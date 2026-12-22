"""Same-platform comparison with three ECC image ciphers (Section 7.14, Table 13).

All schemes run in one Python process on the same OpenSSL 4.0.2 build, with per-pixel loops of the
baselines in C (baselines/baselines.c).  For each scheme: key setup (public-key, hash and table work),
bulk (per-pixel) time, end-to-end throughput and ciphertext expansion, at three image sizes.
"""
import json
import os
import sys
import time

import numpy as np

from common import RES, ROOT, c, images, receiver, save, stats

sys.path.insert(0, os.path.join(ROOT, "baselines"))
import baselines as B  # noqa: E402


def main():
    base = images("highres")[0][1]                   # 1024 x 1024 x 3 Urban100 image
    import cv2
    sizes = {"512x512x3": cv2.resize(base, (512, 512), interpolation=cv2.INTER_AREA), "1024x1024x3": base,
             "2048x2048x3": cv2.resize(base, (2048, 2048), interpolation=cv2.INTER_CUBIC)}
    rk = receiver()
    # ONLY=<scheme name> re-measures one scheme and replaces its rows in an existing baselines.json
    only = os.environ.get("ONLY")
    if only:
        prev = json.load(open(os.path.join(RES, "baselines.json")))
    out = dict(deviations=B.DEVIATIONS, rows=[])
    for sname, img in sizes.items():
        L = img.size
        reps = int(os.environ.get("ROUNDS", 1000))     # every scheme, including He 2025 (0.9-15 s per image)
        # ECDH-SIV (Python, same process)
        t_setup, t_bulk = [], []
        for _ in range(0 if only else reps):
            t0 = time.perf_counter()
            enc, N, kv = c.encap(rk.pk_bytes, c.SUITES[1])
            t1 = time.perf_counter()
            hdr = c.make_hdr(c.SUITES[1], img.shape[0], img.shape[1], 3, 8, enc, N)
            P = img.tobytes()
            tau = c.siv_tag(kv["k_mac"], hdr, P)
            c.xor_stream(c.dem_key(c.SUITES[1], kv["k_enc"], tau), P)
            t2 = time.perf_counter()
            t_setup.append(t1 - t0)
            t_bulk.append(t2 - t1)
        rows = [] if only else [dict(scheme="ECDH-SIV (this work)", size=sname, setup=stats(t_setup), bulk=stats(t_bulk),
                     total=stats(np.add(t_setup, t_bulk)), expansion_B=c.SUITES[1].hdrlen + 32)]
        for S in B.SCHEMES:
            if only and S.name != only:
                continue
            s = S()
            ts, tb, ov = [], [], 0
            for _ in range(reps):
                t0 = time.perf_counter()
                k = s.setup(img)
                t1 = time.perf_counter()
                _, ov = s.bulk(img, k)
                t2 = time.perf_counter()
                ts.append(t1 - t0)
                tb.append(t2 - t1)
            rows.append(dict(scheme=S.name, size=sname, setup=stats(ts), bulk=stats(tb), total=stats(np.add(ts, tb)),
                             expansion_B=ov))
        for r in rows:
            r["setup_ms"], r["bulk_ms"], r["total_ms"] = r["setup"]["mean_ms"], r["bulk"]["mean_ms"], r["total"]["mean_ms"]
            r["rounds"], r["total_ci95_ms"] = r["total"]["rounds"], r["total"]["ci95_ms"]
            r["MBps"] = L / r["total_ms"] / 1e3
            r["L"] = L
            print(f"{r['size']:12s} {r['scheme']:22s} setup {r['setup_ms']:8.2f} ms  bulk {r['bulk_ms']:9.2f} ms  "
                  f"{r['MBps']:8.1f} MB/s  +{r['expansion_B']} B", flush=True)
        out["rows"] += rows
        if only:
            merged = [r for r in prev["rows"] if not (r["scheme"] == only and r["size"] == sname)]
            merged += rows
            prev["rows"] = merged
            save("baselines.json", prev)
        else:
            save("baselines.json", out)


if __name__ == "__main__":
    main()
