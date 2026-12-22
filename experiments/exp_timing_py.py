"""Python timings (cryptography 50.0.1 / OpenSSL 4.0.2): KEM, data layer and end-to-end, per configuration.

Run as:  python3 exp_timing_py.py <config>     (the OPENSSL_ia32cap mask is set by run_timing_py.sh)
"""
import json
import os
import random
import sys
import time

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, AESGCMSIV, AESSIV, ChaCha20Poly1305

from common import save, stats, RES, c, receiver

cfg = sys.argv[1]
SIZES = [65536, 786432, 3145728, 12582912]
ROUNDS = int(os.environ.get("ROUNDS", 1000))   # interleaved rounds per size, after 10 warm-up rounds


def dem_ecdh_siv(s, k_mac, k_enc, hdr, P):
    tau = c.siv_tag(k_mac, hdr, P)
    return tau + c.xor_stream(c.dem_key(s, k_enc, tau), P)


def main():
    rks = {sid: receiver("timing", sid) for sid in (1, 2, 3)}
    out = []
    for L in SIZES:
        img = np.frombuffer(os.urandom(L), np.uint8).reshape(1, -1)
        P = img.tobytes()
        s = c.SUITES[1]
        enc, N, kv = c.encap(rks[1].pk_bytes, s)
        hdr = c.make_hdr(s, 1, L, 1, 8, enc, N)
        k_mac, k_enc = kv["k_mac"], kv["k_enc"]
        siv64 = c.hkdf_expand(k_enc, s.lab(b"siv64"), 64)
        pk1 = c.encrypt(rks[1].pk_bytes, img, 1)
        pk3 = c.encrypt(rks[3].pk_bytes, img, 3)
        jobs = {
            "KEM suite 1": lambda: c.encap(rks[1].pk_bytes, c.SUITES[1]),
            "KEM suite 2": lambda: c.encap(rks[2].pk_bytes, c.SUITES[2]),
            "KEM suite 3 (hybrid)": lambda: c.encap(rks[3].pk_bytes, c.SUITES[3]),
            "DEM ECDH-SIV": lambda: dem_ecdh_siv(s, k_mac, k_enc, hdr, P),
            "DEM AES-256-GCM-SIV": lambda: AESGCMSIV(k_enc).encrypt(b"\0" * 12, P, hdr),
            "DEM AES-256-SIV": lambda: AESSIV(siv64).encrypt(P, [hdr]),
            "DEM AES-256-GCM": lambda: AESGCM(k_enc).encrypt(b"\0" * 12, P, hdr),
            "DEM ChaCha20-Poly1305": lambda: ChaCha20Poly1305(k_enc).encrypt(b"\0" * 12, P, hdr),
            "ECDH-SIV enc suite 1": lambda: c.encrypt(rks[1].pk_bytes, img, 1),
            "ECDH-SIV dec suite 1": lambda: c.decrypt(rks[1], pk1, return_raw=True),
            "ECDH-SIV enc suite 2": lambda: c.encrypt(rks[2].pk_bytes, img, 2),
            "ECDH-SIV enc suite 3": lambda: c.encrypt(rks[3].pk_bytes, img, 3),
            "ECDH-SIV dec suite 3": lambda: c.decrypt(rks[3], pk3, return_raw=True),
        }
        t = {k: [] for k in jobs}
        names = list(jobs)
        for r in range(-10, ROUNDS):
            random.shuffle(names)
            for k in names:
                t0 = time.perf_counter()
                jobs[k]()
                dt = time.perf_counter() - t0
                if r >= 0:
                    t[k].append(dt)
        for k, v in t.items():
            st = stats(v)
            out.append(dict(config=cfg, job=k, L=L, **st, MBps=L / st["mean_ms"] / 1e3))
            print(f"{cfg},{k},{L},{st['mean_ms']:.4f},{st['ci95_ms']:.4f}", flush=True)
    save(f"timing_py_{cfg}.json", out)


if __name__ == "__main__":
    main()
