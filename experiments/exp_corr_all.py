"""Adjacent-pixel correlation of cipher-images over ALL adjacent pairs (horizontal, vertical, diagonal)."""
import json, os
import numpy as np
from common import RES, c, images, receiver
rk = receiver()
out = {}
for n, p in images("all"):
    pkt = c.encrypt(rk.pk_bytes, p)
    dt = ">u2" if p.dtype == np.uint16 else np.uint8
    ci = np.frombuffer(pkt[c.SUITES[1].hdrlen + 32:], dt).reshape(p.shape).astype(np.float64)
    vals, pv = [], []
    for ch in ([ci] if ci.ndim == 2 else [ci[:, :, k] for k in range(ci.shape[2])]):
        for a, b in ((ch[:, :-1], ch[:, 1:]), (ch[:-1, :], ch[1:, :]), (ch[:-1, :-1], ch[1:, 1:])):
            vals.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    pl = p.astype(np.float64)
    for ch in ([pl] if pl.ndim == 2 else [pl[:, :, k] for k in range(pl.shape[2])]):
        pv.append(float(np.corrcoef(ch[:, :-1].ravel(), ch[:, 1:].ravel())[0, 1]))
    out[n] = dict(cipher=vals, max_abs=max(abs(v) for v in vals), plain_h=pv, pairs=int(p.shape[0] * p.shape[1]))
    print(n, round(out[n]["max_abs"], 5), [round(v, 4) for v in pv])
json.dump(out, open(os.path.join(RES, "corr_all.json"), "w"), indent=1)
