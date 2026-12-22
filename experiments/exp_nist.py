"""NIST SP 800-22 Rev. 1a on 100 sequences of 10^6 bits taken from fresh ECDH-SIV/3 cipher-images.

Uses sp80022.py (this repository; checked against the worked examples of SP 800-22 and calibrated
on os.urandom sequences, see nist_validate.py) with the SP 800-22 decision
rules: a test passes if the proportion of sequences with P >= 0.01 lies in the confidence interval
p_hat +- 3 sqrt(p_hat (1 - p_hat) / m) and the uniformity P-value of its P-values is >= 0.0001.
Multi-statistic tests are reported with their lowest proportion and lowest P_T.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.special import gammaincc

from common import c, det_bytes, det_int, images, receiver, save

M, NBITS = 100, 10 ** 6


def sequences():
    rk = receiver()
    imgs = [x for n, x in images("standard")[:3]]
    seqs, k = [], 0
    while len(seqs) < M:
        img = imgs[k % 3]
        pkt = c.encrypt(rk.pk_bytes, img, 1, det_int(f"nist{k}", c.ORDER[1]), det_bytes(f"nist{k}"))
        bits = np.unpackbits(np.frombuffer(pkt[c.SUITES[1].hdrlen + 32:], np.uint8)).astype(np.int64)
        for j in range(bits.size // NBITS):
            if len(seqs) < M:
                seqs.append(bits[j * NBITS:(j + 1) * NBITS])
        k += 1
    return seqs


def summarize(res):
    """SP 800-22 decision rules over m sequences: proportion within p_hat - 3 sqrt(p_hat(1-p_hat)/m) and P_T >= 1e-4."""
    import sp80022
    table = {}
    for name, _ in sp80022.TESTS:
        per = [r[name] for r in res if r.get(name) is not None]
        m = len(per)
        k = len(per[0])
        props, pts = [], []
        for j in range(k):
            col = np.array([x[j] for x in per])
            props.append(int((col >= 0.01).sum()))
            pts.append(uniformity(col))
        phat = 0.99
        thr = int(np.floor((phat - 3 * np.sqrt(phat * (1 - phat) / m)) * m))
        table[name] = dict(sequences=m, statistics=k, min_pass=int(min(props)), min_PT=float(min(pts)),
                           threshold=thr, passed=bool(min(props) >= thr and min(pts) >= 1e-4))
        print(f"{name:28s} {min(props)}/{m} (thr {thr}) P_T {min(pts):.4f} stats {k} "
              f"{'PASS' if table[name]['passed'] else 'FAIL'}", flush=True)
    return table


def uniformity(p):
    h, _ = np.histogram(p, bins=10, range=(0, 1))
    e = len(p) / 10
    chi = ((h - e) ** 2 / e).sum()
    return float(gammaincc(9 / 2, chi / 2))


def run_one(seq):
    import sp80022
    return sp80022.run_all(seq)


def main():
    t0 = time.time()
    seqs = sequences()
    with Pool(2) as pool:
        res = pool.map(run_one, seqs)
    print(f"tests done in {time.time()-t0:.0f}s", flush=True)
    table = summarize(res)
    save("nist.json", dict(implementation="sp80022.py (this repository), STS 2.1.2 default parameters",
                           sequences=M, bits=NBITS, tests=table))


if __name__ == "__main__":
    main()
