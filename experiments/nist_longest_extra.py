"""Follow-up of the longest-run result of the generator calibration (nist_validation.json).

Runs the longest-run-of-ones test of sp80022.py on 1,500 further 10^6-bit sequences from os.urandom and
compares the pass rate with that of an ideal source.  The test's statistic is discrete, so its pass
probability at alpha = 0.01 is not exactly 0.99; it is estimated here by drawing the block counts from
the test's own class probabilities (multinomial, 10^7 draws).
"""
import os
from multiprocessing import Pool

import numpy as np
from scipy.stats import chi2

import sp80022 as s
from common import save

SEQ, BITS = 1500, 10**6
PI = np.array([0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727])   # sp80022.longest_run, n >= 750000
NBLK, K = 100, 6


def one(_):
    return s.longest_run(np.unpackbits(np.frombuffer(os.urandom(BITS // 8), np.uint8)))[0]


def ideal_pass(draws=10**7, seed=2026):
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(draws // 10**6):
        v = rng.multinomial(NBLK, PI, size=10**6)
        stat = ((v - NBLK * PI) ** 2 / (NBLK * PI)).sum(axis=1)
        ok += int((chi2.sf(stat, K) >= 0.01).sum())
    return ok / draws


def main():
    with Pool(2) as p:
        pv = p.map(one, range(SEQ))
    rate = float(np.mean(np.array(pv) >= 0.01))
    ip = ideal_pass()
    out = dict(sequences=SEQ, bits=BITS, pass_rate=rate, passes=int(np.sum(np.array(pv) >= 0.01)),
               ideal_pass_prob=ip, ideal_draws=10**7, p_values=pv)
    save("nist_longest_extra.json", out)
    print(f"longest run: {out['passes']}/{SEQ} = {rate*100:.2f}% (ideal source {ip*100:.2f}%)")


if __name__ == "__main__":
    main()
