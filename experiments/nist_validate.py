"""Calibration of sp80022.py: 300 os.urandom sequences (expected pass proportion ~0.99, uniform P-values)
and 100 sequences from a source with P(1) = 0.502 (frequency-type tests should fail)."""
import os, numpy as np, json
from multiprocessing import Pool
import sp80022 as s
from exp_nist import summarize

def one(seed):
    rng = np.random.default_rng(seed)
    return s.run_all(np.unpackbits(np.frombuffer(os.urandom(125000), np.uint8)))

def biased(seed):
    rng = np.random.default_rng(seed)
    return s.run_all((rng.random(10**6) < 0.502).astype(np.uint8))

if __name__ == "__main__":
    with Pool(2) as p:
        r = p.map(one, range(300)); b = p.map(biased, range(100))
    print("== os.urandom, 300 sequences"); a = summarize(r)
    print("== P(1)=0.502, 100 sequences"); c = summarize(b)
    json.dump(dict(urandom=a, biased=c), open("../results/nist_validation.json", "w"), indent=1)
