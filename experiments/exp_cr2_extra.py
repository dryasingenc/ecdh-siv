"""Follow-up of the one per-image count outside its range in Table 8 (CR-2, NPCR).

Repeats the single-sample differential trial of exp_stats.py on CR-2, under the same repeated session
(r, N), for 200 further trials with a separate random generator, and records per trial the number of
equal samples (MN * (1 - NPCR)) and whether the NPCR passes the Wu et al. critical value.  For an ideal
cipher the number of equal samples is Binomial(MN, 1/(F+1)), so its mean is MN/(F+1).
"""
import numpy as np
from scipy.stats import binom

from common import c, cipher_array, channels, det_bytes, det_int, images, npcr_uaci, receiver, save, wu_npcr_threshold

TRIALS = 200


def main():
    rk = receiver()
    name, img = [(n, i) for n, i in images("medical16") if n.startswith("CR-2")][0]
    F = 65535
    MN = img.shape[0] * img.shape[1]
    r, N = det_int("rr-" + name, c.ORDER[1]), det_bytes("NN-" + name)      # the session of exp_stats.py
    ref = cipher_array(c.encrypt(rk.pk_bytes, img, 1, r, N), img.shape, img.dtype)
    nthr = wu_npcr_threshold(F, MN)
    pn = float(binom.sf(np.floor(nthr * MN), MN, F / (F + 1)))
    rng = np.random.default_rng(2026)
    flat = img.reshape(-1)
    equal, passes = [], 0
    for _ in range(TRIALS):
        mod = flat.copy()
        idx = int(rng.integers(0, flat.size))
        mod[idx] = (int(mod[idx]) + 1) % (F + 1)
        C2 = cipher_array(c.encrypt(rk.pk_bytes, mod.reshape(img.shape), 1, r, N), img.shape, img.dtype)
        n_, _ = npcr_uaci(channels(ref)[0], channels(C2)[0], F)
        equal.append(int(round(MN * (1 - n_))))
        passes += n_ > nthr
    lo, hi = binom.ppf(0.025, TRIALS, pn), binom.ppf(0.975, TRIALS, pn)
    out = dict(image=name, H=img.shape[0], W=img.shape[1], trials=TRIALS, seed=2026,
               equal_per_trial=equal, equal_mean=float(np.mean(equal)), equal_expected=MN / (F + 1),
               equal_sd=float(np.std(equal, ddof=1)), npcr_pass=int(passes), npcr_pass_prob=pn,
               npcr_pass_95=[int(lo), int(hi)])
    save("cr2_extra.json", out)
    print(f"{name}: mean equal {out['equal_mean']:.2f} (expected {out['equal_expected']:.2f}), "
          f"NPCR passes {passes}/{TRIALS} (ideal 95% range {out['npcr_pass_95']})")


if __name__ == "__main__":
    main()
