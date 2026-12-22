"""Statistical and differential tests of ECDH-SIV/3 cipher-images (Tables 7, 8 and the threshold table).

For each image: entropy, chi^2, local entropy (8-bit), adjacent-pixel correlation, and 50 single-sample
differential trials under a repeated session, scored per channel against the Wu et al. critical values
computed for that image's own size H x W and sample range F = 2^B - 1.  The expected number of passes
of an ideal source is obtained with the same dependence structure (one shared reference per image).
"""
import time

import numpy as np
from scipy.stats import binom, norm

from common import (c, cipher_array, channels, chi2, chi2_crit, corr, det_bytes, det_int, entropy,
                    images, local_entropy, npcr_uaci, receiver, save, wu_npcr_threshold, wu_uaci_interval)

TRIALS = 50


def ideal_pass_distribution(F, MN, nch, rng, reps=4000, alpha=0.05):
    """Distribution of the number of NPCR and UACI passes of an ideal cipher over TRIALS trials x nch channels."""
    nthr = wu_npcr_threshold(F, MN, alpha)
    lo, hi = wu_uaci_interval(F, MN, alpha)
    # NPCR: given any reference, the number of differing samples is Binomial(MN, F/(F+1)), independent per trial
    pn = binom.sf(np.floor(nthr * MN), MN, F / (F + 1))
    npcr_counts = rng.binomial(TRIALS * nch, pn, reps)
    # UACI: depends on the reference a; per sample E|a-b| and Var|a-b| for uniform b in [0, F]
    v = np.arange(F + 1, dtype=np.float64)
    m1 = (v * (v + 1) / 2 + (F - v) * (F - v + 1) / 2) / (F + 1)            # E|a-b|
    m2 = ((v * (v + 1) * (2 * v + 1)) / 6 + ((F - v) * (F - v + 1) * (2 * (F - v) + 1)) / 6) / (F + 1)
    var = m2 - m1 ** 2
    uaci_counts = np.zeros(reps, np.int64)
    for _ in range(nch):
        if F == 255:
            hist = rng.multinomial(MN, np.full(F + 1, 1 / (F + 1)), size=reps)          # reference histogram
            mean = hist @ m1 / (MN * F)
            sd = np.sqrt(hist @ var) / (MN * F)
        else:   # 16-bit: reference histogram via its first two moments (CLT on the reference itself)
            mean = rng.normal(m1.mean(), m1.std() / np.sqrt(MN), reps) / F
            sd = np.full(reps, np.sqrt(var.mean() * MN)) / (MN * F)
        pu = norm.cdf((hi - mean) / sd) - norm.cdf((lo - mean) / sd)
        uaci_counts += rng.binomial(TRIALS, pu)
    q = lambda x: [int(np.percentile(x, 2.5)), int(np.percentile(x, 97.5))]  # noqa: E731
    return dict(npcr_pass_prob=float(pn), npcr_95=q(npcr_counts), uaci_95=q(uaci_counts),
                npcr_draws=npcr_counts.tolist(), uaci_draws=uaci_counts.tolist(),
                npcr_threshold=float(nthr), uaci_interval=[float(lo), float(hi)])


def main():
    rk = receiver()
    rng = np.random.default_rng(1)
    out = []
    for group in ("standard", "highres", "medical16"):
        for name, img in images(group):
            t0 = time.time()
            F = 65535 if img.dtype == np.uint16 else 255
            bins = F + 1
            H, W = img.shape[:2]
            MN = H * W
            nch = 1 if img.ndim == 2 else img.shape[2]
            fresh = c.encrypt(rk.pk_bytes, img, 1, det_int("r-" + name, c.ORDER[1]), det_bytes("N-" + name))
            C = cipher_array(fresh, img.shape, img.dtype)
            ch_c, ch_p = channels(C), channels(img)
            rec = dict(image=name, group=group, H=H, W=W, C=nch, B=16 if F == 65535 else 8)
            rec["entropy"] = [entropy(x, bins) for x in ch_c]
            rec["entropy_plain"] = [entropy(x, bins) for x in ch_p]
            rec["chi2"] = [chi2(x, bins) for x in ch_c]
            rec["chi2_crit"] = chi2_crit(bins)
            if F == 255:
                rec["local_entropy"] = [local_entropy(x, seed=k) for k, x in enumerate(ch_c)]
            rec["corr_cipher"] = [corr(x, rng) for x in ch_c]
            rec["corr_plain"] = [corr(x, rng) for x in ch_p]
            # differential trials under a repeated session
            r, N = det_int("rr-" + name, c.ORDER[1]), det_bytes("NN-" + name)
            ref = cipher_array(c.encrypt(rk.pk_bytes, img, 1, r, N), img.shape, img.dtype)
            nthr = wu_npcr_threshold(F, MN)
            lo, hi = wu_uaci_interval(F, MN)
            npcr, uaci, npass, upass = [], [], 0, 0
            flat = img.reshape(-1)
            for t in range(TRIALS):
                mod = flat.copy()
                idx = int(rng.integers(0, flat.size))
                mod[idx] = (int(mod[idx]) + 1) % (F + 1)
                C2 = cipher_array(c.encrypt(rk.pk_bytes, mod.reshape(img.shape), 1, r, N), img.shape, img.dtype)
                for a, b in zip(channels(ref), channels(C2)):
                    n_, u_ = npcr_uaci(a, b, F)
                    npcr.append(n_)
                    uaci.append(u_)
                    npass += n_ > nthr
                    upass += lo <= u_ <= hi
            rec.update(npcr_mean=float(np.mean(npcr)), uaci_mean=float(np.mean(uaci)), npcr_pass=int(npass),
                       uaci_pass=int(upass), tests=len(npcr), npcr_all=npcr, uaci_all=uaci,
                       ideal=ideal_pass_distribution(F, MN, nch, rng))
            # two fresh sessions of the same image
            f2 = cipher_array(c.encrypt(rk.pk_bytes, img, 1), img.shape, img.dtype)
            rec["fresh_vs_fresh_npcr"] = npcr_uaci(C, f2, F)[0]
            rec["seconds"] = time.time() - t0
            out.append(rec)
            print(f"{name:22s} {H}x{W}x{nch} B={rec['B']} H={min(rec['entropy']):.4f} "
                  f"NPCR {rec['npcr_mean']*100:.4f} {npass}/{len(npcr)} (ideal {rec['ideal']['npcr_95']}) "
                  f"UACI {rec['uaci_mean']*100:.4f} {upass}/{len(npcr)} (ideal {rec['ideal']['uaci_95']}) "
                  f"thr {nthr*100:.4f} [{lo*100:.4f},{hi*100:.4f}] {rec['seconds']:.0f}s", flush=True)
            save("stats.json", out)


if __name__ == "__main__":
    main()
