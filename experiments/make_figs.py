"""Regenerate every data figure of the paper from the v3 implementation and results/*.json.
Writes paper/figs/*.jpg (or the directory given as the first argument)."""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, AESGCMSIV, ChaCha20Poly1305  # noqa: E402
from scipy.stats import binom  # noqa: E402

from common import RES, c, det_bytes, det_int, images, receiver, wu_npcr_threshold, wu_uaci_interval  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "..", "paper", "figs")
os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(os.path.join(RES, n)))  # noqa: E731
BLUE, ORANGE, GREY, GREEN, PURPLE, RED = "#2a78d6", "#e8613c", "#6b7280", "#1a9e77", "#7b5cc4", "#c2410c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#dddddd", "grid.linewidth": 0.6, "savefig.dpi": 300, "lines.linewidth": 1.6})
rk = receiver()
HL = c.SUITES[1].hdrlen + 32


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)
    print("wrote", name)


def cipher(img, r=None, N=None):
    pkt = c.encrypt(rk.pk_bytes, img, 1, r, N)
    dt = ">u2" if img.dtype == np.uint16 else np.uint8
    return np.frombuffer(pkt[HL:], dt).reshape(img.shape).astype(img.dtype)


def show16(a):
    """Display a 16-bit image with a 1--99 percentile window."""
    v = a[a > a.min()] if (a > a.min()).mean() > 0.05 else a.ravel()
    lo, hi = np.percentile(v, (1, 99))
    return np.clip((a.astype(float) - lo) / max(hi - lo, 1), 0, 1)


def disp(a, signed=False):
    if signed:
        return show16(a.view(np.int16)), "gray"
    if a.dtype == np.uint16:
        return show16(a), "gray"
    return a, ("gray" if a.ndim == 2 else None)


# ------------------------------------------------------------------ Fig. 2: plain and cipher images
allimg = dict(images("all"))
sel = ["Baboon", "Immunohistochemistry", "Cameraman", "All-black", "Urban100-06", "CT 16-bit", "CR-1 16-bit"]
short = {"Immunohistochemistry": "IHC", "Urban100-06": "Urban100-06 (1024 px)", "CT 16-bit": "CT (16-bit)",
         "CR-1 16-bit": "CR-1 (16-bit)"}
fig, ax = plt.subplots(2, len(sel), figsize=(2.0 * len(sel), 4.3))
for k, n in enumerate(sel):
    p = allimg[n]
    ci = cipher(p)
    for row, a in enumerate((p, ci)):
        im, cm = disp(a, signed=(n.startswith('CT') and row == 0))
        ax[row, k].imshow(im, cmap=cm, vmin=0, vmax=(1 if a.dtype == np.uint16 else 255))
        ax[row, k].axis("off")
    ax[0, k].set_title(short.get(n, n), fontsize=8)
save(fig, "fig2_plain_cipher.jpg")

# ------------------------------------------------------------------ histograms
bab = allimg["Baboon"]
ct = allimg["CT 16-bit"]
fig, ax = plt.subplots(2, 2, figsize=(7, 4.4))
cols = ["#d62728", "#2ca02c", "#1f77b4"]
for k in range(3):
    ax[0, 0].plot(np.bincount(bab[:, :, k].ravel(), minlength=256), color=cols[k], lw=0.9)
    ax[0, 1].plot(np.bincount(cipher(bab)[:, :, k].ravel(), minlength=256), color=cols[k], lw=0.9)
ax[0, 0].set_title("(a) Baboon, plain (R, G, B)")
ax[0, 1].set_title("(b) Baboon, cipher")
ax[0, 1].set_ylim(0, 1.6 * 512 * 512 / 256)
cc = cipher(ct)
ax[1, 0].plot(np.bincount(ct.ravel() >> 8, minlength=256), color=GREY, lw=0.9)
ax[1, 1].plot(np.bincount(cc.ravel() >> 8, minlength=256), color=GREY, lw=0.9)
ax[1, 1].set_ylim(0, 1.6 * ct.size / 256)
ax[1, 0].set_title("(c) CT 16-bit, plain (256 bins)")
ax[1, 1].set_title("(d) CT 16-bit, cipher (256 bins)")
for a in ax.ravel():
    a.set_xlim(0, 255)
    a.set_xlabel("value (16-bit: high byte)" if a in ax[1] else "value")
ax[0, 0].set_ylabel("count")
ax[1, 0].set_ylabel("count")
fig.tight_layout()
save(fig, "fig_hist.jpg")

# ------------------------------------------------------------------ local entropy
st = J("stats.json")
names = [r["image"] for r in st if r["B"] == 8]
le = [r["local_entropy"] for r in st if r["B"] == 8]
fig, ax = plt.subplots(figsize=(6.5, 2.6))
for i, v in enumerate(le):
    ax.scatter([i] * len(v), v, color=BLUE, s=16, zorder=3)
ax.axhspan(7.89939, 7.90557, color=BLUE, alpha=0.12, lw=0)
ax.axhline(7.902469, color=GREY, lw=0.8, ls="--")
ax.set_xticks(range(len(names)))
ax.set_xticklabels([short.get(n, n).replace(" (1024 px)", "") for n in names], rotation=30, ha="right")
ax.set_ylabel("local entropy (bits)")
ax.set_title("Local Shannon entropy per channel (k = 30, 1,936 pixels); band: acceptance interval, dashed: ideal mean", fontsize=8)
save(fig, "fig_lse.jpg")

# ------------------------------------------------------------------ correlation of adjacent pixels
g = bab[:, :, 1]
gc = cipher(bab)[:, :, 1]
rng = np.random.default_rng(1)
i, j = rng.integers(0, 511, 3000), rng.integers(0, 511, 3000)
fig, ax = plt.subplots(1, 2, figsize=(6.5, 3))
for a, x, t in ((ax[0], g, "(a) plain"), (ax[1], gc, "(b) cipher")):
    a.scatter(x[i, j], x[i, j + 1], s=1.5, color=BLUE, alpha=0.6)
    rr = np.corrcoef(x[:, :-1].ravel().astype(float), x[:, 1:].ravel().astype(float))[0, 1]
    a.set_title(f"{t}, Baboon G channel, horizontal (r = {rr:.4f})", fontsize=8)
    a.set_xlim(0, 255)
    a.set_ylim(0, 255)
    a.set_aspect("equal")
    a.set_xlabel("pixel (i, j)")
ax[0].set_ylabel("pixel (i, j+1)")
save(fig, "fig_corr.jpg")

# ------------------------------------------------------------------ NPCR/UACI, standardised per image size
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
from scipy.stats import norm  # noqa: E402
zn, zu = norm.ppf(0.95), norm.ppf(0.975)
for k, r in enumerate(st):
    F = 65535 if r["B"] == 16 else 255
    MN = r["H"] * r["W"]
    mu_n, sd_n = F / (F + 1), np.sqrt(F / ((F + 1) ** 2 * MN))
    mu_u = (F + 2) / (3 * F + 3)
    sd_u = np.sqrt((F + 2) * (F * F + 2 * F + 3) / (18 * (F + 1) ** 2 * MN * F))
    n = (np.array(r["npcr_all"]) - mu_n) / sd_n
    u = (np.array(r["uaci_all"]) - mu_u) / sd_u
    x = k + rng.uniform(-0.28, 0.28, n.size)
    okn, oku = n > -zn, np.abs(u) <= zu
    ax[0].scatter(x[okn], n[okn], s=4, color=BLUE, alpha=0.7, lw=0)
    ax[0].scatter(x[~okn], n[~okn], s=10, color=ORANGE, marker="x", lw=0.9)
    ax[1].scatter(x[oku], u[oku], s=4, color=BLUE, alpha=0.7, lw=0)
    ax[1].scatter(x[~oku], u[~oku], s=10, color=ORANGE, marker="x", lw=0.9)
ax[0].axhline(-zn, color="k", lw=1)
ax[1].axhline(zu, color="k", lw=1)
ax[1].axhline(-zu, color="k", lw=1)
lab = [short.get(r["image"], r["image"]).replace(" (1024 px)", "").replace(" 16-bit", "").replace(" (16-bit)", "")
       .replace("Urban100-", "U").replace("Immunohistochemistry", "IHC") for r in st]
for a, t in ((ax[0], "(a) NPCR, standardised"), (ax[1], "(b) UACI, standardised")):
    a.set_xticks(range(len(st)))
    a.set_xticklabels(lab, rotation=60, ha="right", fontsize=7)
    a.set_title(t)
    a.set_ylabel("z = (value - mean) / s.d.")
    a.axvline(6.5, color=GREY, lw=0.6, ls=":")
    a.axvline(9.5, color=GREY, lw=0.6, ls=":")
fig.tight_layout()
save(fig, "fig_npcr.jpg")

# ------------------------------------------------------------------ key sensitivity
pkt = c.encrypt(rk.pk_bytes, bab, 1, det_int("ks-r", c.ORDER[1]), det_bytes("ks-N"))


def unver(key, p):
    _, P = c.decrypt_unverified_for_analysis(key, p)
    return np.frombuffer(P, np.uint8).reshape(bab.shape)


wrong = c.ReceiverKey(1, d=det_int("receiver", c.ORDER[1]) ^ 1)
q = bytearray(pkt)
q[c.SUITES[1].hdrlen - 1] ^= 1
other = c.encrypt(rk.pk_bytes, allimg["Immunohistochemistry"], 1, det_int("ks-r", c.ORDER[1]), det_bytes("ks-N"))
ks = np.frombuffer(other[HL:], np.uint8) ^ allimg["Immunohistochemistry"].ravel()
kpa = (np.frombuffer(pkt[HL:], np.uint8) ^ ks).reshape(bab.shape)
fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.2))
for a, im, t in zip(ax, (unver(rk, pkt), unver(wrong, pkt), unver(rk, bytes(q)), kpa),
                    ("(a) correct key", "(b) $d_B$ one bit off", "(c) N one bit off", "(d) keystream of\nanother image")):
    a.imshow(im)
    a.axis("off")
    a.set_title(t, fontsize=8)
save(fig, "fig_keysens.jpg")

# ------------------------------------------------------------------ avalanche
av = J("security.json")["avalanche"]
fig, ax = plt.subplots(1, 2, figsize=(7, 2.7))
ax[0].hist(np.array(av["per_input"]) * 100, bins=30, color=BLUE, edgecolor="white", lw=0.5)
ax[0].axvline(50, color="k", lw=1)
ax[0].set_xlabel("output bits changed (%)")
ax[0].set_ylabel("flipped input bits")
ax[0].set_title("(a) per flipped input bit (1,000)")
pb = np.array(av["per_bit_prob"])
cnt = np.round(pb * 1000).astype(int)
h = np.bincount(cnt, minlength=1001)
xs = np.arange(430, 571)
ax[1].bar(xs, h[xs], color=BLUE, width=1.0, lw=0)
ax[1].plot(xs, binom.pmf(xs, 1000, 0.5) * pb.size, color=ORANGE, lw=1.4, label="binomial(1000, 1/2)")
ax[1].set_xlabel("flips of an output bit in 1,000 trials")
ax[1].set_ylabel("output bits")
ax[1].set_title("(b) per output bit (32,768)")
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig, "fig_avalanche.jpg")

# ------------------------------------------------------------------ noise and occlusion
rng2 = np.random.default_rng(7)
pk = c.encrypt(rk.pk_bytes, bab)
rows = []
for dens in (0.01, 0.05, 0.10):
    q = bytearray(pk)
    body = np.frombuffer(bytes(q[HL:]), np.uint8).copy()
    m = rng2.random(body.size) < dens
    body[m] = np.where(rng2.random(m.sum()) < 0.5, 0, 255)
    q[HL:] = body.tobytes()
    rows.append((body.reshape(bab.shape), unver(rk, bytes(q)), f"salt-and-pepper {int(dens*100)}%"))
for side in (64, 128, 256):
    q = bytearray(pk)
    body = np.frombuffer(bytes(q[HL:]), np.uint8).reshape(bab.shape).copy()
    body[:side, :side] = 0
    q[HL:] = body.tobytes()
    rows.append((body, unver(rk, bytes(q)), f"occlusion {side}$\\times${side}"))
fig, ax = plt.subplots(2, 6, figsize=(10, 3.7))
for k, (cimg, dec, t) in enumerate(rows):
    ax[0, k].imshow(cimg)
    ax[1, k].imshow(dec)
    ax[0, k].set_title(t, fontsize=7.5)
    ax[1, k].set_title("decrypted, unverified", fontsize=7.5)
    ax[0, k].axis("off")
    ax[1, k].axis("off")
save(fig, "fig_robust.jpg")

# ------------------------------------------------------------------ session reuse
p1, p2 = allimg["Baboon"], allimg["Immunohistochemistry"]
s = c.SUITES[1]
r0, N0 = det_int("RR", c.ORDER[1]), det_bytes("NN")


def kem_key(shape):
    enc, N, kv = c.encap(rk.pk_bytes, s, r0, N0)
    return c.make_hdr(s, *shape, 8, enc, N), kv["k_enc"]


def aenc(cls, img):
    hdr, key = kem_key(img.shape)
    return np.frombuffer(cls(key).encrypt(b"\0" * 12, img.tobytes(), hdr)[:-16], np.uint8).reshape(img.shape)


panels = [(p1 ^ p2, "(a) $P_1 \\oplus P_2$")]
for cls, nm in ((AESGCM, "AES-256-GCM"), (ChaCha20Poly1305, "ChaCha20-Poly1305"), (AESGCMSIV, "AES-256-GCM-SIV")):
    panels.append((aenc(cls, p1) ^ aenc(cls, p2), nm))
panels.append((cipher(p1, r0, N0) ^ cipher(p2, r0, N0), "ECDH-SIV"))
fig, ax = plt.subplots(1, 5, figsize=(10, 2.5))
for k, (im, t) in enumerate(panels):
    ax[k].imshow(im)
    ax[k].axis("off")
    if k:
        rr = np.corrcoef(im.astype(float).ravel(), (p1 ^ p2).astype(float).ravel())[0, 1]
        t = f"({'abcde'[k]}) {t}\n(corr = {rr:.4f})"
    ax[k].set_title(t, fontsize=8)
save(fig, "fig7_session_reuse.jpg")

# ------------------------------------------------------------------ T-function matrices
chn = J("chaining.json")["rup"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
for a, m, t in ((ax[0], chn["tfunc_matrix"], "(a) ECDH-SIV-BC, unverified"), (ax[1], chn["tfunc_matrix_xor"], "(b) ECDH-SIV (XOR), unverified")):
    im = a.imshow(np.array(m), cmap="Blues", vmin=0, vmax=1, origin="upper")
    a.set_title(t, fontsize=8)
    a.set_xlabel("bit i of the released $B_1$")
    a.set_ylabel("flipped bit of $D_1$") if a is ax[0] else None
    a.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="fraction of 20 keys")
save(fig, "fig_tfunc.jpg")

# ------------------------------------------------------------------ scaling (C++, OpenSSL 4.0.2)
sc = json.load(open(os.path.join(RES, "scaling.json")))
series = [("ECDH-SIV enc", "ECDH-SIV", BLUE), ("KEM+AES-256-GCM-SIV", "KEM + AES-GCM-SIV", ORANGE),
          ("KEM+AES-256-SIV", "KEM + AES-SIV", PURPLE), ("KEM+AES-256-GCM", "KEM + AES-GCM", GREEN),
          ("KEM+ChaCha20-Poly1305", "KEM + ChaCha20-Poly1305", GREY)]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for a, cfg, t in ((ax[0], "on", "(a) all extensions available"), (ax[1], "alloff", "(b) all CPU extensions disabled")):
    for key, nm, col in series:
        pts = sc[cfg][key]
        a.plot([p[0] / 2**20 for p in pts], [p[1] for p in pts], marker="o", ms=3.5, color=col, label=nm)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("image size (MiB)")
    a.set_title(t, fontsize=8.5)
ax[0].set_ylabel("encryption time (ms)")
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig, "fig_timing.jpg")
