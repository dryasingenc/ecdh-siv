"""Shared helpers: test images, deterministic keys, statistics and the Wu et al. critical values."""
import glob
import hashlib
import json
import os
import sys

import cv2
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ecdhsiv import core as c  # noqa: E402

IMG = os.path.join(ROOT, "data", "images")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


def det_int(label, mod):
    """Deterministic scalar from a label, so every result can be reproduced."""
    return int.from_bytes(hashlib.sha512(label.encode()).digest(), "big") % (mod - 1) + 1


def det_bytes(label, n=16):
    return hashlib.sha256(label.encode()).digest()[:n]


def receiver(label="receiver", sid=1):
    return c.ReceiverKey(sid, d=det_int(label, c.ORDER[sid]))


def _dcm(name):
    import pydicom
    a = pydicom.dcmread(os.path.join(IMG, "dcm", name)).pixel_array
    if a.dtype == np.int16:                 # CT: store the two's-complement bit pattern as uint16
        a = a.view(np.uint16)
    return np.ascontiguousarray(a)


def images(group="standard"):
    """Returns a list of (name, array).  group: standard | highres | medical16 | all."""
    out = []
    if group in ("standard", "all"):
        out += [("Baboon", cv2.cvtColor(cv2.imread(os.path.join(IMG, "baboon.png")), cv2.COLOR_BGR2RGB)),
                ("Rocket", np.load(os.path.join(IMG, "sk_rocket.npy"))),
                ("Immunohistochemistry", np.load(os.path.join(IMG, "sk_immunohistochemistry.npy"))),
                ("Coffee", np.load(os.path.join(IMG, "sk_coffee.npy"))),
                ("Cameraman", np.load(os.path.join(IMG, "sk_camera.npy"))),
                ("All-black", np.zeros((512, 512, 3), np.uint8)),
                ("All-white", np.full((512, 512, 3), 255, np.uint8))]
    if group in ("highres", "all"):
        for f in ("u06", "u02", "u09"):
            out.append(("Urban100-" + f[1:], cv2.cvtColor(cv2.imread(os.path.join(IMG, "urban", f + ".png")), cv2.COLOR_BGR2RGB)))
    if group in ("medical16", "all"):
        out += [("CT 16-bit", _dcm("693_UNCR.dcm")), ("MR 16-bit", _dcm("MR2_UNCR.dcm")),
                ("CR-1 16-bit", _dcm("RG1_UNCR.dcm")), ("CR-2 16-bit", _dcm("RG3_UNCR.dcm"))]
    return out


def channels(a):
    return [a] if a.ndim == 2 else [a[:, :, k] for k in range(a.shape[2])]


# ----------------------------------------------------------------------------- statistics
def wu_npcr_threshold(F, MN, alpha=0.05):
    mu = F / (F + 1)
    sd = np.sqrt(F / ((F + 1) ** 2 * MN))
    return mu - norm.ppf(1 - alpha) * sd


def wu_uaci_interval(F, MN, alpha=0.05):
    mu = (F + 2) / (3 * F + 3)
    var = (F + 2) * (F * F + 2 * F + 3) / (18 * (F + 1) ** 2 * MN * F)
    z = norm.ppf(1 - alpha / 2)
    return mu - z * np.sqrt(var), mu + z * np.sqrt(var)


def npcr_uaci(a, b, F):
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    return float(np.mean(a != b)), float(np.mean(np.abs(a - b)) / F)


def entropy(x, bins):
    h = np.bincount(x.ravel(), minlength=bins).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def chi2(x, bins):
    h = np.bincount(x.ravel(), minlength=bins).astype(np.float64)
    e = x.size / bins
    return float(((h - e) ** 2 / e).sum())


def chi2_crit(bins, alpha=0.05):
    from scipy.stats import chi2 as C
    return float(C.ppf(1 - alpha, bins - 1))


def local_entropy(x, k=30, tb=1936, seed=0):
    rng = np.random.default_rng(seed)
    side = int(np.sqrt(tb))
    H, W = x.shape
    s = 0.0
    for _ in range(k):
        i, j = rng.integers(0, H - side), rng.integers(0, W - side)
        s += entropy(x[i:i + side, j:j + side], 256)
    return s / k


def corr(x, rng, n=3000):
    H, W = x.shape
    out = {}
    for name, (di, dj) in {"h": (0, 1), "v": (1, 0), "d": (1, 1)}.items():
        i = rng.integers(0, H - di, n)
        j = rng.integers(0, W - dj, n)
        a, b = x[i, j].astype(float), x[i + di, j + dj].astype(float)
        out[name] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return out


def cipher_array(pkt, shape, dtype):
    """Cipher-image of a packet, viewed with the plain image's shape and sample type."""
    hl = c.SUITES[pkt[10]].hdrlen
    body = pkt[hl + c.TAG_LEN:]
    if dtype == np.uint16:
        return np.frombuffer(body, ">u2").astype(np.uint16).reshape(shape)
    return np.frombuffer(body, np.uint8).reshape(shape)


def env_info():
    """Records the actual library versions and CPU settings of a measurement run."""
    import platform
    import ssl
    import cryptography
    from cryptography.hazmat.backends.openssl import backend
    flags = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                flags = line.split(":", 1)[1].split()
                break
    except OSError:
        pass
    want = ("aes", "vaes", "pclmulqdq", "vpclmulqdq", "sha_ni", "avx2", "avx512f", "ssse3")
    return {"python": platform.python_version(), "cryptography": cryptography.__version__,
            "openssl_used_by_ecdhsiv": backend.openssl_version_text(),
            "openssl_of_python_ssl_module_not_used": ssl.OPENSSL_VERSION,
            "OPENSSL_ia32cap": os.environ.get("OPENSSL_ia32cap", "(unset)"),
            "cpu": platform.processor() or platform.machine(),
            "cpu_flags_present": [f for f in want if f in flags]}


def save(name, obj):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)
    # the environment of every run is recorded next to its result (name.env.json)
    with open(os.path.join(RES, name.rsplit(".", 1)[0] + ".env.json"), "w") as f:
        json.dump(env_info(), f, indent=1)


def stats(v):
    """Mean, 95% confidence half-width of the mean (normal approximation), median and p95 of a list of seconds, in ms."""
    import numpy as _np
    a = _np.asarray(v) * 1e3
    return dict(rounds=int(a.size), mean_ms=float(a.mean()), ci95_ms=float(1.96 * a.std(ddof=1) / _np.sqrt(a.size)),
                median_ms=float(_np.median(a)), p95_ms=float(_np.percentile(a, 95)))
