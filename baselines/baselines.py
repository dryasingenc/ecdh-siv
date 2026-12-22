"""Same-platform re-implementations of three ECC image ciphers, for the comparison of Section 7.14.

Each scheme is timed as  key setup (all public-key, hash and per-session table work)  +  bulk (per-pixel work),
on the same machine and OpenSSL 4.0.2 build as ECDH-SIV.  The re-implementations follow the published
descriptions; choices where a paper leaves details open are listed in DEVIATIONS and in the paper.
"""
import ctypes
import hashlib
import hmac
import os
import struct

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = ctypes.CDLL(os.path.join(HERE, "libbaselines.so"))
u8p = ctypes.POINTER(ctypes.c_uint8)
LIB.zw_chaos.argtypes = [ctypes.c_double, ctypes.c_double, u8p, ctypes.c_size_t]
LIB.zw_chain.argtypes = [u8p, u8p, u8p, ctypes.c_size_t, ctypes.c_int]
LIB.hill_apply.argtypes = [u8p, u8p, u8p, ctypes.c_size_t]
LIB.he_sbox.argtypes = [ctypes.c_double] * 3 + [ctypes.c_size_t, u8p, u8p]
LIB.he_round.argtypes = [u8p, ctypes.c_int, ctypes.c_int, u8p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                         ctypes.c_double, u8p, ctypes.c_uint64, u8p, ctypes.POINTER(ctypes.c_int),
                         ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]

DEVIATIONS = {
    "Zhang-Wang 2018": "brainpoolP512r1 instead of an unspecified 512-bit curve; y-coordinate of uQ recovered by a "
                       "square root (cryptography returns x only); c_1 stored in 64 bytes; the PWLCM sequence is "
                       "restarted at 0.123456789 if it reaches 0 or 1.",
    "Dawahdeh 2018": "brainpoolP512r1 instead of the 31-element toy curve; the 2x2 block K11 is taken from the x "
                     "coordinates of k1 G and k2 G mod 256 and completed to a self-invertible 4x4 matrix "
                     "(K12 = I - K11, K21 = I + K11, K22 = -K11); the sender's key pair is static.",
    "He 2025": "P-256 (secp256r1) for the ECDH key agreement and the ECDSA signature; LSS map of eq. (4) evaluated with a final mod 1; the 2-D permutation uses a SplitMix64 "
               "Fisher-Yates shuffle seeded with permSeed + round; colour images are processed per channel.",
}

ptr = lambda a: a.ctypes.data_as(u8p)  # noqa: E731
P512 = 0xAADD9DB8DBE9C48B3FD4E6AE33C9FC07CB308DB3B3C9D20ED6639CCA703308717D4D9B009BC66842AECDA12AE6A380E62881FF2F2D82C68528AA6056583A48F3
A512 = 0x7830A3318B603B89E2327145AC234CC594CBDD8D3DF91610A83441CAEA9863BC2DED5D5AA8253AA10A2EF1C98B9AC8B57F1117A72BF2C7B9E7C1AC4D77FC94CA
B512 = 0x3DF91610A83441CAEA9863BC2DED5D5AA8253AA10A2EF1C98B9AC8B57F1117A72BF2C7B9E7C1AC4D77FC94CADC083E67984050B75EBAE5DD2809BD638016F723


# ------------------------------------------------------------------ Zhang & Wang 2018
class ZhangWang:
    name = "Zhang-Wang 2018"

    def __init__(self):
        self.sk = ec.generate_private_key(ec.BrainpoolP512R1())
        self.Q = self.sk.public_key()

    def setup(self, img):
        h = hashlib.sha256(img.tobytes()).digest()                                    # eqs. (5)-(7)
        x0 = (np.bitwise_xor.reduce(np.frombuffer(h[:16], np.uint8))) / 255
        q = (np.bitwise_xor.reduce(np.frombuffer(h[16:], np.uint8))) / 510
        x0 = min(max(x0, 1e-6), 1 - 1e-6)
        q = min(max(q, 1e-6), 0.5 - 1e-6)
        eph = ec.generate_private_key(ec.BrainpoolP512R1())                            # C1 = uN
        x2 = int.from_bytes(eph.exchange(ec.ECDH(), self.Q), "big")                    # C2 = uQ
        rhs = (x2 ** 3 + A512 * x2 + B512) % P512
        y2 = pow(rhs, (P512 + 1) // 4, P512)
        t1 = int(x0 * 1e16) * 10 ** 32 + int(q * 1e16) * 10 ** 16                      # eq. (12)
        e2 = (t1 * y2) % P512                                                          # eq. (13)
        C1 = eph.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        return dict(x0=x0, q=q, x2=x2, C1=C1, e2=e2)

    def bulk(self, img, k):
        b = np.ascontiguousarray(img).reshape(-1)
        n = b.size
        pad = (-n) % 63
        b = np.concatenate([b, np.zeros(pad, np.uint8)])
        r = np.empty_like(b)
        LIB.zw_chaos(k["x0"], k["q"], ptr(r), r.size)
        c = np.empty_like(b)
        c1 = ((int.from_bytes(b[:63].tobytes(), "big") * k["x2"]) % P512) ^ int.from_bytes(r[:63].tobytes(), "big")
        c[:63] = np.frombuffer(c1.to_bytes(64, "big")[1:], np.uint8)                    # low 63 bytes in the image
        LIB.zw_chain(ptr(b), ptr(r), ptr(c), b.size, 0)
        return c, len(k["C1"]) + 64 + 1 + pad                                          # C1, e2, high byte of c1, padding


# ------------------------------------------------------------------ Dawahdeh 2018
class Dawahdeh:
    name = "Dawahdeh 2018"

    def __init__(self):
        self.a = ec.generate_private_key(ec.BrainpoolP512R1())
        self.b = ec.generate_private_key(ec.BrainpoolP512R1())

    def setup(self, img):
        k = int.from_bytes(self.a.exchange(ec.ECDH(), self.b.public_key()), "big")     # K_G = n_A P_B = (x, y)
        kx = k
        k1 = ec.derive_private_key(kx % (1 << 500) + 1, ec.BrainpoolP512R1()).public_key().public_numbers()
        k2 = ec.derive_private_key((kx >> 8) % (1 << 500) + 1, ec.BrainpoolP512R1()).public_key().public_numbers()
        K11 = np.array([[k1.x % 256, k1.y % 256], [k2.x % 256, k2.y % 256]], np.int64)
        I = np.eye(2, dtype=np.int64)
        K = np.block([[K11, (I - K11) % 256], [(I + K11) % 256, (-K11) % 256]]) % 256
        assert np.array_equal((K @ K) % 256, np.eye(4, dtype=np.int64))                # self-invertible
        return dict(K=np.ascontiguousarray(K.astype(np.uint8).reshape(-1)))

    def bulk(self, img, k):
        b = np.ascontiguousarray(img).reshape(-1)
        out = np.empty_like(b)
        LIB.hill_apply(ptr(k["K"]), ptr(b), ptr(out), b.size)
        return out, 0


# ------------------------------------------------------------------ He et al. 2025
class He:
    name = "He 2025"

    def __init__(self):
        self.recv = ec.generate_private_key(ec.SECP256R1())
        self.sign = ec.generate_private_key(ec.SECP256R1())

    def setup(self, img):
        eph = ec.generate_private_key(ec.SECP256R1())
        pub = eph.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        sig = self.sign.sign(pub, ec.ECDSA(hashes.SHA256()))                            # eq. (9)
        S = eph.exchange(ec.ECDH(), self.recv.public_key())                              # eq. (8)
        N = os.urandom(12)
        Km = HKDFExpand(hashes.SHA256(), 32, info=b"info").derive(hmac.new(N, S, hashlib.sha256).digest())  # eq. (10)
        Kenc = HKDFExpand(hashes.SHA256(), 64, info=b"ImageEnc/en").derive(Km)          # eq. (11)
        Kmac = HKDFExpand(hashes.SHA256(), 32, info=b"ImageEnc/mac").derive(Km)
        Ksb = HKDFExpand(hashes.SHA256(), 16, info=b"ImageEnc/sbox").derive(Km)
        U = struct.unpack(">16I", Kenc)
        par = dict(s0=U[0] / 2 ** 32, l0=(U[0] >> 5) / 2 ** 27, r=[1 + U[2 * i] / 2 ** 32 for i in range(7)],
                   r1=[1 + U[2 * i + 1] / 2 ** 32 for i in range(7)])
        seeds = struct.unpack(">4Q", Kenc[:32])
        MN = img.shape[0] * img.shape[1]
        A = int.from_bytes(Ksb, "big") % MN + 1
        sbox, inv = np.empty(256, np.uint8), np.empty(256, np.uint8)
        LIB.he_sbox(0.02 + 0.001 * (seeds[0] % 10), 0.01 + 0.001 * (seeds[1] % 10), 0.03 + 0.001 * (seeds[2] % 10),
                    A, ptr(sbox), ptr(inv))                                               # eqs. (13)-(15)
        permseed = sum(int(b) * (i + 1) for i, b in enumerate(Kenc[:4])) % MN + 1        # eqs. (17)-(18)
        tag = hmac.new(Kmac, hashlib.sha256(img.tobytes()).digest(), hashlib.sha256).digest()   # eq. (24)
        return dict(par=par, sbox=sbox, permseed=permseed, overhead=len(pub) + len(sig) + 12 + 32)

    def bulk(self, img, k):
        chans = [img] if img.ndim == 2 else [img[:, :, i] for i in range(img.shape[2])]
        out, extra = [], 0
        for ch in chans:
            cur = np.ascontiguousarray(ch)
            M, N = cur.shape
            st = (ctypes.c_double * 2)(0.0, 0.0)
            for rnd in range(1, 7):
                rcol = np.frombuffer(os.urandom(M), np.uint8).copy()
                o = np.empty(M * (N + 1), np.uint8)
                Mo, No = ctypes.c_int(), ctypes.c_int()
                p = k["par"]
                LIB.he_round(ptr(cur), M, N, ptr(rcol), p["r"][rnd % 7], p["r1"][rnd % 7], p["s0"], p["l0"],
                             ptr(k["sbox"]), k["permseed"] + rnd, ptr(o), ctypes.byref(Mo), ctypes.byref(No), st)
                M, N = Mo.value, No.value
                cur = o.reshape(M, N)
            extra += cur.size - ch.size
            out.append(cur)
        return out, k["overhead"] + extra


SCHEMES = [ZhangWang, Dawahdeh, He]
