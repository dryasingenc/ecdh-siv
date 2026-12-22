"""ECDH-SIV/3 reference implementation.

Packet  = hdr || tau || D

hdr     = "ECDH-SIV/3" || u8(suite) || u32(H) || u32(W) || u16(C) || u8(B) || enc || N
          suite 1: brainpoolP512r1   enc = R (SEC 1 compressed, 65 B)  -> |hdr| = 103 B
          suite 2: P-256             enc = R (SEC 1 compressed, 33 B)  -> |hdr| =  71 B
          suite 3: brainpoolP512r1 + ML-KEM-1024 (hybrid)
                                     enc = R || c_pq (65 + 1568 B)     -> |hdr| = 1671 B
          C in [1, 65535] channels, B in {8, 16} bits per sample; 16-bit samples are big-endian.
          L = H*W*C*B/8 bytes, row-major with interleaved channels.
KEM     prk           = HKDF-Extract(salt = N, IKM = I2OSP(x(S), Lp) [|| ss_pq])
        k_mac||k_enc  = HKDF-Expand(prk, lab("kem") || enc || pk_R, 64)
DEM     tau = HMAC-SHA256(k_mac, hdr || P)
        k_d = HKDF-Expand(k_enc, lab("dem") || tau, 32)
        D   = P xor ChaCha20(k_d, counter = 0, nonce = 0^96)          (RFC 8439)
lab(x)  = "ECDH-SIV/3" || u8(suite) || x      (every domain label of the scheme has this form)

Validity (before any allocation): known version and suite, 1 <= H, W <= 2^31, 1 <= C <= 65535,
B in {8, 16}, H*W <= 2^37 (computed in uint64), then L = H*W*C*B/8 <= 2^37 and |D| = L;
then R must decode to a curve point and S != O.
"""
import hmac
import os
import secrets
import struct

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.hmac import HMAC
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand

VERSION = b"ECDH-SIV/3"
TAG_LEN = 32
NONCE_LEN = 16
MAX_HW = 1 << 37
MAX_LEN = 1 << 37          # < 2^38, the RFC 8439 limit for one ChaCha20 key and nonce
MAX_DIM = 1 << 31
MAX_C = 0xFFFF


class Suite:
    def __init__(self, sid, name, curve, plen, pq=False):
        self.id, self.name, self.curve, self.plen, self.pq = sid, name, curve, plen, pq
        self.rlen = 1 + plen
        self.enclen = self.rlen + (1568 if pq else 0)
        self.hdrlen = len(VERSION) + 1 + 4 + 4 + 2 + 1 + self.enclen + NONCE_LEN

    def lab(self, x: bytes) -> bytes:
        return VERSION + bytes([self.id]) + x


SUITES = {
    1: Suite(1, "ECDH-SIV/3-brainpoolP512r1", ec.BrainpoolP512R1(), 64),
    2: Suite(2, "ECDH-SIV/3-P256", ec.SECP256R1(), 32),
    3: Suite(3, "ECDH-SIV/3-brainpoolP512r1+ML-KEM-1024", ec.BrainpoolP512R1(), 64, pq=True),
}


ORDER = {
    1: 0xAADD9DB8DBE9C48B3FD4E6AE33C9FC07CB308DB3B3C9D20ED6639CCA70330870553E5C414CA92619418661197FAC10471DB1D381085DDADDB58796829CA90069,
    2: 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
}
ORDER[3] = ORDER[1]


class Reject(Exception):
    """Raised for every invalid packet; the reason is for testing only and is never shown to a sender."""


# ----------------------------------------------------------------------------- keys
class ReceiverKey:
    def __init__(self, suite_id=1, d=None, pq_seed=None):
        self.suite = SUITES[suite_id]
        if d is None:
            self.sk = ec.generate_private_key(self.suite.curve)
        else:
            self.sk = ec.derive_private_key(d, self.suite.curve)
        self.pk = self.sk.public_key()
        self.pk_bytes = enc_point(self.pk)
        self.pq_sk = self.pq_pk = None
        if self.suite.pq:
            from cryptography.hazmat.primitives.asymmetric import mlkem
            self.pq_sk = (mlkem.MLKEM1024PrivateKey.from_seed_bytes(pq_seed) if pq_seed
                          else mlkem.MLKEM1024PrivateKey.generate())
            self.pq_pk = self.pq_sk.public_key()
            self.pk_bytes += self.pq_pk.public_bytes_raw()

    @property
    def d(self):
        return self.sk.private_numbers().private_value


def enc_point(pk):
    return pk.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)


def dec_point(curve, b):
    try:
        return ec.EllipticCurvePublicKey.from_encoded_point(curve, b)
    except Exception as e:  # off-curve, wrong prefix, out-of-range coordinate, point at infinity
        raise Reject("invalid point") from e


def i2osp(x, n):
    return x.to_bytes(n, "big")


# ----------------------------------------------------------------------------- KEM
def _hmac_sha256(key, data):
    # Uses the OpenSSL that the cryptography package links (4.0.2 in the paper), like every other primitive here.
    h = HMAC(key, hashes.SHA256())
    h.update(data)
    return h.finalize()


def hkdf_extract(salt, ikm):
    return _hmac_sha256(salt, ikm)


def hkdf_expand(prk, info, n):
    return HKDFExpand(hashes.SHA256(), n, info=info).derive(prk)


def kem_derive(suite, xs_bytes, ss_pq, N, enc, pk_bytes):
    prk = hkdf_extract(N, xs_bytes + (ss_pq or b""))
    o = hkdf_expand(prk, suite.lab(b"kem") + enc + pk_bytes, 64)
    return prk, o[:32], o[32:]


def encap(rk_pub_bytes, suite, r=None, N=None, pq_encap=None):
    """Returns enc, N, intermediates.  r and N may be fixed for test vectors and reuse experiments."""
    eph = ec.generate_private_key(suite.curve) if r is None else ec.derive_private_key(r, suite.curve)
    R = enc_point(eph.public_key())
    Q = dec_point(suite.curve, rk_pub_bytes[:suite.rlen])
    S = eph.exchange(ec.ECDH(), Q)                       # x(S), Lp bytes
    N = os.urandom(NONCE_LEN) if N is None else N
    enc, ss_pq = R, None
    if suite.pq:
        from cryptography.hazmat.primitives.asymmetric import mlkem
        pqpk = mlkem.MLKEM1024PublicKey.from_public_bytes(rk_pub_bytes[suite.rlen:])
        ss_pq, c_pq = (pq_encap or pqpk.encapsulate)()
        enc = R + c_pq
    prk, k_mac, k_enc = kem_derive(suite, S, ss_pq, N, enc, rk_pub_bytes)
    return enc, N, dict(r=eph.private_numbers().private_value, R=R, xS=S, ss_pq=ss_pq,
                        prk=prk, k_mac=k_mac, k_enc=k_enc)


# ----------------------------------------------------------------------------- DEM
def chacha20(key, n):
    c = Cipher(algorithms.ChaCha20(key, b"\x00" * 16), mode=None).encryptor()
    return c.update(b"\x00" * n)


def xor_stream(key, data):
    c = Cipher(algorithms.ChaCha20(key, b"\x00" * 16), mode=None).encryptor()
    return c.update(data)


def dem_key(suite, k_enc, tau):
    return hkdf_expand(k_enc, suite.lab(b"dem") + tau, 32)


def siv_tag(k_mac, hdr, p):
    return _hmac_sha256(k_mac, hdr + p)


# ----------------------------------------------------------------------------- images
def serialize(img):
    """numpy array (H,W) or (H,W,C), dtype uint8 or uint16 -> (H, W, C, B, bytes)."""
    a = np.asarray(img)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3:
        raise ValueError("image must be 2-D or 3-D")
    H, W, C = a.shape
    if a.dtype == np.uint8:
        B, raw = 8, a.tobytes()
    elif a.dtype == np.uint16:
        B, raw = 16, a.astype(">u2").tobytes()
    else:
        raise ValueError("only uint8 and uint16 samples are supported")
    return H, W, C, B, raw


def deserialize(H, W, C, B, raw):
    dt = np.uint8 if B == 8 else np.dtype(">u2")
    a = np.frombuffer(raw, dtype=dt).reshape(H, W, C)
    if B == 16:
        a = a.astype(np.uint16)
    return a[:, :, 0] if C == 1 else a


def make_hdr(suite, H, W, C, B, enc, N):
    return VERSION + struct.pack(">BIIHB", suite.id, H, W, C, B) + enc + N


def check_dims(H, W, C, B):
    """D1, in the order the specification gives; returns L.  Python ints are unbounded, so the
    uint64 order of evaluation is reproduced explicitly (the C++ implementation does the same)."""
    if not (1 <= H <= MAX_DIM and 1 <= W <= MAX_DIM):
        raise Reject("H or W out of range")
    if not (1 <= C <= MAX_C) or B not in (8, 16):
        raise Reject("C or B out of range")
    hw = H * W                       # <= 2^62, fits in uint64
    if hw > MAX_HW:
        raise Reject("H*W too large")
    L = hw * C * (B // 8)            # <= 2^37 * 2^16 * 2 = 2^54, fits in uint64
    if L > MAX_LEN:
        raise Reject("L too large")
    return L


def parse_hdr(pkt):
    if len(pkt) < len(VERSION) + 1 or pkt[:len(VERSION)] != VERSION:
        raise Reject("unknown version")
    sid = pkt[len(VERSION)]
    if sid not in SUITES:
        raise Reject("unknown suite")
    suite = SUITES[sid]
    if len(pkt) < suite.hdrlen + TAG_LEN:
        raise Reject("short packet")
    H, W, C, B = struct.unpack(">IIHB", pkt[11:22])
    L = check_dims(H, W, C, B)
    if len(pkt) != suite.hdrlen + TAG_LEN + L:
        raise Reject("length mismatch")
    enc = pkt[22:22 + suite.enclen]
    N = pkt[22 + suite.enclen:suite.hdrlen]
    return suite, H, W, C, B, L, enc, N


# ----------------------------------------------------------------------------- API
def encrypt(rk_pub_bytes, img, suite_id=1, r=None, N=None, trace=False, pq_encap=None):
    suite = SUITES[suite_id]
    H, W, C, B, P = serialize(img)
    check_dims(H, W, C, B)
    enc, N, kv = encap(rk_pub_bytes, suite, r, N, pq_encap)
    hdr = make_hdr(suite, H, W, C, B, enc, N)
    tau = siv_tag(kv["k_mac"], hdr, P)
    k_d = dem_key(suite, kv["k_enc"], tau)
    D = xor_stream(k_d, P)
    pkt = hdr + tau + D
    if trace:
        kv.update(hdr=hdr, tau=tau, k_d=k_d, keystream=chacha20(k_d, len(P)), P=P, D=D, N=N)
        return pkt, kv
    return pkt


def _open(rk, pkt, verify):
    suite, H, W, C, B, L, enc, N = parse_hdr(pkt)              # D1
    if suite.id != rk.suite.id:
        raise Reject("suite mismatch")
    hdr = pkt[:suite.hdrlen]
    tau = pkt[suite.hdrlen:suite.hdrlen + TAG_LEN]
    D = pkt[suite.hdrlen + TAG_LEN:]
    R = dec_point(suite.curve, enc[:suite.rlen])            # D2 (S != O is implied for cofactor 1)
    xS = rk.sk.exchange(ec.ECDH(), R)                       # D3
    ss_pq = None
    if suite.pq:
        try:
            ss_pq = rk.pq_sk.decapsulate(enc[suite.rlen:])
        except Exception as e:
            raise Reject("ML-KEM decapsulation failed") from e
    _, k_mac, k_enc = kem_derive(suite, xS, ss_pq, N, enc, rk.pk_bytes)
    k_d = dem_key(suite, k_enc, tau)                        # D4
    P = xor_stream(k_d, D)                                  # D5
    if verify and not hmac.compare_digest(siv_tag(k_mac, hdr, P), tau):   # D6, constant-time comparison
        del P   # drops the reference only; Python cannot guarantee that the buffer is wiped
        raise Reject("tag mismatch")
    return (H, W, C, B), P


def decrypt(rk, pkt, return_raw=False):
    """ECDH-SIV decryption. Always verifies the tag before anything is returned (D6 before D7)."""
    dims, P = _open(rk, pkt, verify=True)
    if return_raw:
        return dims, P
    return deserialize(*dims, P)                            # D7


def decrypt_unverified_for_analysis(rk, pkt):
    """ANALYSIS ONLY - never use in an application. Returns the raw plaintext WITHOUT checking the tag.
    Used by the experiments that show what released unverified plaintext would reveal (Sections 6 and 7.8)."""
    return _open(rk, pkt, verify=False)


# convenience for experiments: fixed-session helper
class Session:
    """Encrypt several images under one (r, N): models a sender whose randomness repeats."""
    def __init__(self, rk, suite_id=1, r=None, N=None):
        self.rk, self.sid = rk, suite_id
        self.r = r if r is not None else secrets.randbelow(ORDER[suite_id] - 1) + 1
        self.N = N if N is not None else os.urandom(16)

    def enc(self, img):
        return encrypt(self.rk.pk_bytes, img, self.sid, self.r, self.N)
