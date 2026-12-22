"""ECDH-SIV-BC/3: the block-chaining variant analysed in Section 6.

Same KEM, header and SIV tag as ECDH-SIV/3 (core.py); only the data layer differs:
  k_d || IV1 || IV2 || mu' = HKDF-Expand(k_enc, lab("bcdem") || tau, 32 + 3*63),  mu = mu' | 1
  K^f = ChaCha20(k_d, 0, 0^88||01), K^b = ChaCha20(k_d, 0, 0^88||02)
  63-byte little-endian words, rho = ROTL_251 on 504 bits, then
  F_j = ((B_j ^ K^f_j) + rho(F_{j-1})) mu mod 2^w_j,  D_j = ((F_j ^ K^b_j) + rho(D_{j+1})) mu mod 2^w_j
Supports suites 1 and 2 only; other suites are rejected.
"""
import hmac
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from . import core as c

SUPPORTED_SUITES = (1, 2)   # the chaining variant is an analysis object; the hybrid suite 3 is not supported

BLK = 63
W = 8 * BLK
ROT = 251
NONCE_F = b"\x00" * 11 + b"\x01"
NONCE_B = b"\x00" * 11 + b"\x02"


def _rotl(x, r=ROT, w=W):
    m = (1 << w) - 1
    return ((x << r) | (x >> (w - r))) & m


def _stream(key, n, nonce12):
    enc = Cipher(algorithms.ChaCha20(key, b"\x00\x00\x00\x00" + nonce12), mode=None).encryptor()
    return enc.update(b"\x00" * n)


def _blocks(n):
    return [(s, min(s + BLK, n)) for s in range(0, n, BLK)]


def chain(buf, k_d, iv1, iv2, mu, inverse=False):
    """Bidirectional chaining (the IV-based encryption component of the DEM)."""
    n = len(buf)
    minv = {}

    def M(w):
        return mu & ((1 << w) - 1)

    def Minv(w):
        if w not in minv:
            minv[w] = pow(M(w), -1, 1 << w)
        return minv[w]
    ks1 = _stream(k_d, n, NONCE_F)
    ks2 = _stream(k_d, n, NONCE_B)
    blocks = _blocks(n)
    out = bytearray(buf)
    word = lambda b, s, e: int.from_bytes(b[s:e], "little")

    def put(b, s, e, v):
        b[s:e] = v.to_bytes(e - s, "little")

    if not inverse:
        prev = iv1
        for s, e in blocks:
            w = 8 * (e - s); m = (1 << w) - 1
            x = word(out, s, e) ^ word(ks1, s, e)
            c = ((x + (_rotl(prev) & m)) * M(w)) & m
            put(out, s, e, c); prev = c
        prev = iv2
        for s, e in reversed(blocks):
            w = 8 * (e - s); m = (1 << w) - 1
            x = word(out, s, e) ^ word(ks2, s, e)
            d = ((x + (_rotl(prev) & m)) * M(w)) & m
            put(out, s, e, d); prev = d
    else:
        prevs = [iv2] + [word(out, s, e) for s, e in reversed(blocks)][:-1]
        for (s, e), prev in zip(reversed(blocks), prevs):
            w = 8 * (e - s); m = (1 << w) - 1
            x = (word(out, s, e) * Minv(w) - (_rotl(prev) & m)) & m
            put(out, s, e, x ^ word(ks2, s, e))
        prevs = [iv1] + [word(out, s, e) for s, e in blocks][:-1]
        for (s, e), prev in zip(blocks, prevs):
            w = 8 * (e - s); m = (1 << w) - 1
            x = (word(out, s, e) * Minv(w) - (_rotl(prev) & m)) & m
            put(out, s, e, x ^ word(ks1, s, e))
    return bytes(out)




def dem_keys(suite, k_enc, tau):
    okm = c.hkdf_expand(k_enc, suite.lab(b"bcdem") + tau, 32 + 3 * BLK)
    k_d = okm[:32]
    iv1 = int.from_bytes(okm[32:32 + BLK], "little")
    iv2 = int.from_bytes(okm[32 + BLK:32 + 2 * BLK], "little")
    mu = int.from_bytes(okm[32 + 2 * BLK:], "little") | 1
    return k_d, iv1, iv2, mu


def encrypt(rk_pub_bytes, img, suite_id=1, r=None, N=None, keys=None):
    """keys: optional fixed (k_d, iv1, iv2, mu) = image-independent keys (Section 6 experiments)."""
    if suite_id not in SUPPORTED_SUITES:
        raise c.Reject("ECDH-SIV-BC supports suites 1 and 2 only")
    suite = c.SUITES[suite_id]
    H, W, C, B, P = c.serialize(img)
    c.check_dims(H, W, C, B)
    enc, N, kv = c.encap(rk_pub_bytes, suite, r, N)
    hdr = c.make_hdr(suite, H, W, C, B, enc, N)
    tau = c.siv_tag(kv["k_mac"], hdr, P)
    k = keys or dem_keys(suite, kv["k_enc"], tau)
    return hdr + tau + chain(P, *k)


def _open(rk, pkt, verify, keys):
    suite, H, W, C, B, L, enc, N = c.parse_hdr(pkt)
    if suite.id not in SUPPORTED_SUITES:
        raise c.Reject("ECDH-SIV-BC supports suites 1 and 2 only")
    if suite.id != rk.suite.id:
        raise c.Reject("suite mismatch")
    hdr = pkt[:suite.hdrlen]
    tau = pkt[suite.hdrlen:suite.hdrlen + c.TAG_LEN]
    D = pkt[suite.hdrlen + c.TAG_LEN:]
    R = c.dec_point(suite.curve, enc[:suite.rlen])
    xS = rk.sk.exchange(ec.ECDH(), R)
    _, k_mac, k_enc = c.kem_derive(suite, xS, None, N, enc, rk.pk_bytes)
    k = keys or dem_keys(suite, k_enc, tau)
    P = chain(D, *k, inverse=True)
    if verify and not hmac.compare_digest(c.siv_tag(k_mac, hdr, P), tau):
        raise c.Reject("tag mismatch")
    return c.deserialize(H, W, C, B, P)


def decrypt(rk, pkt, keys=None):
    """Verified decryption: the tag is checked before anything is returned."""
    return _open(rk, pkt, True, keys)


def decrypt_unverified_for_analysis(rk, pkt, keys=None):
    """ANALYSIS ONLY: returns the plaintext without checking the tag (released unverified plaintext)."""
    return _open(rk, pkt, False, keys)
