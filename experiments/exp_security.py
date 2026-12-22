"""Security tests (Table 10), key sensitivity, known/chosen-plaintext attempts, avalanche, noise and occlusion,
session reuse against KEM+AEAD baselines (Table 11) and the predictable-scalar search.

Every count reported in the paper is read from results/security.json, so the totals are consistent.
"""
import hashlib
import os
import struct
import time

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, AESGCMSIV, AESSIV, ChaCha20Poly1305

from common import c, cipher_array, det_bytes, det_int, images, npcr_uaci, receiver, save

rng = np.random.default_rng(2026)


def rejected(rk, pkt):
    try:
        c.decrypt(rk, pkt)
        return False
    except c.Reject:
        return True


def psnr(a, b, F=255):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(F * F / mse))


def unverified(rk, pkt, shape):
    _, raw = c.decrypt_unverified_for_analysis(rk, pkt)
    return np.frombuffer(raw, np.uint8).reshape(shape)


def tamper_tests(rk, rk_other):
    img = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    pkt = c.encrypt(rk.pk_bytes, img)
    pkt_b = c.encrypt(rk.pk_bytes, rng.integers(0, 256, (96, 128, 3), dtype=np.uint8))
    s = c.SUITES[1]
    hl, n = s.hdrlen, len(pkt)
    res = dict(packet_bytes=n)
    flips = 0
    for i in range((hl + 32) * 8):
        q = bytearray(pkt)
        q[i // 8] ^= 1 << (i % 8)
        flips += rejected(rk, bytes(q))
    res["header_tag_bit_flips"] = [flips, (hl + 32) * 8]
    body = 0
    for _ in range(2000):
        q = bytearray(pkt)
        i = int(rng.integers(hl + 32, n))
        q[i] ^= 1 << int(rng.integers(0, 8))
        body += rejected(rk, bytes(q))
    res["body_bit_flips"] = [body, 2000]
    hdr = bytearray(pkt[:hl])
    structural = {
        "truncate_1": pkt[:-1], "truncate_half": pkt[:n // 2], "header_only": pkt[:hl + 32],
        "extend_1": pkt + b"\x00", "extend_double": pkt + pkt[hl + 32:],
        "swap_H_W": c.VERSION + struct.pack(">BIIHB", 1, 128, 96, 3, 8) + pkt[22:],
        "C_3_to_1_W_384": c.VERSION + struct.pack(">BIIHB", 1, 96, 384, 1, 8) + pkt[22:],
        "B_8_to_16_W_64": c.VERSION + struct.pack(">BIIHB", 1, 96, 64, 3, 16) + pkt[22:],
        "splice_hdr_A_body_B": pkt[:hl] + pkt_b[hl:],
        "splice_tag_B": pkt[:hl] + pkt_b[hl:hl + 32] + pkt[hl + 32:],
        "suite_byte_2": pkt[:10] + b"\x02" + pkt[11:],
        "version_byte": b"ECDH-SIV/4" + pkt[10:],
    }
    sres = {k: rejected(rk, v) for k, v in structural.items()}
    try:
        c.decrypt(rk_other, pkt)
        sres["other_receiver_key"] = False
    except c.Reject:
        sres["other_receiver_key"] = True
    res["structural"] = sres
    rnd = 0
    NR = 9995
    for _ in range(NR):
        q = bytearray(pkt)
        for _ in range(int(rng.integers(1, 9))):
            q[int(rng.integers(0, n))] ^= int(rng.integers(1, 256))
        rnd += rejected(rk, bytes(q)) or bytes(q) == pkt
    res["random_byte_mods"] = [rnd, NR]
    tot = flips + body + sum(sres.values()) + rnd
    res["tamper_total"] = [tot, (hl + 32) * 8 + 2000 + len(sres) + NR]
    return res, pkt


def point_tests(rk, pkt):
    s = c.SUITES[1]
    hl = s.hdrlen
    p = 0xAADD9DB8DBE9C48B3FD4E6AE33C9FC07CB308DB3B3C9D20ED6639CCA703308717D4D9B009BC66842AECDA12AE6A380E62881FF2F2D82C68528AA6056583A48F3
    a = 0x7830A3318B603B89E2327145AC234CC594CBDD8D3DF91610A83441CAEA9863BC2DED5D5AA8253AA10A2EF1C98B9AC8B57F1117A72BF2C7B9E7C1AC4D77FC94CA
    b = 0x3DF91610A83441CAEA9863BC2DED5D5AA8253AA10A2EF1C98B9AC8B57F1117A72BF2C7B9E7C1AC4D77FC94CADC083E67984050B75EBAE5DD2809BD638016F723
    out = dict(off_curve=0, off_curve_total=0)
    x = 1
    while out["off_curve_total"] < 100:          # x with x^3 + ax + b a non-residue: no point has that x
        rhs = (x * x * x + a * x + b) % p
        if pow(rhs, (p - 1) // 2, p) == p - 1:
            q = bytearray(pkt)
            q[22:22 + 65] = b"\x02" + x.to_bytes(64, "big")
            out["off_curve"] += rejected(rk, bytes(q))
            out["off_curve_total"] += 1
        x += 1
    special = {"x_equal_p": b"\x02" + p.to_bytes(64, "big"), "x_all_ff": b"\x03" + b"\xff" * 64,
               "infinity_00": b"\x00" * 65, "uncompressed_prefix_04": b"\x04" + pkt[23:22 + 65],
               "prefix_05": b"\x05" + pkt[23:22 + 65]}
    for k, v in special.items():
        q = bytearray(pkt)
        q[22:22 + 65] = v
        out[k] = rejected(rk, bytes(q))
    other = c.encap(rk.pk_bytes, s)[0]
    q = bytearray(pkt)
    q[22:22 + 65] = other
    out["valid_other_point_rejected_by_tag"] = rejected(rk, bytes(q))
    out["total"] = [out["off_curve"] + sum(out[k] for k in special) + out["valid_other_point_rejected_by_tag"],
                    out["off_curve_total"] + len(special) + 1]
    return out


def fix_tests(rk, pkt):
    s = c.SUITES[1]
    hl = s.hdrlen
    rel = c.ReceiverKey(1, d=c.ORDER[1] - rk.d)
    t = {}
    try:
        c.decrypt(rel, pkt)
        t["related_key_n_minus_d"] = False
    except c.Reject:
        t["related_key_n_minus_d"] = True
    mk = lambda H, W, C, B, L: c.VERSION + struct.pack(">BIIHB", 1, H, W, C, B) + pkt[22:hl + 32] + bytes(L)  # noqa
    t["HWC_wraps_2^64"] = rejected(rk, mk(2007567422, 3062868337, 3, 8, 26))
    t["H_W_2^31"] = rejected(rk, mk(1 << 31, 1 << 31, 3, 8, 0))
    t["L_2^54"] = rejected(rk, mk(1 << 18, 1 << 19, 65535, 16, 0))
    t["C_zero"] = rejected(rk, mk(2, 2, 0, 8, 0))
    t["B_12"] = rejected(rk, mk(2, 2, 3, 12, 18))
    return dict(tests=t, total=[sum(t.values()), len(t)])


def key_sensitivity(rk):
    name, img = images("standard")[0]
    r, N = det_int("ks", c.ORDER[1]), det_bytes("ks")
    C0 = cipher_array(c.encrypt(rk.pk_bytes, img, 1, r, N), img.shape, img.dtype)
    out = {}
    C1 = cipher_array(c.encrypt(rk.pk_bytes, img, 1, r ^ 1, N), img.shape, img.dtype)
    out["r_bit"] = npcr_uaci(C0, C1, 255)
    N2 = bytes([N[0] ^ 1]) + N[1:]
    C2 = cipher_array(c.encrypt(rk.pk_bytes, img, 1, r, N2), img.shape, img.dtype)
    out["N_bit"] = npcr_uaci(C0, C2, 255)
    pkt = c.encrypt(rk.pk_bytes, img, 1, r, N)
    wrong = c.ReceiverKey(1, d=rk.d ^ 1)
    out["dB_bit_rejected"] = rejected(wrong, pkt)
    out["dB_bit_psnr_unverified"] = psnr(img, unverified(wrong, pkt, img.shape))
    q = bytearray(pkt)
    q[c.SUITES[1].hdrlen - 16] ^= 1
    out["N_in_packet_rejected"] = rejected(rk, bytes(q))
    out["N_in_packet_psnr_unverified"] = psnr(img, unverified(rk, bytes(q), img.shape))
    out["correct_psnr"] = psnr(img, c.decrypt(rk, pkt))
    # known-plaintext under a repeated session: mask from (P_known, C_known) applied to Baboon
    known = images("standard")[2][1]
    Ck = cipher_array(c.encrypt(rk.pk_bytes, known, 1, r, N), known.shape, known.dtype)
    mask = known ^ Ck
    out["kpa_mask_psnr"] = psnr(img, C0 ^ mask)
    # chosen-plaintext lookup table from 256 constant images
    lut = np.zeros((256,) + img.shape, np.uint8)
    for v in range(256):
        lut[v] = cipher_array(c.encrypt(rk.pk_bytes, np.full(img.shape, v, np.uint8), 1, r, N), img.shape, img.dtype)
    guess = np.argmax(lut == C0[None], axis=0).astype(np.uint8)
    out["cpa_lut_psnr"] = psnr(img, guess)
    return out


def avalanche(rk):
    img = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    r, N = det_int("av", c.ORDER[1]), det_bytes("av")
    base = np.unpackbits(cipher_array(c.encrypt(rk.pk_bytes, img, 1, r, N), img.shape, np.uint8))
    nbits = base.size
    fr, flips = [], np.zeros(nbits)
    for _ in range(1000):
        m = img.reshape(-1).copy()
        i = int(rng.integers(0, nbits))
        m[i // 8] ^= 1 << (7 - i % 8)
        d = np.unpackbits(cipher_array(c.encrypt(rk.pk_bytes, m.reshape(img.shape), 1, r, N), img.shape, np.uint8)) ^ base
        fr.append(d.mean())
        flips += d
    rf = []
    for k in range(50):
        d = np.unpackbits(cipher_array(c.encrypt(rk.pk_bytes, img, 1, r ^ (1 << int(rng.integers(0, 500))), N),
                                       img.shape, np.uint8)) ^ base
        rf.append(d.mean())
    return dict(input_mean=float(np.mean(fr)), input_sd=float(np.std(fr)), r_mean=float(np.mean(rf)),
                per_bit_prob=(flips / 1000).tolist(), per_input=fr)


def robustness(rk):
    name, img = images("standard")[0]
    pkt = c.encrypt(rk.pk_bytes, img)
    hl = c.SUITES[1].hdrlen + 32
    out = {}
    for dens in (0.01, 0.05, 0.10):
        q = bytearray(pkt)
        body = np.frombuffer(bytes(q[hl:]), np.uint8).copy()
        m = rng.random(body.size) < dens
        body[m] = np.where(rng.random(m.sum()) < 0.5, 0, 255)
        q[hl:] = body.tobytes()
        dec = unverified(rk, bytes(q), img.shape)
        out[f"saltpepper_{dens}"] = dict(psnr=psnr(img, dec), changed=float(np.mean(dec != img)),
                                         rejected=rejected(rk, bytes(q)))
    H, W = img.shape[:2]
    for frac, side in ((0.016, 64), (0.063, 128), (0.25, 256)):
        q = bytearray(pkt)
        body = np.frombuffer(bytes(q[hl:]), np.uint8).reshape(img.shape).copy()
        body[:side, :side] = 0
        q[hl:] = body.tobytes()
        dec = unverified(rk, bytes(q), img.shape)
        outside = np.ones((H, W), bool)
        outside[:side, :side] = False
        out[f"occlusion_{frac}"] = dict(psnr=psnr(img, dec), outside_exact=bool(np.array_equal(dec[outside], img[outside])),
                                        rejected=rejected(rk, bytes(q)))
    return out


def session_reuse(rk):
    p1 = images("standard")[0][1]
    p2 = images("standard")[2][1]
    s = c.SUITES[1]

    def kem(r, N, shape):
        enc, N, kv = c.encap(rk.pk_bytes, s, r, N)
        H, W, C = shape
        hdr = c.make_hdr(s, H, W, C, 8, enc, N)
        return hdr, kv["k_enc"]

    def aead(name, key, hdr, data):
        nonce = b"\x00" * 12
        if name == "AES-256-GCM":
            return AESGCM(key).encrypt(nonce, data, hdr)[:-16]
        if name == "ChaCha20-Poly1305":
            return ChaCha20Poly1305(key).encrypt(nonce, data, hdr)[:-16]
        if name == "AES-256-GCM-SIV":
            return AESGCMSIV(key).encrypt(nonce, data, hdr)[:-16]
        if name == "AES-256-SIV":
            k2 = c.hkdf_expand(key, s.lab(b"siv64"), 64)
            return AESSIV(k2).encrypt(data, [hdr])[16:]
    schemes = ["AES-256-GCM", "ChaCha20-Poly1305", "AES-256-GCM-SIV", "AES-256-SIV", "ECDH-SIV"]
    cases = {"N repeated, r fresh": lambda i: (det_int(f"rf{i}", c.ORDER[1]), det_bytes("NN")),
             "r repeated, N fresh": lambda i: (det_int("RR", c.ORDER[1]), det_bytes(f"nf{i}")),
             "r and N repeated": lambda i: (det_int("RR", c.ORDER[1]), det_bytes("NN"))}
    out = {}
    for sch in schemes:
        out[sch] = {}
        for case, rn in cases.items():
            def enc(img, i):
                r, N = rn(i)
                if sch == "ECDH-SIV":
                    return cipher_array(c.encrypt(rk.pk_bytes, img, 1, r, N), img.shape, np.uint8)
                hdr, key = kem(r, N, img.shape)
                return np.frombuffer(aead(sch, key, hdr, img.tobytes()), np.uint8).reshape(img.shape)
            c1, c2 = enc(p1, 1), enc(p2, 2)
            x, y = (c1 ^ c2).astype(float).ravel(), (p1 ^ p2).astype(float).ravel()
            cor = float(np.corrcoef(x, y)[0, 1])
            exact = bool(np.array_equal(c1 ^ c2, p1 ^ p2))
            m = p1.copy()
            m[100, 100, 0] = (int(m[100, 100, 0]) + 1) % 256
            c3, c4 = enc(p1, 3), enc(m, 4)
            out[sch][case] = dict(corr=cor, exact_xor=exact, npcr=float(np.mean(c3 != c4)))
    return out


def predictable_r(rk):
    """r drawn from 4096 candidates: an attacker tests each against R."""
    from cryptography.hazmat.primitives.asymmetric import ec
    img = images("standard")[0][1]
    cands = [det_int(f"weak{i}", c.ORDER[1]) for i in range(4096)]
    r = cands[3000]
    pkt = c.encrypt(rk.pk_bytes, img, 1, r)
    R = pkt[22:22 + 65]
    t0 = time.time()
    for cand in cands:
        if c.enc_point(ec.derive_private_key(cand, c.SUITES[1].curve).public_key()) == R:
            break
    t1 = time.time()
    # with r, recompute the KEM keys as the sender would, and decrypt without d_B
    s = c.SUITES[1]
    N = pkt[s.hdrlen - 16:s.hdrlen]
    enc, _, kv = c.encap(rk.pk_bytes, s, cand, N)
    tau = pkt[s.hdrlen:s.hdrlen + 32]
    P = c.xor_stream(c.dem_key(s, kv["k_enc"], tau), pkt[s.hdrlen + 32:])
    return dict(found=cand == r, seconds=t1 - t0, exact=P == img.tobytes())


def main():
    rk, rk_other = receiver(), receiver("other")
    out = {}
    t0 = time.time()
    out["tamper"], pkt = tamper_tests(rk, rk_other)
    out["points"] = point_tests(rk, pkt)
    out["fixes"] = fix_tests(rk, pkt)
    tot = [out["tamper"]["tamper_total"][i] + out["points"]["total"][i] + out["fixes"]["total"][i] for i in (0, 1)]
    out["all_modified_packets"] = tot
    print("tamper", out["tamper"]["tamper_total"], "points", out["points"]["total"], "fixes", out["fixes"]["total"],
          "total", tot, f"{time.time()-t0:.0f}s", flush=True)
    out["key_sensitivity"] = key_sensitivity(rk)
    print("keysens", {k: v for k, v in out["key_sensitivity"].items()}, flush=True)
    out["avalanche"] = avalanche(rk)
    print("avalanche", out["avalanche"]["input_mean"], out["avalanche"]["input_sd"], out["avalanche"]["r_mean"], flush=True)
    out["robustness"] = robustness(rk)
    print("robust", out["robustness"], flush=True)
    out["session_reuse"] = session_reuse(rk)
    for k, v in out["session_reuse"].items():
        print(k, {kk: (round(vv["corr"], 4), vv["exact_xor"], round(vv["npcr"] * 100, 4)) for kk, vv in v.items()})
    out["predictable_r"] = predictable_r(rk)
    print("predictable", out["predictable_r"])
    save("security.json", out)


if __name__ == "__main__":
    main()
