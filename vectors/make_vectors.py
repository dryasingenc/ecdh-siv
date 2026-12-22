"""Generate the complete, untruncated ECDH-SIV/3 test vectors (vectors/ecdh_siv3_vectors.json).

Every intermediate value is given in full hex.  Positive vectors cover 8-bit RGB, 16-bit grey,
4-channel RGBA, the P-256 suite, a repeated session (equal and distinct images under one (r, N)),
a repeated r with fresh nonces and a decryption-only hybrid ML-KEM vector.  Negative vectors list
packets that every implementation must reject, with the check that rejects them.
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecdhsiv import core as c  # noqa: E402

H = lambda b: b.hex()  # noqa: E731
D_B = {1: int.from_bytes(bytes.fromhex("396687c0da0a9799405f52ddaa3011af" * 4), "big") % c.ORDER[1],
       2: int.from_bytes(bytes.fromhex("1f2e3d4c5b6a79880123456789abcdef" * 2), "big") % c.ORDER[2]}
R_FIX = {1: int.from_bytes(bytes.fromhex("2c71ce41ea013daca3f468533337aa4f" * 4), "big") % c.ORDER[1],
         2: int.from_bytes(bytes.fromhex("0badc0ffee0ddf00d123456789abcdef" * 2), "big") % c.ORDER[2]}
N_FIX = bytes(range(16))


def positive(name, sid, img, r, N, note):
    rk = c.ReceiverKey(sid, d=D_B[sid])
    pkt, kv = c.encrypt(rk.pk_bytes, img, sid, r, N, trace=True)
    out = c.decrypt(rk, pkt)
    assert np.array_equal(out, img)
    Hh, Ww, Cc, Bb, _ = c.serialize(img)
    return dict(name=name, note=note, suite=sid, suite_name=c.SUITES[sid].name,
                receiver_d=format(rk.d, "x"), receiver_pk=H(rk.pk_bytes),
                H=Hh, W=Ww, C=Cc, B=Bb, plaintext=H(kv["P"]),
                r=format(kv["r"], "x"), N=H(kv["N"]), R=H(kv["R"]), xS=H(kv["xS"]),
                prk=H(kv["prk"]), k_mac=H(kv["k_mac"]), k_enc=H(kv["k_enc"]),
                hdr=H(kv["hdr"]), tau=H(kv["tau"]), k_d=H(kv["k_d"]),
                keystream=H(kv["keystream"]), D=H(kv["D"]), packet=H(pkt))


def main():
    vec = dict(spec="ECDH-SIV/3", encoding="all byte strings in lowercase hex; integers in hex",
               labels={"kem": "ECDH-SIV/3 || u8(suite) || 'kem'", "dem": "ECDH-SIV/3 || u8(suite) || 'dem'"},
               positive=[], reuse=[], negative=[])
    rgb = np.array([[[200, 30, 30], [30, 200, 30]], [[30, 30, 200], [250, 250, 250]]], np.uint8)
    g16 = np.array([[0, 1, 4095], [32768, 65535, 1234]], np.uint16)
    rgba = np.concatenate([rgb, np.array([[[255], [128]], [[0], [64]]], np.uint8)], axis=2)
    P = vec["positive"]
    P.append(positive("rgb8_suite1", 1, rgb, R_FIX[1], N_FIX, "worked example of Table 4: 2x2 RGB, 8 bit"))
    P.append(positive("grey16_suite1", 1, g16, R_FIX[1], N_FIX, "2x3 grey, 16-bit big-endian samples"))
    P.append(positive("rgba8_suite1", 1, rgba, R_FIX[1], N_FIX, "2x2 RGBA, C = 4"))
    P.append(positive("rgb8_suite2", 2, rgb, R_FIX[2], N_FIX, "2x2 RGB under the P-256 suite"))

    # repeated session: the same (r, N) for four images (R1.5)
    rk = c.ReceiverKey(1, d=D_B[1])
    flip = rgb.copy()
    flip[0, 0, 0] ^= 1
    other = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], np.uint8)
    imgs = [("A", rgb), ("A_again", rgb), ("A_bitflip", flip), ("B", other)]
    sess = []
    for nm, im in imgs:
        pkt, kv = c.encrypt(rk.pk_bytes, im, 1, R_FIX[1], N_FIX, trace=True)
        sess.append(dict(image=nm, plaintext=H(kv["P"]), tau=H(kv["tau"]), k_d=H(kv["k_d"]),
                         D=H(kv["D"]), packet=H(pkt)))
    assert sess[0]["packet"] == sess[1]["packet"] and sess[0]["tau"] != sess[2]["tau"]
    vec["reuse"].append(dict(name="full_reuse_suite1", r=format(R_FIX[1], "x"), N=H(N_FIX),
                             receiver_d=format(D_B[1], "x"),
                             expect="packets 0 and 1 are identical; packets 2 and 3 have unrelated tags, keys and bodies",
                             packets=sess))
    rr = []
    for N in (N_FIX, bytes(16), b"\xff" * 16):
        pkt, kv = c.encrypt(rk.pk_bytes, rgb, 1, R_FIX[1], N, trace=True)
        rr.append(dict(N=H(N), R=H(kv["R"]), k_mac=H(kv["k_mac"]), k_enc=H(kv["k_enc"]), packet=H(pkt)))
    vec["reuse"].append(dict(name="r_reused_fresh_N_suite1", r=format(R_FIX[1], "x"),
                             expect="R repeats (visible); KEM keys and packets are unrelated", packets=rr))

    # hybrid: decryption-only vector (ML-KEM encapsulation randomness is internal)
    seed = bytes(range(64))
    rk3 = c.ReceiverKey(3, d=D_B[1], pq_seed=seed)
    pkt3 = c.encrypt(rk3.pk_bytes, rgb, 3, R_FIX[1], N_FIX)
    assert np.array_equal(c.decrypt(rk3, pkt3), rgb)
    vec["positive"].append(dict(name="rgb8_suite3_decrypt_only", suite=3, suite_name=c.SUITES[3].name,
                                receiver_d=format(D_B[1], "x"), mlkem_seed=H(seed),
                                receiver_pk=H(rk3.pk_bytes), plaintext=H(rgb.tobytes()), packet=H(pkt3),
                                note="decrypt the packet with (d, ML-KEM-1024 seed); the result must equal plaintext"))

    # negative vectors
    base = bytes.fromhex(P[0]["packet"])
    s1 = c.SUITES[1]
    hl = s1.hdrlen

    def with_dims(Hh, Ww, Cc, Bb, body_len):
        hdr = c.VERSION + struct.pack(">BIIHB", 1, Hh, Ww, Cc, Bb) + base[22:hl]
        return hdr + base[hl:hl + 32] + bytes(body_len)

    neg = vec["negative"]

    def add(name, pkt, check, rkd=None):
        try:
            c.decrypt(c.ReceiverKey(1, d=rkd or D_B[1]), pkt)
            raise SystemExit("negative vector accepted: " + name)
        except c.Reject as e:
            entry = dict(name=name, rejected_by=check, reason=str(e), packet=H(pkt))
            if rkd:
                entry["receiver_d"] = format(rkd, "x")
                entry["note"] = "decrypt with this receiver key (n - d_B); all other negative vectors use the key of rgb8_suite1"
            neg.append(entry)

    add("HWC_wraps_2^64", with_dims(2007567422, 3062868337, 3, 8, 26), "D1: W > 2^31")
    add("H_W_max", with_dims(1 << 31, 1 << 31, 3, 8, 0), "D1: H*W > 2^37")
    add("L_2^54", with_dims(1 << 18, 1 << 19, 65535, 16, 0), "D1: L > 2^37")
    add("C_zero", with_dims(2, 2, 0, 8, 0), "D1: C = 0")
    add("B_12", with_dims(2, 2, 3, 12, 18), "D1: B not in {8,16}")
    add("length_mismatch", base[:-1], "D1: |D| != L")
    add("unknown_version", b"ECDH-SIV/2" + base[10:], "D1: version")
    add("unknown_suite", base[:10] + b"\x09" + base[11:], "D1: suite")
    bad = bytearray(base)
    bad[22] = 0x05
    add("invalid_point_prefix", bytes(bad), "D2")
    bad = bytearray(base)
    bad[23:23 + 64] = b"\xff" * 64
    add("x_out_of_range", bytes(bad), "D2")
    bad = bytearray(base)
    bad[hl] ^= 1
    add("tag_bit", bytes(bad), "D6")
    bad = bytearray(base)
    bad[hl + 32] ^= 0x80
    add("body_bit", bytes(bad), "D6")
    add("related_key_n_minus_d", base, "D6 (Q_B is bound in the KEM info)", rkd=c.ORDER[1] - D_B[1])
    sw = bytearray(base)
    struct.pack_into(">II", sw, 11, 2, 2)    # unchanged dims but channel count 3 -> 1 with same length is impossible; use C=1,W=6
    struct.pack_into(">IIH", sw, 11, 2, 6, 1)
    add("dims_2x6x1_same_length", bytes(sw), "D6 (dimensions are authenticated)")

    out = os.path.join(os.path.dirname(__file__), "ecdh_siv3_vectors.json")
    with open(out, "w") as f:
        json.dump(vec, f, indent=1)
    print(out, len(vec["positive"]), len(vec["reuse"]), len(vec["negative"]))


if __name__ == "__main__":
    main()
