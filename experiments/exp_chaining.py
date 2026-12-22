"""Section 6: the block-chaining data layer (ECDH-SIV-BC/3) versus the keystream layer (Table 5, Fig. 9).

Conditions are explicit in every test name: 'SIV keys' = keys derived from the tag as specified;
'image-independent keys' = the same chaining keys for every image (as in ciphers whose diffusion keys
come only from the KEM or from a static secret); 'RUP' = decryption output released without
checking the tag (verification disabled).
"""
import numpy as np

from common import c, det_bytes, det_int, images, receiver, save
from ecdhsiv import bc

rng = np.random.default_rng(11)
KEYS = 20
S1 = c.SUITES[1]


def rand_keys(r):
    return (r.bytes(32), int.from_bytes(r.bytes(63), "little"), int.from_bytes(r.bytes(63), "little"),
            int.from_bytes(r.bytes(63), "little") | 1)


def body(pkt):
    return np.frombuffer(pkt[S1.hdrlen + 32:], np.uint8)


def npcr_uaci_layers(rk, img):
    """20 random single-byte changes under a repeated session, for the three data layers."""
    r, N = det_int("bcnp", c.ORDER[1]), det_bytes("bcnp")
    fixed = rand_keys(rng)
    out = {}
    for layer in ("xor", "bc_siv", "bc_fixed"):
        enc = {"xor": lambda im: c.encrypt(rk.pk_bytes, im, 1, r, N),
               "bc_siv": lambda im: bc.encrypt(rk.pk_bytes, im, 1, r, N),
               "bc_fixed": lambda im: bc.encrypt(rk.pk_bytes, im, 1, r, N, keys=fixed)}[layer]
        ref = body(enc(img)).astype(np.int64)
        np_, ua = [], []
        for _ in range(20):
            m = img.reshape(-1).copy()
            i = int(rng.integers(0, m.size))
            m[i] = (int(m[i]) + 1) % 256
            d = body(enc(m.reshape(img.shape))).astype(np.int64)
            np_.append(np.mean(d != ref))
            ua.append(np.mean(np.abs(d - ref)) / 255)
        out[layer] = (float(np.mean(np_)), float(np.mean(ua)))
    return out


def last_word(img_bytes, keys):
    """Proposition 1: flipping the MSB of the last word flips exactly the MSB of D_m (image-independent keys)."""
    L = len(img_bytes)
    w = 8 * (L - 63 * ((L - 1) // 63))
    P2 = bytearray(img_bytes)
    P2[-1] ^= 0x80                                         # little-endian word: top bit is in the last byte
    d = np.frombuffer(bc.chain(bytes(img_bytes), *keys), np.uint8) ^ np.frombuffer(bc.chain(bytes(P2), *keys), np.uint8)
    lw = d[63 * ((L - 1) // 63):]                          # bytes of the last word D_m
    return bool(lw[-1] == 0x80 and not lw[:-1].any()), w, int(np.count_nonzero(d))


def last_word_tests(rk):
    out = {}
    img = images("standard")[0][1].tobytes()
    holds_fixed = sum(last_word(img, rand_keys(rng))[0] for _ in range(KEYS))
    # with SIV keys the two images get unrelated keys: chain each image under its own derived keys
    holds_siv = holds_xor = 0
    for t in range(KEYS):
        r, N = det_int(f"lw{t}", c.ORDER[1]), det_bytes(f"lw{t}")
        P = images("standard")[0][1]
        P2 = P.copy().reshape(-1)
        P2[-1] ^= 0x80
        d = body(bc.encrypt(rk.pk_bytes, P, 1, r, N)) ^ body(bc.encrypt(rk.pk_bytes, P2.reshape(P.shape), 1, r, N))
        lw = d[63 * ((d.size - 1) // 63):]
        holds_siv += bool(lw[-1] == 0x80 and not lw[:-1].any())
        dx = body(c.encrypt(rk.pk_bytes, P, 1, r, N)) ^ body(c.encrypt(rk.pk_bytes, P2.reshape(P.shape), 1, r, N))
        lx = dx[63 * ((dx.size - 1) // 63):]
        holds_xor += bool(lx[-1] == 0x80 and not lx[:-1].any())
    out["baboon_last_word_bits"] = last_word(img, rand_keys(rng))[1]
    out["baboon_relation_fixed_keys"] = [holds_fixed, KEYS]
    out["baboon_relation_siv_keys"] = [holds_siv, KEYS]
    out["baboon_relation_xor_layer"] = [holds_xor, KEYS]
    # 63-byte image: one full word; fraction of bytes changed by the MSB flip
    ch = {"xor": [], "bc_siv": [], "bc_fixed": []}
    for t in range(KEYS):
        P = rng.integers(0, 256, (1, 63), dtype=np.uint8)
        P2 = P.copy()
        P2[0, -1] ^= 0x80
        r, N = det_int(f"w63{t}", c.ORDER[1]), det_bytes(f"w63{t}")
        fixed = rand_keys(rng)
        for layer, enc in (("xor", lambda im: c.encrypt(rk.pk_bytes, im, 1, r, N)),
                           ("bc_siv", lambda im: bc.encrypt(rk.pk_bytes, im, 1, r, N)),
                           ("bc_fixed", lambda im: bc.encrypt(rk.pk_bytes, im, 1, r, N, keys=fixed))):
            ch[layer].append(float(np.mean(body(enc(P)) != body(enc(P2)))))
    out["w63_changed_fraction"] = {k: float(np.mean(v)) for k, v in ch.items()}
    out["w63_min_changed_fraction"] = {k: float(np.min(v)) for k, v in ch.items()}
    return out


def rup_tests():
    """Unverified decryption: properties of the first word (Proposition 3)."""
    out = {}
    top_ok, top_bytes = 0, []
    tfun_ok = 0
    probs = np.zeros((504, 504))
    probs_xor = np.zeros((504, 504))
    for t in range(KEYS):
        k = rand_keys(rng)
        P = rng.integers(0, 256, 126, dtype=np.uint8).tobytes()     # two words
        D = bc.chain(P, *k)
        q = bytearray(D)
        q[62] ^= 0x80                                               # top bit of D_1
        P2 = bc.chain(bytes(q), *k, inverse=True)
        d = np.frombuffer(P, np.uint8) ^ np.frombuffer(P2, np.uint8)
        top_ok += bool(d[62] == 0x80 and not d[:62].any())
        top_bytes.append(int(np.count_nonzero(d)))
        b1 = int.from_bytes(P[:63], "little")
        good = True
        for i in range(504):
            q = bytearray(D)
            q[i // 8] ^= 1 << (i % 8)
            x = int.from_bytes(bc.chain(bytes(q), *k, inverse=True)[:63], "little") ^ b1
            if (x & ((1 << i) - 1)) or not (x >> i) & 1:
                good = False
            bits = np.array([(x >> j) & 1 for j in range(504)])
            probs[i] += bits
            probs_xor[i, i] += 1
        tfun_ok += good
    out["top_bit_exact"] = [top_ok, KEYS]
    out["top_bit_bytes_changed_mean"] = float(np.mean(top_bytes))
    out["tfunction_all_bits"] = [tfun_ok, KEYS]
    out["tfunc_matrix"] = (probs / KEYS).round(3).tolist()
    out["tfunc_matrix_xor"] = (probs_xor / KEYS).tolist()
    # steering the first word to a target with released (unverified) output
    succ, qmax = 0, 0
    for t in range(30):
        k = rand_keys(rng)
        P = rng.integers(0, 256, 126, dtype=np.uint8).tobytes()
        target = int.from_bytes(rng.integers(0, 256, 63, dtype=np.uint8).tobytes(), "little")
        D = bytearray(bc.chain(P, *k))
        queries = 0
        for i in range(504):
            cur = int.from_bytes(bc.chain(bytes(D), *k, inverse=True)[:63], "little")
            queries += 1
            if ((cur ^ target) >> i) & 1:
                D[i // 8] ^= 1 << (i % 8)
        final = int.from_bytes(bc.chain(bytes(D), *k, inverse=True)[:63], "little")
        queries += 1
        succ += final == target
        qmax = max(qmax, queries)
    out["steer_first_word"] = [succ, 30]
    out["steer_queries_max"] = qmax
    # one change of a known byte to a chosen value (no oracle use): keystream layer vs chaining
    hits_bc = 0
    hits_top, tries_top = [0, 0], [0, 0]
    for t in range(2000):
        k = rand_keys(rng)
        P = rng.integers(0, 256, 126, dtype=np.uint8)
        pos = int(rng.integers(0, 126))
        want = int(rng.integers(0, 256))
        while want == P[pos]:
            want = int(rng.integers(0, 256))
        D = bytearray(bc.chain(P.tobytes(), *k))
        D[pos] ^= int(P[pos]) ^ want                    # the change that works exactly for XOR
        got = bc.chain(bytes(D), *k, inverse=True)[pos]
        hits_bc += got == want
        top = (pos % 63 == 62) or (pos == 125)
        hits_top[top] += got == want
        tries_top[top] += 1
    out["chosen_value_single_change"] = dict(xor=[2000, 2000], bc=[hits_bc, 2000], chance=2000 / 256,
                                             bc_top_byte_of_word=[hits_top[1], tries_top[1]],
                                             bc_other_bytes=[hits_top[0], tries_top[0]])
    return out


def chosen_only():
    hits_bc = 0
    hits_top, tries_top = [0, 0], [0, 0]
    r = np.random.default_rng(12)
    for t in range(2000):
        k = rand_keys(r)
        P = r.integers(0, 256, 126, dtype=np.uint8)
        pos = int(r.integers(0, 126))
        want = int(r.integers(0, 256))
        while want == P[pos]:
            want = int(r.integers(0, 256))
        D = bytearray(bc.chain(P.tobytes(), *k))
        D[pos] ^= int(P[pos]) ^ want
        got = bc.chain(bytes(D), *k, inverse=True)[pos]
        hits_bc += got == want
        top = (pos % 63 == 62) or (pos == 125)
        hits_top[top] += got == want
        tries_top[top] += 1
    return dict(xor=[2000, 2000], bc=[hits_bc, 2000], chance=2000 / 256,
                bc_top_byte_of_word=[hits_top[1], tries_top[1]], bc_other_bytes=[hits_top[0], tries_top[0]])


def main():
    rk = receiver()
    import json, os
    prev = json.load(open(os.path.join(os.path.dirname(__file__), "..", "results", "chaining.json")))
    out = dict(npcr_uaci=prev["npcr_uaci"])
    print("NPCR/UACI", out["npcr_uaci"], flush=True)
    out["last_word"] = last_word_tests(rk)
    print("last word", {k: v for k, v in out["last_word"].items()}, flush=True)
    keep = prev["rup"]
    new = rup_tests() if os.environ.get("FULL") else None
    out["rup"] = new or keep
    if not new:
        out["rup"]["chosen_value_single_change"] = chosen_only()
    print("RUP", {k: v for k, v in out["rup"].items() if not k.startswith("tfunc_matrix")}, flush=True)
    save("chaining.json", out)


if __name__ == "__main__":
    main()
