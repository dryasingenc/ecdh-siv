"""Checks every vector of ecdh_siv3_vectors.json against the Python reference implementation:
positive vectors (re-encryption with the given r and N, and decryption), the session-reuse sets and
the negative vectors (each must be rejected)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ecdhsiv import core as c  # noqa: E402

D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ecdh_siv3_vectors.json")))
H = bytes.fromhex
ok = bad = 0


def report(name, cond, why=""):
    global ok, bad
    ok += cond
    bad += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {name} {why}")


def receiver(v):
    sid = int(str(v.get("suite", "1")))
    seed = H(v["mlkem_seed"]) if "mlkem_seed" in v else None
    return c.ReceiverKey(sid, d=int(v["receiver_d"], 16), pq_seed=seed) if seed else c.ReceiverKey(sid, d=int(v["receiver_d"], 16))


def img_of(v, P):
    Hh, W, C, B = (int(v[k], 16) if isinstance(v[k], str) else int(v[k]) for k in ("H", "W", "C", "B"))
    return c.deserialize(Hh, W, C, B, P)


for v in D["positive"]:
    rk = receiver(v)
    pkt = H(v["packet"])
    dims, P = c.decrypt(rk, pkt, return_raw=True)
    report(v["name"] + " decrypt", P == H(v["plaintext"]))
    report(v["name"] + " receiver key", rk.pk_bytes == H(v["receiver_pk"]))
    if "r" in v:
        img = img_of(v, H(v["plaintext"]))
        again = c.encrypt(rk.pk_bytes, img, int(str(v["suite"])), int(v["r"], 16), H(v["N"]))
        report(v["name"] + " encrypt", again == pkt)

for s in D["reuse"]:
    rk = c.ReceiverKey(1, d=int(D["positive"][0]["receiver_d"], 16)) if "receiver_d" not in s else c.ReceiverKey(1, d=int(s["receiver_d"], 16))
    pk = [H(p["packet"]) for p in s["packets"]]
    for p, b in zip(s["packets"], pk):
        _, P = c.decrypt(rk, b, return_raw=True)
        ref = p.get("plaintext", D["positive"][0]["plaintext"])
        report(f"{s['name']} {p.get('image', 'N=' + p.get('N', '')[:8])} decrypt", P == H(ref))
    print("     expected:", s["expect"])
    if s["name"].startswith("full"):
        report(s["name"] + " equal images give equal packets", pk[0] == pk[1])
        report(s["name"] + " different images give different tags", len({b[103:135] for b in pk[1:]}) == len(pk) - 1)
    else:
        report(s["name"] + " R repeats", len({p["R"] for p in s["packets"]}) == 1)
        report(s["name"] + " KEM keys all differ", len({p["k_mac"] for p in s["packets"]}) == len(s["packets"]))

STAGE = [("H or W", "D1"), ("H*W", "D1"), ("L too", "D1"), ("C or B", "D1"), ("length mismatch", "D1"),
         ("unknown version", "D1"), ("unknown suite", "D1"), ("short packet", "D1"), ("invalid point", "D2"),
         ("ML-KEM", "D3"), ("tag mismatch", "D6")]


def stage_of(msg):
    for key, st in STAGE:
        if key in msg:
            return st
    return "?"


rk1 = c.ReceiverKey(1, d=int(D["positive"][0]["receiver_d"], 16))
for v in D["negative"]:
    key = c.ReceiverKey(1, d=int(v["receiver_d"], 16)) if "receiver_d" in v else rk1
    want = v["rejected_by"].split(":")[0].split()[0]
    try:
        c.decrypt(key, H(v["packet"]))
        report(v["name"], False, "accepted")
    except c.Reject as e:          # only a protocol rejection counts, and only at the specified check
        got = stage_of(str(e))
        report(v["name"], got == want, f"rejected at {got} ({e}); expected {v['rejected_by']}")
    except Exception as e:         # any other exception is an implementation error, not a rejection
        report(v["name"], False, f"unexpected {type(e).__name__}: {e}")

# round trip with fresh randomness for every suite, and a modified packet must be rejected (D6)
rng = np.random.default_rng(1)
for sid in (1, 2, 3):
    rk = c.ReceiverKey(sid)
    img = rng.integers(0, 65536, (5, 7, 4), dtype=np.uint16)
    pkt = c.encrypt(rk.pk_bytes, img, sid)
    report(f"suite {sid} round trip (16-bit RGBA)", bool((c.decrypt(rk, pkt) == img).all()))
    bad_pkt = bytearray(pkt)
    bad_pkt[-1] ^= 1
    try:
        c.decrypt(rk, bytes(bad_pkt))
        report(f"suite {sid} modified packet", False, "accepted")
    except c.Reject as e:
        report(f"suite {sid} modified packet", stage_of(str(e)) == "D6", f"rejected at {stage_of(str(e))}")

print(f"\n{ok} ok, {bad} failed")
sys.exit(1 if bad else 0)
