"""Flatten ecdh_siv3_vectors.json (suites 1-2) and BC chaining vectors for the C++ checker."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecdhsiv import core as c, bc
v = json.load(open(os.path.join(os.path.dirname(__file__), "ecdh_siv3_vectors.json")))
out = []
for p in v["positive"]:
    if p["suite"] == 3:
        continue
    d = int(p["receiver_d"], 16); n = 64 if p["suite"] == 1 else 32
    out.append(f"type=pos name={p['name']} suite={p['suite']} d={d.to_bytes(n,'big').hex()} pk={p['receiver_pk']} "
               f"r={int(p['r'],16).to_bytes(n,'big').hex()} R={p['R']} N={p['N']} H={p['H']} W={p['W']} C={p['C']} B={p['B']} "
               f"P={p['plaintext']} packet={p['packet']}")
p0 = v["positive"][0]; d = int(p0["receiver_d"], 16)
for ng in v["negative"]:
    dd = d if ng["name"] != "related_key_n_minus_d" else c.ORDER[1] - d
    rk = c.ReceiverKey(1, d=dd)
    out.append(f"type=neg name={ng['name']} suite=1 d={dd.to_bytes(64,'big').hex()} pk={rk.pk_bytes.hex()} packet={ng['packet']}")
# block-chaining vectors: lengths 1, 62, 63, 64, 200, 1000 bytes
import hashlib
for L in (1, 62, 63, 64, 200, 1000):
    ke = hashlib.sha256(b"kenc%d" % L).digest(); tau = hashlib.sha256(b"tau%d" % L).digest()
    P = (hashlib.sha256(b"P").digest() * (L // 32 + 1))[:L]
    o = bc.chain(P, *bc.dem_keys(c.SUITES[1], ke, tau))
    out.append(f"type=bc name=bc_L{L} suite=1 pk=00 kenc={ke.hex()} tau={tau.hex()} P={P.hex()} out={o.hex()}")
open(os.path.join(os.path.dirname(__file__), "flat_vectors.txt"), "w").write("\n".join(out) + "\n")
print(len(out))
