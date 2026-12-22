"""Case study (Section 8): transfer of an evidence JPEG with a signed outer envelope.

Measures sender and receiver times and runs the attack scenarios; the replay store is exercised with
concurrent receiver processes, a restart, out-of-order delivery and a sender key rotation.
"""
import hashlib
import io
import multiprocessing as mp
import os
import struct
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

from common import IMG, c, receiver, save, stats
from ecdhsiv import envelope as ev


def evidence_jpeg():
    base = cv2.cvtColor(cv2.imread(os.path.join(IMG, "urban", "u06.png")), cv2.COLOR_BGR2RGB)
    big = cv2.resize(base, (4000, 3000), interpolation=cv2.INTER_CUBIC)
    big = np.clip(big.astype(np.int16) + np.random.default_rng(5).integers(-6, 7, big.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(big)
    exif = Image.Exif()
    exif[0x010F] = "ExampleCam"          # Make
    exif[0x0110] = "EV-1"                # Model
    exif[0x9003] = "2026:11:20 10:15:00"  # DateTimeOriginal
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90, exif=exif.tobytes())
    return buf.getvalue()


def manifest_for(file_bytes, item="item-07", seq_note=""):
    return {"case": "2026/1234", "item": item, "file_sha256": hashlib.sha256(file_bytes).hexdigest(),
            "file_size": len(file_bytes), "scheme": "ECDH-SIV/3 suite 1", "acquired_ms": 1795688100000}


def attempt(rx, blob, log):
    try:
        rx.open(blob, log)
        return "accepted"
    except c.Reject as e:
        return "rejected: " + str(e)


def worker(args):
    path, blob, d, kid_pk, log = args
    from ecdhsiv import envelope as ev2
    from cryptography.hazmat.primitives.asymmetric import ed448
    rk = c.ReceiverKey(1, d=d)
    rx = ev2.Receiver(rk, {kid_pk[0]: ed448.Ed448PublicKey.from_public_bytes(kid_pk[1])}, ev2.ReplayStore(path))
    return attempt(rx, blob, log)


def main():
    rk = receiver()
    f = evidence_jpeg()
    log = {"item-07": hashlib.sha256(f).hexdigest()}
    snd = ev.Sender(1)
    tmp = tempfile.mkdtemp()
    store = ev.ReplayStore(os.path.join(tmp, "seen.txt"))
    trusted = {snd.kid: snd.sk.public_key()}
    rx = ev.Receiver(rk, trusted, store)
    out = dict(file_bytes=len(f), manifest_bytes=len(ev.jcs(manifest_for(f))))
    # timing: 1,000 transfers, fresh seq each time; mean and 95% CI
    ts, tr = [], []
    for i in range(int(os.environ.get("ROUNDS", 1000))):
        t0 = time.perf_counter()
        blob = ev.seal(snd, rk.pk_bytes, 1, manifest_for(f), f)
        t1 = time.perf_counter()
        m, back = rx.open(blob, log)
        t2 = time.perf_counter()
        assert back == f
        ts.append(t1 - t0)
        tr.append(t2 - t1)
    out["sender"], out["receiver"] = stats(ts), stats(tr)
    out["sender_ms"], out["receiver_ms"] = out["sender"]["mean_ms"], out["receiver"]["mean_ms"]
    out["envelope_bytes"] = 4 + ev.FIELDS_LEN + 4 + 114
    out["bit_identical"] = True
    # attacks
    A = {}
    blob = ev.seal(snd, rk.pk_bytes, 1, manifest_for(f), f)
    q = bytearray(blob)
    q[-100] ^= 1
    A["modified body byte"] = attempt(rx, bytes(q), log)
    tt = []
    for _ in range(int(os.environ.get("ROUNDS", 1000))):
        t0 = time.perf_counter()
        attempt(rx, bytes(q), log)
        tt.append(time.perf_counter() - t0)
    out["reject_modified_body"] = stats(tt)
    out["reject_modified_body_ms"] = out["reject_modified_body"]["mean_ms"]
    weak = ev.Sender(2)                       # Ed25519 key, trusted, but used for a suite-1 packet
    rx_weak = ev.Receiver(rk, {**trusted, weak.kid: weak.sk.public_key()}, store)
    weak.suite_id = 1                         # bypass the sender-side check to build the packet
    A["suite-1 packet signed with a trusted Ed25519 key"] = attempt(rx_weak, ev.seal(weak, rk.pk_bytes, 1, manifest_for(f), f), log)
    outsider = c.encrypt(rk.pk_bytes, np.frombuffer(struct.pack(">I", 2) + b"{}" + b"fake", np.uint8).reshape(1, -1))
    fl = 4 + ev.FIELDS_LEN
    sig_part = blob[fl:fl + 4 + 114]
    A["outsider packet with copied envelope"] = attempt(rx, blob[:fl] + sig_part + outsider, log)
    mallory = ev.Sender(1)
    A["envelope signed with unknown key"] = attempt(rx, ev.seal(mallory, rk.pk_bytes, 1, manifest_for(f), f), log)
    good = ev.seal(snd, rk.pk_bytes, 1, manifest_for(f), f)
    A["first delivery"] = attempt(rx, good, log)
    A["replayed packet"] = attempt(rx, good, log)
    other = receiver("other-lab")
    A["packet for another laboratory"] = attempt(rx, ev.seal(snd, other.pk_bytes, 1, manifest_for(f), f), log)
    # ambiguity: move one byte from the header into the tag position of the signed message;
    # with plain concatenation the signed bytes would be identical, with length prefixes they are not
    hl = c.SUITES[1].hdrlen
    fields = blob[4:4 + ev.FIELDS_LEN]
    pkt = blob[fl + 4 + 114:]
    concat_same = (fields + pkt[:hl] + pkt[hl:hl + 32]) == (fields + pkt[:hl - 1] + pkt[hl - 1:hl + 32])
    prefixed_same = (ev.enc(fields) + ev.enc(pkt[:hl]) + ev.enc(pkt[hl:hl + 32])) == \
        (ev.enc(fields) + ev.enc(pkt[:hl - 1]) + ev.enc(pkt[hl - 1:hl + 32]))
    A["field-boundary shift: plain concatenation identical"] = concat_same
    A["field-boundary shift: length-prefixed identical"] = prefixed_same
    wrong_hash = manifest_for(f)
    wrong_hash["file_sha256"] = hashlib.sha256(b"x").hexdigest()
    A["manifest hash differs from custody log"] = attempt(rx, ev.seal(snd, rk.pk_bytes, 1, wrong_hash, f), log)
    # reject-before-decrypt cost
    tt = []
    for _ in range(int(os.environ.get("ROUNDS", 1000))):
        t0 = time.perf_counter()
        attempt(rx, blob[:fl] + sig_part + outsider, log)
        tt.append(time.perf_counter() - t0)
    out["reject_forged_envelope"] = stats(tt)
    out["reject_forged_envelope_ms"] = out["reject_forged_envelope"]["mean_ms"]
    out["attacks"] = A
    # second hop: the laboratory forwards the verified evidence to a second organisation
    org2 = receiver("second-organisation")
    lab_snd = ev.Sender(1)                                        # the laboratory's own signing key
    rx2 = ev.Receiver(org2, {lab_snd.kid: lab_snd.sk.public_key()}, ev.ReplayStore(os.path.join(tmp, "seen_org2.txt")))
    hop1 = ev.seal(snd, rk.pk_bytes, 1, manifest_for(f), f)
    _, f_lab = rx.open(hop1, log)                                 # hop 1: acquisition unit -> laboratory
    hop2 = ev.seal(lab_snd, org2.pk_bytes, 1, manifest_for(f_lab), f_lab)   # re-encrypted, fresh (r, N), new envelope
    _, f_org2 = rx2.open(hop2, log)                               # hop 2: laboratory -> second organisation
    H = {"hop 1 accepted by the laboratory": f_lab == f,
         "hop 2 accepted by the second organisation": f_org2 == f,
         "file hash at the second organisation equals the original custody record":
             hashlib.sha256(f_org2).hexdigest() == log["item-07"],
         "hop-1 packet forwarded unchanged to the second organisation": attempt(rx2, hop1, log),
         "hop-1 packet forwarded, even if the unit's key were registered there": attempt(
             ev.Receiver(org2, {lab_snd.kid: lab_snd.sk.public_key(), snd.kid: snd.sk.public_key()},
                         ev.ReplayStore(os.path.join(tmp, "seen_org2b.txt"))), hop1, log),
         "packet signed by the acquisition unit (not registered at the second organisation)":
             attempt(rx2, ev.seal(snd, org2.pk_bytes, 1, manifest_for(f), f), log),
         "hop-2 packet replayed": attempt(rx2, hop2, log)}
    out["two_hop"] = H
    # replay store under concurrency, restart, out of order, rotation
    path = os.path.join(tmp, "seen2.txt")
    open(path, "w").close()
    s2 = ev.Sender(1)
    log2 = log
    blob = ev.seal(s2, rk.pk_bytes, 1, manifest_for(f), f, seq=22)
    ctx = mp.get_context("fork")
    with ctx.Pool(2) as pool:
        r = pool.map(worker, [(path, blob, rk.d, (s2.kid, s2.pk_raw), log2)] * 2)
    R = {"two concurrent receivers, same packet": sorted(r)}
    R["after restart, same packet"] = worker((path, blob, rk.d, (s2.kid, s2.pk_raw), log2))
    b23 = ev.seal(s2, rk.pk_bytes, 1, manifest_for(f), f, seq=24)
    b23b = ev.seal(s2, rk.pk_bytes, 1, manifest_for(f), f, seq=23)
    R["seq 24 then 23"] = [worker((path, b23, rk.d, (s2.kid, s2.pk_raw), log2)),
                           worker((path, b23b, rk.d, (s2.kid, s2.pk_raw), log2))]
    s3 = ev.Sender(1)
    b_rot = ev.seal(s3, rk.pk_bytes, 1, manifest_for(f), f, seq=1)
    R["rotated sender key, seq 1"] = worker((path, b_rot, rk.d, (s3.kid, s3.pk_raw), log2))
    out["replay_store"] = R
    # non-canonical and duplicate-key manifests, correctly signed
    def raw_seal(mbytes):
        container = struct.pack(">I", len(mbytes)) + mbytes + f
        pk = c.encrypt(rk.pk_bytes, np.frombuffer(container, np.uint8).reshape(1, -1))
        snd.seq += 1
        fields = bytes([1]) + snd.kid + ev.fingerprint(rk.pk_bytes) + struct.pack(">QQ", snd.seq, 0)
        sig = snd.sk.sign(ev.signed_message(fields, pk))
        return ev.enc(fields) + ev.enc(sig) + pk
    canon = ev.jcs(manifest_for(f))
    out["manifest_noncanonical"] = attempt(rx, raw_seal(canon.replace(b",", b", ", 1)), log)
    out["manifest_duplicate_key"] = attempt(rx, raw_seal(canon[:-1] + b',"item":"item-07"}'), log)
    for k, v in out.items():
        print(k, v)
    save("case.json", out)


if __name__ == "__main__":
    main()
