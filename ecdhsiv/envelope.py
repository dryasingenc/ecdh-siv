"""Signed evidence envelope for the case study (Section 8).

The envelope travels in the clear in front of the ECDH-SIV packet and carries only routing metadata.
It is signed with the sender's Ed448 key (Ed25519 for the P-256 profile).  The signed message is an
unambiguous, domain-separated, length-prefixed encoding:

  M = enc("ECDH-SIV/3 evidence envelope v1") || enc(fields) || enc(hdr) || enc(tau) || enc(SHA-256(D))
  enc(x) = u32(len(x)) || x
  D is the encrypted body; its hash is recomputed by the receiver, not transmitted.
  fields = u8(version) || sender_key_id(32) || receiver_key_id(32) || u64(seq) || u64(time_ms)
  key ids are full SHA-256 fingerprints of the raw public keys.

The signature therefore covers every byte of the packet, so any modification is rejected before
decryption.  The signature algorithm is fixed by the suite: Ed448 for suites 1 and 3, Ed25519 for suite 2;
the receiver rejects any other pairing.  The receiver verifies, in this order and before any decryption:
  1. known sender key id and signature,  2. receiver key id is its own,  3. (sender key id, seq) unseen,
then decrypts (tag check), parses the inner manifest and compares the file hash with the custody log,
and only then records (sender key id, seq) as seen and releases the file.
"""
import fcntl
import hashlib
import json
import os
import struct
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed448, ed25519

from . import core as c

LABEL = b"ECDH-SIV/3 evidence envelope v1"
FIELDS_LEN = 1 + 32 + 32 + 8 + 8
PROFILE = {1: ed448.Ed448PublicKey, 2: ed25519.Ed25519PublicKey, 3: ed448.Ed448PublicKey}   # suite -> signature
MANIFEST_KEY_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789_")


def enc(x):
    return struct.pack(">I", len(x)) + x


def fingerprint(raw):
    return hashlib.sha256(raw).digest()


def raw_pub(pk):
    return pk.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def signed_message(fields, pkt):
    """The exact byte string that is signed (and verified)."""
    hl = c.SUITES[pkt[10]].hdrlen
    return enc(LABEL) + enc(fields) + enc(pkt[:hl]) + enc(pkt[hl:hl + c.TAG_LEN]) + enc(
        hashlib.sha256(pkt[hl + c.TAG_LEN:]).digest())


class Sender:
    def __init__(self, suite_id=1):
        """The signing algorithm follows the suite: Ed448 for suites 1 and 3, Ed25519 for suite 2."""
        self.suite_id = suite_id
        self.sk = ed25519.Ed25519PrivateKey.generate() if suite_id == 2 else ed448.Ed448PrivateKey.generate()
        self.pk_raw = raw_pub(self.sk.public_key())
        self.kid = fingerprint(self.pk_raw)
        self.seq = 0


def jcs(obj):
    """JSON Canonicalization Scheme (RFC 8785) for the restricted manifest profile used here:
    a flat object whose keys use only [a-z0-9_] and whose values are printable-ASCII strings or
    integers in [0, 2^53).  Within this profile, sorting by code point (sort_keys) equals the UTF-16
    ordering of RFC 8785, and json.dumps produces the RFC 8785 string and number forms.  Anything
    outside the profile is refused rather than canonicalised approximately."""
    if not isinstance(obj, dict):
        raise ValueError("manifest must be a flat JSON object")
    for k, v in obj.items():
        if not k or not set(k) <= MANIFEST_KEY_CHARS:
            raise ValueError("manifest keys must use only [a-z0-9_]")
        if isinstance(v, bool) or not (
                (isinstance(v, str) and all(0x20 <= ord(ch) < 0x7F for ch in v)) or
                (isinstance(v, int) and 0 <= v < 2 ** 53)):
            raise ValueError("manifest values must be printable-ASCII strings or integers below 2^53")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def seal(sender, receiver_pk_bytes, suite_id, manifest, file_bytes, seq=None, now_ms=None):
    m = jcs(manifest)
    container = struct.pack(">I", len(m)) + m + file_bytes
    img = __import__("numpy").frombuffer(container, __import__("numpy").uint8).reshape(1, -1)
    if suite_id != sender.suite_id:
        raise ValueError("the sender's signing key does not match the suite")
    pkt = c.encrypt(receiver_pk_bytes, img, suite_id)
    sender.seq = seq if seq is not None else sender.seq + 1
    fields = bytes([1]) + sender.kid + fingerprint(receiver_pk_bytes) + struct.pack(
        ">QQ", sender.seq, now_ms if now_ms is not None else int(time.time() * 1000))
    sig = sender.sk.sign(signed_message(fields, pkt))
    return enc(fields) + enc(sig) + pkt


class ReplayStore:
    """Persistent set of (sender key id, seq), updated under an exclusive lock with fsync."""
    def __init__(self, path):
        self.path = path
        open(path, "a").close()

    def check_and_add(self, kid, seq, commit=True):
        with open(self.path, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            key = kid.hex() + ":" + str(seq)
            seen = set(f.read().split())
            if key in seen:
                return False
            if commit:
                f.seek(0, 2)
                f.write(key + "\n")
                f.flush()
                os.fsync(f.fileno())
            return True


class Receiver:
    def __init__(self, rk, trusted, store):
        self.rk, self.trusted, self.store = rk, trusted, store      # trusted: kid -> public key object
        self.my_kid = fingerprint(rk.pk_bytes)

    def open(self, blob, custody_log):
        """Returns (manifest, file) or raises c.Reject; each check is labelled for the experiments."""
        try:
            (fl,) = struct.unpack(">I", blob[:4])
            if fl != FIELDS_LEN:
                raise c.Reject("envelope: bad field length")
            fields = blob[4:4 + fl]
            (sl,) = struct.unpack(">I", blob[4 + fl:8 + fl])
            sig = blob[8 + fl:8 + fl + sl]
            pkt = blob[8 + fl + sl:]
            if fields[0] != 1:
                raise c.Reject("envelope: version")
            kid, rkid = fields[1:33], fields[33:65]
            seq, ts = struct.unpack(">QQ", fields[65:81])
            if kid not in self.trusted:
                raise c.Reject("envelope: unknown sender key")
            sid = pkt[10]
            if sid not in PROFILE or not isinstance(self.trusted[kid], PROFILE[sid]):
                raise c.Reject("envelope: signature algorithm does not match the suite")
            try:
                self.trusted[kid].verify(sig, signed_message(fields, pkt))
            except Exception:
                raise c.Reject("envelope: signature")
            if rkid != self.my_kid:
                raise c.Reject("envelope: not addressed to this receiver")
            if not self.store.check_and_add(kid, seq, commit=False):
                raise c.Reject("envelope: replay")
        except (struct.error, IndexError, KeyError) as e:
            raise c.Reject("envelope: malformed") from e
        (H, W, C, B), raw = c.decrypt(self.rk, pkt, return_raw=True)    # tag check; nothing is released on failure
        try:
            (ml,) = struct.unpack(">I", raw[:4])
            mbytes = raw[4:4 + ml]
            manifest = json.loads(mbytes)
            if jcs(manifest) != mbytes or len(manifest) != len(json.loads(mbytes, object_pairs_hook=lambda p: p)):
                raise c.Reject("manifest: not canonical or duplicate keys")
            file_bytes = raw[4 + ml:]
            if hashlib.sha256(file_bytes).hexdigest() != manifest["file_sha256"] or \
               custody_log.get(manifest["item"]) != manifest["file_sha256"] or len(file_bytes) != manifest["file_size"]:
                raise c.Reject("manifest: file hash does not match the custody log")
        except c.Reject:
            del raw   # drops the reference; Python cannot guarantee that the buffer is wiped
            raise
        except Exception as e:
            del raw
            raise c.Reject("manifest: malformed") from e
        if not self.store.check_and_add(kid, seq):                      # commit only after every check passed
            raise c.Reject("envelope: replay (concurrent)")
        return manifest, file_bytes
