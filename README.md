# ECDH-SIV/3 — misuse-resistant elliptic-curve image encryption

Reference implementation, C++ implementation, test vectors and every experiment of the article

> **ECDH-SIV: A Misuse-Resistant Elliptic Curve-Based Image Encryption Scheme**
> (revised version, submitted to the *Journal of Information Security and Applications*).

Each image is encapsulated under a fresh ephemeral ECDH key and a 128-bit nonce. An HMAC-SHA256 tag over the
authenticated header and the image derives a fresh ChaCha20 key (synthetic IV). The header authenticates the
dimensions, the channel count (1–65,535) and the bit depth (8 or 16).

| Suite | KEM | Header | Overhead |
|---|---|---|---|
| 1 (default) | ECDH brainpoolP512r1 | 103 B | 135 B |
| 2 | ECDH P-256 | 71 B | 103 B |
| 3 (hybrid) | ECDH brainpoolP512r1 + ML-KEM-1024 | 1,671 B | 1,703 B |

## Layout

```
ecdhsiv/        Python reference implementation (the specification)
  core.py       KEM, DEM, header, encrypt/decrypt (E1–E7, D1–D7 of the paper)
  bc.py         ECDH-SIV-BC/3 block-chaining variant analysed in Section 6 (suites 1 and 2 only)
  envelope.py   signed evidence envelope of the case study (Section 8)
cpp/            C++17 implementation (suites 1 and 2, chaining variant) and benchmark (OpenSSL 4.0.2); Makefile
vectors/        machine-readable test vectors (JSON) and the flat file read by the C++ checker
baselines/      same-platform re-implementations of three ECC image ciphers (Section 7.11)
experiments/    one script per experiment; make_tables.py and make_figs.py build every table and figure
results/        raw results of the paper (JSON / CSV / logs)
scripts/        build_openssl.sh, fetch_data.py, run_all.sh
data/           checksums of the test images (images are not redistributed; see below)
```

## Quick start

```bash
pip install -r requirements.txt
python3 -c "
import numpy as np
from ecdhsiv import core as c
rk  = c.ReceiverKey(1)                                    # receiver key pair, suite 1
img = np.random.randint(0, 256, (64, 64, 3), np.uint8)
pkt = c.encrypt(rk.pk_bytes, img, suite_id=1)
assert (c.decrypt(rk, pkt) == img).all()
print(len(pkt) - img.size, 'bytes overhead')"
```

16-bit images are passed as `uint16` arrays and serialised big-endian; any channel count from 1 to 65,535 is
accepted.

`decrypt()` always verifies the tag before it returns anything.  The experiments that show what released
unverified plaintext would reveal (Sections 6 and 7.8) use `decrypt_unverified_for_analysis()`, which must
never be used in an application.  Python cannot guarantee that a rejected plaintext buffer is wiped from memory;
the C++ implementation clears key material with `OPENSSL_cleanse`.

## Test vectors

`vectors/ecdh_siv3_vectors.json` contains

* 5 positive vectors (2×2 RGB, 2×3 16-bit grey, 2×2 RGBA, suite 2, suite 3) with every intermediate value
  (shared secret, prk, k_mac, k_enc, header, tag, k_d, keystream, packet).  The suite-3 vector is
  decrypt-only, because ML-KEM encapsulation in the `cryptography` package draws its own randomness and
  cannot be replayed; `check_vectors.py` also round-trips all three suites with fresh randomness;
* 2 session-reuse sets: the same (r, N) for a repeated image, a one-bit variant and a different image, and the
  same r with fresh N — showing which packets are equal and which are unrelated;
* 14 negative vectors, each with the check (D1–D6) at which it must be rejected; a negative vector passes
  only if it is rejected as a protocol error (`Reject`) at that check.

The Python implementation (all three suites) reproduces all of them; the C++ implementation covers suites 1
and 2 and the chaining variant, reproduces the four positive vectors of those suites byte for byte and rejects
all 14 negative vectors:

```bash
python3 vectors/check_vectors.py   # 45 ok, 0 failed
make -C cpp check                  # 24 ok, 0 failed (4 positive, 14 negative, 6 chaining; with and without assembly)
```

The worked example of the paper is reproduced untruncated in Supplementary Section S4.

## Reproducing the paper

```bash
bash scripts/build_openssl.sh      # OpenSSL 4.0.2, with and without assembly, into /opt
make -C cpp
python3 scripts/fetch_data.py      # assembles data/images and verifies checksums
bash scripts/run_all.sh            # every experiment, table and figure (2–3 h on one core)
```

Timing configurations (Section 7.1) are selected with `OPENSSL_ia32cap`:

| Configuration | Setting |
|---|---|
| on | unset |
| AES off | `~0x200000200000000:~0x60000000000` |
| all off | `~0xFFFFFFFF00000000:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF` |
| no-asm | `cpp/ecdh_siv3_noasm` (OpenSSL configured with `no-asm`) |

NIST SP 800-22 is run with `experiments/sp80022.py`, an implementation of all 15 tests that reproduces the
worked examples of SP 800-22 (`python3 experiments/sp80022.py`) and is calibrated on the operating system's
generator by `experiments/nist_validate.py`; `experiments/nist_longest_extra.py` repeats the longest-run test
on 1,500 further sequences and estimates its exact pass probability.  `experiments/exp_cr2_extra.py` runs the 200
further differential trials on CR-2 that the paper reports.  `experiments/make_tables.py` prints a warning, and
still writes every table, when a measured result differs from what the paper's text states.

## Test images

Third-party images are not redistributed.  `scripts/fetch_data.py`

1. writes the scikit-image test images (`sk_*.npy`) itself;
2. copies four DICOM files from the pydicom test data (`pip install pydicom-data`): `693_UNCR.dcm` (CT),
   `MR2_UNCR.dcm` (MR), `RG1_UNCR.dcm` and `RG3_UNCR.dcm` (computed radiographs);
3. checks the two images that must be downloaded by hand:
   * `data/images/baboon.png` – USC-SIPI image 4.2.03 (Mandrill), converted from TIFF to PNG without change;
   * `data/images/urban/u02.png`, `u06.png`, `u09.png` – three HR images of the Urban100 set
     (Huang et al., CVPR 2015), saved as PNG;

and verifies every file against the SHA-256 values in `data/checksums.txt`, so that a wrong file is detected.

## Measurement environment

Every Python measurement writes `<result>.env.json` next to its result (Python, `cryptography` and OpenSSL
versions, `OPENSSL_ia32cap`, CPU flags).  `run_cpp_bench.sh` writes `results/cpp_env.txt`.  `OPENSSL_ia32cap`
acts only on OpenSSL, which performs every cryptographic operation of both implementations; the C++ code itself
handles buffers and, for the chaining variant, the word arithmetic.  All shell scripts stop at the first error
(`set -euo pipefail`), and the C++ vector checker fails if its file cannot be read or no vector is run.

Timing statistics: every timing (C++, Python, baselines including He et al., memory table, cost breakdown and
case study) is the mean of 1,000 runs after warm-up; in the benchmarks the schemes run in random order in each round.
Every result file reports `rounds`, `mean_ms`, `ci95_ms` (half-width of the 95% confidence interval of the mean),
`median_ms` and `p95_ms` where applicable.  Set `ROUNDS` (Python) or `ROUNDS_S`/`ROUNDS_L` (C++) to change the counts;
`ONLY="<scheme>"` re-measures one baseline.  The full campaign takes about ten hours on two cores (He et al. alone
about five).

## Licence and citation

MIT licence (see `LICENSE`). If you use this code, please cite the article and the archived version of this
repository (see `CITATION.cff`).
