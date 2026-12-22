"""Assembles data/images/ from public sources.  Third-party images are not redistributed in this repository.

  * scikit-image test images: written automatically (BSD licence).
  * pydicom test data (CT, MR, CR): `pip install pydicom-data`, then copied automatically.
  * Baboon (USC-SIPI 4.2.03, saved as PNG) and Urban100 (Huang et al., CVPR 2015, images img_002/006/009
    HR set, three images saved as u02/u06/u09.png): download manually; the script verifies the SHA-256 checksums of the files used
    in the paper (data/checksums.txt).
"""
import hashlib
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "data", "images")
os.makedirs(os.path.join(IMG, "dcm"), exist_ok=True)
os.makedirs(os.path.join(IMG, "urban"), exist_ok=True)

from skimage import data  # noqa: E402
for name in ("rocket", "immunohistochemistry", "coffee", "camera", "astronaut", "chelsea"):
    np.save(os.path.join(IMG, f"sk_{name}.npy"), getattr(data, name)())

try:
    from pydicom.data import get_testdata_file
    for f in ("693_UNCR.dcm", "MR2_UNCR.dcm", "RG1_UNCR.dcm", "RG3_UNCR.dcm"):
        shutil.copy(get_testdata_file(f), os.path.join(IMG, "dcm", f))
except Exception as e:  # pragma: no cover
    print("pydicom test data not found (pip install pydicom-data):", e)

ok = True
for line in open(os.path.join(ROOT, "data", "checksums.txt")):
    h, rel = line.split()
    p = os.path.join(IMG, rel)
    if not os.path.exists(p):
        print("missing  ", rel)
        ok = False
    elif hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
        print("MISMATCH ", rel)
        ok = False
print("all images present and verified" if ok else "some images are missing or differ (see above)")
sys.exit(0 if ok else 1)
