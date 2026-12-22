"""Structural tests on three published diffusion layers (Section 6.1, Table 6).

Controlled substitution: the chaotic generators of each scheme are replaced by a seeded PRNG, so the
results describe the structure of the layer for a given key, not the published chaotic maps.
  Gao 2021 (Nonlinear Dyn.)    row/column cyclic shifts, then 2-D additive forward and backward diffusion
                               F = S + F(i,j-1) + F(i-1,j) + K1,  B = F + B(i,j+1) + B(i+1,j) + K2  (mod 256)
  Li 2024 (ESWA 252:124316)    bit-plane reversal, C-box pixel swap, XOR forward/backward diffusion (FDBD)
                               C_i = P_i ^ E_i ^ C_{i-1},  D_k = C_{L+1-k} ^ D_{k-1} ^ F_k
  Haider 2025 (IEEE IoT J.)    additive masks on central pixels and their neighbourhoods, then row and
                               column permutations:  C = sigma_s(sigma_r(I + X)) mod 256
Tests over 20 keys on the 256 x 256 grey Baboon image.
"""
import subprocess

import cv2
import numpy as np

from common import IMG, save, wu_npcr_threshold, wu_uaci_interval

rng = np.random.default_rng(7)
KEYS = 20
P0 = cv2.resize(cv2.cvtColor(cv2.imread(IMG + "/baboon.png"), cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_AREA)
n = P0.shape[0]


# ----------------------------------------------------------------- layers
def gao_key(r):
    return dict(rs=r.integers(0, n, n), cs=r.integers(0, n, n), K1=r.integers(0, 256, (n, n)), K2=r.integers(0, 256, (n, n)))


def gao(P, k):
    S = P.astype(np.int64).copy()
    for i in range(n):
        S[i] = np.roll(S[i], k["rs"][i])
    for j in range(n):
        S[:, j] = np.roll(S[:, j], k["cs"][j])
    F = np.zeros_like(S)
    for i in range(n):
        up = F[i - 1] if i else np.zeros(n, np.int64)
        acc = 0
        for j in range(n):
            acc = (S[i, j] + acc + up[j] + k["K1"][i, j]) & 255
            F[i, j] = acc
    B = np.zeros_like(F)
    for i in range(n - 1, -1, -1):
        dn = B[i + 1] if i < n - 1 else np.zeros(n, np.int64)
        acc = 0
        for j in range(n - 1, -1, -1):
            acc = (F[i, j] + acc + dn[j] + k["K2"][i, j]) & 255
            B[i, j] = acc
    return B.astype(np.uint8)


def li_key(r):
    return dict(perm=r.permutation(n * n), E=r.integers(0, 256, n * n), F=r.integers(0, 256, n * n))


REV = np.array([int(f"{v:08b}"[::-1], 2) for v in range(256)], np.uint8)   # bit-plane reversal (1,8),(2,7),...


def li(P, k):
    x = REV[P].reshape(-1)[k["perm"]].astype(np.int64)          # bit planes reversed, pixels swapped (C-box)
    C = np.bitwise_xor.accumulate(x ^ k["E"])                    # C_i = P_i ^ E_i ^ C_{i-1}
    D = np.bitwise_xor.accumulate(C[::-1] ^ k["F"])              # D_k = C_{L+1-k} ^ D_{k-1} ^ F_k
    return D.astype(np.uint8).reshape(P.shape)


def haider_key(r, centres=2048, d=2):
    X = np.zeros((n, n), np.int64)
    ci = r.integers(d, n - d, centres)
    cj = r.integers(d, n - d, centres)
    for i, j in zip(ci, cj):
        X[i - d:i + d + 1, j - d:j + d + 1] = r.integers(1, 256, (2 * d + 1, 2 * d + 1))
    return dict(X=X, sr=r.permutation(n), ss=r.permutation(n))


def haider(P, k):
    D = (P.astype(np.int64) + k["X"]) & 255
    return D[k["sr"]][:, k["ss"]].astype(np.uint8)


DESIGNS = {"Gao 2021": (gao, gao_key, "add"), "Li 2024": (li, li_key, "xor"), "Haider 2025": (haider, haider_key, "add")}


def same_perm_other_mask(name, k, r):
    k2 = dict(k)
    if name == "Gao 2021":
        k2.update(K1=r.integers(0, 256, (n, n)), K2=r.integers(0, 256, (n, n)))
    elif name == "Li 2024":
        k2.update(E=r.integers(0, 256, n * n), F=r.integers(0, 256, n * n))
    else:
        k2["X"] = np.where(k["X"] != 0, r.integers(1, 256, (n, n)), 0)
    return k2


def main():
    MN = n * n
    nthr = wu_npcr_threshold(255, MN)
    lo, hi = wu_uaci_interval(255, MN)
    out = {}
    for name, (f, kg, kind) in DESIGNS.items():
        res = dict(npcr=[], uaci=[], wu_n=0, wu_u=0, wu_both=0, bitflip_only=0, bitflip_npcr=[], mask_indep=0, affine=0)
        for t in range(KEYS):
            k = kg(rng)
            C = f(P0, k).astype(np.int64)
            # (a) random +1 change of one pixel
            P1 = P0.copy()
            i, j = rng.integers(0, n, 2)
            P1[i, j] = (int(P1[i, j]) + 1) % 256
            C1 = f(P1, k).astype(np.int64)
            npcr, uaci = np.mean(C != C1), np.mean(np.abs(C - C1)) / 255
            res["npcr"].append(npcr)
            res["uaci"].append(uaci)
            res["wu_n"] += npcr > nthr
            res["wu_u"] += lo <= uaci <= hi
            res["wu_both"] += (npcr > nthr) and (lo <= uaci <= hi)
            # (b) bit flip: additive layers keep a bit-7 flip on bit 7; Li maps bit b to bit 7-b and keeps it there
            b = 7 if kind == "add" else int(rng.integers(0, 8))
            target = 7 if kind == "add" else 7 - b
            P2 = P0.copy()
            P2[i, j] ^= 1 << b
            dC = (C ^ f(P2, k).astype(np.int64))
            res["bitflip_only"] += bool(np.all((dC & ~(1 << target)) == 0))
            res["bitflip_npcr"].append(float(np.mean(dC != 0)))
            # (c) difference independent of the masks (same permutations)
            k2 = same_perm_other_mask(name, k, rng)
            if kind == "add":
                d1, d2 = (C1 - C) % 256, (f(P1, k2).astype(np.int64) - f(P0, k2).astype(np.int64)) % 256
            else:
                d1, d2 = C1 ^ C, f(P1, k2).astype(np.int64) ^ f(P0, k2).astype(np.int64)
            res["mask_indep"] += bool(np.array_equal(d1, d2))
            # (d) affine relation for random a, b:  additive mod 256, or XOR
            a = rng.integers(0, 256, P0.shape)
            bb = rng.integers(0, 256, P0.shape)
            if kind == "add":
                Ca = f(((P0 + a) % 256).astype(np.uint8), k).astype(np.int64)
                Cb = f(((P0 + bb) % 256).astype(np.uint8), k).astype(np.int64)
                Cab = f(((P0 + a + bb) % 256).astype(np.uint8), k).astype(np.int64)
                res["affine"] += bool(np.all((Cab - Ca - Cb + C) % 256 == 0))
            else:
                Ca = f((P0 ^ a).astype(np.uint8), k).astype(np.int64)
                Cb = f((P0 ^ bb).astype(np.uint8), k).astype(np.int64)
                Cab = f((P0 ^ a ^ bb).astype(np.uint8), k).astype(np.int64)
                res["affine"] += bool(np.all(Cab ^ Ca ^ Cb ^ C == 0))
        res["npcr_mean"], res["uaci_mean"] = float(np.mean(res["npcr"])), float(np.mean(res["uaci"]))
        res["bitflip_npcr_mean"] = float(np.mean(res["bitflip_npcr"]))
        out[name] = res
        print(f"{name:12s} +1: NPCR {res['npcr_mean']*100:.4f} UACI {res['uaci_mean']*100:.4f} Wu {res['wu_n']}/{res['wu_u']}/{res['wu_both']} "
              f"| bit flip only one plane {res['bitflip_only']}/20, NPCR {res['bitflip_npcr_mean']*100:.2f} "
              f"| mask-indep {res['mask_indep']}/20 | affine {res['affine']}/20", flush=True)
    exact = {}
    for nm, arg in (("Gao 2021", "gao"), ("Li 2024", "li")):
        o = subprocess.run(["./pubdiff_exact", arg, str(n)], capture_output=True, text=True).stdout
        exact[nm] = float(o.split("mean_npcr=")[1].split("%")[0])
    exact["Haider 2025"] = 100 / MN
    out["exact_bitflip_npcr_percent"] = exact
    print("exact mean NPCR of a bit flip over all positions:", exact)
    save("pubdiff.json", out)


if __name__ == "__main__":
    main()
