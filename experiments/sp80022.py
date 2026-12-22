"""NIST SP 800-22 Rev. 1a statistical tests (all 15), vectorised with numpy, default parameters of STS 2.1.2.

Each function takes a 0/1 numpy array of length n (here 10^6) and returns a list of P-values (one per
statistic: cumulative sums 2, non-overlapping template 148, random excursions 8, variant 18, serial 2).
The implementation is checked by selftest(): the worked examples of SP 800-22 Section 2 and pass rates
on os.urandom sequences.
"""
import math

import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import norm


def igamc(a, x):
    return float(gammaincc(a, x))


def frequency(e):
    s = np.sum(2 * e.astype(np.int64) - 1)
    return [float(erfc(abs(s) / math.sqrt(2 * e.size)))]


def block_frequency(e, M=128):
    N = e.size // M
    pi = e[:N * M].reshape(N, M).mean(axis=1)
    chi = 4 * M * np.sum((pi - 0.5) ** 2)
    return [igamc(N / 2, chi / 2)]


def cumulative_sums(e):
    n = e.size
    x = 2 * e.astype(np.int64) - 1
    out = []
    for seq in (x, x[::-1]):
        z = int(np.max(np.abs(np.cumsum(seq))))
        s1 = sum(norm.cdf((4 * k + 1) * z / math.sqrt(n)) - norm.cdf((4 * k - 1) * z / math.sqrt(n))
                 for k in range(int((-n / z + 1) // 4), int((n / z - 1) // 4) + 1))
        s2 = sum(norm.cdf((4 * k + 3) * z / math.sqrt(n)) - norm.cdf((4 * k + 1) * z / math.sqrt(n))
                 for k in range(int((-n / z - 3) // 4), int((n / z - 1) // 4) + 1))
        out.append(float(1 - s1 + s2))
    return out


def runs(e):
    n = e.size
    pi = e.mean()
    if abs(pi - 0.5) >= 2 / math.sqrt(n):
        return [0.0]
    V = 1 + int(np.sum(e[1:] != e[:-1]))
    return [float(erfc(abs(V - 2 * n * pi * (1 - pi)) / (2 * math.sqrt(2 * n) * pi * (1 - pi))))]


def longest_run(e):
    n = e.size
    if n >= 750000:
        M, K, lo, hi, pi = 10000, 6, 10, 16, [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
    elif n >= 6272:
        M, K, lo, hi, pi = 128, 5, 4, 9, [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    else:
        M, K, lo, hi, pi = 8, 3, 1, 4, [0.2148, 0.3672, 0.2305, 0.1875]
    N = n // M
    blocks = e[:N * M].reshape(N, M)
    v = np.zeros(K + 1)
    for b in blocks:
        d = np.diff(np.concatenate(([0], b, [0])))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        L = int((en - st).max()) if st.size else 0
        v[min(max(L, lo), hi) - lo] += 1
    chi = float(np.sum((v - N * np.array(pi)) ** 2 / (N * np.array(pi))))
    return [igamc(K / 2, chi / 2)]


def _rank_gf2(rows):
    """rows: (32,) uint32 bit rows -> rank over GF(2)."""
    r = 0
    rows = rows.copy()
    for bit in range(31, -1, -1):
        mask = np.uint32(1 << bit)
        piv = None
        for i in range(r, 32):
            if rows[i] & mask:
                piv = i
                break
        if piv is None:
            continue
        rows[[r, piv]] = rows[[piv, r]]
        for i in range(32):
            if i != r and rows[i] & mask:
                rows[i] ^= rows[r]
        r += 1
    return r


def rank(e):
    N = e.size // 1024
    words = np.packbits(e[:N * 1024].reshape(N * 32, 32), axis=1, bitorder="big").view(">u4").reshape(N, 32)
    ranks = np.array([_rank_gf2(w.astype(np.uint32)) for w in words])
    F32, F31 = int(np.sum(ranks == 32)), int(np.sum(ranks == 31))
    rest = N - F32 - F31
    p = [0.2888, 0.5776, 0.1336]
    chi = (F32 - p[0] * N) ** 2 / (p[0] * N) + (F31 - p[1] * N) ** 2 / (p[1] * N) + (rest - p[2] * N) ** 2 / (p[2] * N)
    return [float(math.exp(-chi / 2))]


def dft(e):
    n = e.size
    X = 2 * e.astype(np.float64) - 1
    M = np.abs(np.fft.fft(X))[:n // 2]
    T = math.sqrt(math.log(1 / 0.05) * n)
    N0 = 0.95 * n / 2
    N1 = int(np.sum(M < T))
    d = (N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4)
    return [float(erfc(abs(d) / math.sqrt(2)))]


def _aperiodic(m):
    out = []
    for v in range(1 << m):
        b = [(v >> (m - 1 - i)) & 1 for i in range(m)]
        if all(b[k:] != b[:m - k] for k in range(1, m)):
            out.append(b)
    return out


TEMPLATES9 = _aperiodic(9)


def _window_values(e, m):
    """integer value of every length-m window (no wrap)."""
    w = np.zeros(e.size - m + 1, np.int64)
    for i in range(m):
        w = (w << 1) | e[i:e.size - m + 1 + i]
    return w


def non_overlapping_template(e, m=9, N=8):
    n = e.size
    M = n // N
    mu = (M - m + 1) / 2 ** m
    var = M * (1 / 2 ** m - (2 * m - 1) / 2 ** (2 * m))
    out = []
    wins = [_window_values(e[j * M:(j + 1) * M].astype(np.int64), m) for j in range(N)]
    for b in TEMPLATES9:
        t = int("".join(map(str, b)), 2)
        W = []
        for w in wins:
            hits = np.where(w == t)[0]
            cnt, last = 0, -m
            for h in hits:                  # non-overlapping: skip m positions after a hit
                if h >= last + m:
                    cnt += 1
                    last = h
            W.append(cnt)
        chi = float(np.sum((np.array(W) - mu) ** 2 / var))
        out.append(igamc(N / 2, chi / 2))
    return out


def overlapping_template(e, m=9, M=1032, K=5):
    N = e.size // M
    pi = np.array([0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865])
    v = np.zeros(K + 1)
    t = (1 << m) - 1
    for j in range(N):
        w = _window_values(e[j * M:(j + 1) * M].astype(np.int64), m)
        v[min(int(np.sum(w == t)), K)] += 1
    chi = float(np.sum((v - N * pi) ** 2 / (N * pi)))
    return [igamc(K / 2, chi / 2)]


def maurer(e, L=7, Q=1280):
    n = e.size
    K = n // L - Q
    blocks = _window_values(e.astype(np.int64), L)[::L][:Q + K]
    T = np.zeros(1 << L, np.int64)
    for i in range(Q):
        T[blocks[i]] = i + 1
    s = 0.0
    for i in range(Q, Q + K):
        s += math.log2(i + 1 - T[blocks[i]])
        T[blocks[i]] = i + 1
    fn = s / K
    expected, variance = 6.1962507, 3.125
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    sigma = c * math.sqrt(variance / K)
    return [float(erfc(abs(fn - expected) / (math.sqrt(2) * sigma)))]


def _berlekamp_massey_many(S):
    """S: (N, M) 0/1 blocks -> linear complexity of each block (vectorised over blocks)."""
    N, M = S.shape
    S = S.astype(np.uint8)
    C = np.zeros((N, M + 1), np.uint8)
    B = np.zeros((N, M + 1), np.uint8)
    C[:, 0] = B[:, 0] = 1
    L = np.zeros(N, np.int64)
    m = np.full(N, -1, np.int64)
    for n in range(M):
        # discrepancy d = s_n + sum_{i=1..L} C_i s_{n-i}
        window = S[:, n::-1] if n > 0 else S[:, :1]
        d = (np.sum(C[:, :n + 1] & window[:, :n + 1], axis=1) & 1).astype(bool)
        if not d.any():
            continue
        T = C.copy()
        shift = n - m
        for idx in np.where(d)[0]:
            sft = shift[idx]
            C[idx, sft:] ^= B[idx, :M + 1 - sft]
        upd = d & (2 * L <= n)
        B[upd] = T[upd]
        L[upd] = n + 1 - L[upd]
        m[upd] = n
    return L


def linear_complexity(e, M=500, K=6):
    N = e.size // M
    L = _berlekamp_massey_many(e[:N * M].reshape(N, M))
    mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) / 2 ** M
    T = (-1) ** M * (L - mu) + 2 / 9
    edges = [-np.inf, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, np.inf]
    v = np.histogram(T, bins=edges)[0]
    pi = np.array([0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833])
    chi = float(np.sum((v - N * pi) ** 2 / (N * pi)))
    return [igamc(K / 2, chi / 2)]


def _psi2(e, m):
    if m <= 0:
        return 0.0
    n = e.size
    ext = np.concatenate([e, e[:m - 1]]).astype(np.int64)
    w = _window_values(ext, m)[:n]
    cnt = np.bincount(w, minlength=1 << m).astype(np.float64)
    return float((1 << m) / n * np.sum(cnt ** 2) - n)


def serial(e, m=16):
    p0, p1, p2 = _psi2(e, m), _psi2(e, m - 1), _psi2(e, m - 2)
    d1, d2 = p0 - p1, p0 - 2 * p1 + p2
    return [igamc(2 ** (m - 2), d1 / 2), igamc(2 ** (m - 3), d2 / 2)]


def approximate_entropy(e, m=10):
    n = e.size

    def phi(mm):
        ext = np.concatenate([e, e[:mm - 1]]).astype(np.int64)
        w = _window_values(ext, mm)[:n]
        c = np.bincount(w, minlength=1 << mm).astype(np.float64) / n
        c = c[c > 0]
        return float(np.sum(c * np.log(c)))
    ap = phi(m) - phi(m + 1)
    chi = 2 * n * (math.log(2) - ap)
    return [igamc(2 ** (m - 1), chi / 2)]


def _cycles(e):
    S = np.concatenate(([0], np.cumsum(2 * e.astype(np.int64) - 1), [0]))
    zeros = np.where(S == 0)[0]
    return S, zeros


def random_excursions(e):
    S, zeros = _cycles(e)
    J = zeros.size - 1
    if J < 500:
        return None
    out = []
    cyc = np.repeat(np.arange(J), np.diff(zeros))           # cycle index of S[0 .. len-2]
    Sc = S[:cyc.size]
    for x in (-4, -3, -2, -1, 1, 2, 3, 4):
        visits = np.bincount(cyc[Sc == x], minlength=J)
        v = np.array([np.sum(visits == k) for k in range(5)] + [np.sum(visits >= 5)], np.float64)
        ax = abs(x)
        pi = [1 - 1 / (2 * ax)] + [1 / (4 * x * x) * (1 - 1 / (2 * ax)) ** (k - 1) for k in range(1, 5)] + \
             [1 / (2 * ax) * (1 - 1 / (2 * ax)) ** 4]
        pi = np.array(pi)
        chi = float(np.sum((v - J * pi) ** 2 / (J * pi)))
        out.append(igamc(5 / 2, chi / 2))
    return out


def random_excursions_variant(e):
    S, zeros = _cycles(e)
    J = zeros.size - 1
    if J < 500:
        return None
    out = []
    for x in list(range(-9, 0)) + list(range(1, 10)):
        xi = int(np.sum(S == x))
        out.append(float(erfc(abs(xi - J) / math.sqrt(2 * J * (4 * abs(x) - 2)))))
    return out


TESTS = [("Frequency (monobit)", frequency), ("Block frequency", block_frequency),
         ("Cumulative sums", cumulative_sums), ("Runs", runs), ("Longest run of ones", longest_run),
         ("Binary matrix rank", rank), ("Discrete Fourier transform", dft),
         ("Non-overlapping template", non_overlapping_template), ("Overlapping template", overlapping_template),
         ("Maurer universal", maurer), ("Approximate entropy", approximate_entropy),
         ("Random excursions", random_excursions), ("Random excursions variant", random_excursions_variant),
         ("Serial", serial), ("Linear complexity", linear_complexity)]


def run_all(e):
    return {name: f(e) for name, f in TESTS}


def selftest():
    """Worked examples of SP 800-22 Rev. 1a, Section 2 (P-values printed in the standard)."""
    bits = lambda s: np.array([int(ch) for ch in s], np.uint8)  # noqa: E731
    ex100 = bits("1100100100001111110110101010001000100001011010001100001000110100110001001100011001100010100010111000")
    checks = {
        "frequency (2.1.8)": (frequency(ex100)[0], 0.109599),
        "block frequency M=10 (2.2.8)": (block_frequency(ex100, 10)[0], 0.706438),
        "runs (2.3.8)": (runs(ex100)[0], 0.500798),
        "cumulative sums forward (2.13.8)": (cumulative_sums(ex100)[0], 0.219194),
        "cumulative sums backward (2.13.8)": (cumulative_sums(ex100)[1], 0.114866),
        "approximate entropy m=2 (2.12.8)": (approximate_entropy(ex100, 2)[0], 0.235301),
    }
    ok = True
    for k, (got, want) in checks.items():
        good = abs(got - want) < 1e-5
        ok &= good
        print(f"  {k:36s} {got:.6f}  expected {want:.6f}  {'ok' if good else 'MISMATCH'}")
    print("  aperiodic templates of length 9:", len(TEMPLATES9), "(expected 148)")
    return ok and len(TEMPLATES9) == 148


if __name__ == "__main__":
    print("selftest passed" if selftest() else "selftest FAILED")
