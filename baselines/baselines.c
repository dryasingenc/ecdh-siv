/* Hot loops of three ECC image ciphers re-implemented for the same-platform comparison (Section 7.14).
 * The ECC and hash steps are done in Python with the same OpenSSL build; these loops are the per-pixel work.
 *
 *  zw_*   Zhang & Wang 2018 (IEEE Access 6:70025): PWLCM chaotic image, 63-byte big-integer grouping,
 *         c_1 = (b_1 x_2 mod p) xor r_1, c_i = b_i xor c_{i-1} xor r_i  (eqs. 4, 8-11)
 *  hill_* Dawahdeh et al. 2018 (J. King Saud Univ.): 4x4 self-invertible key matrix, C = K P mod 256 per block
 *  he_*   He et al. 2025 (Sci. Rep. 15:39951): Lorenz S-box, logistic-sine (LSS) keystreams, six rounds of
 *         random-column insertion, 2-D XOR diffusion (eq. 20), S-box, rot90 and a keyed 2-D permutation.
 * Build: gcc -O2 -march=native -shared -fPIC baselines.c -o libbaselines.so -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- Zhang & Wang 2018 */
static inline double pwlcm(double x, double q) {
  if (x >= 0.5) x = 1.0 - x;
  return x < q ? x / q : (x - q) / (0.5 - q);
}
/* chaotic image y_i = mod(floor(x_i 1e16), 256), i = 1..n */
void zw_chaos(double x0, double q, uint8_t* y, size_t n) {
  double x = x0;
  for (size_t i = 0; i < n; i++) {
    x = pwlcm(x, q);
    if (x <= 0.0 || x >= 1.0) x = 0.123456789;
    y[i] = (uint8_t)fmod(floor(x * 1e16), 256.0);
  }
}
/* chain over 63-byte big integers: blocks 2..m (block 1 is done in Python with the modular multiplication) */
void zw_chain(const uint8_t* b, const uint8_t* r, uint8_t* c, size_t n, int inverse) {
  for (size_t i = 63; i < n; i++) c[i] = inverse ? (b[i] ^ b[i - 63] ^ r[i]) : (b[i] ^ c[i - 63] ^ r[i]);
}

/* ---------------------------------------------------------------- Dawahdeh 2018 */
void hill_apply(const uint8_t K[16], const uint8_t* in, uint8_t* out, size_t n) {
  size_t nb = n / 4;
  for (size_t b = 0; b < nb; b++) {
    const uint8_t* p = in + 4 * b;
    for (int r = 0; r < 4; r++)
      out[4 * b + r] = (uint8_t)(K[4 * r] * p[0] + K[4 * r + 1] * p[1] + K[4 * r + 2] * p[2] + K[4 * r + 3] * p[3]);
  }
  for (size_t i = 4 * nb; i < n; i++) out[i] = in[i];
}

/* ---------------------------------------------------------------- He et al. 2025 */
static inline double lss(double r, double x) {   /* eq. (4): (e^{a x(1-x)} mod 1) + (e^{a sin(pi x / 4)} mod 1), a = 111 - r */
  double a = 111.0 - r, u = exp(fmod(a * x * (1.0 - x), 700.0)), v = exp(fmod(a * sin(M_PI * x / 4.0), 700.0));
  double s = fmod(u, 1.0) + fmod(v, 1.0);
  return fmod(s, 1.0);
}
/* Lorenz S-box: burn-in 1000, take H1(A+1..A+256), argsort -> S-box (eqs. 13-15) */
void he_sbox(double x0, double y0, double z0, size_t A, uint8_t sbox[256], uint8_t inv[256]) {
  double x = x0, y = y0, z = z0, h = 0.001, seg[256];
  for (size_t i = 0; i < 1000 + A + 256; i++) {
    double nx = x + 10.0 * (y - x) * h, ny = y + (28.0 * x - y - x * z) * h, nz = z + (x * y - 8.0 / 3.0 * z) * h;
    x = nx; y = ny; z = nz;
    if (i >= 1000 + A) seg[i - 1000 - A] = x;
  }
  int idx[256];
  for (int i = 0; i < 256; i++) idx[i] = i;
  for (int i = 1; i < 256; i++) { int t = idx[i], j = i - 1; while (j >= 0 && seg[idx[j]] > seg[t]) { idx[j + 1] = idx[j]; j--; } idx[j + 1] = t; }
  for (int i = 0; i < 256; i++) { sbox[i] = (uint8_t)idx[i]; inv[idx[i]] = (uint8_t)i; }
}
static uint64_t splitmix(uint64_t* s) { uint64_t z = (*s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
/* one encryption round on an M x N image (row-major) -> output M x (N+1) after random column, then rot90(.,3):
 * returns the new dims through *Mo, *No.  rnd: M random bytes (first column), r_k, r_k1: LSS parameters. */
void he_round(const uint8_t* in, int M, int N, const uint8_t* rnd, double rk, double rk1, double s0, double l0,
              const uint8_t sbox[256], uint64_t permseed, uint8_t* out, int* Mo, int* No, double* state) {
  int W = N + 1;
  uint8_t* B = (uint8_t*)malloc((size_t)M * W);
  double S = state[0] ? state[0] : s0, L = state[1] ? state[1] : l0;
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < W; j++) {
      uint8_t R = j == 0 ? rnd[i] : in[(size_t)i * N + j - 1];                       /* eq. (19) */
      S = lss(rk, S); L = lss(rk1, L);
      uint8_t s = (uint8_t)fmod(floor(S * 1e11), 256.0) ^ (uint8_t)fmod(floor(L * 1e11), 256.0);
      uint8_t v;
      if (i == 0 && j == 0) v = R;                                                    /* eq. (20) */
      else if (i == 0) v = B[j - 1] ^ R;
      else if (j == 0) v = B[(size_t)(i - 1) * W] ^ R;
      else v = B[(size_t)i * W + j - 1] ^ B[(size_t)(i - 1) * W + j] ^ R ^ s;
      B[(size_t)i * W + j] = v;
    }
  }
  state[0] = S; state[1] = L;
  /* rot90(B, 3) = rotate 270 deg counter-clockwise (= 90 deg clockwise): out is W x M, then S-box (eq. 22) */
  size_t n = (size_t)M * W;
  uint8_t* E = (uint8_t*)malloc(n);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < W; j++) E[(size_t)j * M + (M - 1 - i)] = sbox[B[(size_t)i * W + j]];
  /* keyed 2-D permutation (eq. 23): Fisher-Yates from a PRNG seeded with permSeed + round */
  uint32_t* perm = (uint32_t*)malloc(n * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) perm[i] = (uint32_t)i;
  uint64_t st = permseed;
  for (size_t i = n - 1; i > 0; i--) { size_t j = splitmix(&st) % (i + 1); uint32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
  for (size_t i = 0; i < n; i++) out[i] = E[perm[i]];
  *Mo = W; *No = M;
  free(B); free(E); free(perm);
}
