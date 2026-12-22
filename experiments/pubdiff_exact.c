/* Exact NPCR of a bit-7 flip, over every flipped position, for the diffusion layers of Section 6.1.
 * A bit-7 flip adds 128 mod 256; additive layers keep every difference in {0, 128}, so the difference
 * propagates as a GF(2) pattern of the same linear recurrences (Proposition 4).  XOR layers (Li 2024)
 * propagate a single bit plane in the same way.  The count does not depend on the masks.
 *   gao: F = S + F(i,j-1) + F(i-1,j); B = F + B(i,j+1) + B(i+1,j)         (Gao 2021, form of Zhang et al.)
 *   li : C_i = P_i ^ C_{i-1}; D_k = C_{L+1-k} ^ D_{k-1}                       (Li 2024, FDBD)
 * Usage: pubdiff_exact <gao|li> <side>   -> mean NPCR (%) over all side^2 positions, min, max
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
  int n = atoi(argv[2]); size_t L = (size_t)n * n;
  uint8_t* F = calloc(L, 1); uint8_t* B = calloc(L, 1);
  double sum = 0; size_t mn = L, mx = 0;
  for (size_t pos = 0; pos < L; pos++) {
    size_t cnt = 0;
    if (argv[1][0] == 'g') {
      int i0 = pos / n, j0 = pos % n;
      memset(F, 0, L);
      for (int i = i0; i < n; i++)
        for (int j = 0; j < n; j++) {
          uint8_t s = (i == i0 && j == j0);
          uint8_t l = j ? F[i * n + j - 1] : 0, u = i ? F[(i - 1) * n + j] : 0;
          F[i * n + j] = s ^ l ^ u;
        }
      for (int i = n - 1; i >= 0; i--)
        for (int j = n - 1; j >= 0; j--) {
          uint8_t r = j < n - 1 ? B[i * n + j + 1] : 0, d = i < n - 1 ? B[(i + 1) * n + j] : 0;
          B[i * n + j] = F[i * n + j] ^ r ^ d;
          cnt += B[i * n + j];
        }
    } else {     /* 1-D XOR forward then backward over the reversed sequence */
      size_t k0 = L - pos;           /* R = reverse(C): C differs for indices >= pos (0-based) -> R differs for k < L - pos */
      size_t d = 0;
      for (size_t k = 0; k < L; k++) { d ^= (k < k0); cnt += d; }
    }
    sum += cnt; if (cnt < mn) mn = cnt; if (cnt > mx) mx = cnt;
  }
  printf("%s side=%d mean_npcr=%.6f%% min=%zu max=%zu\n", argv[1], n, 100.0 * sum / L / L, mn, mx);
  return 0;
}
