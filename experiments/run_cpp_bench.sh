#!/bin/bash
set -euo pipefail
# C++ benchmark campaign: same OpenSSL 4.0.2 in four configurations, five sizes.
# on      : all CPU extensions available
# aesoff  : AES-NI, PCLMULQDQ, VAES, VPCLMULQDQ masked (as in the original submission)
# alloff  : every CPUID.1:ECX and CPUID.7 feature masked: no AES-NI, SSSE3, AVX, AVX2, AVX-512, SHA extensions
# noasm   : OpenSSL built with no-asm (portable C only)
cd "$(dirname "$0")/../cpp"
OUT=../results/cpp_bench.csv
{ echo "# environment of the C++ benchmark"; date -u; uname -m; grep -m1 "model name" /proc/cpuinfo || true
  for b in ecdh_siv3 ecdh_siv3_noasm; do echo "$b: $(ldd ./$b | grep libcrypto)"; done
  /opt/ossl4/bin/openssl version -a 2>/dev/null | head -3 || true; } > ../results/cpp_env.txt
echo "config,scheme,suite,L,rounds,mean_ms,ci95_ms,median_ms,p95_ms,MBps" > $OUT
AESOFF="~0x200000200000000:~0x60000000000"
ALLOFF="~0xFFFFFFFF00000000:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF"
# 1,000 interleaved rounds per size (48 MiB is run separately because one round of all ten schemes takes 1-3 s there)
SIZES_S="65536 786432 3145728 12582912"
SIZES_L="50331648"
ROUNDS_S=${ROUNDS_S:-1000}
ROUNDS_L=${ROUNDS_L:-1000}
for cfg in on aesoff alloff noasm; do
  BIN=./ecdh_siv3; unset OPENSSL_ia32cap
  [ $cfg = aesoff ] && export OPENSSL_ia32cap="$AESOFF"
  [ $cfg = alloff ] && export OPENSSL_ia32cap="$ALLOFF"
  [ $cfg = noasm ] && BIN=./ecdh_siv3_noasm
  echo "$(date -u +%T) $cfg" >&2
  $BIN bench $ROUNDS_S $SIZES_S | tail -n +2 | sed "s/^/$cfg,/" >> $OUT
  $BIN bench $ROUNDS_L $SIZES_L | tail -n +2 | sed "s/^/$cfg,/" >> $OUT
done
unset OPENSSL_ia32cap
./ecdh_siv3 breakdown 1000 786432 > ../results/cpp_breakdown.csv
for cfg in alloff; do export OPENSSL_ia32cap="$ALLOFF"; ./ecdh_siv3 breakdown 1000 786432 > ../results/cpp_breakdown_alloff.csv; done
unset OPENSSL_ia32cap
echo done
