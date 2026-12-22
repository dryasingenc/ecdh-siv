#!/bin/bash
set -euo pipefail
# Confirms that the "all off" mask forces scalar code: openssl speed (16 KiB blocks) with and without it.
cd "$(dirname "$0")"
ALLOFF="~0xFFFFFFFF00000000:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF"
OSSL=/opt/ossl4/bin/openssl
export LD_LIBRARY_PATH=/opt/ossl4/lib
out=../results/openssl_speed.txt
: > $out
for cfg in on alloff; do
  if [ $cfg = alloff ]; then export OPENSSL_ia32cap="$ALLOFF"; else unset OPENSSL_ia32cap; fi
  for alg in aes-256-gcm chacha20 sha256; do
    v=$($OSSL speed -seconds 2 -bytes 16384 -evp $alg 2>/dev/null | tail -1 | awk '{print $NF}')
    echo "$cfg $alg ${v%k}" >> $out     # kB/s (1000 bytes) for 16 KiB blocks
  done
done
cat $out
