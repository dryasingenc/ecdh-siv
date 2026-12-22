#!/bin/bash
set -euo pipefail
# Runs after run_cpp_bench.sh: Python timings in three configurations, baselines, memory, case-study timing.
cd "$(dirname "$0")"
while pgrep -f run_cpp_bench.sh >/dev/null; do sleep 20; done
AESOFF="~0x200000200000000:~0x60000000000"
ALLOFF="~0xFFFFFFFF00000000:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF:~0xFFFFFFFFFFFFFFFF"
env -u OPENSSL_ia32cap python3 exp_timing_py.py on > ../results/timing_py_on.log 2>&1
OPENSSL_ia32cap="$AESOFF" python3 exp_timing_py.py aesoff > ../results/timing_py_aesoff.log 2>&1
OPENSSL_ia32cap="$ALLOFF" python3 exp_timing_py.py alloff > ../results/timing_py_alloff.log 2>&1
python3 exp_baselines.py > ../results/baselines.log 2>&1
cd ../cpp
{ ./ecdh_siv3 mem 1000 1 512 512 3 8; ./ecdh_siv3 mem 1000 1 1024 1024 3 8; ./ecdh_siv3 mem 1000 1 4096 4096 3 8;
  ./ecdh_siv3 mem 1000 1 8192 8192 3 8; ./ecdh_siv3 mem 1000 1 512 512 1 16; ./ecdh_siv3 mem 1000 1 1024 1024 1 16;
  ./ecdh_siv3 mem 1000 1 1955 1841 1 16; ./ecdh_siv3 mem 1000 1 4096 4096 1 16; ./ecdh_siv3 mem 1000 1 4096 4096 4 16; } > ../results/cpp_mem.txt 2>&1
cd ../experiments && python3 exp_case.py > ../results/case.log 2>&1
echo ALLDONE > ../results/after.done
