#!/bin/bash
set -euo pipefail
# Reproduces every result, table and figure of the paper (about 2-3 hours on one core).
set -e
cd "$(dirname "$0")/.."
python3 scripts/fetch_data.py
python3 vectors/check_vectors.py
make -C cpp check
gcc -O3 -march=native -shared -fPIC baselines/baselines.c -o baselines/libbaselines.so
gcc -O3 -march=native experiments/pubdiff_exact.c -o experiments/pubdiff_exact -lm
cd experiments
python3 sp80022.py
python3 exp_stats.py
python3 exp_cr2_extra.py
python3 exp_corr_all.py
python3 exp_security.py
python3 nist_validate.py
python3 nist_longest_extra.py
python3 exp_nist.py
python3 exp_pubdiff.py
python3 exp_chaining.py
bash run_cpp_bench.sh
bash run_after_cpp.sh
python3 make_tables.py ../paper
python3 make_figs.py ../paper/figs
