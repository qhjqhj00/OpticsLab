#!/bin/bash
# T4 v2: screen instances for T1 seeds 26-50 (one process per seed, unchanged screen_t4.py)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf "%s\n" "$@" | xargs -P 13 -I{} sh -c '~/miniconda3/envs/optics/bin/python -u screen_t4.py {} > screen_{}.log 2>&1'
echo ALLDONE > screen_new25.done
