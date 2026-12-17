#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"

export FAST_WORK_ROOT="$(dirname "$PWD")"
export HD_DH_MAXTIME=2700
export HD_HOST_ARENA_INITIAL_GB=586
export HD_PWC_NO_GROW=1
export HD_LAZY_SYNC=1
export HD_BWC_LAZY_SYNC=0
export HD_BWC_CACHE_GB=36
export HD_BWC_SSD_GB=36
export HD_HBM_PWC_GB=0
export HD_HBM_PWC_WRITEBACK=0
export HD_HBM_BWC_GB=0
export HD_GPU_NATIVE_BWC=0
export HD_RELEASE_POOL_STAGING=1
export HD_POOL_THREADS=12
export HD_NUMA_PIN_REDUCER=0
export MALLOC_ARENA_MAX=4

RUNNER="/home/work-bleaker/kmatsuoka/sources/SVP-workspace/BGJ-Sieve-GPU/tools/run_a100x2.sh"

echo $$ > supervisor.pid
nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used --format=csv -l 10 > gpu.csv &
mon=$!
trap 'rc=$?; kill "$mon" 2>/dev/null || true; echo "$(date) exit=$rc"' EXIT

echo "$(date) Starting 45-min Dual-Hash (POS 0, ESD 30, CSD 145) on completed CSD 145 pool (3.66B vecs)"
"$RUNNER" sieve svp175_csd145_dh \
    --task dh \
    --input "$FAST_WORK_ROOT/L_175_0.bkz156.pre" \
    --POS 0 > dh145.log 2>&1 &
pid=$!
echo "$pid" > dh.pid
python3 monitor.py "$pid" > memory.csv &
wait "$pid"

touch dh145.done
python3 verify.py dh145.log || echo 'No qualifying vector in dh145.log'
