#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"

test -f clone.done || { echo "Missing clone.done" >&2; exit 2; }
test ! -e sieve144.log || { echo "sieve144.log already exists" >&2; exit 2; }
(( $(df -BG --output=avail . | tail -1 | tr -dc 0-9) > 500 ))

export FAST_WORK_ROOT="$(dirname "$PWD")"
export HD_RESUME_COMPLETED_CSD=143
export HD_BGJ3_MIN_CSD=145
export HD_SIEVE_SEED=0
export HD_HOST_ARENA_INITIAL_GB=520
export HD_PWC_NO_GROW=1
export HD_LAZY_SYNC=1
export HD_BWC_LAZY_SYNC=1
export HD_BWC_CACHE_GB=280
export HD_BWC_SSD_GB=280
export HD_BWC_FINALIZE_THREADS=8
export HD_HBM_PWC_GB=0
export HD_HBM_PWC_WRITEBACK=0
export HD_HBM_BWC_GB=0
export HD_HBM_BWC_STAGE_HOST=0
export HD_GPU_NATIVE_BWC=0
export HD_GPU_NATIVE_BWC_P2P=0
export HD_GPU_NATIVE_BWC_DIRECT_STORES=0
export HD_RELEASE_POOL_STAGING=1
export HD_PROFILE_BUCKET_STATS=0
export HD_SIEVE_DIAGNOSTICS=1
export HD_BGJ2_REDUCER_THREADS=10
export HD_BUCKET_THREADS=12
export HD_FULL_WAVE_BATCH0=1
export HD_BUC_DOUBLE_BUFFER=1
export HD_BUC_KERNEL_BLOCKS=104
export HD_POOL_THREADS=12
export HD_NUMA_PIN_REDUCER=0
export MALLOC_ARENA_MAX=4

RUNNER="/home/work-bleaker/kmatsuoka/sources/SVP-workspace/BGJ-Sieve-GPU/tools/run_a100x2.sh"

echo $$ > supervisor.pid
nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used --format=csv -l 10 > gpu.csv &
mon=$!
trap 'rc=$?; kill "$mon" 2>/dev/null || true; echo "$(date) exit=$rc"' EXIT

echo "$(date) Starting optimized full CSD 144 from completed CSD 143 on 2x A100-40GB + 1 TiB RAM (Config C: raw 520/280/48 GiB, batch0=128, double-buf, r10, kb104, hbm0)"
"$RUNNER" sieve svp175_csd144 \
    --task sieve \
    --input "$FAST_WORK_ROOT/L_175_0.bkz156.pre" \
    --CSD 143 --TSD 144 --MLD 120 > sieve144.log 2>&1 &
pid=$!
echo "$pid" > sieve.pid
python3 monitor.py "$pid" > memory.csv &
wait "$pid"

grep -q 'phase=solve_done csd=144' sieve144.log
touch sieve144.done
python3 verify.py sieve144.log || echo 'No qualifying vector in sieve log'
