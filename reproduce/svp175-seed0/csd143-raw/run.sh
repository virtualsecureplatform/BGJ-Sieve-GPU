#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
test -s validation.log && test -f copy.done || exit 2
test ! -e sieve143.log
source profile143.sh
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "HD_PACK7=$HD_PACK7, raw cache 137 GiB host + 2 x 113 GiB GPU, NVMe overflow enabled"
(( $(df -BG --output=avail . | tail -1 | tr -dc 0-9) > 125 ))
export FAST_WORK_ROOT="$(dirname "$PWD")" HD_REQUIRE_GPU_NATIVE_BWC=1 HD_CUDA_BLOCKING_SYNC=0 HD_PROFILE_BUCKET_STATS=0
echo $$ > supervisor.pid
nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used --format=csv -l 10 >gpu.csv &
mon=$!
trap 'rc=$?; kill "$mon" 2>/dev/null || true; echo "$(date) exit=$rc"' EXIT
echo "$(date) full CSD 143 from completed 142"
HD_RESUME_COMPLETED_CSD=142 "$PWD/build/tools/run_h200x2.sh" sieve run7_143_raw --task sieve --input "$FAST_WORK_ROOT/L_175_0.bkz156.pre" --CSD 142 --TSD 143 --MLD 120 > sieve143.log 2>&1 &
pid=$!
python3 monitor.py "$pid" >memory.csv &
wait "$pid"
grep -q 'phase=solve_done csd=143' sieve143.log
touch sieve143.done
python3 verify.py sieve143.log || echo 'No qualifying vector in sieve log'
