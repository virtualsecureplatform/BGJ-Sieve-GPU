#!/bin/bash
#SBATCH --job-name=svp169-single-calibration
#SBATCH --partition=gr20100g
#SBATCH --rsc=g=4
#SBATCH --time=12:00:00
set -euo pipefail
ulimit -c 0
: "${TUNING_SNAPSHOT:?Immutable source snapshot required}"
BASE="/LARGE0/gr20116/${USER}/BGJ-Sieve-GPU"
SIF="${BASE}/bgj-sieve-gpu-cuda13.3.sif"
RUN="${BASE}/diagnostics/svp169-calibration-${SLURM_JOB_ID}"
mkdir "${RUN}"
cp "${TUNING_SNAPSHOT}/manifest.json" "${RUN}/manifest.json"
for name in ${!APPTAINERENV_HD_@}; do unset "${name}"; done
source "${TUNING_SNAPSHOT}/reproduce/svp169-search/serial_runtime.sh"
export APPTAINERENV_HD_OPERATION_TIMING=1
export APPTAINERENV_HD_RSS_TELEMETRY=1 APPTAINERENV_HD_HBM_TELEMETRY=1
export APPTAINERENV_HD_HBM_PWC_WRITEBACK=0 APPTAINERENV_HD_HBM_PWC_GB=0
export APPTAINERENV_HD_HBM_BWC_GB=12 APPTAINERENV_HD_POOL_BUFFER_CACHE=0
export APPTAINERENV_HD_PWC_NO_GROW=1 APPTAINERENV_HD_LAZY_SYNC=1
export APPTAINERENV_HD_BWC_LAZY_SYNC=0 APPTAINERENV_HD_BGJ3_MIN_CSD=177
export APPTAINERENV_HD_HOST_ARENA_INITIAL_GB=64
export APPTAINERENV_HD_CACHE_WAIT_TIMEOUT_S=120
export APPTAINERENV_HD_PHASE_BENCH_CHECK=1
export APPTAINERENV_HD_BUCKET_THREADS=20
FLAGS="-DHD_A100X4_500G_CACHE_PROFILE=1 -DHD_A100X4_PWC_GB=390 -DHD_A100X4_BWC_GB=4 -DHD_A100X4_SWC_GB=16 -DPOOL_HOST_VEC_MAX_DIM=144 -DENABLE_PROFILING=0"
printf '%s\n' "${FLAGS}" > "${RUN}/build-flags.txt"
start=${SLURM_JOB_START_TIME:-$(date +%s)}
budget_seconds=${TUNING_BUDGET_SECONDS:-43200}
# A failed build never launches pilots. Build time counts toward the same allocation.
timeout --signal=TERM --kill-after=60 6900 apptainer exec --cleanenv --nv --bind "${BASE}" "${SIF}" \
    bash -s -- "${TUNING_SNAPSHOT}" "${FLAGS}" > "${RUN}/build.log" 2>&1 <<'BUILD'
set -euo pipefail
g++ -std=c++11 -O2 "$1/tests/test_sampling_arena.cpp" -o "$1/test-sampling-arena"
"$1/test-sampling-arena"
make -C "$1/src" -j 16 CPPFLAGS="$2"
make -C "$1/app" -j 4 hd_sieve hd_phase_bench CPPFLAGS="$2"
nvcc -ccbin g++ -Xcompiler '-O2 -fopenmp -march=native -pthread' -O2 \
    $2 "$1/tools/test_hbm_writeback.cpp" -L"$1/src" -lllib -lntl -lgmp -lm -lcudart -lnuma \
    -gencode arch=compute_80,code=sm_80 -o "$1/app/test_hbm_writeback"
BUILD
python3 "${TUNING_SNAPSHOT}/reproduce/svp169-search/campaign.py" \
    --snapshot "${TUNING_SNAPSHOT}" --run "${RUN}" --started "${start}" --budget-seconds "${budget_seconds}" \
    --container "${SIF}" --base "${BASE}"
