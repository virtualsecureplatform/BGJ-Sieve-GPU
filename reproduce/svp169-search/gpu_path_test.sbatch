#!/bin/bash
#SBATCH --job-name=svp169-gpu-path-test
#SBATCH --partition=gr20100g
#SBATCH --rsc=g=4
set -euo pipefail
ulimit -c 0
: "${TUNING_SNAPSHOT:?}"
base="/LARGE0/gr20116/${USER}/BGJ-Sieve-GPU"
sif="${base}/bgj-sieve-gpu-cuda13.3.sif"
run="${base}/diagnostics/svp169-calibration-${SLURM_JOB_ID}"
basis="${base}/runs/svp167-search/potlll-simulation-8744618/seed-38/result.basis"
mkdir "${run}"
cp "${TUNING_SNAPSHOT}/manifest.json" "${run}/manifest.json"
for name in ${!APPTAINERENV_HD_@}; do unset "${name}"; done
source "${TUNING_SNAPSHOT}/reproduce/svp169-search/serial_runtime.sh"
export APPTAINERENV_HD_SIEVE_DIAGNOSTICS=1 APPTAINERENV_HD_PHASE_BENCH_CHECK=1
export APPTAINERENV_HD_SIEVE_SEED=1234 APPTAINERENV_HD_BUCKET_THREADS=20
export APPTAINERENV_HD_BGJ2_REDUCER_THREADS=32 APPTAINERENV_HD_POOL_BUFFER_CACHE=0
export APPTAINERENV_HD_LAZY_SYNC=1 APPTAINERENV_HD_BWC_LAZY_SYNC=0
flags="-DHD_A100X4_500G_CACHE_PROFILE=1 -DHD_A100X4_PWC_GB=390 -DHD_A100X4_BWC_GB=4 -DHD_A100X4_SWC_GB=16 -DPOOL_HOST_VEC_MAX_DIM=144 -DENABLE_PROFILING=0"
container=(apptainer exec --cleanenv --nv --bind "${base}" "${sif}")
"${container[@]}" bash -s -- "${TUNING_SNAPSHOT}" "${flags}" > "${run}/build.log" 2>&1 <<'BUILD'
set -euo pipefail
make -C "$1/src" -j 16 CPPFLAGS="$2"
make -C "$1/app" -j 4 hd_phase_bench CPPFLAGS="$2"
BUILD
trial() {
    local name=$1 dimension=$2 direct=$3 load=$4 verify=$5
    export APPTAINERENV_HD_GPU_NATIVE_BWC_DIRECT_STORES="$direct"
    export APPTAINERENV_HD_GPU_UID_SHARED_LOAD_PCT="$load"
    export APPTAINERENV_HD_GPU_NATIVE_BWC_VERIFY="$verify"
    timeout --kill-after=20 550 "${container[@]}" "${TUNING_SNAPSHOT}/app/hd_phase_bench" \
        "${basis}" "${dimension}" "${run}/${name}" > "${run}/${name}.log" 2>&1
    rg '^\[PHASE-BENCH\] ranks=|^\[PHASE-QUALITY\]|^\[GPU-BWC\] buckets direct' "${run}/${name}.log"
}
trial exact-check 100 1 60 64
trial baseline 112 0 60 0
trial direct 112 1 60 0
trial uid-load75 112 0 75 0
