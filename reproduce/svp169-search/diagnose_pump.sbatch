#!/bin/bash
#SBATCH --job-name=svp169-bkz120-diagnostics
#SBATCH --partition=gr20100g
#SBATCH --rsc=g=4
set -euo pipefail
ulimit -c 0
: "${TUNING_SNAPSHOT:?}" "${TUNING_BUDGET_SECONDS:?}"
base="/LARGE0/gr20116/${USER}/BGJ-Sieve-GPU"
sif="${base}/bgj-sieve-gpu-cuda13.3.sif"
run="${base}/diagnostics/svp169-calibration-${SLURM_JOB_ID}"
started=${SLURM_JOB_START_TIME:-$(date +%s)}
seed="${base}/runs/svp167-search/potlll-simulation-8744618/seed-38"
mkdir "${run}"
cp "${TUNING_SNAPSHOT}/manifest.json" "${run}/manifest.json"
for name in ${!APPTAINERENV_HD_@}; do unset "${name}"; done
source "${TUNING_SNAPSHOT}/reproduce/svp169-search/serial_runtime.sh"
export APPTAINERENV_HD_SIEVE_DIAGNOSTICS=1 APPTAINERENV_HD_OPERATION_TIMING=1
export APPTAINERENV_HD_RSS_TELEMETRY=1 APPTAINERENV_HD_HBM_TELEMETRY=1
export APPTAINERENV_HD_HBM_PWC_WRITEBACK=1 APPTAINERENV_HD_HBM_PWC_GB=0
export APPTAINERENV_HD_POOL_BUFFER_CACHE=0 APPTAINERENV_HD_PWC_NO_GROW=1 APPTAINERENV_HD_LAZY_SYNC=1
export APPTAINERENV_HD_BWC_LAZY_SYNC=0 APPTAINERENV_HD_HOST_ARENA_INITIAL_GB=64
export APPTAINERENV_HD_CACHE_WAIT_TIMEOUT_S=120 APPTAINERENV_HD_BGJ3_MIN_CSD=177
export APPTAINERENV_HD_BUCKET_THREADS=20 APPTAINERENV_HD_BGJ2_REDUCER_THREADS=32
export APPTAINERENV_HD_SIEVE_SEED=1234 APPTAINERENV_HD_PUMP_VALIDATE_POOL=1 APPTAINERENV_HD_SKIP_EMPTY_HBM_FLUSH=0
flags="-DHD_A100X4_500G_CACHE_PROFILE=1 -DHD_A100X4_PWC_GB=390 -DHD_A100X4_BWC_GB=4 -DHD_A100X4_SWC_GB=16 -DPOOL_HOST_VEC_MAX_DIM=144 -DENABLE_PROFILING=0"
printf '%s\n' "${flags}" > "${run}/build-flags.txt"
if [[ "${TUNING_FULL_PAIR:-0}" == 1 ]]; then
    test -x "${TUNING_SNAPSHOT}/app/hd_sieve"
else
    apptainer exec --cleanenv --nv --bind "${base}" "${sif}" bash -s -- "${TUNING_SNAPSHOT}" "${flags}" > "${run}/build.log" 2>&1 <<'BUILD'
set -euo pipefail
make -C "$1/src" -j 16 CPPFLAGS="$2"
make -C "$1/app" -j 4 hd_sieve CPPFLAGS="$2"
BUILD
fi
cd "${run}"
if [[ "${TUNING_FULL_PAIR:-0}" == 1 ]]; then
    export base sif seed started
    pair_rc=0
    for reducers in 32 48; do
        mkdir "r${reducers}"
        export TUNING_PAIR_REDUCERS="${reducers}"
        bash -c 'set -euo pipefail; cd "$1"; source "$2"' bash "r${reducers}" "${TUNING_TRIAL_SCRIPT}" \
            || pair_rc=1
    done
    exit "${pair_rc}"
fi
if [[ "${TUNING_PUMP_SCREEN:-0}" == 1 ]]; then
    for reducers in 32 48; do
        mkdir "r${reducers}"
        (
            cd "r${reducers}"
            export TUNING_SCREEN_REDUCERS="${reducers}"
            source "${TUNING_SNAPSHOT}/reproduce/svp169-search/run_pump_trial.sh"
        )
    done
    exit 0
fi
source "${TUNING_SNAPSHOT}/reproduce/svp169-search/run_pump_trial.sh"
