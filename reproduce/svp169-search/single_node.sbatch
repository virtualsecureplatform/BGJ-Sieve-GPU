#!/bin/bash
#SBATCH --job-name=svp169-seed52-bsd143
#SBATCH --partition=gr20100g
#SBATCH --rsc=g=4
#SBATCH --time=7-00:00:00
set -euo pipefail
ulimit -c 0
: "${PACKAGE_ROOT:?Directory containing selected.schedule.json}" "${TUNING_SNAPSHOT:?Validated calibration source/build}"
BASE="/LARGE0/gr20116/${USER}/BGJ-Sieve-GPU"
SIF="${BASE}/bgj-sieve-gpu-cuda13.3.sif"
INPUT="${BASE}/runs/svp169-search/potlll-simulation-20261105-184254/seed-52/potlll.basis"
RUN="${BKZ_WORK_DIR:-${BASE}/runs/svp169-search/seed52-bsd143-${SLURM_JOB_ID}}"
[[ "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" == 1 ]]
python3 "${TUNING_SNAPSHOT}/reproduce/svp169-search/verify_package.py" "${PACKAGE_ROOT}" "${TUNING_SNAPSHOT}" --backend serial
mkdir -p "${RUN}"
for kind in pool bucket sol uid; do
    for disk in 0 1; do mkdir -p "${RUN}/.${kind}/${disk}"; done
done
# Pin the tested control settings; experimental switches remain disabled.
for name in ${!APPTAINERENV_HD_@}; do unset "${name}"; done
source "${TUNING_SNAPSHOT}/reproduce/svp169-search/serial_runtime.sh"
export APPTAINERENV_HD_OPERATION_TIMING=1
export APPTAINERENV_HD_BGJ2_REDUCER_THREADS=32 APPTAINERENV_HD_BUCKET_THREADS=20
export APPTAINERENV_HD_SKIP_EMPTY_HBM_FLUSH=0
export APPTAINERENV_HD_RSS_TELEMETRY=1 APPTAINERENV_HD_HBM_TELEMETRY=1
export APPTAINERENV_HD_HBM_PWC_WRITEBACK=1 APPTAINERENV_HD_HBM_PWC_GB=16
export APPTAINERENV_HD_HBM_PWC_MIN_CSD=143 APPTAINERENV_HD_HBM_BWC_GB=12
export APPTAINERENV_HD_POOL_BUFFER_CACHE=0 APPTAINERENV_HD_PWC_NO_GROW=1
export APPTAINERENV_HD_LAZY_SYNC=1 APPTAINERENV_HD_BWC_LAZY_SYNC=0
export APPTAINERENV_HD_HOST_ARENA_INITIAL_GB=64 APPTAINERENV_HD_CACHE_WAIT_TIMEOUT_S=600
apptainer exec --cleanenv --nv --bind "${BASE}" "${SIF}" python3 "${TUNING_SNAPSHOT}/tools/bkz_scheduler.py" \
    --input "${INPUT}" --schedule "${PACKAGE_ROOT}/selected.schedule.json" \
    --binary "${TUNING_SNAPSHOT}/app/hd_sieve" --work-dir "${RUN}" --output "${RUN}/result.basis"
python3 "${TUNING_SNAPSHOT}/tools/check_basis_det_mod.py" \
    "${BASE}/runs/svp169-search/potlll-simulation-20261105-184254/seed-52/input.raw" "${RUN}/result.basis"
