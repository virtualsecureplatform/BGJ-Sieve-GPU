#!/bin/bash
#SBATCH --job-name=svp169-seed52-mpi
#SBATCH --partition=gr20100g
#SBATCH --rsc=g=8
#SBATCH --time=7-00:00:00
set -euo pipefail
ulimit -c 0
: "${PACKAGE_ROOT:?}" "${TUNING_SNAPSHOT:?}" "${MPI_BINARY:?Validated MPI binary supporting BSD 147}"
: "${MPI_HOST_RUNTIME:?}" "${MPI_RELEASE_REPORT:?}" "${BKZ_INPUT:?Completed single-node output}"
[[ "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" == 2 ]]
export MPI_BASE="/LARGE0/gr20116/${USER}/BGJ-Sieve-GPU"
export MPI_SIF="${MPI_BASE}/bgj-sieve-gpu-cuda13.3.sif"
export MPI_LIBDIR="$(mpicxx --showme:link | tr ' ' '\n' | sed -n 's/^-L//p' | head -1)"
python3 "${TUNING_SNAPSHOT}/reproduce/svp169-search/verify_package.py" "${PACKAGE_ROOT}" "${TUNING_SNAPSHOT}" --backend mpi --mpi-release "${MPI_RELEASE_REPORT}" --mpi-binary "${MPI_BINARY}"
RUN="${BKZ_WORK_DIR:-${MPI_BASE}/runs/svp169-search/seed52-mpi-${SLURM_JOB_ID}}"
mkdir -p "${RUN}"
python3 "${TUNING_SNAPSHOT}/tools/check_basis_det_mod.py" \
    "${MPI_BASE}/runs/svp169-search/potlll-simulation-20261105-184254/seed-52/input.raw" "${BKZ_INPUT}"
export OMPI_MCA_pml=ucx OMPI_MCA_osc=ucx OMPI_MCA_pml_ucx_tls=any OMPI_MCA_pml_ucx_devices=any PMIX_MCA_gds=hash
for name in ${!APPTAINERENV_HD_@}; do unset "${name}"; done
export APPTAINERENV_UCX_TLS=rc,sm,self
export APPTAINERENV_HD_MPI_PIPELINE=async APPTAINERENV_HD_MPI_ASYNC_PROFILE=baseline
export APPTAINERENV_HD_MPI_CHECKPOINT_WRITER=legacy
export APPTAINERENV_HD_OPERATION_TIMING=1 APPTAINERENV_HD_SKIP_EMPTY_HBM_FLUSH=0
export APPTAINERENV_HD_FAIL_ON_SPILL=1 APPTAINERENV_HD_LAZY_SYNC=1 APPTAINERENV_HD_BWC_LAZY_SYNC=1
export APPTAINERENV_HD_HBM_PWC_WRITEBACK=1 APPTAINERENV_HD_HBM_PWC_GB=0 APPTAINERENV_HD_HBM_BWC_GB=12
export APPTAINERENV_HD_POOL_BUFFER_CACHE=0 APPTAINERENV_HD_PWC_NO_GROW=1
export APPTAINERENV_HD_BGJ2_REDUCER_THREADS=16 APPTAINERENV_HD_BUCKET_THREADS=16
export APPTAINERENV_HD_BGJ3_MIN_CSD=177 APPTAINERENV_HD_CACHE_WAIT_TIMEOUT_S=600
python3 "${TUNING_SNAPSHOT}/tools/bkz_scheduler.py" --backend mpi --input "${BKZ_INPUT}" \
    --schedule "${PACKAGE_ROOT}/mpi.schedule.json" \
    --binary "${TUNING_SNAPSHOT}/reproduce/svp167-search/mpi_rank.sh" \
    --work-dir "${RUN}" --output "${RUN}/result.basis"
python3 "${TUNING_SNAPSHOT}/tools/check_basis_det_mod.py" \
    "${MPI_BASE}/runs/svp169-search/potlll-simulation-20261105-184254/seed-52/input.raw" "${RUN}/result.basis"
