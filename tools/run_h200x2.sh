#!/usr/bin/env bash
set -euo pipefail

# Run hd_sieve or hd_phase_bench on 2x NVIDIA H200 NVL using fast local NVMe storage
# under /home/local/kmatsuoka/bgj-sieve-gpu/work (avoiding NFS for .pool/.bucket/.sol/.uid).
#
# Usage:
#   tools/run_h200x2.sh sieve <run_name> [hd_sieve args...]
#   tools/run_h200x2.sh bench <run_name> <basis_file> <csd>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FAST_WORK_ROOT="${FAST_WORK_ROOT:-/home/local/kmatsuoka/bgj-sieve-gpu/work}"

if [[ $# -lt 2 ]]; then
    echo "Usage:" >&2
    echo "  $0 sieve <run_name> [hd_sieve args...]" >&2
    echo "  $0 bench <run_name> <basis_file> <csd>" >&2
    exit 2
fi

MODE="$1"
RUN_NAME="$2"
shift 2

# Tuned 2x H200 NVL (280.8 GiB HBM3e, NV18 P2P) + 64-core EPYC 9355 defaults.
export HD_GPU_NATIVE_BWC="${HD_GPU_NATIVE_BWC:-1}"
export HD_GPU_NATIVE_BWC_P2P="${HD_GPU_NATIVE_BWC_P2P:-1}"
export HD_GPU_NATIVE_BWC_DIRECT_STORES="${HD_GPU_NATIVE_BWC_DIRECT_STORES:-1}"
export HD_HBM_BWC_GB="${HD_HBM_BWC_GB:-24}"
export HD_HBM_BWC_MIN_CSD="${HD_HBM_BWC_MIN_CSD:-80}"
export HD_BWC_LAZY_SYNC="${HD_BWC_LAZY_SYNC:-0}"
export HD_HBM_PWC_MIN_CSD="${HD_HBM_PWC_MIN_CSD:-135}"
export HD_HBM_PWC_GB="${HD_HBM_PWC_GB:-48}"
export HD_HBM_PWC_WRITEBACK="${HD_HBM_PWC_WRITEBACK:-1}"
export HD_BGJ2_REDUCER_THREADS="${HD_BGJ2_REDUCER_THREADS:-16}"
export HD_BUCKET_THREADS="${HD_BUCKET_THREADS:-8}"
export HD_POOL_THREADS="${HD_POOL_THREADS:-16}"
export HD_LAZY_SYNC="${HD_LAZY_SYNC:-1}"
export HD_PWC_NO_GROW="${HD_PWC_NO_GROW:-1}"

WORK_DIR="${FAST_WORK_ROOT}/${RUN_NAME}"

case "${MODE}" in
    sieve)
        mkdir -p "${WORK_DIR}"
        echo "[run_h200x2] mode=sieve work_dir=${WORK_DIR}"
        cd "${WORK_DIR}"
        exec "${REPO_ROOT}/app/hd_sieve" "$@"
        ;;
    bench)
        if [[ $# -lt 2 ]]; then
            echo "Usage: $0 bench <run_name> <basis_file> <csd>" >&2
            exit 2
        fi
        BASIS="$(realpath "$1")"
        CSD="$2"
        mkdir -p "${FAST_WORK_ROOT}"
        if [[ -e "${WORK_DIR}" ]]; then
            echo "[Error] Scratch directory already exists: ${WORK_DIR} (remove it or pick a new run_name)" >&2
            exit 2
        fi
        echo "[run_h200x2] mode=bench work_dir=${WORK_DIR} basis=${BASIS} csd=${CSD}"
        exec "${REPO_ROOT}/app/hd_phase_bench" "${BASIS}" "${CSD}" "${WORK_DIR}"
        ;;
    *)
        echo "[Error] Unknown mode '${MODE}' (expected 'sieve' or 'bench')" >&2
        exit 2
        ;;
esac
