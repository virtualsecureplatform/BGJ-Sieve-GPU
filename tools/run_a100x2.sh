#!/usr/bin/env bash
set -euo pipefail

# Run hd_sieve or hd_phase_bench on 2x NVIDIA A100-PCIE-40GB + 1 TiB RAM.
# Raw 520/224/48 GiB host DRAM cache keeps CSD 143/144 pools, buckets, and
# solutions fully resident in host RAM (zero compression, zero disk spill
# during sieving), while GPU HBM holds reducers + GPU-native BWC.
#
# Usage:
#   tools/run_a100x2.sh sieve <run_name> [hd_sieve args...]
#   tools/run_a100x2.sh bench <run_name> <basis_file> <csd>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FAST_WORK_ROOT="${FAST_WORK_ROOT:-/mnt/nvme_raid0/bgj-sieve-gpu/work}"

if [[ $# -lt 2 ]]; then
    echo "Usage:" >&2
    echo "  $0 sieve <run_name> [hd_sieve args...]" >&2
    echo "  $0 bench <run_name> <basis_file> <csd>" >&2
    exit 2
fi

MODE="$1"
RUN_NAME="$2"
shift 2

# Tuned 2x A100-PCIE-40GB (108 SMs, 39.5 GiB HBM2e, PCIe Gen3 x16) + 1 TiB RAM defaults.
# Note: PCIe P2P is disabled by default (hardware integrity self-test also guards opt-in P2P).
# Benchmarks at CSD 143/144 show raw 520/280/48 GiB host-RAM caches + double-buffered bucketer
# + full-wave batch0=128 + 10 BGJ2 reducers (5/GPU) with HD_HBM_BWC_GB=0 sustains 14.0+ GB/s
# bucketer H2D (93% of PCIe Gen3 peak), eliminates finalize stall, and keeps ~14-17 GiB HBM free/GPU.
export HD_GPU_NATIVE_BWC="${HD_GPU_NATIVE_BWC:-0}"
export HD_GPU_NATIVE_BWC_P2P="${HD_GPU_NATIVE_BWC_P2P:-0}"
export HD_GPU_NATIVE_BWC_DIRECT_STORES="${HD_GPU_NATIVE_BWC_DIRECT_STORES:-0}"
export HD_GPU_NATIVE_BWC_BOUNCE_MB="${HD_GPU_NATIVE_BWC_BOUNCE_MB:-32}"
export HD_HBM_BWC_GB="${HD_HBM_BWC_GB:-0}"
export HD_HBM_BWC_RESERVE_GB="${HD_HBM_BWC_RESERVE_GB:-20}"
export HD_HBM_BWC_MIN_CSD="${HD_HBM_BWC_MIN_CSD:-80}"
export HD_HBM_BWC_STAGE_HOST="${HD_HBM_BWC_STAGE_HOST:-0}"
export HD_BWC_LAZY_SYNC="${HD_BWC_LAZY_SYNC:-1}"
export HD_BWC_CACHE_GB="${HD_BWC_CACHE_GB:-240}"
export HD_BWC_SSD_GB="${HD_BWC_SSD_GB:-240}"
export HD_BWC_FINALIZE_THREADS="${HD_BWC_FINALIZE_THREADS:-8}"
export HD_HBM_PWC_GB="${HD_HBM_PWC_GB:-0}"
export HD_HBM_PWC_WRITEBACK="${HD_HBM_PWC_WRITEBACK:-0}"
export HD_RELEASE_POOL_STAGING="${HD_RELEASE_POOL_STAGING:-1}"
export HD_BGJ2_REDUCER_THREADS="${HD_BGJ2_REDUCER_THREADS:-10}"
export HD_BUCKET_THREADS="${HD_BUCKET_THREADS:-12}"
export HD_FULL_WAVE_BATCH0="${HD_FULL_WAVE_BATCH0:-1}"
export HD_BUC_DOUBLE_BUFFER="${HD_BUC_DOUBLE_BUFFER:-1}"
export HD_BUC_KERNEL_BLOCKS="${HD_BUC_KERNEL_BLOCKS:-104}"
export HD_POOL_THREADS="${HD_POOL_THREADS:-12}"
export HD_NUMA_PIN_REDUCER="${HD_NUMA_PIN_REDUCER:-0}"
export HD_LAZY_SYNC="${HD_LAZY_SYNC:-1}"
export HD_PWC_NO_GROW="${HD_PWC_NO_GROW:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

WORK_DIR="${FAST_WORK_ROOT}/${RUN_NAME}"

case "${MODE}" in
    sieve)
        mkdir -p "${WORK_DIR}"/.{pool,bucket,sol,uid}/{0,1}
        echo "[run_a100x2] mode=sieve work_dir=${WORK_DIR}"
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
        echo "[run_a100x2] mode=bench work_dir=${WORK_DIR} basis=${BASIS} csd=${CSD}"
        exec "${REPO_ROOT}/app/hd_phase_bench" "${BASIS}" "${CSD}" "${WORK_DIR}"
        ;;
    *)
        echo "[Error] Unknown mode '${MODE}' (expected 'sieve' or 'bench')" >&2
        exit 2
        ;;
esac
