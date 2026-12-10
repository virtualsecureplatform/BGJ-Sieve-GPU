#!/usr/bin/env bash
set -euo pipefail

# Build BGJ-Sieve-GPU tuned for 2x NVIDIA H200 NVL (sm_90, NV18 P2P) + 256 GiB host RAM.
# Uses local NVMe sysroot under /home/local/kmatsuoka/bgj-sieve-gpu/sysroot for NTL/GMP/MPFR.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
SYSROOT="${SYSROOT:-/home/local/kmatsuoka/bgj-sieve-gpu/sysroot}"
CUARCH="${CUARCH:--gencode arch=compute_90,code=sm_90}"
ENABLE_PROFILING="${ENABLE_PROFILING:-1}"
HD_FILTER_TASK_VECS="${HD_FILTER_TASK_VECS:-524288}"
JOBS="${JOBS:-32}"
CLEAN="${CLEAN:-0}"
TARGETS="${TARGETS:-hd_sieve hd_phase_bench}"

if [[ ! -x "${NVCC}" ]]; then
    echo "[Error] nvcc not found at ${NVCC}" >&2
    exit 1
fi

CPPFLAGS="-DHD_H200X2_256G_CACHE_PROFILE=1 -DHD_GPU_NUM=2 -DENABLE_PROFILING=${ENABLE_PROFILING} -DHD_FILTER_TASK_VECS=${HD_FILTER_TASK_VECS}"
EXTRA_LDFLAGS=""

if [[ -d "${SYSROOT}/usr/include" ]]; then
    CPPFLAGS="${CPPFLAGS} -I${SYSROOT}/usr/include -I${SYSROOT}/usr/include/x86_64-linux-gnu"
fi
if [[ -d "${SYSROOT}/usr/lib/x86_64-linux-gnu" ]]; then
    EXTRA_LDFLAGS="-L${SYSROOT}/usr/lib/x86_64-linux-gnu -Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker ${SYSROOT}/usr/lib/x86_64-linux-gnu"
fi

echo "[build_h200x2] NVCC=${NVCC}"
echo "[build_h200x2] CUARCH=${CUARCH}"
echo "[build_h200x2] ENABLE_PROFILING=${ENABLE_PROFILING} HD_FILTER_TASK_VECS=${HD_FILTER_TASK_VECS}"
echo "[build_h200x2] SYSROOT=${SYSROOT}"

if [[ "${CLEAN}" == "1" ]]; then
    make -C "${REPO_ROOT}/src" clean
    make -C "${REPO_ROOT}/app" clean
fi

make -C "${REPO_ROOT}/src" -j"${JOBS}" \
    NVCC="${NVCC}" CUARCH="${CUARCH}" CPPFLAGS="${CPPFLAGS}"

make -C "${REPO_ROOT}/app" -j4 ${TARGETS} \
    NVCC="${NVCC}" CUARCH="${CUARCH}" CPPFLAGS="${CPPFLAGS}" EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"

echo "[build_h200x2] Built targets: ${TARGETS} in ${REPO_ROOT}/app"
