#ifndef __COMMON_DEVICE_H
#define __COMMON_DEVICE_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#define CHECK_CUDA_ERR(val) do {                                        \
    cudaError_t __err = (val);                                          \
    if (__err != cudaSuccess) {                                         \
        fprintf(stderr, "CUDA error at %s:%d \"%s\", code = %d(%s)\n",  \
        __FILE__, __LINE__, #val, __err, cudaGetErrorString(__err));    \
        fflush(stderr);                                                 \
        abort();                                                        \
    }                                                                   \
} while (0)

#define CHECK_LAST_ERR do {                                             \
    cudaError_t __err = cudaGetLastError();                             \
    if (__err != cudaSuccess) {                                         \
        fprintf(stderr, "CUDA error found at %s:%d, code = %d(%s)\n",   \
        __FILE__, __LINE__, __err, cudaGetErrorString(__err));          \
        fflush(stderr);                                                 \
        abort();                                                        \
    }                                                                   \
} while (0)

struct utils_t {
    static __device__ __forceinline__ unsigned int _lane_id() {
        unsigned int ret; 
        asm volatile ("mov.u32 %0, %laneid;" : "=r"(ret));
        return ret;
    }
    static __device__ __forceinline__ unsigned int _warp_id() {
        // NOTE: must return the *logical* (block-relative) warp index, not the
        // PTX %warpid special register. %warpid is the physical warp slot on the
        // SM (0..maxWarpsPerSM-1) and is only equal to the block-relative index
        // at low occupancy. dim_lose_kernel uses this to index a per-warp shared
        // buffer (warp_vec = vec + wid*16*vec_nbytes); with %warpid, high occupancy
        // (large pools, CSD>=~70) makes wid exceed the 8 warps/block and writes
        // out of bounds -> CUDA error 700. Blocks here are 1-D (blockThreads=256).
        return threadIdx.x >> 5;
    }
    static __device__ __forceinline__ unsigned int _thread_id() {
        unsigned int ret; 
        asm volatile ("mov.u32 %0, %tid.x;" : "=r"(ret));
        return ret;
    }
    static __device__ __forceinline__ void _ldgsts_128b_async(void *dst, const void *src) {
        int dst_sh_addr = __cvta_generic_to_shared(dst);
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 16, 16;\n"
            :
            : "r"(dst_sh_addr), "l"(src)
        );
    }
    static __device__ __forceinline__ void _ldgsts_64b_async(void *dst, const void *src) {
        int dst_sh_addr = __cvta_generic_to_shared(dst);
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 8, 8;\n"
            :
            : "r"(dst_sh_addr), "l"(src)
        );
    }
    static __device__ __forceinline__ void _ldgsts_32b_async(void *dst, const void *src) {
        int dst_sh_addr = __cvta_generic_to_shared(dst);
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 4, 4;\n"
            :
            : "r"(dst_sh_addr), "l"(src)
        );
    }
    static __device__ __forceinline__ void _commit_async_group() {
        asm volatile(
            "cp.async.commit_group;\n"
            :
            :
        );
    }
    static __device__ __forceinline__ void _wait_async_group() {
        asm volatile(
            "cp.async.wait_group 0;\n"
            :
            :
        );
    }
    static __device__ __forceinline__ void _wait_async_group_exp1() {
        asm volatile(
            "cp.async.wait_group 1;\n"
            :
            :
        );
    }
    static __device__ __forceinline__ unsigned long long _clock() {
        unsigned long long ret;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(ret)::"memory");
        return ret;
    }

    static __device__ __forceinline__ void _spin_lock_device(int *_lock) {
        while (atomicCAS(_lock, 0, 1) != 0) {}
    }
    static __device__ __forceinline__ void _spin_unlock_device(int *_lock) {
        atomicExch(_lock, 0);
    }

    static constexpr int packBatch   = 16;
#if HD_H200X2_256G_CACHE_PROFILE
    static constexpr int packBlocks  = 128;
#elif HD_A100X2_1TB_CACHE_PROFILE
    static constexpr int packBlocks  = 108;
#else
    static constexpr int packBlocks  = 64;
#endif
    static constexpr int packThreads = 256;
    static constexpr int packshmem   = 90112;
    static void init_shared_mem_limit();
    static void device_unpackf(cudaStream_t stream, int8_t *__restrict__ dst, int8_t *__restrict__ src, int CSD, int num_vec);
    static void device_packf(cudaStream_t stream, int8_t *__restrict__ dst, int8_t *__restrict__ src, int CSD, int num_vec);
};

// Native PTX int8 Tensor Core helpers (sm_80 / sm_90):
// Uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (2x K-throughput and
// half the fragment register footprint of legacy 16x16x16 WMMA) plus an
// m16n8k16 tail when CSD16 is an odd multiple of 16 (144, 176).
// The 8-element accumulator layout acc[0..7] matches wmma::fragment<accumulator,16,16,16,int32_t>
// bit-for-bit across all 32 warp lanes.
struct mma_a_k32_t {
    uint32_t r[4];
};
struct mma_a_k16_t {
    uint32_t r[2];
};
struct mma_b_k32_t {
    uint32_t l[2];
    uint32_t r[2];
};
struct mma_b_k16_t {
    uint32_t l;
    uint32_t r;
};

static __device__ __forceinline__ void imma_ldmatrix_a_16x32(
        mma_a_k32_t &dst, const int8_t *smem_ptr, int stride_bytes, unsigned int lid) {
    const int row = lid & 15;
    const int col = (lid >> 4) * 16;
    const uint32_t addr = __cvta_generic_to_shared(smem_ptr + row * stride_bytes + col);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst.r[0]), "=r"(dst.r[1]), "=r"(dst.r[2]), "=r"(dst.r[3])
        : "r"(addr));
}

static __device__ __forceinline__ void imma_ldmatrix_a_16x16(
        mma_a_k16_t &dst, const int8_t *smem_ptr, int stride_bytes, unsigned int lid) {
    const int row = lid & 15;
    const uint32_t addr = __cvta_generic_to_shared(smem_ptr + row * stride_bytes);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(dst.r[0]), "=r"(dst.r[1])
        : "r"(addr));
}

static __device__ __forceinline__ void imma_ldmatrix_b_32x16(
        mma_b_k32_t &dst, const int8_t *smem_ptr, int stride_bytes, unsigned int lid) {
    const int vec_idx = (lid & 7) + ((lid >> 4) << 3);
    const int col = ((lid >> 3) & 1) * 16;
    const uint32_t addr = __cvta_generic_to_shared(smem_ptr + vec_idx * stride_bytes + col);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst.l[0]), "=r"(dst.l[1]), "=r"(dst.r[0]), "=r"(dst.r[1])
        : "r"(addr));
}

static __device__ __forceinline__ void imma_ldmatrix_b_16x16(
        mma_b_k16_t &dst, const int8_t *smem_ptr, int stride_bytes, unsigned int lid) {
    const int vec_idx = lid & 15;
    const uint32_t addr = __cvta_generic_to_shared(smem_ptr + vec_idx * stride_bytes);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(dst.l), "=r"(dst.r)
        : "r"(addr));
}

static __device__ __forceinline__ void imma_load_global_a_16x32(
        mma_a_k32_t &dst, const int8_t *gmem_ptr, int stride_bytes,
        int valid_rows, unsigned int lid) {
    const int g = lid >> 2;
    const int t4 = (lid & 3) * 4;
    if (g < valid_rows) {
        dst.r[0] = *(const uint32_t *)(gmem_ptr + g * stride_bytes + t4);
        dst.r[2] = *(const uint32_t *)(gmem_ptr + g * stride_bytes + 16 + t4);
    } else {
        dst.r[0] = 0;
        dst.r[2] = 0;
    }
    if (g + 8 < valid_rows) {
        dst.r[1] = *(const uint32_t *)(gmem_ptr + (g + 8) * stride_bytes + t4);
        dst.r[3] = *(const uint32_t *)(gmem_ptr + (g + 8) * stride_bytes + 16 + t4);
    } else {
        dst.r[1] = 0;
        dst.r[3] = 0;
    }
}

static __device__ __forceinline__ void imma_load_global_a_16x16(
        mma_a_k16_t &dst, const int8_t *gmem_ptr, int stride_bytes,
        int valid_rows, unsigned int lid) {
    const int g = lid >> 2;
    const int t4 = (lid & 3) * 4;
    dst.r[0] = (g < valid_rows) ? *(const uint32_t *)(gmem_ptr + g * stride_bytes + t4) : 0;
    dst.r[1] = (g + 8 < valid_rows) ? *(const uint32_t *)(gmem_ptr + (g + 8) * stride_bytes + t4) : 0;
}

static __host__ __device__ constexpr int imma_smem_stride(int csd16) {
    // Pad even 16B-chunk strides (128 -> 144, 160 -> 176) to odd chunk count so
    // ldmatrix.m8n8.x4 phases across 8 consecutive rows hit 8 distinct bank groups (0 conflicts).
    return (csd16 % 32 == 0) ? (csd16 + 16) : csd16;
}

static __device__ __forceinline__ void imma_16x16x32_init(
        int32_t acc[8], const mma_a_k32_t &a, const mma_b_k32_t &b, int32_t c0, int32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(acc[0]), "=r"(acc[1]), "=r"(acc[2]), "=r"(acc[3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.l[0]), "r"(b.l[1]),
          "r"(c0), "r"(c0), "r"(c1), "r"(c1));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(acc[4]), "=r"(acc[5]), "=r"(acc[6]), "=r"(acc[7])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]),
          "r"(c0), "r"(c0), "r"(c1), "r"(c1));
}

static __device__ __forceinline__ void imma_16x16x32_zero(
        int32_t acc[8], const mma_a_k32_t &a, const mma_b_k32_t &b) {
    imma_16x16x32_init(acc, a, b, 0, 0);
}

static __device__ __forceinline__ void imma_16x16x32(
        int32_t acc[8], const mma_a_k32_t &a, const mma_b_k32_t &b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.l[0]), "r"(b.l[1]));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(acc[4]), "+r"(acc[5]), "+r"(acc[6]), "+r"(acc[7])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]));
}

static __device__ __forceinline__ void imma_16x16x16(
        int32_t acc[8], const mma_a_k16_t &a, const mma_b_k16_t &b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(b.l));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(acc[4]), "+r"(acc[5]), "+r"(acc[6]), "+r"(acc[7])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(b.r));
}


__global__ void _device_unpackf(int8_t *__restrict__ dst, int8_t *__restrict__ src, int CSD, int num_vec);
__global__ void _device_packf(int8_t *__restrict__ dst, int8_t *__restrict__ src, int CSD, int num_vec);
template <int32_t CSD16>
__global__ void _device_unpack(int8_t *__restrict__ dst, int8_t *__restrict__ src, int CSD, int num_vec);
template <int32_t CSD16>
__global__ void _device_pack(int8_t *__restrict__ dst, int8_t *__restrict__ src, int CSD, int num_vec);

#endif
