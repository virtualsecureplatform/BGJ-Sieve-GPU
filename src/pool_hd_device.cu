#include "../include/operation_timing.h"
/// @file pool_hd_device.cu
/// @brief Implementation of device related pool operations

#include "../include/pool_hd_device.h"
#include "../include/mpi_sieve.h"
#include "../include/sieve_cache_budget.h"

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

using namespace nvcuda;

#include <algorithm>    // for sort, maybe...
#include <chrono>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <unordered_map>
#include <unordered_set>

double dot_avx2(double *src1, double *src2, long n);
void red(float *dst, float *src, float q, long n);
void copy(float *dst, float *src, long n);
int _cuda_device_mem_info(int device_ptr, size_t *free_nbytes,
                          size_t *total_nbytes);
int _cuda_device_malloc(int device_ptr, void **ptr, size_t nbytes);

static std::atomic<int> ck_allocator_started{0};

namespace {
struct pwc_hbm_shard_t {
    int8_t *base = NULL;
    int32_t slots = 0;
    std::vector<int32_t> free_slots;
    std::unordered_map<long, int32_t> chunks;
    std::unordered_set<long> dirty_chunks;
    cudaStream_t stream = NULL;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

struct pwc_hbm_cache_t {
    std::atomic<int> initialized{0};
    size_t slot_nbytes = 0;
    pwc_hbm_shard_t shard[MAX_NUM_DEVICE];
    std::atomic<uint64_t> stores{0}, loads{0}, overflows{0};

    void init(long csd) {
        if (initialized.load(std::memory_order_acquire)) return;
        const char *min_env = getenv("HD_HBM_PWC_MIN_CSD");
        const long min_csd = min_env ? atol(min_env)
            : (HD_H200X2_256G_CACHE_PROFILE ? 135 : 143);
        const char *gb_env = getenv("HD_HBM_PWC_GB");
        const double gib_per_gpu = gb_env ? atof(gb_env)
            : (HD_H200X2_256G_CACHE_PROFILE ? 48.0 : 0.0);
        if (csd < min_csd || gib_per_gpu <= 0.0) return;
        int expected = 0;
        if (!initialized.compare_exchange_strong(expected, -1,
                                                  std::memory_order_acq_rel)) {
            while (initialized.load(std::memory_order_acquire) == -1) usleep(1000);
            return;
        }
        slot_nbytes = Pool_hd_t::chunk_max_nvecs *
                      (size_t)POOL_HOST_VEC_SLOT_NBYTES +
                      (ONE_TIME_IO ? 4096ULL : 0ULL);
        int enabled = 0;
        for (int d = 0; d < hw::gpu_num; ++d) {
            size_t free_nbytes = 0, total_nbytes = 0;
            if (_cuda_device_mem_info(d, &free_nbytes, &total_nbytes)) continue;
            size_t requested = (size_t)(gib_per_gpu * (1ULL << 30));
            const char *reserve_env = getenv("HD_HBM_PWC_RESERVE_GB");
            const size_t reserve = reserve_env ?
                (size_t)(atof(reserve_env) * (1ULL << 30)) : (40ULL << 30);
            if (free_nbytes <= reserve) continue;
            if (requested > free_nbytes - reserve) requested = free_nbytes - reserve;
            int32_t slots = (int32_t)(requested / slot_nbytes);
            while (slots > 0 && _cuda_device_malloc(d,
                    (void **)&shard[d].base, (size_t)slots * slot_nbytes))
                slots /= 2;
            if (!shard[d].base || slots <= 0) continue;
            const char *require_capacity = getenv("HD_HBM_PWC_REQUIRE_CAPACITY");
            if (require_capacity && atoi(require_capacity) != 0 &&
                    (size_t)slots < (size_t)(gib_per_gpu * (1ULL << 30)) / slot_nbytes) {
                fprintf(stderr, "[PWC-HBM-CAPACITY] GPU %d: requested %.3f GiB, obtained %.3f GiB; aborting\n",
                        hw::gpu_id_list[d], gib_per_gpu,
                        slots * slot_nbytes / 1073741824.0);
                fflush(stderr);
                abort();
            }
            CHECK_CUDA_ERR(cudaStreamCreateWithFlags(&shard[d].stream, cudaStreamNonBlocking));
            shard[d].slots = slots;
            shard[d].free_slots.reserve(slots);
            shard[d].chunks.reserve(slots * 2);
            for (int32_t i = slots - 1; i >= 0; --i)
                shard[d].free_slots.push_back(i);
            ++enabled;
            printf("[PWC-HBM] GPU %d shard %.3f GiB, %d exact chunks\n",
                   hw::gpu_id_list[d], slots * slot_nbytes / 1073741824.0,
                   slots);
        }
        const char *require_capacity = getenv("HD_HBM_PWC_REQUIRE_CAPACITY");
        if (require_capacity && atoi(require_capacity) != 0 && enabled != hw::gpu_num) {
            fprintf(stderr, "[PWC-HBM-CAPACITY] only %d/%d GPU shards allocated; aborting\n",
                    enabled, hw::gpu_num);
            fflush(stderr);
            abort();
        }
        initialized.store(enabled ? 1 : 2, std::memory_order_release);
        fflush(stdout);
    }
};

static pwc_hbm_cache_t pwc_hbm_cache;
}

namespace {
constexpr int pool_device_buffer_cache_slots = 64;

struct pool_device_buffer_cache_entry_t {
    int device = -1;
    size_t buffer_nbytes = 0;
    size_t pack_nbytes = 0;
    int8_t *d_buffer = NULL;
    int8_t *pack_buffer = NULL;
    int8_t *h_buffer = NULL;
};

pool_device_buffer_cache_entry_t
    pool_device_buffer_cache[pool_device_buffer_cache_slots];

bool pool_device_buffer_cache_enabled() {
    static const bool enabled = []() {
        const char *env = getenv("HD_POOL_BUFFER_CACHE");
        return !env || atoi(env) != 0;
    }();
    return enabled;
}
}  // namespace

void _pool_hd_device_buffers_acquire(int cache_slot, size_t buffer_nbytes,
                                     size_t pack_nbytes, int8_t *&d_buffer,
                                     int8_t *&pack_buffer, int8_t *&h_buffer,
                                     bool &cached) {
    cached = pool_device_buffer_cache_enabled() && cache_slot >= 0 &&
             cache_slot < pool_device_buffer_cache_slots;
    if (!cached) {
        CHECK_CUDA_ERR(cudaMallocHost(&h_buffer, buffer_nbytes));
        CHECK_CUDA_ERR(cudaMalloc(&d_buffer, buffer_nbytes));
        CHECK_CUDA_ERR(cudaMalloc(&pack_buffer, pack_nbytes));
        return;
    }

    int device = -1;
    CHECK_CUDA_ERR(cudaGetDevice(&device));
    pool_device_buffer_cache_entry_t &entry =
        pool_device_buffer_cache[cache_slot];
    if (entry.d_buffer &&
        (entry.device != device || entry.buffer_nbytes != buffer_nbytes ||
         entry.pack_nbytes != pack_nbytes)) {
        CHECK_CUDA_ERR(cudaSetDevice(entry.device));
        CHECK_CUDA_ERR(cudaFree(entry.d_buffer));
        CHECK_CUDA_ERR(cudaFree(entry.pack_buffer));
        CHECK_CUDA_ERR(cudaFreeHost(entry.h_buffer));
        CHECK_CUDA_ERR(cudaSetDevice(device));
        entry = {};
    }
    if (!entry.d_buffer) {
        entry.device = device;
        entry.buffer_nbytes = buffer_nbytes;
        entry.pack_nbytes = pack_nbytes;
        CHECK_CUDA_ERR(cudaMallocHost(&entry.h_buffer, buffer_nbytes));
        CHECK_CUDA_ERR(cudaMalloc(&entry.d_buffer, buffer_nbytes));
        CHECK_CUDA_ERR(cudaMalloc(&entry.pack_buffer, pack_nbytes));
    }
    d_buffer = entry.d_buffer;
    pack_buffer = entry.pack_buffer;
    h_buffer = entry.h_buffer;
}

void _pool_hd_device_buffers_release(int8_t *d_buffer, int8_t *pack_buffer,
                                     int8_t *h_buffer, bool cached) {
    if (cached) return;
    CHECK_CUDA_ERR(cudaFree(d_buffer));
    CHECK_CUDA_ERR(cudaFree(pack_buffer));
    CHECK_CUDA_ERR(cudaFreeHost(h_buffer));
}

void _destroy_pool_hd_device_buffers() {
    int original_device = -1;
    cudaGetDevice(&original_device);
    for (int i = 0; i < pool_device_buffer_cache_slots; i++) {
        pool_device_buffer_cache_entry_t &entry =
            pool_device_buffer_cache[i];
        if (!entry.d_buffer) continue;
        CHECK_CUDA_ERR(cudaSetDevice(entry.device));
        CHECK_CUDA_ERR(cudaFree(entry.d_buffer));
        CHECK_CUDA_ERR(cudaFree(entry.pack_buffer));
        CHECK_CUDA_ERR(cudaFreeHost(entry.h_buffer));
        entry = {};
    }
    if (original_device >= 0) CHECK_CUDA_ERR(cudaSetDevice(original_device));
}

#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <sched.h>
#include <fcntl.h>

struct chunk_arena_t {
    chunk_arena_t() { pthread_spin_init(&cache_lock, PTHREAD_PROCESS_PRIVATE); }

    ~chunk_arena_t() {
        if (using_num) fprintf(stderr, "[Warning] %ld %s chunks not freed\n",
                               using_num, compact ? "bucket" : "regular");
        pthread_spin_destroy(&cache_lock);
        free(cached_chunks);
    }

    void start(long num_chunks, bool compact_vec_norm, const char *hugepage_name) {
        compact = compact_vec_norm;
        max_cached_chunks = num_chunks;
        cached_chunks = (chunk_t *)calloc(max_cached_chunks, sizeof(chunk_t));
        if (!cached_chunks) {
            fprintf(stderr, "[Error] chunk metadata allocation failed\n");
            abort();
        }

        const long fields_nbytes = compact ? 4 : (2 + 4 + 8);
        chunk_nbytes = Pool_hd_t::chunk_max_nvecs *
                       (Pool_hd_t::host_vec_nbytes + fields_nbytes) +
                       (ONE_TIME_IO ? 4096 : 0);
        const size_t arena_nbytes = (size_t)max_cached_chunks * chunk_nbytes;

        #if USE_HUGE_PAGE
        hp_size = ((arena_nbytes + 2097151L) / 2097152L) * 2097152L;
        char hp_path[128];
        snprintf(hp_path, sizeof(hp_path), "/dev/hugepages/%s", hugepage_name);
        hp_fd = open(hp_path, O_CREAT | O_RDWR, 0755);
        if (hp_fd < 0) {
            perror("open");
            exit(1);
        }
        space = (int8_t *)mmap(NULL, hp_size, PROT_READ | PROT_WRITE,
                               MAP_SHARED, hp_fd, 0);
        if (space == MAP_FAILED) {
            perror("mmap");
            close(hp_fd);
            exit(1);
        }
        CHECK_CUDA_ERR(cudaHostRegister(space, hp_size, cudaHostAllocPortable));
        #else
        const char *thp_env = getenv("HD_THP_ARENA");
        const bool use_thp = thp_env && atoi(thp_env) != 0;
        const size_t align_bytes = use_thp ? (2ULL << 20) : 4096ULL;
        const size_t alloc_nbytes = use_thp
            ? (((arena_nbytes + (2ULL << 20) - 1ULL) / (2ULL << 20)) * (2ULL << 20))
            : arena_nbytes;
        if (posix_memalign((void **)&space, align_bytes, alloc_nbytes)) {
            fprintf(stderr, "[Error] chunk arena allocation of %.2f GiB failed\n",
                    alloc_nbytes / 1073741824.0);
            abort();
        }
        double touch_s = 0.0;
        if (use_thp) {
            if (madvise(space, alloc_nbytes, MADV_HUGEPAGE) != 0) {
                perror("[Warning] madvise(MADV_HUGEPAGE) failed");
            }
            auto touch_t0 = std::chrono::steady_clock::now();
            const size_t step = (2ULL << 20);
            const size_t n_pages = alloc_nbytes / step;
            #pragma omp parallel for num_threads(32) schedule(static)
            for (size_t p = 0; p < n_pages; p++) {
                ((volatile char *)space)[p * step] = 0;
            }
            touch_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - touch_t0).count();
        }
        auto reg_t0 = std::chrono::steady_clock::now();
        CHECK_CUDA_ERR(cudaHostRegister(space, alloc_nbytes, cudaHostAllocPortable));
        double reg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - reg_t0).count();
        fprintf(stderr, "[arena] %s %.2f GiB %s touch=%.2fs reg=%.2fs\n",
                compact ? "bucket" : "regular", alloc_nbytes / 1073741824.0,
                use_thp ? "(THP 2MiB)" : "(4KiB)", touch_s, reg_s);
        #endif

        for (long i = 0; i < max_cached_chunks; i++) {
            int8_t *base = space + i * chunk_nbytes + (ONE_TIME_IO ? 12L : 0);
            if (compact) {
                cached_chunks[i].score = NULL;
                cached_chunks[i].norm = (int32_t *)base;
                cached_chunks[i].u = NULL;
                cached_chunks[i].vec = (int8_t *)(cached_chunks[i].norm +
                                                  Pool_hd_t::chunk_max_nvecs);
            } else {
                cached_chunks[i].score = (uint16_t *)base;
                cached_chunks[i].norm = (int32_t *)(cached_chunks[i].score +
                                                    Pool_hd_t::chunk_max_nvecs);
                cached_chunks[i].u = (uint64_t *)(cached_chunks[i].norm +
                                                  Pool_hd_t::chunk_max_nvecs);
                cached_chunks[i].vec = (int8_t *)(cached_chunks[i].u +
                                                  Pool_hd_t::chunk_max_nvecs);
            }
        }
        cached_num = max_cached_chunks;
    }

    // Extend the regular arena only between sieve dimensions, while no SWC
    // chunks exist.  The original arena remains in place, so PWC pointers are
    // stable; the free-slot stack merely gains descriptors backed by a second
    // pinned allocation.  Failure is lossless and leaves the old capacity.
    long grow(long num_chunks) {
        if (num_chunks <= max_cached_chunks) return max_cached_chunks;
        if (compact) return max_cached_chunks;

        const long add_chunks = num_chunks - max_cached_chunks;
        const size_t add_nbytes = (size_t)add_chunks * chunk_nbytes;
        int8_t *new_space = NULL;
        if (posix_memalign((void **)&new_space, 4096, add_nbytes)) return max_cached_chunks;
        cudaError_t status = cudaHostRegister(new_space, add_nbytes, cudaHostAllocPortable);
        if (status != cudaSuccess) {
            cudaGetLastError();
            free(new_space);
            return max_cached_chunks;
        }

        pthread_spin_lock(&cache_lock);
        chunk_t *new_cache = (chunk_t *)realloc(cached_chunks,
                                                 num_chunks * sizeof(chunk_t));
        if (!new_cache) {
            pthread_spin_unlock(&cache_lock);
            cudaHostUnregister(new_space);
            free(new_space);
            return max_cached_chunks;
        }

        cached_chunks = new_cache;
        for (long i = 0; i < add_chunks; i++) {
            int8_t *base = new_space + i * chunk_nbytes + (ONE_TIME_IO ? 12L : 0);
            chunk_t &chunk = cached_chunks[cached_num + i];
            chunk.score = (uint16_t *)base;
            chunk.norm = (int32_t *)(chunk.score + Pool_hd_t::chunk_max_nvecs);
            chunk.u = (uint64_t *)(chunk.norm + Pool_hd_t::chunk_max_nvecs);
            chunk.vec = (int8_t *)(chunk.u + Pool_hd_t::chunk_max_nvecs);
        }
        extra_spaces.push_back(new_space);
        extra_sizes.push_back(add_nbytes);
        cached_num += add_chunks;
        max_cached_chunks = num_chunks;
        pthread_spin_unlock(&cache_lock);
        return max_cached_chunks;
    }

    long capacity() const { return max_cached_chunks; }

    void destroy() {
        pthread_spin_lock(&cache_lock);
        if (space) {
            CHECK_CUDA_ERR(cudaHostUnregister(space));
            #if USE_HUGE_PAGE
            munmap(space, hp_size);
            close(hp_fd);
            #else
            free(space);
            #endif
            space = NULL;
        }
        for (size_t i = 0; i < extra_spaces.size(); ++i) {
            CHECK_CUDA_ERR(cudaHostUnregister(extra_spaces[i]));
            free(extra_spaces[i]);
        }
        extra_spaces.clear();
        extra_sizes.clear();
        cached_num = 0;
        if (using_num) {
            fprintf(stderr, "[Warning] %ld %s chunks not freed\n",
                    using_num, compact ? "bucket" : "regular");
            using_num = 0;
        }
        pthread_spin_unlock(&cache_lock);
    }

    void allocate(chunk_t *chunk) {
        const char *timeout_env = getenv("HD_CACHE_WAIT_TIMEOUT_S");
        const long timeout_s = timeout_env ? atol(timeout_env) : 0;
        const auto wait_start = std::chrono::steady_clock::now();
        for (;;) {
            pthread_spin_lock(&cache_lock);
            if (cached_num > 0) {
                using_num++;
                if (using_num > peak_using_num) peak_using_num = using_num;
                chunk_t *src = &cached_chunks[--cached_num];
                chunk->score = src->score;
                chunk->norm = src->norm;
                chunk->u = src->u;
                chunk->vec = src->vec;
                src->score = NULL;
                src->norm = NULL;
                src->u = NULL;
                src->vec = NULL;
                pthread_spin_unlock(&cache_lock);
                return;
            }
            if (timeout_s > 0 && std::chrono::steady_clock::now() - wait_start >
                    std::chrono::seconds(timeout_s)) {
                fprintf(stderr, "[arena-wait-timeout] kind=%s used=%ld capacity=%ld\n",
                        compact ? "bucket" : "regular", using_num, max_cached_chunks);
                fflush(stderr);
                pthread_spin_unlock(&cache_lock);
                abort();
            }
            pthread_spin_unlock(&cache_lock);
            usleep(1000);
        }
    }

    void usage(long *used, long *peak, long *capacity_out,
               long *bytes_per_chunk) {
        pthread_spin_lock(&cache_lock);
        *used = using_num;
        *peak = peak_using_num;
        *capacity_out = max_cached_chunks;
        *bytes_per_chunk = chunk_nbytes;
        pthread_spin_unlock(&cache_lock);
    }

    void release(chunk_t *src) {
        pthread_spin_lock(&cache_lock);
        using_num--;
        chunk_t *dst = &cached_chunks[cached_num++];
        dst->score = src->score;
        dst->norm = src->norm;
        dst->u = src->u;
        dst->vec = src->vec;
        src->score = NULL;
        src->norm = NULL;
        src->u = NULL;
        src->vec = NULL;
        pthread_spin_unlock(&cache_lock);
    }

    private:
    bool compact = false;
    int hp_fd = -1;
    size_t hp_size = 0;
    pthread_spinlock_t cache_lock;
    long max_cached_chunks = 0;
    long cached_num = 0;
    long using_num = 0;
    long peak_using_num = 0;
    long chunk_nbytes = 0;
    chunk_t *cached_chunks = NULL;
    int8_t *space = NULL;
    std::vector<int8_t *> extra_spaces;
    std::vector<size_t> extra_sizes;
};

struct chunk_allocator_t {
    static constexpr long bucket_chunks = BWC_DEFAULT_MAX_CACHED_CHUNKS + 64;

    void _ck_allocator_start() {
        struct bitmask *nodes = numa_get_mems_allowed();
        numa_set_interleave_mask(nodes);
        numa_bitmask_free(nodes);
        long regular_chunks = PWC_DEFAULT_MAX_CACHED_CHUNKS +
                              SWC_DEFAULT_MAX_CACHED_CHUNKS + 256;
#if HD_STAGED_HOST_ARENA
        const char *eager_env = getenv("HD_EAGER_HOST_ARENA");
        const bool eager = eager_env && atoi(eager_env) != 0;
        if (!eager) {
            const char *initial_env = getenv("HD_HOST_ARENA_INITIAL_GB");
            double initial_gib = initial_env ? atof(initial_env) : 64.0;
            if (initial_gib < 24.0) initial_gib = 24.0;
            const uint64_t chunk_nbytes = Pool_hd_t::chunk_max_nvecs *
                (uint64_t)POOL_HOST_VEC_SLOT_NBYTES + (ONE_TIME_IO ? 4096ULL : 0ULL);
            const long staged_chunks = (long)(initial_gib * (1ULL << 30) /
                                               chunk_nbytes);
            if (staged_chunks > 0 && staged_chunks < regular_chunks)
                regular_chunks = staged_chunks;
        }
#endif
        const long bucket_max = runtime_bwc_max_cached_chunks(
            BWC_DEFAULT_MAX_CACHED_CHUNKS, BWC_HOST_VEC_SLOT_NBYTES,
            ONE_TIME_IO != 0);
        regular.start(regular_chunks, false, "bgj-regular");
        bucket.start(bucket_max + 64, true, "bgj-bucket");
    }

    void destory() {
        if (!ck_allocator_started.load()) return;
        bucket.destroy();
        regular.destroy();
        cudaDeviceReset();
    }

    chunk_arena_t regular;
    chunk_arena_t bucket;
};

static chunk_allocator_t chunk_allocator;

int _cuda_device_mem_info(int device_ptr, size_t *free_nbytes,
                          size_t *total_nbytes);

static int _common_gpu_numa_node() {
    static int cached = -2;
    if (cached != -2) return cached;

    const char *override_node = getenv("HD_GPU_NUMA_NODE");
    if (override_node) {
        cached = atoi(override_node);
        return cached;
    }

    int common = -1;
    for (int device_ptr = 0; device_ptr < hw::gpu_num; device_ptr++) {
        char bus_id[32] = {};
        if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), hw::gpu_id_list[device_ptr]) !=
            cudaSuccess) {
            cached = -1;
            return cached;
        }
        char path[128];
        snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bus_id);
        FILE *fp = fopen(path, "r");
        int node = -1;
        if (!fp || fscanf(fp, "%d", &node) != 1) node = -1;
        if (fp) fclose(fp);
        if (node < 0 || (common >= 0 && common != node)) {
            cached = -1;
            return cached;
        }
        common = node;
    }
    cached = common;
    return cached;
}

int _gpu_numa_host_alloc(void **ptr, size_t alignment, size_t nbytes) {
    if (posix_memalign(ptr, alignment, nbytes)) return -1;

    const char *local_env = getenv("HD_GPU_NUMA_LOCAL");
    if (local_env && atoi(local_env) == 0) return 0;
    const int node = _common_gpu_numa_node();
    if (node < 0 || node >= (int)(8 * sizeof(unsigned long))) return 0;

    // Binding a large reducer buffer to the GPU node is useful only while it
    // leaves enough local memory for CUDA, I/O workers, and transient solution
    // queues.  The SVP-140 cache profile nearly fills both NUMA nodes; blindly
    // binding another ~8 GiB to node 0 can therefore invoke the kernel OOM
    // killer even while the other node still has free pages.
    const char *reserve_env = getenv("HD_GPU_NUMA_RESERVE_GB");
    const double reserve_gb = reserve_env ? atof(reserve_env) : 16.0;
    long long node_free = 0;
    if (numa_node_size64(node, &node_free) >= 0 && reserve_gb >= 0.0) {
        const uint64_t reserve = (uint64_t)(reserve_gb * (1ULL << 30));
        if ((uint64_t)node_free < nbytes + reserve) {
            static std::atomic<int> reported{0};
            if (!reported.fetch_or(1))
                fprintf(stderr,
                        "[Info] GPU-NUMA staging left interleaved: node %d has %.2f GiB free, "
                        "%.2f GiB allocation plus %.2f GiB reserve requested\n",
                        node, node_free / (double)(1ULL << 30),
                        nbytes / (double)(1ULL << 30), reserve_gb);
            return 0;
        }
    }

    unsigned long node_mask = 1UL << node;
    if (mbind(*ptr, nbytes, MPOL_BIND, &node_mask, node + 1, 0) != 0) {
        static std::atomic<int> warned{0};
        if (!warned.fetch_or(1))
            fprintf(stderr, "[Warning] NUMA binding of GPU staging memory to node %d failed: %s\n",
                    node, strerror(errno));
    }
    return 0;
}

void _start_ck_allocator() {
    if (!ck_allocator_started.fetch_or(1, std::memory_order_acq_rel)) {
        chunk_allocator._ck_allocator_start();
        report_host_memory("allocator_ready");
    }
}

void _destory_ck_allocator() {
    chunk_allocator.destory();
}

long _ensure_regular_chunk_capacity(long num_chunks) {
    if (!ck_allocator_started.load(std::memory_order_acquire)) _start_ck_allocator();
    return chunk_allocator.regular.grow(num_chunks);
}

long _regular_chunk_capacity() {
    if (!ck_allocator_started.load(std::memory_order_acquire)) _start_ck_allocator();
    return chunk_allocator.regular.capacity();
}

void report_cache_memory(const char *phase, Pool_hd_t *pool,
                         long swc_chunks, long swc_resident) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("HD_HBM_TELEMETRY");
        enabled = !env || atoi(env) != 0;
    }
    if (!enabled) return;

    long regular_used = 0, regular_peak = 0, regular_capacity = 0;
    long regular_chunk_bytes = 0;
    long bucket_used = 0, bucket_peak = 0, bucket_capacity = 0;
    long bucket_chunk_bytes = 0;
    if (ck_allocator_started.load(std::memory_order_acquire)) {
        chunk_allocator.regular.usage(&regular_used, &regular_peak,
                                      &regular_capacity,
                                      &regular_chunk_bytes);
        chunk_allocator.bucket.usage(&bucket_used, &bucket_peak,
                                     &bucket_capacity,
                                     &bucket_chunk_bytes);
    }

    const long pool_chunks = pool ? pool->pwc_manager->num_chunks() : -1;
    const long pool_resident = pool ? pool->pwc_manager->resident_chunks() : -1;
    const long pool_vectors = pool ? pool->pwc_manager->num_vec() : -1;
    printf("[cache] phase=%s csd=%ld pool_vectors=%ld pool_chunks=%ld "
           "pool_resident=%ld swc_chunks=%ld swc_resident=%ld "
           "regular_used=%ld regular_peak=%ld regular_capacity=%ld "
           "regular_used_gib=%.3f regular_free_gib=%.3f "
           "bucket_used=%ld bucket_peak=%ld bucket_capacity=%ld "
           "bucket_used_gib=%.3f\n",
           phase ? phase : "unknown", pool ? pool->CSD : -1,
           pool_vectors, pool_chunks, pool_resident, swc_chunks, swc_resident,
           regular_used, regular_peak, regular_capacity,
           regular_used * regular_chunk_bytes / 1073741824.0,
           (regular_capacity - regular_used) * regular_chunk_bytes / 1073741824.0,
           bucket_used, bucket_peak, bucket_capacity,
           bucket_used * bucket_chunk_bytes / 1073741824.0);

    for (int device_ptr = 0; device_ptr < hw::gpu_num; ++device_ptr) {
        size_t free_nbytes = 0, total_nbytes = 0;
        if (!_cuda_device_mem_info(device_ptr, &free_nbytes, &total_nbytes))
            printf("[hbm] phase=%s csd=%ld device=%d free_gib=%.3f "
                   "used_gib=%.3f total_gib=%.3f\n",
                   phase ? phase : "unknown", pool ? pool->CSD : -1,
                   device_ptr, free_nbytes / 1073741824.0,
                   (total_nbytes - free_nbytes) / 1073741824.0,
                   total_nbytes / 1073741824.0);
    }
    _pwc_hbm_report(phase, pool ? pool->CSD : -1);
    fflush(stdout);
}

int _pin_thread_to_gpu_numa(int device_ptr, int worker_index) {
    if (device_ptr < 0 || device_ptr >= hw::gpu_num) return -1;

    char bus_id[32];
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id),
                              hw::gpu_id_list[device_ptr]) != cudaSuccess)
        return -1;
    for (char *p = bus_id; *p; p++)
        if (*p >= 'A' && *p <= 'F') *p += 'a' - 'A';
    char node_path[128];
    snprintf(node_path, sizeof(node_path),
             "/sys/bus/pci/devices/%s/numa_node", bus_id);
    FILE *fp = fopen(node_path, "r");
    if (!fp) return -1;
    int node = -1;
    int scanned = fscanf(fp, "%d", &node);
    fclose(fp);
    if (scanned != 1 || node < 0 || node > numa_max_node()) return -1;

    struct bitmask *node_cpus = numa_allocate_cpumask();
    if (!node_cpus) return -1;
    if (numa_node_to_cpus(node, node_cpus)) {
        numa_free_cpumask(node_cpus);
        return -1;
    }

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) {
        numa_free_cpumask(node_cpus);
        return -1;
    }
    int cpu_count = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE && cpu < (int)node_cpus->size; cpu++)
        if (CPU_ISSET(cpu, &allowed) && numa_bitmask_isbitset(node_cpus, cpu))
            cpu_count++;
    if (!cpu_count) {
        numa_free_cpumask(node_cpus);
        return -1;
    }

    int selected = worker_index % cpu_count;
    int target_cpu = -1;
    for (int cpu = 0, seen = 0;
         cpu < CPU_SETSIZE && cpu < (int)node_cpus->size; cpu++) {
        if (!CPU_ISSET(cpu, &allowed) || !numa_bitmask_isbitset(node_cpus, cpu))
            continue;
        if (seen++ == selected) {
            target_cpu = cpu;
            break;
        }
    }
    numa_free_cpumask(node_cpus);
    if (target_cpu < 0) return -1;

    cpu_set_t target;
    CPU_ZERO(&target);
    CPU_SET(target_cpu, &target);
    return pthread_setaffinity_np(pthread_self(), sizeof(target), &target);
}

extern void _malloc_chunk(chunk_t *chunk) {
    chunk_allocator.regular.allocate(chunk);
}

extern void _free_chunk(chunk_t *chunk) {
    chunk_allocator.regular.release(chunk);
}

extern void _malloc_bucket_chunk(chunk_t *chunk) {
    chunk_allocator.bucket.allocate(chunk);
}

extern void _free_bucket_chunk(chunk_t *chunk) {
    chunk_allocator.bucket.release(chunk);
}

int _cuda_device_mem_info(int device_ptr, size_t *free_nbytes, size_t *total_nbytes) {
    if (device_ptr < 0 || device_ptr >= hw::gpu_num) return -1;
    if (cudaSetDevice(hw::gpu_id_list[device_ptr]) != cudaSuccess) return -1;
    return cudaMemGetInfo(free_nbytes, total_nbytes) == cudaSuccess ? 0 : -1;
}

int _cuda_device_malloc(int device_ptr, void **ptr, size_t nbytes) {
    if (device_ptr < 0 || device_ptr >= hw::gpu_num) return -1;
    if (cudaSetDevice(hw::gpu_id_list[device_ptr]) != cudaSuccess) return -1;
    cudaError_t status = cudaMalloc(ptr, nbytes);
    if (status != cudaSuccess) {
        cudaGetLastError();
        *ptr = NULL;
        return -1;
    }
    return 0;
}

int _cuda_device_free(int device_ptr, void *ptr) {
    if (!ptr || device_ptr < 0 || device_ptr >= hw::gpu_num) return -1;
    if (cudaSetDevice(hw::gpu_id_list[device_ptr]) != cudaSuccess) return -1;
    return cudaFree(ptr) == cudaSuccess ? 0 : -1;
}

bool _pwc_hbm_writeback_enabled() {
    const char *env = getenv("HD_HBM_PWC_WRITEBACK");
    return env && atoi(env) != 0;
}

bool _pwc_hbm_store(long chunk_id, const chunk_t *chunk, long csd, bool dirty) {
    pwc_hbm_cache.init(csd);
    if (pwc_hbm_cache.initialized.load(std::memory_order_acquire) != 1 ||
        !chunk || !chunk->score || hw::gpu_num <= 0)
        return false;
    const int d = (int)((uint64_t)chunk_id % (uint64_t)hw::gpu_num);
    pwc_hbm_shard_t &s = pwc_hbm_cache.shard[d];
    if (!s.base) return false;
    pthread_mutex_lock(&s.lock);
    auto it = s.chunks.find(chunk_id);
    const bool existed = it != s.chunks.end();
    int32_t slot = existed ? it->second : -1;
    if (!existed && !s.free_slots.empty()) {
        slot = s.free_slots.back();
        s.free_slots.pop_back();
        s.chunks.emplace(chunk_id, slot);
    }
    if (slot < 0) {
        pthread_mutex_unlock(&s.lock);
        pwc_hbm_cache.overflows.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const int8_t *src = (const int8_t *)chunk->score -
                        (ONE_TIME_IO ? 12 : 0);
    cudaSetDevice(hw::gpu_id_list[d]);
    cudaError_t status = cudaMemcpyAsync(s.base + (size_t)slot * pwc_hbm_cache.slot_nbytes,
                                    src, pwc_hbm_cache.slot_nbytes,
                                    cudaMemcpyHostToDevice, s.stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(s.stream);
    if (status != cudaSuccess && !existed) {
        s.chunks.erase(chunk_id);
        s.free_slots.push_back(slot);
    }
    if (status != cudaSuccess && existed && s.dirty_chunks.count(chunk_id)) {
        fprintf(stderr, "[Error] CUDA copy failed for authoritative HBM chunk %ld: %s\n",
                chunk_id, cudaGetErrorString(status));
        abort();
    }
    if (status == cudaSuccess && dirty) s.dirty_chunks.insert(chunk_id);
    pthread_mutex_unlock(&s.lock);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    pwc_hbm_cache.stores.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void _pwc_hbm_prepare(long csd) {
    pwc_hbm_cache.init(csd);
    _pwc_hbm_report("prepared", csd);
}

// Experimental fast path: an uninitialized/clean HBM tier owns no dirty
// authoritative data to drain before a context change. Regular host chunks
// retain the existing lazy-sync/store() policy. Call with workers quiescent.
// Leave durable checkpoints and destructor flushing unchanged.
bool _pwc_hbm_context_flush_required() {
    if (!_pwc_hbm_writeback_enabled()) return false;
    const char *skip = getenv("HD_SKIP_EMPTY_HBM_FLUSH");
    if (!skip || atoi(skip) == 0) return true;
    if (pwc_hbm_cache.initialized.load(std::memory_order_acquire) != 1) return false;
    for (int d=0; d<hw::gpu_num; ++d) {
        pwc_hbm_shard_t &s = pwc_hbm_cache.shard[d];
        pthread_mutex_lock(&s.lock);
        const bool dirty = !s.dirty_chunks.empty();
        pthread_mutex_unlock(&s.lock);
        if (dirty) return true;
    }
    return false;
}

// Call only with pool workers quiescent and after explicit dirty write-back.
void _pwc_hbm_reset() {
    if (pwc_hbm_cache.initialized.load(std::memory_order_acquire) != 1) return;
    for (int d = 0; d < hw::gpu_num; ++d) {
        pwc_hbm_shard_t &s = pwc_hbm_cache.shard[d];
        pthread_mutex_lock(&s.lock);
        if (!s.dirty_chunks.empty()) {
            fprintf(stderr, "[Error] refusing to discard %zu dirty HBM chunks on GPU %d\n",
                    s.dirty_chunks.size(), d);
            abort();
        }
        s.chunks.clear();
        s.free_slots.clear();
        for (int32_t i = s.slots - 1; i >= 0; --i)
            s.free_slots.push_back(i);
        pthread_mutex_unlock(&s.lock);
    }
}

void _pwc_hbm_forget(long chunk_id) {
    if (pwc_hbm_cache.initialized.load(std::memory_order_acquire) != 1 || hw::gpu_num <= 0)
        return;
    pwc_hbm_shard_t &s = pwc_hbm_cache.shard[(uint64_t)chunk_id % hw::gpu_num];
    pthread_mutex_lock(&s.lock);
    auto it = s.chunks.find(chunk_id);
    if (it != s.chunks.end()) {
        s.free_slots.push_back(it->second);
        s.chunks.erase(it);
    }
    s.dirty_chunks.erase(chunk_id);
    pthread_mutex_unlock(&s.lock);
}

bool _pwc_hbm_load(long chunk_id, chunk_t *chunk, long csd) {
    pwc_hbm_cache.init(csd);
    if (pwc_hbm_cache.initialized.load(std::memory_order_acquire) != 1 ||
        !chunk || !chunk->score || hw::gpu_num <= 0)
        return false;
    const int d = (int)((uint64_t)chunk_id % (uint64_t)hw::gpu_num);
    pwc_hbm_shard_t &s = pwc_hbm_cache.shard[d];
    if (!s.base) return false;
    pthread_mutex_lock(&s.lock);
    auto it = s.chunks.find(chunk_id);
    if (it == s.chunks.end()) {
        pthread_mutex_unlock(&s.lock);
        return false;
    }
    const int32_t slot = it->second;
    int8_t *dst = (int8_t *)chunk->score - (ONE_TIME_IO ? 12 : 0);
    cudaSetDevice(hw::gpu_id_list[d]);
    cudaError_t status = cudaMemcpyAsync(dst,
                                    s.base + (size_t)slot * pwc_hbm_cache.slot_nbytes,
                                    pwc_hbm_cache.slot_nbytes,
                                    cudaMemcpyDeviceToHost, s.stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(s.stream);
    if (status == cudaSuccess) {
        s.chunks.erase(it);
        s.free_slots.push_back(slot);
        s.dirty_chunks.erase(chunk_id);
    }
    pthread_mutex_unlock(&s.lock);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    pwc_hbm_cache.loads.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void _pwc_hbm_report(const char *phase, long csd) {
    if (pwc_hbm_cache.initialized.load(std::memory_order_acquire) != 1) return;
    uint64_t used = 0, capacity = 0, dirty = 0;
    for (int d = 0; d < hw::gpu_num; ++d) {
        pwc_hbm_shard_t &s = pwc_hbm_cache.shard[d];
        pthread_mutex_lock(&s.lock);
        used += s.chunks.size();
        dirty += s.dirty_chunks.size();
        capacity += s.slots;
        pthread_mutex_unlock(&s.lock);
    }
    printf("[PWC-HBM] phase=%s csd=%ld used_chunks=%lu capacity_chunks=%lu "
           "used_gib=%.3f stores=%lu loads=%lu overflows=%lu dirty_chunks=%lu\n",
           phase ? phase : "unknown", csd, used, capacity,
           used * pwc_hbm_cache.slot_nbytes / 1073741824.0,
           pwc_hbm_cache.stores.load(), pwc_hbm_cache.loads.load(),
           pwc_hbm_cache.overflows.load(), dirty);
    fflush(stdout);
}

static thread_local cudaStream_t hbm_copy_streams[MAX_NUM_DEVICE] = {};

static cudaStream_t _cuda_hbm_copy_stream(int device_ptr) {
    cudaStream_t &stream = hbm_copy_streams[device_ptr];
    if (!stream && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
        return NULL;
    return stream;
}

int _cuda_device_h2d_pair_enqueue(int device_ptr,
                                  void *dst0, const void *src0, size_t nbytes0,
                                  void *dst1, const void *src1, size_t nbytes1) {
    if (device_ptr < 0 || device_ptr >= hw::gpu_num) return -1;
    if (cudaSetDevice(hw::gpu_id_list[device_ptr]) != cudaSuccess) return -1;

    // Finalizer workers persist across dimensions, so each worker/device pair
    // can retain a copy stream. Non-blocking streams do not impose legacy
    // default-stream barriers on the reducer streams, allowing an already
    // finalized bucket to reduce while the next bucket is staged.
    cudaStream_t stream = _cuda_hbm_copy_stream(device_ptr);
    if (!stream) return -1;
    if (cudaMemcpyAsync(dst0, src0, nbytes0, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(dst1, src1, nbytes1, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return -1;
    return 0;
}

int _cuda_device_h2d_wait(int device_ptr) {
    if (device_ptr < 0 || device_ptr >= hw::gpu_num) return -1;
    if (cudaSetDevice(hw::gpu_id_list[device_ptr]) != cudaSuccess) return -1;
    cudaStream_t stream = _cuda_hbm_copy_stream(device_ptr);
    if (!stream) return -1;
    return cudaStreamSynchronize(stream) == cudaSuccess ? 0 : -1;
}

extern int _prepare_device_prop(int &num_devices, cudaDeviceProp device_props[]) {
    num_devices = hw::gpu_num;
    if (num_devices == 0) {
        return -1;
    } else {
        for (int i = 0; i < num_devices; i++) {
            CHECK_CUDA_ERR(cudaGetDeviceProperties(&device_props[i], hw::gpu_id_list[i]));
        }
    }
    return 0;
}

#define WRITE_BACK_TO_CHUNK(_chunk)                                                                 \
    do {                                                                                            \
        _chunk->size = 0;                                                                           \
        int _n = task_vecs - num_used > chunk_max_nvecs ? chunk_max_nvecs : task_vecs - num_used;   \
        if (_n > 0) {                                                                               \
            memcpy(_chunk->score, &h_buffer_score[num_used], _n * sizeof(uint16_t));                \
            memcpy(_chunk->norm, &h_buffer_norm[num_used], _n * sizeof(int32_t));                   \
            memcpy(_chunk->u, &h_buffer_u[num_used], _n * sizeof(uint64_t));                        \
        } else _n = 0;                                                                              \
        if (_n < chunk_max_nvecs) {                                                                 \
            memset(&_chunk->score[_n], 0, (chunk_max_nvecs - _n) * sizeof(uint16_t));               \
            memset(&_chunk->norm[_n], 0, (chunk_max_nvecs - _n) * sizeof(int32_t));                 \
        }                                                                                           \
        for (int j = 0; j < _n; j++) if (_chunk->score[j]) _chunk->size++;                          \
        ut_checker.task_commit(_chunk);                                                             \
        num_used += _n;                                                                             \
    } while (0)


template <>
void check_traits::_prep_device_local_data(int CSD16, int ESD8, local_data_t *&local_data, Pool_hd_t *p) {
    local_data_t *host_local_data = (local_data_t *) calloc(1, sizeof(local_data_t));
    host_local_data->CSD = p->CSD;
    host_local_data->ESD = p->ESD;
    host_local_data->dhalf = p->_dhalf;
    host_local_data->dshift = p->_dshift;

    const int CSD = p->CSD;
    const int ESD = p->ESD;

    for (int i = ESD; i < ESD8; i++) host_local_data->igh[i]    = 0x1p20f;
    for (int i = 0; i < ESD; i++) host_local_data->igh[i]       = p->_boost_data->igh[i];
    for (int i = 0; i < ESD; i++) host_local_data->inorm[i]     = p->_boost_data->inorm[i];
    for (int i = 0; i < CSD; i++) host_local_data->uid_coeff[i] = p->uid_table->coeff(i);
    
    int8_t *ip = host_local_data->b_dual;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = row; col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 16; j++) *ip++ = (i < CSD && j < CSD) ? p->_b_dual[i * vec_nbytes + j] : 0;
            }
        }
    }

    float *fp = host_local_data->b_full;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = 0; col < ESD8; col += 8) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i < CSD && j < ESD) ? p->_boost_data->evec[(ESD + i) * ESD + j] : 0.0f;
                }
            }
        }
        for (int col = 0; col < row + 16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i < CSD && j < CSD) ? p->_b_local[i][j] : 0.0f;
                }
            }

            for (int i = row; i < row + 16; i++) {
                for (int j = col + 8; j < col + 16; j++) {
                    *fp++ = (i < CSD && j < CSD) ? p->_b_local[i][j] : 0.0f;
                }
            }
        }
    }

    float *ep = host_local_data->b_ext_head;
    for (int i = ESD8 - 1; i >= 0; i--) {
        for (int j = 0; j < ((i + 2) & ~1); j++) {
            *ep++ = (i < ESD && j < ESD) ? p->_boost_data->evec[i * ESD + j] : 0.0f;
        }
    }
    
    CHECK_CUDA_ERR(cudaMalloc(&local_data, sizeof(local_data_t)));
    CHECK_CUDA_ERR(cudaMemcpy(local_data, host_local_data, sizeof(local_data_t), cudaMemcpyHostToDevice));
    free(host_local_data);
}

template <>
void extend_left_traits::_prep_device_local_data(int CSD16, int ESD8, local_data_t *&local_data, Pool_hd_t *p) {
    int32_t _dhalf_old = p->_dhalf;
    int32_t _dshift_old = p->_dshift;
    int8_t *_b_dual_old = p->_b_dual;
    p->_b_dual = NULL;

    p->index_l--;
    p->CSD++;
    p->_update_b_local();
    p->uid_table->reset_hash_function(p->CSD);

    if (p->ESD > p->index_l) p->ESD--;
    if (p->ESD) p->_update_boost_data();
    
    
    local_data_t *host_local_data = (local_data_t *) calloc(1, sizeof(local_data_t));
    host_local_data->CSD = p->CSD;
    host_local_data->ESD = p->ESD;
    host_local_data->dhalf = _dhalf_old;
    host_local_data->dshift = _dshift_old;

    const int CSD = p->CSD;
    const int ESD = p->ESD;

    for (int i = ESD; i < ESD8; i++) host_local_data->igh[i]        = 0x1p20f;
    for (int i = 0; i < ESD; i++) host_local_data->igh[i]           = p->_boost_data->igh[i];
    for (int i = 0; i < ESD; i++) host_local_data->inorm[i]         = p->_boost_data->inorm[i];
    for (int i = 0; i < CSD - 1; i++) host_local_data->uid_coeff[i] = p->uid_table->coeff(i + 1);
    host_local_data->uid_coeff[CSD16 - 1]                           = p->uid_table->coeff(0);

    int8_t *ip = host_local_data->b_dual;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = row; col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 16; j++) *ip++ = (i < CSD - 1 && j < CSD - 1) ? _b_dual_old[i * vec_nbytes + j] : 0;
            }
        }
    }

    float *fp = host_local_data->b_full;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = 0; col < ESD8; col += 8) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i + 1 < CSD && j < ESD) ? p->_boost_data->evec[(ESD + i + 1) * ESD + j] : 0.0f;
                }
            }
        }
        for (int col = 0; col <= row + 16 && col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i + 1 < CSD && j < CSD) ? p->_b_local[i + 1][j] : 0.0f;
                }
            }

            for (int i = row; i < row + 16; i++) {
                for (int j = col + 8; j < col + 16; j++) {
                    *fp++ = (i + 1 < CSD && j < CSD) ? p->_b_local[i + 1][j] : 0.0f;
                }
            }
        }
    }
    host_local_data->b_full[ESD8 * CSD16 + (CSD16 / 2 + 8) * CSD16 + 16 * (CSD16 - 16) + ESD8] = p->_b_local[0][0];
    for (int i = 0; i < ESD8; i++) host_local_data->b_full[ESD8 * CSD16 + (CSD16 / 2 + 8) * CSD16  + 16 * (CSD16 - 16) + i] = 
                                                                    (i < ESD) ? p->_boost_data->evec[ESD * ESD + i] : 0.0f;

    float *ep = host_local_data->b_ext_head;
    for (int i = ESD8 - 1; i >= 0; i--) {
        for (int j = 0; j < ((i + 2) & ~1); j++) {
            *ep++ = (i < ESD && j < ESD) ? p->_boost_data->evec[i * ESD + j] : 0.0f;
        }
    }

    CHECK_CUDA_ERR(cudaMalloc(&local_data, sizeof(local_data_t)));
    CHECK_CUDA_ERR(cudaMemcpy(local_data, host_local_data, sizeof(local_data_t), cudaMemcpyHostToDevice));
    free(host_local_data);
    FREE_VEC((void *)_b_dual_old);
}

template <>
void shrink_left_traits::_prep_device_local_data(int CSD16, int ESD8, local_data_t *&local_data, Pool_hd_t *p) {
    int32_t _dhalf_old = p->_dhalf;
    int32_t _dshift_old = p->_dshift;
    int8_t *_b_dual_old = p->_b_dual;
    p->_b_dual = NULL;

    p->index_l++;
    p->CSD--;
    p->_update_b_local();
    p->uid_table->reset_hash_function(p->CSD);

    if (p->ESD) p->_update_boost_data();

    local_data_t *host_local_data = (local_data_t *) calloc(1, sizeof(local_data_t));
    host_local_data->CSD = p->CSD;
    host_local_data->ESD = p->ESD;
    host_local_data->dhalf = _dhalf_old;
    host_local_data->dshift = _dshift_old;

    const int CSD = p->CSD;
    const int ESD = p->ESD;

    for (int i = ESD; i < ESD8; i++) host_local_data->igh[i]        = 0x1p20f;
    for (int i = 0; i < ESD; i++) host_local_data->igh[i]           = p->_boost_data->igh[i];
    for (int i = 0; i < ESD; i++) host_local_data->inorm[i]         = p->_boost_data->inorm[i];
    for (int i = 1; i < CSD + 1; i++) host_local_data->uid_coeff[i] = p->uid_table->coeff(i - 1);
    host_local_data->uid_coeff[0]                                   = 0ULL;

    int8_t *ip = host_local_data->b_dual;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = row; col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 16; j++) *ip++ = (i < CSD + 1 && j < CSD + 1) ? _b_dual_old[i * vec_nbytes + j] : 0;
            }
        }
    }

    float *fp = host_local_data->b_full;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = 0; col < ESD8; col += 8) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i && i < CSD + 1 && j < ESD) ? p->_boost_data->evec[(ESD + i - 1) * ESD + j] : 0.0f;
                }
            }
        }
        for (int col = 0; col < row + 16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i && i < CSD + 1 && j < CSD) ? p->_b_local[i - 1][j] : 0.0f;
                }
            }

            for (int i = row; i < row + 16; i++) {
                for (int j = col + 8; j < col + 16; j++) {
                    *fp++ = (i && i < CSD + 1 && j < CSD) ? p->_b_local[i - 1][j] : 0.0f;
                }
            }
        }
    }

    float *ep = host_local_data->b_ext_head;
    for (int i = ESD8 - 1; i >= 0; i--) {
        for (int j = 0; j < ((i + 2) & ~1); j++) {
            *ep++ = (i < ESD && j < ESD) ? p->_boost_data->evec[i * ESD + j] : 0.0f;
        }
    }

    CHECK_CUDA_ERR(cudaMalloc(&local_data, sizeof(local_data_t)));
    CHECK_CUDA_ERR(cudaMemcpy(local_data, host_local_data, sizeof(local_data_t), cudaMemcpyHostToDevice));
    free(host_local_data);
    FREE_VEC((void *)_b_dual_old);
}

template <>
void min_lift_traits::_prep_device_local_data(int CSD16, int ESD8, local_data_t *&local_data, Pool_hd_t *p) {
    int force_one = ((int *)local_data)[0];
    free(local_data);
    local_data_t *host_local_data = (local_data_t *) calloc(1, sizeof(local_data_t) + ESD8 * (1024 + 4 + 4));
    host_local_data->CSD = p->CSD;
    host_local_data->ESD = p->ESD;
    host_local_data->dhalf = p->_dhalf;
    host_local_data->dshift = p->_dshift;

    const int CSD = p->CSD;
    const int ESD = p->ESD;

    for (int i = ESD; i < ESD8; i++) host_local_data->igh[i]    = 0x1p20f;
    for (int i = 0; i < ESD; i++) host_local_data->igh[i]       = p->_boost_data->igh[i];
    for (int i = 0; i < ESD; i++) host_local_data->inorm[i]     = p->_boost_data->inorm[i];
    for (int i = 0; i < CSD; i++) host_local_data->uid_coeff[i] = p->uid_table->coeff(i);
    host_local_data->uid_coeff[0] = force_one;
    
    int8_t *ip = host_local_data->b_dual;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = row; col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 16; j++) *ip++ = (i < CSD && j < CSD) ? p->_b_dual[i * vec_nbytes + j] : 0;
            }
        }
    }

    float *fp = host_local_data->b_full;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = 0; col < ESD8; col += 8) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i < CSD && j < ESD) ? p->_boost_data->evec[(ESD + i) * ESD + j] : 0.0f;
                }
            }
        }
        for (int col = 0; col < row + 16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i < CSD && j < CSD) ? p->_b_local[i][j] : 0.0f;
                }
            }

            for (int i = row; i < row + 16; i++) {
                for (int j = col + 8; j < col + 16; j++) {
                    *fp++ = (i < CSD && j < CSD) ? p->_b_local[i][j] : 0.0f;
                }
            }
        }
    }

    float *ep = host_local_data->b_ext_head;
    for (int i = ESD8 - 1; i >= 0; i--) {
        for (int j = 0; j < ((i + 2) & ~1); j++) {
            *ep++ = (i < ESD && j < ESD) ? p->_boost_data->evec[i * ESD + j] : 0.0f;
        }
    }

    float *tail = (float *)(host_local_data + 1);
    for (int i = 0; i < ESD8; i++) {
        tail[i] = i < ESD ? p->_boost_data->evec[i * ESD + i] * p->_boost_data->evec[i * ESD + i] * 0x1p20f : 0.0f;
    }
    
    CHECK_CUDA_ERR(cudaMalloc(&local_data, sizeof(local_data_t) + ESD8 * (1024 + 4 + 4)));
    CHECK_CUDA_ERR(cudaMemcpy(local_data, host_local_data, sizeof(local_data_t) + ESD8 * (1024 + 4 + 4), cudaMemcpyHostToDevice));
    free(host_local_data);
}

template <>
void insert_traits::_prep_device_local_data(int CSD16, int ESD8, local_data_t *&local_data, Pool_hd_t *p) {
    int *coeff = (int *)local_data;
    const int insert_pos = ((int *)local_data)[256];
    const int remove_pos = ((int *)local_data)[257];
    const int old_ESD = ((int *)local_data)[258];
    const int auto_lll = ((int *)local_data)[259];
    
    struct timeval lll_start, lll_stop;
    gettimeofday(&lll_start, NULL);
    VEC_QP v_QP = NEW_VEC_QP(p->basis->NumCols());
    MAT_QP b_QP = p->basis->get_b();
    MAT_QP b_trans_QP = min_lift_traits::b_trans_QP(p);

    int CSD = p->CSD;
    int ESD = p->ESD;
    int bias = p->index_l - p->ESD;

    for (int i = 0; i < ESD + CSD; i++) 
        copy(b_QP.hi[bias + i], b_QP.lo[bias + i], b_trans_QP.hi[i], b_trans_QP.lo[i], p->basis->NumCols());

    FREE_MAT_QP(b_trans_QP);

    for (int j = 0; j < ESD; j++) {
        red(v_QP.hi, v_QP.lo, b_QP.hi[bias + j], b_QP.lo[bias + j], NTL::quad_float(-coeff[j]), p->basis->NumCols());
    }
    for (int j = 0; j < CSD; j++) {
        red(v_QP.hi, v_QP.lo, b_QP.hi[p->index_l + j], b_QP.lo[p->index_l + j], NTL::quad_float(-coeff[ESD8 + j]), p->basis->NumCols());
    }
    for (long j = bias - 1; j >= 0; j--) {
        int32_t c = round(dot_avx2(v_QP.hi, p->basis->get_b_star().hi[j], p->basis->NumCols()) / p->basis->get_B().hi[j]);
        red(v_QP.hi, v_QP.lo, b_QP.hi[j], b_QP.lo[j], NTL::quad_float(c), p->basis->NumCols());
    }

    for (long i = remove_pos; i > insert_pos; i--) {
        copy(b_QP.hi[i], b_QP.lo[i], b_QP.hi[i-1], b_QP.lo[i-1], p->basis->NumCols());
    }
    copy(b_QP.hi[insert_pos], b_QP.lo[insert_pos], v_QP.hi, v_QP.lo, p->basis->NumCols());
    FREE_VEC_QP(v_QP);

    p->basis->compute_gso_QP();

    float **b_trans = (float **) NEW_MAT(CSD, vec_nbytes, sizeof(float));
    for (int j = 0; j < CSD - 1; j++) {
        float x = sqrt(p->basis->get_B().hi[j + p->index_l + 1]);
        for (int i = 0; i < CSD; i++) {
            if (i < remove_pos - p->index_l)
                b_trans[i][j] = p->basis->get_miu().hi[i + p->index_l + 1][j + p->index_l + 1] * x;
            if (i > remove_pos - p->index_l)
                b_trans[i][j] = p->basis->get_miu().hi[i + p->index_l + 0][j + p->index_l + 1] * x;
        }
        for (int i = 0; i < CSD; i++) {
            if (i == remove_pos - p->index_l) continue;
            b_trans[remove_pos - p->index_l][j] -= b_trans[i][j] * coeff[ESD8 + i];
        }
    }
    free(local_data);
    p->basis->size_reduce();
    if (auto_lll) {
        Lattice_QP *L_tmp = p->basis->b_loc_QP(p->index_l + 1, p->index_r);
        L_tmp->LLL_QP();
        int deep_ind_l = L_tmp->NumRows() >= 90 ? (L_tmp->NumRows() - 90) : 0;
        int deep_ind_r = L_tmp->NumRows();
        L_tmp->LLL_DEEP_QP(0.97, deep_ind_l, deep_ind_r);
        L_tmp->LLL_QP();
        Lattice_QP *L_tmp_dual = L_tmp->dual_QP();
        p->basis->trans_to(p->index_l + 1, p->index_r, L_tmp);
        p->basis->compute_gso_QP();
        p->basis->size_reduce();
        delete L_tmp;

        Lattice_QP *L_normal = p->basis->b_loc_QP(p->index_l + 1, p->index_r);

        double max_fperr = 0.0;
        for (int i = 0; i < CSD; i++) {
            double c[vec_nbytes] = {};
            double v[vec_nbytes] = {};
            for (int j = 0; j < CSD - 1; j++) {
                for (int l = 0; l < CSD - 1; l++) c[j] += L_tmp_dual->get_b().hi[j][l] * b_trans[i][l];
                max_fperr = fmax(max_fperr, fabs(c[j] - round(c[j])));
                c[j] = round(c[j]);
                for (int l = 0; l < CSD - 1; l++) v[l] += c[j] * L_normal->get_b().hi[j][l];
            }
            for (int l = 0; l < CSD - 1; l++) b_trans[i][l] = v[l];
        }

        delete L_normal;
        delete L_tmp_dual;
    }
    gettimeofday(&lll_stop, NULL);
    #if ENABLE_PROFILING
    p->logger->ev_init_time.tv_sec += lll_stop.tv_sec - lll_start.tv_sec;
    p->logger->ev_init_time.tv_usec += lll_stop.tv_usec - lll_start.tv_usec;
    double lll_time = lll_stop.tv_sec - lll_start.tv_sec + 1e-6 * (lll_stop.tv_usec - lll_start.tv_usec);
    p->logger->info("insert: lll time = %.3fs", lll_time);
    #endif

    int8_t *_b_dual_old = p->_b_dual;
    int32_t _dhalf_old = p->_dhalf;
    int32_t _dshift_old = p->_dshift;
    p->_b_dual = NULL;

    p->index_l++;
    p->CSD--;
    p->_update_b_local();
    p->set_boost_depth(old_ESD);
    p->uid_table->reset_hash_function(p->CSD);

    for (int i = 0; i < CSD; i++) {
        for (int j = 0; j < CSD; j++) b_trans[i][j] *= p->_ratio;
    }

    float max_fperr = 0.0f;
    uint64_t u_trans[vec_nbytes] = {};
    float **e_trans = (float **) NEW_MAT(CSD, p->ESD, sizeof(float));
    for (int i = 0; i < CSD; i++) {
        __attribute__ ((aligned (64))) float tmp[256];
        copy(tmp, b_trans[i], vec_nbytes);
        for (int j = CSD - 2; j >= 0; j--) {
            float c = roundf(tmp[j] / p->_b_local[j][j]);
            max_fperr = fmaxf(fabsf(c - tmp[j] / p->_b_local[j][j]), max_fperr);
            red(tmp, p->_b_local[j], c, vec_nbytes);
            u_trans[i] += p->uid_table->coeff(j) * (int)c;
            for (int l = 0; l < p->ESD; l++) e_trans[i][l] += p->_boost_data->evec[(p->ESD + j) * p->ESD + l] * c;
        }
    }
    if (max_fperr > 0.1) {
        fprintf(stderr, "[Error] insert_traits::_prep_device_local_data: "
                        "large floating point error(%.2f)\n", max_fperr);
        if (mpi_sieve_active()) abort();
    } else if (max_fperr > 0.01) {
        fprintf(stderr, "[Warning] insert_traits::_prep_device_local_data: "
                        "floating point error(%.2f) warning\n", max_fperr);
    }


    local_data_t *host_local_data = (local_data_t *) calloc(1, sizeof(local_data_t));
    host_local_data->CSD = p->CSD;
    host_local_data->ESD = p->ESD;
    host_local_data->dhalf = _dhalf_old;
    host_local_data->dshift = _dshift_old;

    CSD = p->CSD;
    ESD = p->ESD;

    for (int i = ESD; i < ESD8; i++) host_local_data->igh[i]        = 0x1p20f;
    for (int i = 0; i < ESD; i++) host_local_data->igh[i]           = p->_boost_data->igh[i];
    for (int i = 0; i < ESD; i++) host_local_data->inorm[i]         = p->_boost_data->inorm[i];
    for (int i = 0; i < CSD + 1; i++) host_local_data->uid_coeff[i] = u_trans[i];
    
    int8_t *ip = host_local_data->b_dual;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = row; col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 16; j++) *ip++ = (i < CSD + 1 && j < CSD + 1) ? _b_dual_old[i * vec_nbytes + j] : 0;
            }
        }
    }

    float *fp = host_local_data->b_full;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = 0; col < ESD8; col += 8) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i < CSD + 1 && j < ESD) ? e_trans[i][j] : 0.0f;
                }
            }
        }
        for (int col = 0; col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 8; j++) {
                    *fp++ = (i < CSD + 1 && j < CSD) ? b_trans[i][j] : 0.0f;
                }
            }

            for (int i = row; i < row + 16; i++) {
                for (int j = col + 8; j < col + 16; j++) {
                    *fp++ = (i < CSD + 1 && j < CSD) ? b_trans[i][j] : 0.0f;
                }
            }
        }
    }

    FREE_MAT(b_trans);
    FREE_MAT(e_trans);
    FREE_VEC((void *)_b_dual_old);

    float *ep = host_local_data->b_ext_head;
    for (int i = ESD8 - 1; i >= 0; i--) {
        for (int j = 0; j < ((i + 2) & ~1); j++) {
            *ep++ = (i < ESD && j < ESD) ? p->_boost_data->evec[i * ESD + j] : 0.0f;
        }
    }
    
    CHECK_CUDA_ERR(cudaMalloc(&local_data, sizeof(local_data_t)));
    CHECK_CUDA_ERR(cudaMemcpy(local_data, host_local_data, sizeof(local_data_t), cudaMemcpyHostToDevice));
    free(host_local_data);
}

template <>
void dim_lose_traits::_prep_device_local_data(int CSD16, int ESD8, local_data_t *&local_data, Pool_hd_t *p) {
    local_data_t *host_local_data = (local_data_t *) calloc(1, sizeof(local_data_t));
    host_local_data->CSD = p->CSD;
    host_local_data->ESD = p->ESD;
    host_local_data->dhalf = p->_dhalf;
    host_local_data->dshift = p->_dshift;

    const int CSD = p->CSD;

    int8_t *ip = host_local_data->b_dual;
    for (int row = CSD16 - 16; row >= 0; row -= 16) {
        for (int col = row; col < CSD16; col += 16) {
            for (int i = row; i < row + 16; i++) {
                for (int j = col; j < col + 16; j++) *ip++ = (i < CSD && j < CSD) ? p->_b_dual[i * vec_nbytes + j] : 0;
            }
        }
    }

    CHECK_CUDA_ERR(cudaMalloc(&local_data, sizeof(local_data_t)));
    CHECK_CUDA_ERR(cudaMemcpy(local_data, host_local_data, sizeof(local_data_t), cudaMemcpyHostToDevice));
    free(host_local_data);
}

template <>
void (*const check_traits::kernel)(int8_t *__restrict__ data, int n, local_data_t *__restrict__ local_data) = 
    check_kernel<check_traits::vec_nbytes, check_traits::max_boost_dim>;

template <>
void (*const extend_left_traits::kernel)(int8_t *__restrict__ data, int n, local_data_t *__restrict__ local_data) = 
    extend_left_kernel<extend_left_traits::vec_nbytes, extend_left_traits::max_boost_dim>;

template <>
void (*const shrink_left_traits::kernel)(int8_t *__restrict__ data, int n, local_data_t *__restrict__ local_data) = 
    check_kernel<shrink_left_traits::vec_nbytes, shrink_left_traits::max_boost_dim>;

template <>
void (*const min_lift_traits::kernel)(int8_t *__restrict__ data, int n, local_data_t *__restrict__ local_data) = 
    min_lift_kernel<min_lift_traits::vec_nbytes, min_lift_traits::max_boost_dim>;

template <>
void (*const insert_traits::kernel)(int8_t *__restrict__ data, int n, local_data_t *__restrict__ local_data) = 
    insert_kernel<insert_traits::vec_nbytes, insert_traits::max_boost_dim>;

template <>
void (*const dim_lose_traits::kernel)(int8_t *__restrict__ data, int n, local_data_t *__restrict__ local_data) = 
    dim_lose_kernel<dim_lose_traits::vec_nbytes>;


template <class traits> 
int Pool_hd_t::stream_task_template(int num_devices, cudaDeviceProp device_props[], local_data_t **local_data) {
    #if ENABLE_PROFILING
    logger->ev_total_chunks = pwc_manager->num_chunks();
    logger->num_thread = this->_num_threads;
    #endif

    for (int i = 0; i < 65536; i++) score_stat[i] = 0U;
    pthread_spinlock_t score_stat_lock;
    pthread_spin_init(&score_stat_lock, PTHREAD_PROCESS_SHARED);

    int old_CSD = CSD;
    {
        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[0]));
        local_data_t *h_local_data;
        CHECK_CUDA_ERR(cudaMalloc(&h_local_data, sizeof(local_data_t)));
        traits::prep_device_local_data(local_data[0], this);
        CHECK_CUDA_ERR(cudaMemcpy(h_local_data, local_data[0], sizeof(local_data_t), cudaMemcpyHostToDevice));
        for (int i = 1; i < num_devices; i++) {
            CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[i]));
            CHECK_CUDA_ERR(cudaMalloc(&local_data[i], sizeof(local_data_t)));
            CHECK_CUDA_ERR(cudaMemcpy(local_data[i], h_local_data, sizeof(local_data_t), cudaMemcpyDeviceToDevice));
        }
        CHECK_CUDA_ERR(cudaFree(h_local_data));
    }
    // Construct ut_checker AFTER prep_device_local_data so ut_checker.CSD
    // matches the post-transform CSD (e.g. extend_left increments CSD,
    // shrink_left decrements CSD) when _normalize_chunk compacts vectors.
    ut_checker_t ut_checker(ut_checker_t::type_others, this, uid_table, pwc_manager);
    ut_checker.set_score_stat(score_stat, score_stat_lock);
    constexpr int taskChunks = traits::taskChunks;
    constexpr int taskVecs = traits::taskVecs;
    
    const int total_tasks = (pwc_manager->num_chunks() + taskChunks - 1) / taskChunks;
    
    #pragma omp parallel for num_threads(_num_threads)
    for (long thread = 0; thread < _num_threads; thread++) {
        const int device_ptr = hw::gpu_ptr(thread, _num_threads);
        const int begin_ind = (thread * total_tasks) / _num_threads;
        const int end_ind = ((thread + 1) * total_tasks) / _num_threads;

        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[device_ptr]));

        traits::init_shared_mem_limit();

        cudaStream_t stream;
        typename traits::stream_with_l2_holder_t 
        l2_holder(stream, local_data[device_ptr]->b_full, traits::b_full_active_nbytes);

        int8_t *h_buffer, *d_buffer, *pack_buffer;
        uint16_t *h_buffer_score; int32_t *h_buffer_norm; uint64_t *h_buffer_u;
        typename traits::pool_hd_buffer_holder_t 
        buffer_holder(thread, stream, d_buffer, pack_buffer, h_buffer, h_buffer_score, h_buffer_norm, h_buffer_u);

        #if ENABLE_PROFILING
        cudaEvent_t ev[taskChunks * 2 + 5];
        for (int i = 0; i < taskChunks * 2 + 5; i++) CHECK_CUDA_ERR(cudaEventCreate(&ev[i]));
        #endif

        for (int i = 0; i < taskChunks && end_ind > begin_ind; i++) 
            pwc_manager->prefetch(begin_ind * taskChunks + i);

        for (int ind = begin_ind; ind < end_ind; ind++) {
            uint64_t ld_stall_us = 0;
            int task_chunks, task_vecs = 0;
            if (ind != total_tasks - 1) {
                for (int i = 0; i < taskChunks && ind + 1 < end_ind; i++) pwc_manager->prefetch((ind + 1) * taskChunks + i);
                task_chunks = taskChunks;
            } else {
                task_chunks = pwc_manager->num_chunks() - ind * taskChunks;
            }

            chunk_t *working_chunk[taskChunks];
            for (int i = 0; i < task_chunks; i++) {
                struct timeval ld_start, ld_end;
                gettimeofday(&ld_start, NULL);
                working_chunk[i] = pwc_manager->fetch(ind * taskChunks + i);
                gettimeofday(&ld_end, NULL);
                ld_stall_us += (ld_end.tv_sec - ld_start.tv_sec) * 1000000ULL + 
                                (ld_end.tv_usec - ld_start.tv_usec);
                if (working_chunk[i] == NULL) continue;

                _normalize_chunk(working_chunk[i], old_CSD);
                #if ENABLE_PROFILING
                CHECK_CUDA_ERR(cudaEventRecord(ev[i*2], stream));
                #endif
                CHECK_CUDA_ERR(cudaMemcpyAsync(pack_buffer + old_CSD * task_vecs, working_chunk[i]->vec, 
                            working_chunk[i]->size * old_CSD, cudaMemcpyHostToDevice, stream));
                #if ENABLE_PROFILING
                CHECK_CUDA_ERR(cudaEventRecord(ev[i*2+1], stream));
                #endif
                task_vecs += working_chunk[i]->size;
            }
            
            #if ENABLE_PROFILING
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+0], stream));
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, old_CSD, task_vecs);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+1], stream));
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+2], stream));
            utils_t::device_packf(stream, pack_buffer, d_buffer, CSD, task_vecs);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+3], stream));
            int real_i = 0;
            for (int i = 0; i < task_chunks; i++) {
                if (working_chunk[i] == NULL) continue;
                int nn = (real_i + 1) * chunk_max_nvecs > task_vecs ?
                        task_vecs - real_i * chunk_max_nvecs : chunk_max_nvecs;
                if (nn <= 0) break;
                CHECK_CUDA_ERR(cudaMemcpyAsync(working_chunk[i]->vec, pack_buffer + real_i * chunk_max_nvecs * CSD, 
                            nn * CSD, cudaMemcpyDeviceToHost, stream));
                real_i++;
            }
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer_score, d_buffer + taskVecs * vec_nbytes, taskVecs * 14,
                        cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+4], stream));
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
            float x, y, z, w;
            for (int i = 0; i < task_chunks; i++) {
                if (working_chunk[i] == NULL) continue;
                CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[2*i+0], ev[2*i+1]));
                logger->ev_h2d_us += (uint64_t) round(x * 1e3);
            }
            CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[2*task_chunks+0], ev[2*task_chunks+1]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&y, ev[2*task_chunks+1], ev[2*task_chunks+2]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&z, ev[2*task_chunks+2], ev[2*task_chunks+3]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&w, ev[2*task_chunks+3], ev[2*task_chunks+4]));
            logger->ev_unpack_us    += (uint64_t) round(x * 1e3);
            logger->ev_kernel_us    += (uint64_t) round(y * 1e3);
            logger->ev_pack_us      += (uint64_t) round(z * 1e3);
            logger->ev_d2h_us       += (uint64_t) round(w * 1e3);
            logger->ev_h2d_nbytes   += CSD * task_vecs;
            logger->ev_d2h_nbytes   += (CSD + 14) * task_vecs;
            logger->ev_vec_nbytes   += CSD * task_vecs;
            logger->ev_curr_chunks  += task_chunks;
            logger->ev_ld_stall_us  += ld_stall_us;
            #else
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, old_CSD, task_vecs);
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            utils_t::device_packf(stream, pack_buffer, d_buffer, CSD, task_vecs);
            int real_i = 0;
            for (int i = 0; i < task_chunks; i++) {
                if (working_chunk[i] == NULL) continue;
                int nn = (real_i + 1) * chunk_max_nvecs > task_vecs ?
                        task_vecs - real_i * chunk_max_nvecs : chunk_max_nvecs;
                if (nn <= 0) break;
                CHECK_CUDA_ERR(cudaMemcpyAsync(working_chunk[i]->vec, pack_buffer + real_i * chunk_max_nvecs * CSD, 
                            nn * CSD, cudaMemcpyDeviceToHost, stream));
                real_i++;
            }
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer_score, d_buffer + taskVecs * vec_nbytes, taskVecs * 14,
                        cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
            #endif

            int num_used = 0;
            for (int i = 0; i < task_chunks; i++) {
                chunk_t *chunk = working_chunk[i];
                if (chunk == NULL) continue;
                WRITE_BACK_TO_CHUNK(chunk);            
            }
            mpi_sieve_note_progress(task_chunks);
        }

        #if ENABLE_PROFILING
        for (int i = 0; i < taskChunks * 2 + 5; i++) CHECK_CUDA_ERR(cudaEventDestroy(ev[i]));
        #endif
    }
    ut_checker.input_done();

    ut_checker.wait_work();
    pthread_spin_destroy(&score_stat_lock);

    return 0;
}

template <class traits>
int Pool_hd_t::stream_stat_template(int num_devices, cudaDeviceProp device_props[], local_data_t **local_data) {
    #if ENABLE_PROFILING
    logger->ev_total_chunks = pwc_manager->num_chunks();
    logger->num_thread = this->_num_threads;
    #endif

    for (int i = 0; i < num_devices; i++) {
        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[i]));
        traits::prep_device_local_data(local_data[i], this);
    }
    constexpr int taskChunks = traits::taskChunks;
    
    const int total_tasks = (pwc_manager->num_chunks() + taskChunks - 1) / taskChunks;
    
    #pragma omp parallel for num_threads(_num_threads)
    for (long thread = 0; thread < _num_threads; thread++) {
        const int device_ptr = hw::gpu_ptr(thread, _num_threads);
        const int begin_ind = (thread * total_tasks) / _num_threads;
        const int end_ind = ((thread + 1) * total_tasks) / _num_threads;

        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[device_ptr]));

        traits::init_shared_mem_limit();

        cudaStream_t stream;
        typename traits::stream_with_l2_holder_t 
        l2_holder(stream, local_data[device_ptr]->b_full, traits::b_full_active_nbytes);

        int8_t *h_buffer, *d_buffer, *pack_buffer;
        uint16_t *h_buffer_score; int32_t *h_buffer_norm; uint64_t *h_buffer_u;
        typename traits::pool_hd_buffer_holder_t 
        buffer_holder(thread, stream, d_buffer, pack_buffer, h_buffer, h_buffer_score, h_buffer_norm, h_buffer_u);

        #if ENABLE_PROFILING
        cudaEvent_t ev[2 * taskChunks + 3];
        for (int i = 0; i < 2 * taskChunks + 3; i++) CHECK_CUDA_ERR(cudaEventCreate(&ev[i]));
        #endif

        for (int i = 0; i < taskChunks && end_ind > begin_ind; i++) 
            pwc_manager->prefetch(begin_ind * taskChunks + i);

        for (int ind = begin_ind; ind < end_ind; ind++) {
            uint64_t ld_stall_us = 0;
            int task_chunks, task_vecs = 0;
            if (ind != total_tasks - 1) {
                for (int i = 0; i < taskChunks && ind + 1 < end_ind; i++) pwc_manager->prefetch((ind + 1) * taskChunks + i);
                task_chunks = taskChunks;
            } else {
                task_chunks = pwc_manager->num_chunks() - ind * taskChunks;
            }

            chunk_t *working_chunk[taskChunks];
            int chunk_modified[taskChunks] = {};
            for (int i = 0; i < task_chunks; i++) {
                struct timeval ld_start, ld_end;
                gettimeofday(&ld_start, NULL);
                working_chunk[i] = pwc_manager->fetch(ind * taskChunks + i);
                gettimeofday(&ld_end, NULL);
                ld_stall_us += (ld_end.tv_sec - ld_start.tv_sec) * 1000000ULL + 
                                (ld_end.tv_usec - ld_start.tv_usec);
                
                if (working_chunk[i] == NULL) continue;

                chunk_modified[i] = _normalize_chunk(working_chunk[i], CSD);

                #if ENABLE_PROFILING
                CHECK_CUDA_ERR(cudaEventRecord(ev[i*2], stream));
                CHECK_CUDA_ERR(cudaMemcpyAsync(pack_buffer + CSD * task_vecs, working_chunk[i]->vec, 
                            working_chunk[i]->size * CSD, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA_ERR(cudaEventRecord(ev[i*2+1], stream));
                #else 
                CHECK_CUDA_ERR(cudaMemcpyAsync(pack_buffer + vec_nbytes * task_vecs, working_chunk[i]->vec, 
                            working_chunk[i]->size * CSD, cudaMemcpyHostToDevice, stream));
                #endif
                task_vecs += working_chunk[i]->size;
            }
            cudaStreamSynchronize(stream);
            for (int i = 0; i < task_chunks; i++) {
                if (working_chunk[i]) {
                    if (chunk_modified[i]) pwc_manager->release_sync(working_chunk[i]->id);
                    else pwc_manager->release(working_chunk[i]->id);
                }
            }

            #if ENABLE_PROFILING
            float x, y;
            if (ind != begin_ind) {
                CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[taskChunks*2+0], ev[taskChunks*2+1]));
                CHECK_CUDA_ERR(cudaEventElapsedTime(&y, ev[taskChunks*2+1], ev[taskChunks*2+2]));
                logger->ev_unpack_us += (uint64_t) round(x * 1e3);
                logger->ev_kernel_us += (uint64_t) round(y * 1e3);
            }

            CHECK_CUDA_ERR(cudaEventRecord(ev[taskChunks*2+0], stream));
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, CSD, task_vecs);
            CHECK_CUDA_ERR(cudaEventRecord(ev[taskChunks*2+1], stream));
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            CHECK_CUDA_ERR(cudaEventRecord(ev[taskChunks*2+2], stream));
            for (int i = 0; i < task_chunks; i++) {
                if (working_chunk[i] == NULL) continue;
                CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[i*2], ev[i*2+1]));
                logger->ev_h2d_us  += (uint64_t) round(x * 1e3);
            }
            logger->ev_ld_stall_us += ld_stall_us;
            logger->ev_vec_nbytes  += CSD * task_vecs;
            logger->ev_h2d_nbytes  += CSD * task_vecs;
            logger->ev_curr_chunks += task_chunks;
            #else
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, CSD, task_vecs);
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            #endif
        }

        CHECK_CUDA_ERR(cudaStreamSynchronize(stream));

        #if ENABLE_PROFILING
        if (end_ind > begin_ind) {
            float x, y;
            CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[taskChunks*2+0], ev[taskChunks*2+1]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&y, ev[taskChunks*2+1], ev[taskChunks*2+2]));
            logger->ev_unpack_us  += (uint64_t) round(x * 1e3);
            logger->ev_kernel_us  += (uint64_t) round(y * 1e3);
        }
        
        for (int i = 0; i < 2 * taskChunks + 3; i++) CHECK_CUDA_ERR(cudaEventDestroy(ev[i]));
        #endif
    }

    return 0;
}

// Between sieves pwc may borrow the idle swc arena slots so more of the pool
// stays cached during extend_left/min_lift at CSD > 120. BWC slots now use the
// compact vec+norm layout and cannot safely hold pool chunks. The borrow is
// repaid by a positional shrink at the next sieve start, which first writes
// out every lazy-dirty chunk; when the base cap already holds the whole pool
// the borrow buys nothing and that drain dominates per-dim SSD writes. The
// borrow is skipped by default (profiles here size PWC to hold the pool);
// HD_PWC_NO_GROW=0 restores it for runs whose pool exceeds the base cap.
static long __pwc_between_sieve_target(long base_chunks) {
    static long no_grow = -1;
    if (no_grow < 0) {
        const char *e = getenv("HD_PWC_NO_GROW");
        no_grow = e ? (atoi(e) ? 1 : 0) : 1;
    }
    if (no_grow) return base_chunks;
    return base_chunks + SWC_DEFAULT_MAX_CACHED_CHUNKS;
}

int Pool_hd_t::extend_left() {
    lg_init();
    if (this->index_l == 0) {
        lg_warn("index_l = 0, cannot extend_left, nothing done.");
        lg_exit();
        return -2;
    }
    if (CSD >= host_vec_nbytes) {
        fprintf(stderr, "[Error] cannot extend CSD %ld: host cache slots are "
                        "configured for at most %ld bytes\n",
                        CSD, host_vec_nbytes);
        lg_exit();
        return -1;
    }

    pwc_manager->wait_work();
    if (_pwc_hbm_context_flush_required()) {
        hd_operation_timer timer("context_durable_flush", CSD, index_l, index_r);
        pwc_manager->flush();
    }
    _pwc_hbm_reset();
    if (CSD > 120) {
        long target_cached_chunks = __pwc_between_sieve_target(pwc_manager->base_max_cached_chunks());
        if (pwc_manager->max_cached_chunks() != target_cached_chunks) {
            pwc_manager->set_max_cached_chunks(target_cached_chunks);
        }
    }

    // check for device
    int num_devices;
    cudaDeviceProp device_props[MAX_NUM_DEVICE];
    if (_prepare_device_prop(num_devices, device_props)) {
        lg_err("no device detected, nothing done.");
        lg_exit();
        return -1;
    }

    local_data_t *local_data[MAX_NUM_DEVICE];
    stream_task_template<extend_left_traits>(num_devices, device_props, local_data);
    for (int i = 0; i < num_devices; i++) CHECK_CUDA_ERR(cudaFree(local_data[i]));

    lg_report();
    lg_exit();

    return 0;
}

int Pool_hd_t::shrink_left() {
    lg_init();

    pwc_manager->wait_work();
    if (_pwc_hbm_context_flush_required()) {
        hd_operation_timer timer("context_durable_flush", CSD, index_l, index_r);
        pwc_manager->flush();
    }
    _pwc_hbm_reset();
    if (CSD > 120) {
        long target_cached_chunks = __pwc_between_sieve_target(pwc_manager->base_max_cached_chunks());
        if (pwc_manager->max_cached_chunks() != target_cached_chunks) {
            pwc_manager->set_max_cached_chunks(target_cached_chunks);
        }
    }

    // check for device
    int num_devices;
    cudaDeviceProp device_props[MAX_NUM_DEVICE];
    if (_prepare_device_prop(num_devices, device_props)) {
        lg_err("no device detected, nothing done.");
        lg_exit();
        return -1;
    }

    local_data_t *local_data[MAX_NUM_DEVICE];
    stream_task_template<shrink_left_traits>(num_devices, device_props, local_data);
    for (int i = 0; i < num_devices; i++) CHECK_CUDA_ERR(cudaFree(local_data[i]));

    lg_report();
    lg_exit();

    return 0;
}

int Pool_hd_t::show_min_lift(long index) {
    lg_init();

    if (index > index_l) {
        lg_warn("index(%ld) > index_l(%ld), nothing done.", index, index_l);
        lg_exit();
        return -2;
    }
    if (index >= 0 && index_l - index > boost_data_t::max_boost_dim) {
        lg_warn("index(%ld) < index_l(%ld) - 48, nothing done.", index, index_l);
    }
    if (index < 0 && index < -boost_data_t::max_boost_dim) {
        lg_warn("out of range(%ld), nothing done.", index);
        lg_exit();
        return -2;
    }

    // check for device
    int num_devices;
    cudaDeviceProp device_props[MAX_NUM_DEVICE];
    if (_prepare_device_prop(num_devices, device_props)) {
        lg_err("no device detected, nothing done.");
        lg_exit();
        return -1;
    }

    pwc_manager->wait_work();

    const int old_ESD = ESD;
    const int new_ESD = index >= 0 ? index_l - index : -index;

    this->set_boost_depth(new_ESD);

    typedef min_lift_traits traits;

    local_data_t *local_data[MAX_NUM_DEVICE];
    for (int i = 0; i < num_devices; i++) local_data[i] = (local_data_t *)calloc(1, 4);
    stream_stat_template<traits>(num_devices, device_props, local_data);

    int *res[MAX_NUM_DEVICE];
    for (int i = 0; i < num_devices; i++) {
        res[i] = (int *) malloc(traits::max_boost_dim * (1024 + 4 + 4));
        CHECK_CUDA_ERR(cudaMemcpy(res[i], local_data[i] + 1, 
            traits::max_boost_dim * (1024 + 4 + 4), cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERR(cudaFree(local_data[i]));
    }

    for (int l = 1; l < num_devices; l++) {
        for (int i = 0; i < ESD; i++) {
            if (res[l][i] < res[0][i]) {
                res[0][i] = res[l][i];
                memcpy(res[0] + traits::max_boost_dim * 2 + i * 256, res[l] + traits::max_boost_dim * 2 + i * 256, 1024);
            }
        }
    }


    VEC_QP v_QP = NEW_VEC_QP(basis->NumCols());
    MAT_QP b_QP = basis->get_b();
    MAT_QP b_trans_QP = traits::b_trans_QP(this);

    for (int i = 0; i < ESD; i++) {
        int pos = index_l - ESD + i;
        if ((index >= 0 && index != pos) || (index < 0 && index_l - pos > -index)) continue;
        float old_scaled_norm = _boost_data->evec[i * ESD + i] * _boost_data->evec[i * ESD + i];
        float new_scaled_norm = ((float *)res[0])[i];
        if (new_scaled_norm < 0.9995f * old_scaled_norm || 1) {
            int *coeff = &res[0][traits::max_boost_dim * 2 + i * 256];
            int has_one = 0;
            for (int j = 48; j < 48 + CSD; j++) if (coeff[j] == 1 || coeff[j] == -1) has_one = 1;
            for (int j = 0; j < basis->NumCols(); j++) {
                v_QP.hi[j] = 0.0;
                v_QP.lo[j] = 0.0;
            }
            for (int j = 0; j < ESD; j++) {
                red(v_QP.hi, v_QP.lo, b_trans_QP.hi[j], b_trans_QP.lo[j], NTL::quad_float(-coeff[j]), basis->NumCols());
            }
            for (int j = 0; j < CSD; j++) {
                red(v_QP.hi, v_QP.lo, b_trans_QP.hi[ESD+j], b_trans_QP.lo[ESD+j], NTL::quad_float(-coeff[traits::max_boost_dim + j]), basis->NumCols());
            }

            for (long j = index_l - ESD - 1; j >= 0; j--) {
                int32_t c = round(dot_avx2(v_QP.hi, basis->get_b_star().hi[j], basis->NumCols()) / basis->get_B().hi[j]);
                red(v_QP.hi, v_QP.lo, b_QP.hi[j], b_QP.lo[j], NTL::quad_float(c), basis->NumCols());
            }

            printf("%s[pos %d] length = %.2f(%.3f gh, %.3f old)\033[0m, vec = [", has_one ? "" : "\033[33m", pos, sqrt(new_scaled_norm) / _ratio, 
                    sqrt(new_scaled_norm) / _ratio / basis->gh(pos, index_r), sqrt(new_scaled_norm / old_scaled_norm));
            fflush(stdout);
            for (int j = 0; j < basis->NumCols(); j++) {
                std::cout << NTL::quad_float(v_QP.hi[j], v_QP.lo[j]);
                if (j < basis->NumCols() - 1) std::cout << " ";
                else std::cout << "]\n";
            }
            std::cout.flush();
        }
    }

    this->set_boost_depth(old_ESD);

    for (int i = 0; i < num_devices; i++) free(res[i]);
    FREE_VEC_QP(v_QP);
    FREE_MAT_QP(b_trans_QP);

    lg_report();
    lg_exit();

    return 0;
}

int Pool_hd_t::insert(long index, double eta, long *pos, long auto_lll) {
    lg_init();
    if (index < 0 || index > index_l || index < index_l - boost_data_t::max_boost_dim) {
        lg_warn("index(%ld) out of range [%ld, %ld], nothing done.\n",
                        index, std::max(0L, index_l - boost_data_t::max_boost_dim), index_l);
        lg_exit();
        return -2;
    }

    // check for device
    int num_devices;
    cudaDeviceProp device_props[MAX_NUM_DEVICE];
    if (_prepare_device_prop(num_devices, device_props)) {
        lg_err("no device detected, nothing done.");
        lg_exit();
        return -1;
    }

    pwc_manager->wait_work();
    if (_pwc_hbm_context_flush_required()) {
        hd_operation_timer timer("context_durable_flush", CSD, index_l, index_r);
        pwc_manager->flush();
    }
    _pwc_hbm_reset();
    if (CSD > 120) {
        long target_cached_chunks = __pwc_between_sieve_target(pwc_manager->base_max_cached_chunks());
        if (pwc_manager->max_cached_chunks() != target_cached_chunks) {
            pwc_manager->set_max_cached_chunks(target_cached_chunks);
        }
    }

    const int old_ESD = ESD;
    const int new_ESD = index_l - index;

    this->set_boost_depth(new_ESD);

    local_data_t *local_data[MAX_NUM_DEVICE];
    for (int i = 0; i < num_devices; i++) {
        local_data[i] = (local_data_t *) malloc(4);
        *((int *)local_data[i]) = 1;
    }
    stream_stat_template<min_lift_traits>(num_devices, device_props, local_data);

    lg_report();
    lg_info("min_lift search done");
    #if ENABLE_PROFILING
    logger->clear();
    #endif

    int *res[MAX_NUM_DEVICE];
    for (int i = 0; i < num_devices; i++) {
        res[i] = (int *) malloc(min_lift_traits::max_boost_dim * (1024 + 4 + 4));
        CHECK_CUDA_ERR(cudaMemcpy(res[i], local_data[i] + 1, 
            min_lift_traits::max_boost_dim * (1024 + 4 + 4), cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERR(cudaFree(local_data[i]));
    }

    for (int l = 1; l < num_devices; l++) {
        for (int i = 0; i < ESD; i++) {
            if (res[l][i] < res[0][i]) {
                res[0][i] = res[l][i];
                memcpy(res[0] + min_lift_traits::max_boost_dim * 2 + i * 256, res[l] + min_lift_traits::max_boost_dim * 2 + i * 256, 1024);
            }
        }
    }
    

    float best_ratio = 0x1p30f;
    int remove_pos = -1, insert_pos = -1;
    for (int i = 0; i < ESD; i++) {
        float ratio = ((float *)res[0])[i] / (_boost_data->evec[i * ESD + i] * _boost_data->evec[i * ESD + i]);
        if (ratio * pow(eta, i) < best_ratio && (ratio < 0.9995f)) {
            best_ratio = ratio;
            insert_pos = index_l - ESD + i;
        }
    }

    for (int i = CSD - 1; i >= 0 && insert_pos != -1; i--) {
        int *coeff = &res[0][2 * min_lift_traits::max_boost_dim + (insert_pos - index_l + ESD) * 256];
        if (coeff[boost_data_t::max_boost_dim + i] == 1) {
            remove_pos = index_l + i;
            break;
        }
        if (coeff[boost_data_t::max_boost_dim + i] == -1) {
            remove_pos = index_l + i;
            for (int j = 0; j < 256; j++) coeff[j] = -coeff[j];
            break;
        }
    }

    if (mpi_sieve_active()) {
        mpi_insert_candidate_t candidate;
        // Search valid lifts on this shard using the weighted insertion objective.
        // A locally shorter, non-primitive candidate must not hide a valid lift.
        for (int i = 0; i < ESD; ++i) {
            const double ratio = ((float *)res[0])[i] /
                (_boost_data->evec[i*ESD+i] * _boost_data->evec[i*ESD+i]);
            if (!std::isfinite(ratio) || ratio >= 0.9995) continue;
            int *coeff = res[0] + 2*min_lift_traits::max_boost_dim + i*256;
            int unit = -1, sign = 1;
            for (int j = CSD-1; j >= 0; --j)
                if (coeff[boost_data_t::max_boost_dim+j] == 1 ||
                    coeff[boost_data_t::max_boost_dim+j] == -1) {
                    unit = index_l+j; sign = coeff[boost_data_t::max_boost_dim+j]; break;
                }
            const double objective = ratio * pow(eta, i);
            if (unit < 0 || (candidate.valid && objective >= candidate.objective)) continue;
            candidate.valid = 1; candidate.objective = objective;
            candidate.insert_pos = index_l-ESD+i; candidate.remove_pos = unit;
            for (int j = 0; j < 256; ++j) candidate.coeff[j] = sign * coeff[j];
        }
        if (mpi_sieve_select_insert(&candidate)) abort();
        insert_pos = candidate.valid ? candidate.insert_pos : -1;
        remove_pos = candidate.valid ? candidate.remove_pos : -1;
        if (candidate.valid)
            memcpy(res[0] + 2 * min_lift_traits::max_boost_dim +
                   (insert_pos - index_l + ESD) * 256, candidate.coeff,
                   sizeof(candidate.coeff));
    }

    if (insert_pos == -1 || remove_pos == -1) {
        if (insert_pos != -1 && remove_pos == -1) 
            lg_err("all coeff is not 1 or -1, please check");
        for (int i = 0; i < num_devices; i++) free(res[i]);
        this->set_boost_depth(old_ESD);
        this->_update_boost_data();
        if (pos) pos[0] = -1;
        lg_exit();
        this->shrink_left();
        return -1;
    }
    lg_info("insert_pos = %d, remove_pos = %d", insert_pos, remove_pos);
    if (pos) pos[0] = insert_pos;

    typedef insert_traits traits;

    for (int i = 0; i < num_devices; i++) {
        local_data[i] = (local_data_t *) calloc(256 + 4, 4);
        ((int *)local_data[i])[256] = insert_pos;
        ((int *)local_data[i])[257] = remove_pos;
        ((int *)local_data[i])[258] = old_ESD;
        ((int *)local_data[i])[259] = auto_lll;
        for (int j = 0; j < 256; j++) ((int *)local_data[i])[j] = res[0][2 * traits::max_boost_dim + (insert_pos - index_l + ESD) * 256 + j];
    }
    for (int i = 0; i < num_devices; i++) free(res[i]);

    pwc_manager->wait_work();

    stream_task_template<traits>(num_devices, device_props, local_data);
    for (int i = 0; i < num_devices; i++) CHECK_CUDA_ERR(cudaFree(local_data[i]));

    lg_report();
    lg_exit();

    return 0;
}

int Pool_hd_t::check_dim_lose() {
    lg_init();

    // check for device
    int num_devices;
    cudaDeviceProp device_props[MAX_NUM_DEVICE];
    if (_prepare_device_prop(num_devices, device_props)) {
        lg_err("no device detected, nothing done.");
        lg_exit();
        return -1;
    }

    local_data_t *local_data[MAX_NUM_DEVICE];
    stream_stat_template<dim_lose_traits>(num_devices, device_props, local_data);

    uint64_t res[vec_nbytes] = {};
    uint64_t tmp[vec_nbytes];
    for (int i = 0; i < num_devices; i++) {
        CHECK_CUDA_ERR(cudaMemcpy(tmp, local_data[i]->uid_coeff, 8 * vec_nbytes, cudaMemcpyDeviceToHost));
        for (int j = 0; j < vec_nbytes; j++) res[j] += tmp[j];
        CHECK_CUDA_ERR(cudaFree(local_data[i]));
    }

    int ret = 0;
    if (mpi_sieve_active()) {
        for (long i = 0; i < CSD; ++i) res[i] = mpi_sieve_global_u64(res[i]);
    }
    long num_vec = mpi_sieve_global_u64(pwc_manager->num_vec());
    for (long i = 0; i < CSD; i++) {
        if (res[i] == 0) {
            ret = -1;
            printf("%ld-th basis vec definitely lost\n", i);
        } else if (res[i] * 100 < num_vec) {
            ret = -1;
            printf("%ld-th basis vec may lost, %ld/%ld nonzero\n", i, res[i], num_vec);
        }
    }

    lg_report();
    lg_exit();
    
    return ret;
}

int pop_check_vec_err(int8_t *src1, int8_t *src2, int CSD);

int Pool_hd_t::check(int log_level) {
    #define LOG(level, fmt, ...) if (log_level >= level) { \
        const char* color = ""; \
        switch (level) { \
            case 1: color = "\033[31m"; break; /* Red for ERROR */ \
            case 2: color = "\033[33m"; break; /* Yellow for WARN */ \
            case 3: color = "\033[0m"; break; /* Green for INFO */ \
            default: color = "\033[0m"; break; /* Reset */ \
        } \
        fprintf(stdout, "%s" fmt "\033[0m", color, ##__VA_ARGS__); \
    }

    constexpr int ll_info   = 3;
    constexpr int ll_warn   = 2;
    constexpr int ll_err    = 1;

    lg_init();

    int ret = 0;
    int64_t num_overflow = 0;       
    int64_t num_uid_notin = 0;      
    int64_t num_uid_err = 0;        
    int64_t vec_err_stat[4] = {};
    int64_t norm_err_stat[128] = {};
    int64_t score_err_stat[128] = {};
    int64_t *norm_stat = (int64_t *) calloc(65536 * 2, sizeof(int64_t));
    int64_t *score_stat64 = (int64_t *) calloc(65536, sizeof(int64_t));
    pthread_spinlock_t stat_lock;
    pthread_spin_init(&stat_lock, PTHREAD_PROCESS_SHARED);

    // check for device
    int num_devices;
    cudaDeviceProp device_props[MAX_NUM_DEVICE];
    if (_prepare_device_prop(num_devices, device_props)) {
        lg_err("no device detected, nothing done.");
        lg_exit();
        return -1;
    } 

    #if ENABLE_PROFILING
    logger->ev_total_chunks = pwc_manager->num_chunks();
    logger->num_thread = this->_num_threads;
    #endif

    ut_checker_t ut_checker(ut_checker_t::type_check, this, uid_table, NULL);

    typedef check_traits traits;

    local_data_t *local_data[MAX_NUM_DEVICE];
    for (int i = 0; i < num_devices; i++) {
        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[i]));
        traits::prep_device_local_data(local_data[i], this);
    }
    constexpr int taskChunks = traits::taskChunks;
    constexpr int taskVecs = traits::taskVecs;
    
    const int total_tasks = (pwc_manager->num_chunks() + taskChunks - 1) / taskChunks;

    uint64_t rscore[65536] = {};

    #pragma omp parallel for num_threads(_num_threads) reduction(+:rscore[:65536])
    for (long thread = 0; thread < _num_threads; thread++) {
        int64_t _num_overflow = 0;
        int64_t _num_uid_err = 0;
        int64_t _vec_err_stat[4] = {};
        int64_t _norm_err_stat[128] = {};
        int64_t _score_err_stat[128] = {};
        int64_t *_norm_stat = (int64_t *) calloc(65536 * 2, sizeof(int64_t));
        int64_t *_score_stat64 = (int64_t *) calloc(65536, sizeof(int64_t));

        const int device_ptr = hw::gpu_ptr(thread, _num_threads);
        const int begin_ind = (thread * total_tasks) / _num_threads;
        const int end_ind = ((thread + 1) * total_tasks) / _num_threads;

        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[device_ptr]));

        traits::init_shared_mem_limit();

        cudaStream_t stream;
        traits::stream_with_l2_holder_t 
        l2_holder(stream, local_data[device_ptr]->b_full, traits::b_full_active_nbytes);

        int8_t *h_buffer, *d_buffer, *pack_buffer;
        uint16_t *h_buffer_score; int32_t *h_buffer_norm; uint64_t *h_buffer_u;
        traits::pool_hd_buffer_holder_t 
        buffer_holder(thread, stream, d_buffer, pack_buffer, h_buffer, h_buffer_score, h_buffer_norm, h_buffer_u);

        for (int i = 0; i < taskChunks; i++) pwc_manager->prefetch(begin_ind * taskChunks + i);

        chunk_t working_chunk[taskChunks];
        for (int i = 0; i < taskChunks; i++) _malloc_chunk(&working_chunk[i]);

        #if ENABLE_PROFILING
        cudaEvent_t ev[taskChunks * 2 + 5];
        for (int i = 0; i < taskChunks * 2 + 5; i++) CHECK_CUDA_ERR(cudaEventCreate(&ev[i]));
        #endif
        
        for (int ind = begin_ind; ind < end_ind; ind++) {
            uint64_t ld_stall_us = 0;
            int task_chunks, task_vecs = 0;
            if (ind != total_tasks - 1) {
                for (int i = 0; i < taskChunks && ind + 1 < end_ind; i++) pwc_manager->prefetch((ind + 1) * taskChunks + i);
                task_chunks = taskChunks;
            } else {
                task_chunks = pwc_manager->num_chunks() - ind * taskChunks;
            }

            for (int i = 0; i < task_chunks; i++) {
                struct timeval ld_start, ld_end;
                gettimeofday(&ld_start, NULL);
                chunk_t *chunk = pwc_manager->fetch(ind * taskChunks + i);
                if (chunk == NULL) {
                    working_chunk[i].size = 0;
                } else {
                    memcpy(working_chunk[i].vec, chunk->vec, chunk_max_nvecs * CSD);
                    memcpy(working_chunk[i].score, chunk->score, chunk_max_nvecs * sizeof(uint16_t));
                    memcpy(working_chunk[i].norm, chunk->norm, chunk_max_nvecs * sizeof(int32_t));
                    memcpy(working_chunk[i].u, chunk->u, chunk_max_nvecs * sizeof(uint64_t));
                    working_chunk[i].size = chunk->size;
                    pwc_manager->release(chunk->id);
                }
                gettimeofday(&ld_end, NULL);
                ld_stall_us += (ld_end.tv_sec - ld_start.tv_sec) * 1000000ULL + 
                               (ld_end.tv_usec - ld_start.tv_usec);
                if (working_chunk[i].size) _normalize_chunk(&working_chunk[i], CSD);
                for (int j = 0; j < chunk_max_nvecs; j++) rscore[working_chunk[i].score[j]]++;
                #if ENABLE_PROFILING
                CHECK_CUDA_ERR(cudaEventRecord(ev[i*2], stream));
                #endif
                CHECK_CUDA_ERR(cudaMemcpyAsync(pack_buffer + CSD * task_vecs, working_chunk[i].vec, 
                            working_chunk[i].size * CSD, cudaMemcpyHostToDevice, stream));
                #if ENABLE_PROFILING
                CHECK_CUDA_ERR(cudaEventRecord(ev[i*2+1], stream));
                #endif
                task_vecs += working_chunk[i].size;
            }
            
            #if ENABLE_PROFILING
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+0], stream));
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, CSD, task_vecs);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+1], stream));
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+2], stream));
            utils_t::device_packf(stream, pack_buffer, d_buffer, CSD, task_vecs);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+3], stream));
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer, pack_buffer, 
                        task_vecs * CSD, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer_score, d_buffer + taskVecs * vec_nbytes, taskVecs * 14, 
                        cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+4], stream));
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
            float x, y, z, w;
            for (int i = 0; i < task_chunks; i++) {
                CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[2*i+0], ev[2*i+1]));
                logger->ev_h2d_us += (uint64_t) round(x * 1e3);
            }
            CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[2*task_chunks+0], ev[2*task_chunks+1]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&y, ev[2*task_chunks+1], ev[2*task_chunks+2]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&z, ev[2*task_chunks+2], ev[2*task_chunks+3]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&w, ev[2*task_chunks+3], ev[2*task_chunks+4]));
            logger->ev_unpack_us    += (uint64_t) round(x * 1e3);
            logger->ev_kernel_us    += (uint64_t) round(y * 1e3);
            logger->ev_pack_us      += (uint64_t) round(z * 1e3);
            logger->ev_d2h_us       += (uint64_t) round(w * 1e3);
            logger->ev_h2d_nbytes   += CSD * task_vecs;
            logger->ev_d2h_nbytes   += (CSD + 14) * task_vecs;
            logger->ev_vec_nbytes   += CSD * task_vecs;
            logger->ev_curr_chunks  += task_chunks;
            logger->ev_ld_stall_us  += ld_stall_us;
            #else
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, CSD, task_vecs);
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            utils_t::device_packf(stream, pack_buffer, d_buffer, CSD, task_vecs);
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer, pack_buffer, 
                        task_vecs * CSD, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer_score, d_buffer + taskVecs * vec_nbytes, taskVecs * 14, 
                        cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
            #endif

            int num_to_check_u = 0;
            uint64_t to_check_u[taskVecs];

            int ptr = 0;
            for (int i = 0; i < task_chunks; i++) {
                chunk_t *chunk = &working_chunk[i];
                for (int j = 0; j < chunk->size; j++) {
                    if (chunk->score[j] == 0) continue;
                    if (h_buffer_score[ptr] == 0) _num_overflow++;
                    else {
                        if (h_buffer_u[ptr] != chunk->u[j]) _num_uid_err++;
                        else {
                            to_check_u[num_to_check_u++] = h_buffer_u[ptr];
                            do {
                                int vec_err = pop_check_vec_err(&h_buffer[ptr * CSD], &chunk->vec[j * CSD], CSD);
                                _vec_err_stat[vec_err]++;

                                int norm_err = abs(h_buffer_norm[ptr] - chunk->norm[j]);
                                int score_err = abs(h_buffer_score[ptr] - chunk->score[j]);
                                int norm = h_buffer_norm[ptr] > 131071 ? 131071 : h_buffer_norm[ptr];
                                int score = h_buffer_score[ptr] > 65535 ? 65535 : h_buffer_score[ptr];
                                norm_err = norm_err > 127 ? 127 : norm_err;
                                score_err = score_err > 127 ? 127 : score_err;

                                _norm_err_stat[norm_err]++;
                                _score_err_stat[score_err]++;
                                _norm_stat[norm]++;
                                _score_stat64[score]++;
                            } while (0);
                        }
                    }
                    ptr++;
                }
            }

            ut_checker.task_commit(to_check_u, num_to_check_u);
        }

        #if ENABLE_PROFILING
        for (int i = 0; i < taskChunks * 2 + 5; i++) CHECK_CUDA_ERR(cudaEventDestroy(ev[i]));
        #endif

        for (int i = 0; i < taskChunks; i++) _free_chunk(&working_chunk[i]);

        pthread_spin_lock(&stat_lock);
        num_overflow += _num_overflow;
        num_uid_err += _num_uid_err;
        for (int i = 0; i < 4; i++) vec_err_stat[i] += _vec_err_stat[i];
        for (int i = 0; i < 128; i++) norm_err_stat[i] += _norm_err_stat[i];
        for (int i = 0; i < 128; i++) score_err_stat[i] += _score_err_stat[i];
        for (int i = 0; i < 65536 * 2; i++) norm_stat[i] += _norm_stat[i];
        for (int i = 0; i < 65536; i++) score_stat64[i] += _score_stat64[i];
        pthread_spin_unlock(&stat_lock);
        free(_norm_stat);
        free(_score_stat64);
    }
    ut_checker.input_done();
    pthread_spin_destroy(&stat_lock);
    
    #if MULTI_SSD
    LOG(ll_info, "basis hash = %lx, prefix = \"%s\", context [%ld, %ld], gh ~ %.1f\n", 
                this->basis_hash, this->pwc_manager->pfx(), index_l, index_r, 
                this->_gh2 * this->_ratio * this->_ratio * 0.25);
    #else
    LOG(ll_info, "basis hash = %lx, prefix = \"%s\", context [%ld, %ld], gh ~ %.1f\n", 
                this->basis_hash, this->pwc_manager->prefix(), index_l, index_r, 
                this->_gh2 * this->_ratio * this->_ratio * 0.25);
    #endif
    
    long num_chunk = pwc_manager->num_chunks();
    long num_empty = pwc_manager->num_empty();
    long num_vec = pwc_manager->num_vec();
    long num_uid = uid_table->size() - CSD - 1;
    int rscore_err = 0;
    for (int i = 1; i < 65536; i++) if (rscore[i] != score_stat[i]) rscore_err++;
    num_uid_notin = ut_checker.wait_work();

    LOG(ll_info, "#chunks = %ld (%ld inactive), #vecs = %ld, %.2f vecs / chunk, %s\n",
            num_chunk, num_empty, num_vec, (num_vec + 0.0) / num_chunk, !rscore_err ? "score_stat ok" : "wrong score_stat");

    {
        int ll = ll_info;
        int th = num_vec * 0.001 > 10 ? 10 : num_vec * 0.001;
        if (num_uid != num_vec || num_overflow || num_uid_notin || num_uid_err) ll = ll_warn;
        if (abs(num_uid - num_vec) > th || num_overflow > th || num_uid_notin > th || num_uid_err > th) ll = ll_err;
        LOG(ll, "#uid - #vec = %ld, #overflow = %ld, #uid_notin = %ld, #uid_err = %ld\n", 
                num_uid - num_vec, num_overflow, num_uid_notin, num_uid_err);
        if (ll == ll_err) ret = -1;
    }

    {
        int ll = ll_info;
        if (vec_err_stat[1] > 0.1 * num_vec || vec_err_stat[2] > 0.01 * num_vec || vec_err_stat[3] > 0.001 * num_vec) ll = ll_warn;
        if (vec_err_stat[1] > 0.5 * num_vec || vec_err_stat[2] > 0.1 * num_vec || vec_err_stat[3] > 0.01 * num_vec) ll = ll_err;
        LOG(ll, "#vec_err:\t%ld(%.2f%%) is 0, %ld(%.2f%%) is 1, %ld(%.2f%%) is 2, %ld(%.2f%%) > 2\n", 
                vec_err_stat[0], vec_err_stat[0] * 100.0 / num_vec,
                vec_err_stat[1], vec_err_stat[1] * 100.0 / num_vec,
                vec_err_stat[2], vec_err_stat[2] * 100.0 / num_vec,
                vec_err_stat[3], vec_err_stat[3] * 100.0 / num_vec);
        if (ll == ll_err) ret = -1;
    }

    {
        int ll = ll_info;
        int64_t acc[8];
        double wth[8] = {1.0, 0.8, 0.5, 0.3, 0.15, 0.08, 0.03, 0.005};
        double eth[8] = {1.0, 1.0, 0.9, 0.5, 0.3, 0.15, 0.08, 0.02};
        for (int i = 0; i < 8; i++) {
            acc[i] = 0;
            if (i) for (int j = (1 << (i-1)); j < (1 << i); j++) acc[i] += norm_err_stat[j];
        }
        acc[0] = norm_err_stat[0];
        for (int i = 1; i < 8; i++) {
            if (acc[i] > wth[i] * num_vec) ll = ll_warn;
            if (acc[i] > eth[i] * num_vec) ll = ll_err;
        }
        LOG(ll, "#norm_err:\t%ld(%.2f%%) is 0, %ld(%.2f%%) is 1, %ld(%.2f%%) is 2-3, %ld(%.2f%%) is 4-7, "
                "%ld(%.2f%%) is 8-15, %ld(%.2f%%) is 16-31, %ld(%.2f%%) is 32-63, %ld(%.2f%%) > 63\n",
                acc[0], acc[0] * 100.0 / num_vec,
                acc[1], acc[1] * 100.0 / num_vec,
                acc[2], acc[2] * 100.0 / num_vec,
                acc[3], acc[3] * 100.0 / num_vec,
                acc[4], acc[4] * 100.0 / num_vec,
                acc[5], acc[5] * 100.0 / num_vec,
                acc[6], acc[6] * 100.0 / num_vec,
                acc[7], acc[7] * 100.0 / num_vec);
        if (ll == ll_err) ret = -1;
    }

    {
        int ll = ll_info;
        int64_t acc[8];
        double wth[8] = {1.0, 0.65, 0.3, 0.15, 0.08, 0.03, 0.005, 0.001};
        double eth[8] = {1.0, 1.0, 0.4, 0.2, 0.15, 0.08, 0.02, 0.005};
        for (int i = 0; i < 8; i++) {
            acc[i] = 0;
            if (i) for (int j = (1 << (i-1)); j < (1 << i); j++) acc[i] += score_err_stat[j];
        }
        acc[0] = score_err_stat[0];
        for (int i = 1; i < 8; i++) {
            if (acc[i] > wth[i] * num_vec) ll = ll_warn;
            if (acc[i] > eth[i] * num_vec) ll = ll_err;
        }
        LOG(ll, "#score_err:\t%ld(%.2f%%) is 0, %ld(%.2f%%) is 1, %ld(%.2f%%) is 2-3, %ld(%.2f%%) is 4-7, "
                "%ld(%.2f%%) is 8-15, %ld(%.2f%%) is 16-31, %ld(%.2f%%) is 32-63, %ld(%.2f%%) > 63\n",
                acc[0], acc[0] * 100.0 / num_vec,
                acc[1], acc[1] * 100.0 / num_vec,
                acc[2], acc[2] * 100.0 / num_vec,
                acc[3], acc[3] * 100.0 / num_vec,
                acc[4], acc[4] * 100.0 / num_vec,
                acc[5], acc[5] * 100.0 / num_vec,
                acc[6], acc[6] * 100.0 / num_vec,
                acc[7], acc[7] * 100.0 / num_vec);
        if (ll == ll_err) ret = -1;
    }

    {
        int ll = ll_info;
        int gh = this->_gh2 * this->_ratio * this->_ratio * 0.5;
        double gh_ratio[19] = {1.00, 1.02, 1.05, 1.10, 1.11, 1.12, 1.13, 1.14, sqrt(4./3.), 1.17, 
                               1.19, 1.22, 1.25, 1.30, 1.35, 1.40, 1.50, 2.00, 3.00};
        int64_t gh_stat[20] = {};
        int ptr = 0;
        int th = gh_ratio[0] * gh_ratio[0] * gh;
        for (int i = 0; i < 131072; i++) {
            if (i > th) {
                ptr++;
                if (ptr < 19) th = gh_ratio[ptr] * gh_ratio[ptr] * gh;
                else th = 131072;
            }
            gh_stat[ptr] += norm_stat[i];
        }

        if (gh < 10000 || gh > 50000) ll = ll_warn;
        if (norm_stat[131071] > 0.1 * num_vec) ll = ll_warn;
        if (norm_stat[131071] > 0.5 * num_vec) ll = ll_err;
        for (int i = 0; i < 19; i++) {
            if (gh_stat[i] > num_vec * pow(gh_ratio[i], CSD) * 2) ll = ll_warn;
            if (gh_stat[i] > num_vec * pow(gh_ratio[i], CSD) * 10) ll = ll_err;
        }
        LOG(ll, "================= norm stat =================\n"
                "radius\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t\n"
                "#vec\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t\t\n"
                "radius\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t res\n"
                "#vec\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t\t\n",
                gh_ratio[0], gh_ratio[1], gh_ratio[2], gh_ratio[3], gh_ratio[4], gh_ratio[5], gh_ratio[6], gh_ratio[7], gh_ratio[8], gh_ratio[9],
                gh_stat[0], gh_stat[1], gh_stat[2], gh_stat[3], gh_stat[4], gh_stat[5], gh_stat[6], gh_stat[7], gh_stat[8], gh_stat[9], 
                gh_ratio[10], gh_ratio[11], gh_ratio[12], gh_ratio[13], gh_ratio[14], gh_ratio[15], gh_ratio[16], gh_ratio[17], gh_ratio[18],
                gh_stat[10], gh_stat[11], gh_stat[12], gh_stat[13], gh_stat[14], gh_stat[15], gh_stat[16], gh_stat[17], gh_stat[18], gh_stat[19]);
        if (ll == ll_err) ret = -1;
    }

    {
        int ll = ll_info;
        int gh = this->_gh2 * this->_ratio * this->_ratio * 0.25;
        double gh_ratio[19] = {1.00, 1.02, 1.05, 1.10, 1.11, 1.12, 1.13, 1.14, sqrt(4./3.), 1.17, 
                               1.19, 1.22, 1.25, 1.30, 1.35, 1.40, 1.50, 2.00, 3.00};
        int64_t gh_stat[20] = {};
        int ptr = 0;
        int th = gh_ratio[0] * gh_ratio[0] * gh;
        for (int i = 0; i < 65536; i++) {
            if (i > th) {
                ptr++;
                if (ptr < 19) th = gh_ratio[ptr] * gh_ratio[ptr] * gh;
                else th = 65536;
            }
            gh_stat[ptr] += score_stat64[i];
        }
        if (gh < 5000 || gh > 25000) ll = ll_warn;
        if (score_stat64[65535] > 0.1 * num_vec) ll = ll_warn;
        if (score_stat64[65535] > 0.5 * num_vec) ll = ll_err;
        for (int i = 0; i < 19; i++) {
            if (gh_stat[i] > num_vec * pow(gh_ratio[i], CSD) * 5) ll = ll_warn;
            if (gh_stat[i] > num_vec * pow(gh_ratio[i], CSD) * 50) ll = ll_err;
        }
        LOG(ll, "================= score stat =================\n"
                "radius\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t\n"
                "#vec\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t\t\n"
                "radius\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t%.2f\t\t res\n"
                "#vec\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t%12ld\t\t\n",
                gh_ratio[0], gh_ratio[1], gh_ratio[2], gh_ratio[3], gh_ratio[4], gh_ratio[5], gh_ratio[6], gh_ratio[7], gh_ratio[8], gh_ratio[9],
                gh_stat[0], gh_stat[1], gh_stat[2], gh_stat[3], gh_stat[4], gh_stat[5], gh_stat[6], gh_stat[7], gh_stat[8], gh_stat[9], 
                gh_ratio[10], gh_ratio[11], gh_ratio[12], gh_ratio[13], gh_ratio[14], gh_ratio[15], gh_ratio[16], gh_ratio[17], gh_ratio[18],
                gh_stat[10], gh_stat[11], gh_stat[12], gh_stat[13], gh_stat[14], gh_stat[15], gh_stat[16], gh_stat[17], gh_stat[18], gh_stat[19]);
        if (ll == ll_err) ret = -1;
    }
    
    for (int i = 0; i < num_devices; i++) CHECK_CUDA_ERR(cudaFree(local_data[i]));
    free(norm_stat);
    free(score_stat64);
    
    lg_report();
    lg_exit();

    return ret;
    
    #undef LOG
}

#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <sys/select.h>
#include <dirent.h>
#include <cstring>

struct load_ckpfcher_t {
    static constexpr int pfch_ahead = 32;
    static constexpr int tail_stop = 128;

    load_ckpfcher_t(Pool_hd_t *pool, int *exp_left) {
        this->pwc_manager = pool->pwc_manager;
        this->exp_left = exp_left;
        pthread_spin_init(&lock, PTHREAD_PROCESS_SHARED);
        std::fill(std::begin(pfch_id), std::end(pfch_id), -1);

        if (exp_left[0] >= tail_stop) {
            for (int i = 0; i < pfch_ahead; i++) {
                pfch_id[i] = pwc_manager->create_chunk();
                pwc_manager->prefetch(pfch_id[i]);
            }
        }
    }

    ~load_ckpfcher_t() {
        pthread_spin_destroy(&lock);
    }

    chunk_t *pop() {
        int to_pfch_id = -1;
        pthread_spin_lock(&lock);
        int ret_id = pfch_id[curr_pos];
        if (ret_id == -1) {
            pthread_spin_unlock(&lock);
            ret_id = pwc_manager->create_chunk();
            return pwc_manager->fetch(ret_id);
        }
        if (exp_left[0] >= tail_stop) {
            pfch_id[curr_pos] = pwc_manager->create_chunk();
            to_pfch_id = pfch_id[curr_pos];
        } else pfch_id[curr_pos] = -1;
        curr_pos = (curr_pos + 1) % pfch_ahead;
        pthread_spin_unlock(&lock);

        chunk_t *ret = pwc_manager->fetch(ret_id);
        if (to_pfch_id >= 0) pwc_manager->prefetch(to_pfch_id);
        
        return ret;
    }
    
    int curr_pos = 0;
    int pfch_id[pfch_ahead];
    
    int *exp_left = NULL;
    pthread_spinlock_t lock;
    pwc_manager_t *pwc_manager;
};

int Pool_hd_t::canonicalize_records() {
    pwc_manager->wait_work();
    if (_pwc_hbm_context_flush_required()) {
        hd_operation_timer timer("context_durable_flush", CSD, index_l, index_r);
        pwc_manager->flush();
    }
    _pwc_hbm_reset();
    uint64_t coeff[vec_nbytes];
    for (long i = 0; i < CSD; ++i) coeff[i] = uid_table->coeff(i);
    // Rebuild UID membership from reconstructed records using the same hash.
    if (uid_table->reset_hash_function(CSD, coeff)) return -1;
    int devices;
    cudaDeviceProp properties[MAX_NUM_DEVICE];
    if (_prepare_device_prop(devices, properties)) return -1;
    local_data_t *local[MAX_NUM_DEVICE] = {};
    stream_task_template<check_traits>(devices, properties, local);
    for (int i = 0; i < devices; ++i) CHECK_CUDA_ERR(cudaFree(local[i]));
    return 0;
}

int Pool_hd_t::load(long log_level) {
    lg_init();
    const bool recovery_trace = getenv("HD_PUMP_RECOVERY_TRACE") != NULL;
    if (recovery_trace) {
        fprintf(stderr, "[pool-load] enter csd=%ld threads=%ld time=%ld\n",
                CSD, _num_threads, (long)time(NULL));
        fflush(stderr);
    }
    
    if (pwc_manager->num_chunks()) {
        lg_err("pool is not empty, nothing done.");
        lg_exit();
        return -1;
    }

    int num_devices;
    cudaDeviceProp device_props[MAX_NUM_DEVICE];
    if (_prepare_device_prop(num_devices, device_props)) {
        lg_err("no device detected, nothing done.");
        lg_exit();
        return -1;
    }

    pwc_manager->wait_work();
    if (CSD > 120) {
        long target_cached_chunks = __pwc_between_sieve_target(pwc_manager->base_max_cached_chunks());
        if (pwc_manager->max_cached_chunks() != target_cached_chunks) {
            pwc_manager->set_max_cached_chunks(target_cached_chunks);
        }
    }

    // Unified single-file flat pool fast load (.pool/unified.meta + .pool/pool_unified.bin):
    // zero per-chunk directory scan or open/close syscalls; parallel O_DIRECT pread().
    unified_pool_meta_t uni_meta{};
    if (ONE_TIME_IO && read_unified_pool_meta(".pool/unified.meta", &uni_meta)) {
        if ((long)uni_meta.index_l != index_l || (long)uni_meta.index_r != index_r ||
            (long)uni_meta.csd != CSD || uni_meta.basis_hash != basis_hash ||
            uni_meta.num_chunks == 0) {
            lg_err("[unified-load] metadata mismatch: meta=[%d,%d] csd=%d hash=%lx chunks=%lu vs pool=[%ld,%ld] csd=%ld hash=%lx",
                   uni_meta.index_l, uni_meta.index_r, uni_meta.csd, (unsigned long)uni_meta.basis_hash,
                   (unsigned long)uni_meta.num_chunks, index_l, index_r, CSD, (unsigned long)basis_hash);
            lg_exit();
            return -1;
        }
        const size_t exp_bytes = 4096ULL + (size_t)chunk_max_nvecs * (size_t)(14 + CSD);
        if (exp_bytes > (size_t)uni_meta.slot_bytes) {
            lg_err("[unified-load] exp_bytes %zu > meta.slot_bytes %lu", exp_bytes, (unsigned long)uni_meta.slot_bytes);
            lg_exit();
            return -1;
        }
        if (pwc_manager->unified_fd() < 0) {
            if (pwc_manager->enable_unified_flat(".pool/pool_unified.bin", (size_t)uni_meta.slot_bytes,
                                                 pwc_manager->is_unified_read_only(), false) != 0) {
                lg_exit();
                return -1;
            }
        }
        const int uni_fd = pwc_manager->unified_fd();
        const long nchunks = (long)uni_meta.num_chunks;
        const size_t slot_bytes = (size_t)uni_meta.slot_bytes;
        const long max_resident_chunks = std::min(nchunks, pwc_manager->max_cached_chunks());
        const long required_arena_chunks = max_resident_chunks + 256;
        const long arena_chunks = _ensure_regular_chunk_capacity(required_arena_chunks);
        if (arena_chunks < required_arena_chunks) {
            lg_err("[unified-load] host chunk arena growth failed: capacity %ld, required %ld",
                   arena_chunks, required_arena_chunks);
            lg_exit();
            return -1;
        }
        auto fl_t0 = std::chrono::steady_clock::now();
        const size_t hdr_bytes = 12ULL + (size_t)chunk_max_nvecs * sizeof(uint16_t);
        const size_t hdr_aligned_bytes = ((hdr_bytes + 4095ULL) / 4096ULL) * 4096ULL;
        const long ram_chunks = pwc_manager->prepare_partial_restore(nchunks);
        for (int i = 0; i < 65536; i++) score_stat[i] = 0U;
        std::atomic<long> total_vecs{0};
        std::atomic<int> failed{0};
        int nthr = 24;
        const char *fl_thr_env = getenv("HD_FAST_LOAD_THREADS");
        if (fl_thr_env && atoi(fl_thr_env) > 0) nthr = atoi(fl_thr_env);
        pthread_spinlock_t uni_stat_lock;
        pthread_spin_init(&uni_stat_lock, PTHREAD_PROCESS_SHARED);
        #pragma omp parallel num_threads(nthr)
        {
            std::vector<uint64_t> local_stat(65536, 0);
            void *raw_hdr = nullptr;
            if (posix_memalign(&raw_hdr, 4096, hdr_aligned_bytes) != 0) abort();
            char *hdr_buf = reinterpret_cast<char *>(raw_hdr);
            #pragma omp for schedule(dynamic, 64)
            for (long id = 0; id < nchunks; id++) {
                if (failed.load(std::memory_order_relaxed)) continue;
                const off_t base_off = (off_t)id * (off_t)slot_bytes;
                chunk_t *dst_chunk = pwc_manager->partial_restore_slot(id);
                if (dst_chunk) {
                    char *meta_data = ((char *)dst_chunk->score) - 12;
                    size_t off = 0;
                    while (off < exp_bytes) {
                        ssize_t n = pread(uni_fd, meta_data + off, exp_bytes - off, base_off + (off_t)off);
                        if (n < 0 && errno == EINTR) continue;
                        if (n <= 0) break;
                        off += (size_t)n;
                    }
                    if (off < 4096ULL + (size_t)chunk_max_nvecs * 14ULL ||
                        *((uint8_t *)(&meta_data[10])) != index_l ||
                        *((uint8_t *)(&meta_data[11])) != index_r ||
                        *((uint64_t *)(&meta_data[2])) != basis_hash) {
                        failed.store(1);
                        continue;
                    }
                    uint16_t disk_cnt = *((uint16_t *)(&meta_data[0]));
                    if (disk_cnt == 0 || disk_cnt > chunk_max_nvecs) {
                        failed.store(1);
                        continue;
                    }
                    int read_vecs = (int)((off - 4096ULL - (size_t)chunk_max_nvecs * 14ULL) / (size_t)CSD);
                    if (read_vecs > chunk_max_nvecs) read_vecs = chunk_max_nvecs;
                    if (read_vecs < chunk_max_nvecs) {
                        memset(dst_chunk->norm + read_vecs, 0, (chunk_max_nvecs - read_vecs) * sizeof(int32_t));
                        memset(dst_chunk->score + read_vecs, 0, (chunk_max_nvecs - read_vecs) * sizeof(uint16_t));
                    }
                    dst_chunk->size = 0;
                    for (int j = 0; j < read_vecs; j++) {
                        if (dst_chunk->score[j]) dst_chunk->size++;
                    }
                    if (dst_chunk->size != disk_cnt) {
                        failed.store(1);
                        continue;
                    }
                    _normalize_chunk(dst_chunk, CSD);
                    for (int j = 0; j < dst_chunk->size; j++) local_stat[dst_chunk->score[j]]++;
                    total_vecs.fetch_add(dst_chunk->size, std::memory_order_relaxed);
                } else {
                    size_t off = 0;
                    while (off < hdr_aligned_bytes) {
                        ssize_t n = pread(uni_fd, hdr_buf + off, hdr_aligned_bytes - off, base_off + (off_t)off);
                        if (n < 0 && errno == EINTR) continue;
                        if (n <= 0) break;
                        off += (size_t)n;
                    }
                    if (off < hdr_bytes ||
                        *((uint8_t *)(&hdr_buf[10])) != index_l ||
                        *((uint8_t *)(&hdr_buf[11])) != index_r ||
                        *((uint64_t *)(&hdr_buf[2])) != basis_hash) {
                        failed.store(1);
                        continue;
                    }
                    uint16_t disk_cnt = *((uint16_t *)(&hdr_buf[0]));
                    if (disk_cnt == 0 || disk_cnt > chunk_max_nvecs) {
                        failed.store(1);
                        continue;
                    }
                    const uint16_t *sc = (const uint16_t *)(hdr_buf + 12);
                    int nonzero = 0;
                    for (int j = 0; j < chunk_max_nvecs; j++) {
                        if (sc[j]) { local_stat[sc[j]]++; nonzero++; }
                    }
                    if (nonzero != disk_cnt) {
                        failed.store(1);
                        continue;
                    }
                    pwc_manager->set_partial_disk_size(id, disk_cnt);
                    total_vecs.fetch_add(disk_cnt, std::memory_order_relaxed);
                }
            }
            free(raw_hdr);
            pthread_spin_lock(&uni_stat_lock);
            for (int s = 0; s < 65536; s++) score_stat[s] += local_stat[s];
            pthread_spin_unlock(&uni_stat_lock);
        }
        pthread_spin_destroy(&uni_stat_lock);
        if (!failed.load()) {
            pwc_manager->publish_partial_restore();
            double fl_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fl_t0).count();
            double gb = ((double)ram_chunks * (double)exp_bytes +
                         (double)(nchunks - ram_chunks) * (double)hdr_aligned_bytes) / 1e9;
            fprintf(stderr, "[unified-load] %ld chunks (%ld ram + %ld disk, %ld vecs, %.2f GB read) in %.2fs (%.2f GB/s, %d threads, ro=%d)\n",
                    nchunks, ram_chunks, nchunks - ram_chunks, total_vecs.load(), gb, fl_s,
                    gb / (fl_s > 1e-6 ? fl_s : 1e-6), nthr, (int)pwc_manager->is_unified_read_only());
            lg_info("%ld vectors unified-loaded to %ld chunks (%ld ram) in %.2fs (%.2f GB/s)",
                    total_vecs.load(), nchunks, ram_chunks, fl_s, gb / (fl_s > 1e-6 ? fl_s : 1e-6));
            lg_exit();
            return 0;
        }
        fprintf(stderr, "[unified-load] verification failed; aborting\n");
        pwc_manager->abort_partial_restore();
        lg_exit();
        return -1;
    }

    constexpr uint32_t _id_processing = 0x80000000;

    std::vector<std::string> wrong_name;
    int32_t *exist_ids_ptr;
    int32_t exist_ids_size;
    std::vector<int32_t> exist_ids;
    std::vector<int32_t> wrong_hash;
    std::vector<int32_t> wrong_context;
    std::vector<int32_t> wrong_format;
    int max_available_id = -1;
    pthread_spinlock_t lock;
    pthread_spinlock_t stat_lock;
    pthread_spin_init(&lock, PTHREAD_PROCESS_SHARED);
    pthread_spin_init(&stat_lock, PTHREAD_PROCESS_SHARED);

    #if MULTI_SSD
    char protect_prefix[32];
    for (int I = 0; I < hw::ssd_num; I++)
    #else
    char dir[32];
    char protect_prefix[32];
    #endif
    {   
        // get all possible file names
        #if MULTI_SSD
        char dir[256];
        snprintf(dir, sizeof(dir), "%s/%s", pwc_manager->dir(), hw::ssd_name_list[I]);
        #else
        memcpy(dir, pwc_manager->prefix(), 32);
        for (int i = strlen(dir) - 1; i >= 0; i--) {
            if (dir[i] == '/') {
                dir[i] = '\0';
                break;
            }
        }
        #endif

        DIR* dirp = opendir(dir);
        if (!dirp) {
            pthread_spin_destroy(&lock);
            pthread_spin_destroy(&stat_lock);
            lg_err("opendir failed, %s", strerror(errno));
            lg_exit();
            return -1;
        }

        #if MULTI_SSD
        const int exp_len = strlen(pwc_manager->pfx()) + 6;
        #else
        const int dir_len = strlen(dir);
        const int exp_len = strlen(pwc_manager->prefix()) + 6 - dir_len - 1;
        #endif
        struct dirent* entry;
        while ((entry = readdir(dirp)) != NULL) {
            if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
                continue;
            }
            int len = strlen(entry->d_name);
            #if MULTI_SSD
            if (len != exp_len) wrong_name.push_back(std::string(hw::ssd_name_list[I]) + "/" + std::string(entry->d_name));
            #else
            if (len != exp_len) wrong_name.push_back(std::string(entry->d_name));
            #endif
            else {
                int format_ok = 1;
                int id = 0;
                for (int i = 0; i < exp_len - 6; i++) {
                    #if MULTI_SSD
                    if (entry->d_name[i] != pwc_manager->pfx()[i]) format_ok = 0;
                    #else
                    if (entry->d_name[i] != pwc_manager->prefix()[dir_len + 1 + i]) format_ok = 0;
                    #endif
                }
                for (int i = 0; i < 6; i++) {
                    if (entry->d_name[exp_len - 6 + i] >= 'a' && entry->d_name[exp_len - 6 + i] <= 'f') id += (entry->d_name[exp_len - 6 + i] - 'a' + 10) << (4 * (5 - i));
                    else if (entry->d_name[exp_len - 6 + i] >= '0' && entry->d_name[exp_len - 6 + i] <= '9') id += (entry->d_name[exp_len - 6 + i] - '0') << (4 * (5 - i));
                    else format_ok = 0;
                }
                #if MULTI_SSD
                if (strcmp(hw::ssd_name(id), hw::ssd_name_list[I])) format_ok = 0;
                #endif
                if (format_ok) exist_ids.push_back(id);
                #if MULTI_SSD
                else wrong_name.push_back(std::string(hw::ssd_name_list[I]) + "/" + std::string(entry->d_name));
                #else
                else wrong_name.push_back(std::string(entry->d_name));
                #endif
            }
        }

        closedir(dirp);
        #if MULTI_SSD
    }
        #endif
        
        std::sort(exist_ids.begin(), exist_ids.end(), std::greater<int32_t>());
        exist_ids_ptr = exist_ids.data();
        exist_ids_size = exist_ids.size();
        if (recovery_trace) {
            fprintf(stderr, "[pool-load] discovery complete files=%d wrong_names=%zu time=%ld\n",
                    exist_ids_size, wrong_name.size(), (long)time(NULL));
            fflush(stderr);
        }

        time_t now = time(NULL);
        struct tm *local_time = localtime(&now);
        strftime(protect_prefix, sizeof(protect_prefix), "PROTECTED-%Y-%m-%d-%H-%M-%S", local_time);
    #if !MULTI_SSD
    }
    #endif

    #if ENABLE_PROFILING
    logger->ev_total_chunks = exist_ids_size;
    logger->num_thread = this->_num_threads;
    #endif

    typedef check_traits traits;
    constexpr int taskChunks = traits::taskChunks;
    constexpr int taskVecs = traits::taskVecs;

    // Recovery creates output chunks while the input is still being read.
    // The A100 profile starts with a 64-GiB pinned arena; exhausting it makes
    // every worker wait in chunk_arena_t::allocate() with no worker left to
    // release a slot.  Grow once, before starting any recovery workers.
    const long max_resident_chunks = std::min((long)exist_ids.size(),
        pwc_manager->max_cached_chunks());
    const long required_arena_chunks = max_resident_chunks +
        2 * _num_threads * taskChunks + load_ckpfcher_t::pfch_ahead + 256;
    const long arena_chunks = _ensure_regular_chunk_capacity(required_arena_chunks);
    if (recovery_trace) {
        fprintf(stderr, "[pool-load] arena capacity=%ld required=%ld time=%ld\n",
                arena_chunks, required_arena_chunks, (long)time(NULL));
        fflush(stderr);
    }
    if (arena_chunks < required_arena_chunks) {
        lg_err("host chunk arena growth failed: capacity %ld, required %ld",
               arena_chunks, required_arena_chunks);
        pthread_spin_destroy(&lock);
        pthread_spin_destroy(&stat_lock);
        lg_exit();
        return -1;
    }

    // Opt-in fast direct NVMe load (HD_FAST_LOAD=1): skips GPU norm/score/UID
    // recomputation and UidTable insertion for contiguous checkpoints. Loads
    // pinned chunks directly into Zone-0 RAM via O_DIRECT and leaves unpinned
    // chunks on disk (reading only their 16 KiB header+score).
    const char *fast_load_env = getenv("HD_FAST_LOAD");
    if (fast_load_env && atoi(fast_load_env) != 0 && ONE_TIME_IO &&
        !exist_ids.empty() && wrong_name.empty()) {
        bool contiguous = ((long)exist_ids.size() == (long)exist_ids[0] + 1);
        for (size_t i = 0; contiguous && i < exist_ids.size(); i++) {
            if (exist_ids[i] != (int32_t)(exist_ids.size() - 1 - i)) contiguous = false;
        }
        if (contiguous) {
            auto fl_t0 = std::chrono::steady_clock::now();
            const long nchunks = (long)exist_ids.size();
            const size_t exp_bytes = 4096ULL + (size_t)chunk_max_nvecs * (size_t)(14 + CSD);
            const size_t hdr_bytes = 12ULL + (size_t)chunk_max_nvecs * sizeof(uint16_t);
            const long ram_chunks = pwc_manager->prepare_partial_restore(nchunks);
            for (int i = 0; i < 65536; i++) score_stat[i] = 0U;
            std::atomic<long> total_vecs{0};
            std::atomic<int> failed{0};
            int nthr = 24;
            const char *fl_thr_env = getenv("HD_FAST_LOAD_THREADS");
            if (fl_thr_env && atoi(fl_thr_env) > 0) nthr = atoi(fl_thr_env);
            #pragma omp parallel num_threads(nthr)
            {
                std::vector<uint64_t> local_stat(65536, 0);
                std::vector<char> hdr_buf(hdr_bytes);
                #pragma omp for schedule(dynamic, 64)
                for (long id = 0; id < nchunks; id++) {
                    if (failed.load(std::memory_order_relaxed)) continue;
                    char chunk_filename[256];
                    #if MULTI_SSD
                    snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s/%s%06lx",
                             pwc_manager->dir(), hw::ssd_name(id), pwc_manager->pfx(), id);
                    #else
                    snprintf(chunk_filename, sizeof(chunk_filename), "%s%06lx",
                             pwc_manager->prefix(), id);
                    #endif
                    chunk_t *dst_chunk = pwc_manager->partial_restore_slot(id);
                    if (dst_chunk) {
                        char *meta_data = ((char *)dst_chunk->score) - 12;
                        int fd = open(chunk_filename, O_RDONLY | O_DIRECT);
                        if (fd < 0) fd = open(chunk_filename, O_RDONLY);
                        if (fd < 0) { failed.store(1); continue; }
                        size_t off = 0;
                        while (off < exp_bytes) {
                            ssize_t n = read(fd, meta_data + off, exp_bytes - off);
                            if (n < 0 && errno == EINTR) continue;
                            if (n <= 0) break;
                            off += (size_t)n;
                        }
                        close(fd);
                        if (off < 4096ULL + (size_t)chunk_max_nvecs * 14ULL ||
                            *((uint8_t *)(&meta_data[10])) != index_l ||
                            *((uint8_t *)(&meta_data[11])) != index_r ||
                            *((uint64_t *)(&meta_data[2])) != basis_hash) {
                            failed.store(1);
                            continue;
                        }
                        uint16_t disk_cnt = *((uint16_t *)(&meta_data[0]));
                        if (disk_cnt == 0 || disk_cnt > chunk_max_nvecs) {
                            failed.store(1);
                            continue;
                        }
                        int read_vecs = (int)((off - 4096ULL - (size_t)chunk_max_nvecs * 14ULL) / (size_t)CSD);
                        if (read_vecs > chunk_max_nvecs) read_vecs = chunk_max_nvecs;
                        if (read_vecs < chunk_max_nvecs) {
                            memset(dst_chunk->norm + read_vecs, 0, (chunk_max_nvecs - read_vecs) * sizeof(int32_t));
                            memset(dst_chunk->score + read_vecs, 0, (chunk_max_nvecs - read_vecs) * sizeof(uint16_t));
                        }
                        dst_chunk->size = 0;
                        for (int j = 0; j < read_vecs; j++) {
                            if (dst_chunk->score[j]) dst_chunk->size++;
                        }
                        if (dst_chunk->size != disk_cnt) {
                            failed.store(1);
                            continue;
                        }
                        _normalize_chunk(dst_chunk, CSD);
                        for (int j = 0; j < dst_chunk->size; j++) local_stat[dst_chunk->score[j]]++;
                        total_vecs.fetch_add(dst_chunk->size, std::memory_order_relaxed);
                    } else {
                        int fd = open(chunk_filename, O_RDONLY);
                        if (fd < 0) { failed.store(1); continue; }
                        size_t off = 0;
                        while (off < hdr_bytes) {
                            ssize_t n = read(fd, hdr_buf.data() + off, hdr_bytes - off);
                            if (n < 0 && errno == EINTR) continue;
                            if (n <= 0) break;
                            off += (size_t)n;
                        }
                        close(fd);
                        if (off < hdr_bytes ||
                            *((uint8_t *)(&hdr_buf[10])) != index_l ||
                            *((uint8_t *)(&hdr_buf[11])) != index_r ||
                            *((uint64_t *)(&hdr_buf[2])) != basis_hash) {
                            failed.store(1);
                            continue;
                        }
                        uint16_t disk_cnt = *((uint16_t *)(&hdr_buf[0]));
                        if (disk_cnt == 0 || disk_cnt > chunk_max_nvecs) {
                            failed.store(1);
                            continue;
                        }
                        const uint16_t *sc = (const uint16_t *)(hdr_buf.data() + 12);
                        int nonzero = 0;
                        for (int j = 0; j < chunk_max_nvecs; j++) {
                            if (sc[j]) { local_stat[sc[j]]++; nonzero++; }
                        }
                        if (nonzero != disk_cnt) {
                            failed.store(1);
                            continue;
                        }
                        pwc_manager->set_partial_disk_size(id, disk_cnt);
                        total_vecs.fetch_add(disk_cnt, std::memory_order_relaxed);
                    }
                }
                pthread_spin_lock(&stat_lock);
                for (int s = 0; s < 65536; s++) score_stat[s] += local_stat[s];
                pthread_spin_unlock(&stat_lock);
            }
            if (!failed.load()) {
                pwc_manager->publish_partial_restore();
                double fl_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fl_t0).count();
                double gb = (double)ram_chunks * (double)exp_bytes / 1e9;
                fprintf(stderr, "[fast-load] %ld chunks (%ld ram + %ld disk, %ld vecs, %.1f GB read) in %.2fs (%.2f GB/s, %d threads)\n",
                        nchunks, ram_chunks, nchunks - ram_chunks, total_vecs.load(), gb, fl_s, gb / (fl_s > 1e-6 ? fl_s : 1e-6), nthr);
                lg_info("%ld vectors fast-loaded to %ld chunks (%ld ram) in %.2fs (%.2f GB/s)",
                        total_vecs.load(), nchunks, ram_chunks, fl_s, gb / (fl_s > 1e-6 ? fl_s : 1e-6));
                pthread_spin_destroy(&lock);
                pthread_spin_destroy(&stat_lock);
                lg_exit();
                return 0;
            }
            fprintf(stderr, "[fast-load] verification failed; aborting\n");
            pwc_manager->abort_partial_restore();
            pthread_spin_destroy(&lock);
            pthread_spin_destroy(&stat_lock);
            lg_exit();
            return -1;
        }
    }

    ut_checker_t ut_checker(ut_checker_t::type_others, this, uid_table, pwc_manager);

    ut_checker.set_exp_batch(exist_ids_size * ut_checker_t::default_batch_ratio);
    ut_checker.set_max_available_id(&max_available_id);
    ut_checker.set_score_stat(score_stat, stat_lock);

    for (int i = 0; i < 65536; i++) score_stat[i] = 0U;

    local_data_t *local_data[MAX_NUM_DEVICE];
    for (int i = 0; i < num_devices; i++) {
        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[i]));
        traits::prep_device_local_data(local_data[i], this);
    }
    load_ckpfcher_t ckpfcher(this, &exist_ids_size);
    std::atomic<long> recovered_chunks{0};
    std::atomic<long> selected_chunks{0};
    std::atomic<long> disk_ready_chunks{0};
    std::atomic<long> output_reserved_chunks{0};
    std::atomic<long> gpu_launched_chunks{0};
    std::atomic<long> gpu_ready_chunks{0};
    std::atomic<long> uid_handoff_chunks{0};
    std::atomic<bool> recovery_monitor_stop{false};
    std::thread recovery_monitor;
    if (recovery_trace) {
        recovery_monitor = std::thread([&]() {
            while (!recovery_monitor_stop.load()) {
                for (int i = 0; i < 30 && !recovery_monitor_stop.load(); i++)
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                if (recovery_monitor_stop.load()) break;
                fprintf(stderr, "[pool-load] heartbeat selected=%ld disk_ready=%ld "
                        "output_reserved=%ld gpu_launched=%ld gpu_ready=%ld "
                        "uid_handoff=%ld recovered=%ld/%zu cache_limit=%ld time=%ld\n",
                        selected_chunks.load(), disk_ready_chunks.load(),
                        output_reserved_chunks.load(), gpu_launched_chunks.load(),
                        gpu_ready_chunks.load(), uid_handoff_chunks.load(),
                        recovered_chunks.load(), exist_ids.size(),
                        pwc_manager->max_cached_chunks(), (long)time(NULL));
                fflush(stderr);
            }
        });
    }
    if (recovery_trace) {
        fprintf(stderr, "[pool-load] workers begin devices=%d time=%ld\n",
                num_devices, (long)time(NULL));
        fflush(stderr);
    }

    #pragma omp parallel for num_threads(_num_threads)
    for (long thread = 0; thread < _num_threads; thread++) {
        const int device_ptr = hw::gpu_ptr(thread, _num_threads);
        CHECK_CUDA_ERR(cudaSetDevice(hw::gpu_id_list[device_ptr]));

        traits::init_shared_mem_limit();

        cudaStream_t stream;
        traits::stream_with_l2_holder_t 
        l2_holder(stream, local_data[device_ptr]->b_full, traits::b_full_active_nbytes);

        int8_t *h_buffer, *d_buffer, *pack_buffer;
        uint16_t *h_buffer_score; int32_t *h_buffer_norm; uint64_t *h_buffer_u;
        traits::pool_hd_buffer_holder_t 
        buffer_holder(thread, stream, d_buffer, pack_buffer, h_buffer, h_buffer_score, h_buffer_norm, h_buffer_u);

        chunk_t working_chunk[taskChunks];
        for (int i = 0; i < taskChunks; i++) _malloc_chunk(&working_chunk[i]);

        #if ENABLE_PROFILING
        cudaEvent_t ev[taskChunks * 2 + 5];
        for (int i = 0; i < taskChunks * 2 + 5; i++) CHECK_CUDA_ERR(cudaEventCreate(&ev[i]));
        #endif

        for (;;) {
            int task_chunks = 0, task_vecs = 0;
            uint64_t ld_stall_us = 0;
            while (task_chunks < taskChunks) {
                int32_t ptr, id = -1;
                pthread_spin_lock(&lock);
                while (exist_ids_size > 0) {
                    if (exist_ids_ptr[exist_ids_size - 1] == -1) exist_ids_size--;
                    else break;
                }
                for (int i = exist_ids_size - 1; i >= 0; i--) {
                    if ((exist_ids_ptr[i] & _id_processing) == 0) {
                        id = exist_ids[i];
                        ptr = i;
                        exist_ids[i] |= _id_processing;
                        break;
                    }
                }
                if (exist_ids_size == 0) max_available_id = 0xfffffff;
                else max_available_id = (exist_ids_ptr[exist_ids_size - 1] & 0x7fffffff) - 1 > max_available_id ? 
                                        (exist_ids_ptr[exist_ids_size - 1] & 0x7fffffff) - 1 : max_available_id;                
                pthread_spin_unlock(&lock);

                if (id != -1) {
                    if (recovery_trace) selected_chunks.fetch_add(1);
                    char chunk_filename[256];
                    #if MULTI_SSD
                    snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s/%s%06x", pwc_manager->dir(), 
                                hw::ssd_name(id), pwc_manager->pfx(), id);
                    #else
                    snprintf(chunk_filename, sizeof(chunk_filename), "%s%06x", pwc_manager->prefix(), id);
                    #endif
                    chunk_t *dst_chunk = &working_chunk[task_chunks];

                    int read_vecs, read_bytes;

                    struct timeval ld_start, ld_end;
                    gettimeofday(&ld_start, NULL);
                    #if ONE_TIME_IO
                    char *meta_data = ((char *)dst_chunk->score) - 12;
                    #else
                    char meta_data[12];
                    #endif
                    // Pool discovery/recovery is a one-shot path.  Buffered I/O
                    // is more portable here (notably through checkpoint
                    // symlinks); the hot cache loader retains O_DIRECT.
                    int fd = open(chunk_filename, O_RDONLY);
                    if (fd == -1) {
                        if (errno != ENOENT) lg_err("open %s failed, %s, ignored", chunk_filename, strerror(errno));
                        goto pool_load_id_process_end;
                    }

                    #define FAIL_DUETO(_reason) do {    \
                        pthread_spin_lock(&lock);       \
                        _reason.push_back(id);          \
                        pthread_spin_unlock(&lock);     \
                        goto pool_load_id_process_end;  \
                    } while (0)
                    
                    #if ONE_TIME_IO
                    // The direct-I/O layout has a full aligned metadata page,
                    // not merely the 12 meaningful header bytes.  Asking for
                    // the shorter, unaligned length makes O_DIRECT fail with
                    // EINVAL and previously made every checkpoint look empty.
                    read_bytes = read(fd, meta_data, 4096 + chunk_max_nvecs * (2 + 4 + 8 + CSD));
                    if (read_bytes < 4096 + (2 + 4 + 8) * chunk_max_nvecs) FAIL_DUETO(wrong_format);
                    #else
                    read_bytes = read(fd, meta_data, 12);
                    if (read_bytes != 12) FAIL_DUETO(wrong_format);
                    #endif
                    
                    if (*((uint8_t *)(&meta_data[10])) != index_l || 
                        *((uint8_t *)(&meta_data[11])) != index_r) FAIL_DUETO(wrong_context);

                    if (*((uint64_t *)(&meta_data[2])) != basis_hash) FAIL_DUETO(wrong_hash);

                    #if !ONE_TIME_IO
                    read_bytes = read(fd, dst_chunk->score, sizeof(uint16_t) * chunk_max_nvecs);
                    read_bytes += read(fd, dst_chunk->norm, sizeof(int32_t) * chunk_max_nvecs);
                    read_bytes += read(fd, dst_chunk->u, sizeof(uint64_t) * chunk_max_nvecs);
                    if (read_bytes < chunk_max_nvecs * (2 + 4 + 8)) FAIL_DUETO(wrong_format);
                    #endif
                    #undef FAIL_DUETO

                    #if ONE_TIME_IO
                    read_bytes -= 4096 + (2 + 4 + 8) * chunk_max_nvecs;
                    #else
                    read_bytes = read(fd, dst_chunk->vec, CSD * chunk_max_nvecs);
                    #endif
                    read_vecs = read_bytes / CSD;
                    memset(dst_chunk->norm + read_vecs, 0, (chunk_max_nvecs - read_vecs) * sizeof(int32_t));
                    memset(dst_chunk->score + read_vecs, 0, (chunk_max_nvecs - read_vecs) * sizeof(uint16_t));
                    dst_chunk->size = 0;
                    for (int i = 0; i < read_vecs; i++) {
                        if (dst_chunk->score[i]) dst_chunk->size++;
                    }
                    if (dst_chunk->size == 0) {
                        pthread_spin_lock(&lock);
                        wrong_format.push_back(id);
                        pthread_spin_unlock(&lock);
                        goto pool_load_id_process_end;
                    } else if (dst_chunk->size != *((uint16_t *)(&meta_data[0]))) {
                        lg_err("%s size validation failed, real %d, disk %d, ignored", 
                                chunk_filename, dst_chunk->size, *((uint16_t *)(&meta_data[0])));
                    }
                    gettimeofday(&ld_end, NULL);
                    ld_stall_us += (ld_end.tv_sec - ld_start.tv_sec) * 1000000ULL + 
                                   (ld_end.tv_usec - ld_start.tv_usec);
                    _normalize_chunk(dst_chunk, CSD);
                    #if ENABLE_PROFILING
                    CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2], stream));
                    #endif
                    CHECK_CUDA_ERR(cudaMemcpyAsync(pack_buffer + CSD * task_vecs, dst_chunk->vec, 
                                dst_chunk->size * CSD, cudaMemcpyHostToDevice, stream));
                    #if ENABLE_PROFILING
                    CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+1], stream));
                    #endif
                    task_vecs += dst_chunk->size;
                    task_chunks++;
                    if (recovery_trace) disk_ready_chunks.fetch_add(1);
                    close(fd);
                    exist_ids[ptr] = -1;
                    continue;
                    
                    pool_load_id_process_end:
                    #if ENABLE_PROFILING
                    logger->ev_total_chunks--;
                    #endif
                    if (fd != -1) close(fd);
                    char old_filename[256];
                    char new_filename[256+32];
                    #if MULTI_SSD
                    snprintf(old_filename, sizeof(old_filename), "%s/%s/%s%06x", pwc_manager->dir(), 
                                hw::ssd_name(id), pwc_manager->pfx(), id);
                    snprintf(new_filename, sizeof(new_filename), "%s/%s/%s%s%06x", pwc_manager->dir(), 
                                hw::ssd_name(id), protect_prefix, pwc_manager->pfx(), id);
                    #else
                    snprintf(old_filename, sizeof(old_filename), "%s%06x", pwc_manager->prefix(), id);
                    snprintf(new_filename, sizeof(new_filename), "%s/%s%s%06x", dir, protect_prefix, 
                                pwc_manager->prefix() + strlen(dir) + 1, id);
                    #endif
                    if (rename(old_filename, new_filename)) {
                        lg_warn("rename wrong file %s --> %s fail, %s, ignored.", old_filename, new_filename, strerror(errno));
                    }
                    exist_ids[ptr] = -1;
                    continue;
                }
                
                if (exist_ids_size == 0) break;
            }
            
            chunk_t *to_store[taskChunks];
            for (int i = 0; i * chunk_max_nvecs < task_vecs; i++) {
                to_store[i] = ckpfcher.pop();
                if (recovery_trace) output_reserved_chunks.fetch_add(1);
            }
            
            #if ENABLE_PROFILING
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+0], stream));
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, CSD, task_vecs);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+1], stream));
            if (recovery_trace) gpu_launched_chunks.fetch_add(task_chunks);
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+2], stream));
            utils_t::device_packf(stream, pack_buffer, d_buffer, CSD, task_vecs);
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+3], stream));
            for (int i = 0; i * chunk_max_nvecs < task_vecs; i++) {
                int n = (i + 1) * chunk_max_nvecs <= task_vecs ? chunk_max_nvecs : task_vecs - i * chunk_max_nvecs;
                CHECK_CUDA_ERR(cudaMemcpyAsync(to_store[i]->vec, pack_buffer + i * chunk_max_nvecs * CSD, 
                            n * CSD, cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer_score, d_buffer + taskVecs * vec_nbytes, taskVecs * 14, 
                        cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaEventRecord(ev[task_chunks*2+4], stream));
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
            float x, y, z, w;
            for (int i = 0; i < task_chunks; i++) {
                CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[2*i+0], ev[2*i+1]));
                logger->ev_h2d_us += (uint64_t) round(x * 1e3);
            }
            CHECK_CUDA_ERR(cudaEventElapsedTime(&x, ev[2*task_chunks+0], ev[2*task_chunks+1]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&y, ev[2*task_chunks+1], ev[2*task_chunks+2]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&z, ev[2*task_chunks+2], ev[2*task_chunks+3]));
            CHECK_CUDA_ERR(cudaEventElapsedTime(&w, ev[2*task_chunks+3], ev[2*task_chunks+4]));
            logger->ev_unpack_us   += (uint64_t) round(x * 1e3);
            logger->ev_kernel_us   += (uint64_t) round(y * 1e3);
            logger->ev_pack_us     += (uint64_t) round(z * 1e3);
            logger->ev_d2h_us      += (uint64_t) round(w * 1e3);
            logger->ev_h2d_nbytes  += CSD * task_vecs;
            logger->ev_d2h_nbytes  += (CSD + 14) * task_vecs;
            logger->ev_vec_nbytes  += CSD * task_vecs;
            logger->ev_curr_chunks += task_chunks;
            logger->ev_ld_stall_us += ld_stall_us;

            #else
            utils_t::device_unpackf(stream, d_buffer, pack_buffer, CSD, task_vecs);
            if (recovery_trace) gpu_launched_chunks.fetch_add(task_chunks);
            traits::launch(stream, d_buffer, task_vecs, local_data[device_ptr]);
            utils_t::device_packf(stream, pack_buffer, d_buffer, CSD, task_vecs);
            for (int i = 0; i * chunk_max_nvecs < task_vecs; i++) {
                int n = (i + 1) * chunk_max_nvecs <= task_vecs ? chunk_max_nvecs : task_vecs - i * chunk_max_nvecs;
                CHECK_CUDA_ERR(cudaMemcpyAsync(to_store[i]->vec, pack_buffer + i * chunk_max_nvecs * CSD, 
                            n * CSD, cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA_ERR(cudaMemcpyAsync(h_buffer_score, d_buffer + taskVecs * vec_nbytes, taskVecs * 14, 
                        cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
            #endif
            if (recovery_trace) gpu_ready_chunks.fetch_add(task_chunks);

            // write back
            int num_used = 0;
            for (int i = 0; i * chunk_max_nvecs < task_vecs; i++) {
                chunk_t *chunk = to_store[i];

                WRITE_BACK_TO_CHUNK(chunk);
                if (recovery_trace) uid_handoff_chunks.fetch_add(1);
                if (num_used == task_vecs) break;
            }
            if (recovery_trace && task_chunks) {
                long before = recovered_chunks.fetch_add(task_chunks);
                long after = before + task_chunks;
                if (before / 8192 != after / 8192) {
                    fprintf(stderr, "[pool-load] recovered_chunks=%ld/%zu time=%ld\n",
                            after, exist_ids.size(), (long)time(NULL));
                    fflush(stderr);
                }
            }
            if (exist_ids_size == 0) break;
        }
        
        #if ENABLE_PROFILING
        for (int i = 0; i < taskChunks * 2 + 5; i++) CHECK_CUDA_ERR(cudaEventDestroy(ev[i]));
        #endif

        for (int i = 0; i < taskChunks; i++) _free_chunk(&working_chunk[i]);
    }

    ut_checker.input_done();
    if (recovery_trace) {
        fprintf(stderr, "[pool-load] workers complete recovered_chunks=%ld time=%ld\n",
                recovered_chunks.load(), (long)time(NULL));
        fflush(stderr);
    }

    for (int i = 0; i < num_devices; i++) CHECK_CUDA_ERR(cudaFree(local_data[i]));
    pthread_spin_destroy(&lock);

    #if MULTI_SSD
    #define PRINT_DUETO(_reason, _rstr) do {                                                \
        char out_buf[4000];                                                                 \
        int len = snprintf(out_buf, sizeof(out_buf), "detected %lu %s (protected):\n",      \
                                                    _reason.size(), _rstr);                 \
        for (int i = 0; i < _reason.size(); i++) {                                          \
            if (len > 3900) {                                                               \
                len += snprintf(&out_buf[len], sizeof(out_buf) - len, "......");            \
                break;                                                                      \
            } else len += snprintf(&out_buf[len], sizeof(out_buf) - len, "%s%06x   ",       \
                                                        pwc_manager->pfx(), _reason[i]);    \
        }                                                                                   \
        lg_warn("%s", out_buf);                                                             \
    } while (0)

    #define DELETE_DUETO(_reason) do {                                                                  \
        for (int i = 0; i < _reason.size(); i++) {                                                      \
            char chunk_filename[256+32];                                                                \
            snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s/%s%s%06x", pwc_manager->dir(),      \
                    hw::ssd_name(_reason[i]), protect_prefix, pwc_manager->pfx(), _reason[i]);          \
            if (remove(chunk_filename)) lg_warn("remove wrong file %s fail, %s, ignored.",              \
                                                chunk_filename, strerror(errno));                       \
        }                                                                                               \
    } while (0)
    #else
    #define PRINT_DUETO(_reason, _rstr) do {                                                \
        char out_buf[4000];                                                                 \
        int len = snprintf(out_buf, sizeof(out_buf), "detected %lu %s (protected):\n",      \
                                                    _reason.size(), _rstr);                 \
        for (int i = 0; i < _reason.size(); i++) {                                          \
            if (len > 3900) {                                                               \
                len += snprintf(&out_buf[len], sizeof(out_buf) - len, "......");            \
                break;                                                                      \
            } else len += snprintf(&out_buf[len], sizeof(out_buf) - len, "%s%06x   ",       \
                                  pwc_manager->prefix() + strlen(dir) + 1, _reason[i]);     \
        }                                                                                   \
        lg_warn("%s", out_buf);                                                             \
    } while (0)

    #define DELETE_DUETO(_reason) do {                                                                  \
        for (int i = 0; i < _reason.size(); i++) {                                                      \
            char chunk_filename[256+32];                                                                \
            snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s%s%06x", dir, protect_prefix,        \
                                pwc_manager->prefix() + strlen(dir) + 1, _reason[i]);                   \
            if (remove(chunk_filename)) lg_warn("remove wrong file %s fail, %s, ignored.",              \
                                                chunk_filename, strerror(errno));                       \
        }                                                                                               \
    } while (0)
    #endif

    #define WAIT_CONFIRM_FOR(action) \
    do { \
        char input[8]; \
        int confirmed = 0; \
        fprintf(stderr, "Type 'confirm' to execute delete.\n"); \
        for (int i = 9; i >= 0; i--) { \
            fprintf(stderr, "\r%d", i); \
            fflush(stdout); \
            sleep(1); \
            struct timeval timeout; \
            fd_set set; \
            FD_ZERO(&set); \
            FD_SET(STDIN_FILENO, &set); \
            timeout.tv_sec = 0; \
            timeout.tv_usec = 0; \
            int rv = select(STDIN_FILENO + 1, &set, NULL, NULL, &timeout); \
            if (rv > 0) { \
                if (fgets(input, sizeof(input), stdin) != NULL) { \
                    if (strncmp(input, "confirm", 7) == 0) { \
                        confirmed = 1; \
                        break; \
                    } \
                } \
            } \
            FILE *file = fopen(".in", "r"); \
            if (file) { \
                char buffer[8]; \
                if (fgets(buffer, sizeof(buffer), file) != NULL) { \
                    if (strncmp(buffer, "confirm", 7) == 0) { \
                        confirmed = 1; \
                        fclose(file); \
                        remove(".in"); \
                        break; \
                    } \
                } \
                fclose(file); \
            } \
        } \
        if (confirmed) { \
            fprintf(stderr, "\r\033[36mCONFIRMED\033[0m\n"); \
            sleep(1); \
            action; \
        } else { \
            fprintf(stderr, "\r\033[36mNOT CONFIRMED\033[0m\n"); \
            sleep(1); \
        } \
    } while (0)

    uint64_t total_wrong = wrong_name.size() + wrong_format.size() + wrong_context.size() + wrong_hash.size();
    if (log_level == -1 && total_wrong) {
        lg_warn("detected %lu wrong name, %lu wrong format, %lu wrong context, %lu wrong hash, all deleted\n",
                                wrong_name.size(), wrong_format.size(), wrong_context.size(), wrong_hash.size());
        for (int i = 0; i < wrong_name.size(); i++) {
            char chunk_filename[256];
            #if MULTI_SSD
            snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s", pwc_manager->dir(), wrong_name[i].c_str());
            #else
            snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s", dir, wrong_name[i].c_str());
            #endif
            if (remove(chunk_filename)) {
                lg_warn("remove wrong file %s fail, %s, ignored.", chunk_filename, strerror(errno));
            }
        }
        DELETE_DUETO(wrong_format);
        DELETE_DUETO(wrong_context);
        DELETE_DUETO(wrong_hash);
    }

    if (log_level >= 0) {
        if (wrong_name.size()) {
            char out_buf[4000];
            int len = snprintf(out_buf, sizeof(out_buf), "detected %lu wrong name (protected):\n", wrong_name.size());
            for (int i = 0; i < wrong_name.size(); i++) {
                if (len > 3900) {
                    len += snprintf(&out_buf[len], sizeof(out_buf) - len, "......");
                    break;
                } else {
                    len += snprintf(&out_buf[len], sizeof(out_buf) - len, "%s   ", wrong_name[i].c_str());
                    if (len >= 4000) lg_warn("wrong name too long, truncated");
                }
            }
            lg_warn("%s", out_buf);
            if (log_level >= 1) {
                int need_delete = 0;
                WAIT_CONFIRM_FOR(need_delete = 1);
                if (need_delete) {
                    for (int i = 0; i < wrong_name.size(); i++) {
                        char chunk_filename[256];
                        #if MULTI_SSD
                        snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s", pwc_manager->dir(), wrong_name[i].c_str());
                        #else
                        snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s", dir, wrong_name[i].c_str());
                        #endif
                        if (remove(chunk_filename)) {
                            lg_warn("remove wrong file %s fail, %s, ignored.", chunk_filename, strerror(errno));
                        }
                    }
                }
            }
        }

        if (wrong_format.size()) {
            PRINT_DUETO(wrong_format, "wrong format");
            if (log_level >= 1) WAIT_CONFIRM_FOR(DELETE_DUETO(wrong_format));
        }
        if (wrong_context.size()) {
            PRINT_DUETO(wrong_context, "wrong context");
            if (log_level >= 1) WAIT_CONFIRM_FOR(DELETE_DUETO(wrong_context));
        }
        if (wrong_hash.size()) {
            PRINT_DUETO(wrong_hash, "wrong hash");
            if (log_level >= 1) WAIT_CONFIRM_FOR(DELETE_DUETO(wrong_hash));
        }
        lg_info("%ld vectors loaded to %ld chunks", pwc_manager->num_vec(), pwc_manager->num_chunks());
    }

    #undef PRINT_DUETO
    #undef DELETE_DUETO
    #undef WAIT_CONFIRM_FOR

    ut_checker.wait_work();
    if (recovery_trace) {
        recovery_monitor_stop.store(true);
        recovery_monitor.join();
    }
    if (recovery_trace) {
        fprintf(stderr, "[pool-load] uid check complete time=%ld\n", (long)time(NULL));
        fflush(stderr);
    }
    pthread_spin_destroy(&stat_lock);
    if (!exist_ids.empty() && pwc_manager->num_vec() == 0) {
        lg_err("pool recovery produced zero vectors from %zu saved chunks",
               exist_ids.size());
        lg_exit();
        return -1;
    }
    
    lg_report();
    lg_exit();

    return 0;
}

/// for dh_insert
template int Pool_hd_t::stream_task_template<pdev_traits_t<5u>>(int, cudaDeviceProp*, local_data_t**);
