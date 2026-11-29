// One real sieve phase, with no BKZ insertion or checkpoint I/O in the timer.
// Compile twice so the serial executable uses the normal weak MPI stubs.
#ifdef HD_PHASE_BENCH_MPI
#include <mpi.h>
#endif
#include <filesystem>
#include <climits>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#define main bgj_serial_benchmark_unused_main
#include "bin_hd_sieve.cu"
#undef main
#include "../include/bgj_hd.h"
#include "../include/sieve_cache_budget.h"

struct phase_bench_pool_access_t {
    static void discard(Pool_hd_t &pool) {
        pool.pwc_manager->wait_work();
        for (long id = 0; id < pool.pwc_manager->num_chunks(); ++id)
            if (pool.pwc_manager->chunk_size(id) <= Pool_hd_t::chunk_max_nvecs)
                pool.pwc_manager->release_del(id);
    }
};

struct phase_bench_heartbeat_t {
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false;
    std::thread worker;
    explicit phase_bench_heartbeat_t(long csd) {
        if (!mpi_sieve_active()) return;
        worker = std::thread([this, csd] {
            std::unique_lock<std::mutex> lock(mutex);
            while (!cv.wait_for(lock, std::chrono::seconds(60), [this] { return stop; })) {
                // Local atomics/queue telemetry only. Never call MPI here.
                const auto m = mpi_sieve_metrics();
                printf("[PHASE-BENCH heartbeat] rank=%d csd=%ld buckets=%llu "
                       "candidate_exchanges=%llu pending_bytes=%llu sent_bytes=%llu "
                       "received_bytes=%llu processed_chunks=%llu candidate_highwater=%llu "
                       "candidate_wait_s=%.3f swc_wait_s=%.3f uid_wait_s=%.3f\n",
                       mpi_sieve_rank(), csd, (unsigned long long)m.buckets,
                       (unsigned long long)m.candidate_exchanges,
                       (unsigned long long)m.pending_candidate_bytes,
                       (unsigned long long)m.sent_bytes, (unsigned long long)m.received_bytes,
                       (unsigned long long)m.processed_chunks,
                       (unsigned long long)m.candidate_highwater_bytes,
                       m.candidate_wait_ns*1e-9,m.swc_wait_ns*1e-9,m.uid_wait_ns*1e-9);
                fflush(stdout);
            }
        });
    }
    ~phase_bench_heartbeat_t() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s BASIS CSD SCRATCH\n", argv[0]); return 2; }
    int rank = 0;
#ifdef HD_PHASE_BENCH_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    if (provided < MPI_THREAD_SERIALIZED) MPI_Abort(MPI_COMM_WORLD, 2);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    namespace fs = std::filesystem;
    const fs::path input = fs::absolute(argv[1]);
    const fs::path root = fs::absolute(argv[3]);
    char *end = nullptr; const long dimension = strtol(argv[2], &end, 10);
    if (*end || dimension < 40 || dimension > Pool_hd_t::host_vec_nbytes) return 2;
    fs::create_directories(root);
    const fs::path scratch = root/("rank"+std::to_string(rank));
    // Claim our directory atomically BEFORE runtime initialization creates it
    // for rank-local logs. Never accept a pre-existing run, even if empty.
    std::error_code scratch_error;
    if (!fs::create_directory(scratch, scratch_error)) {
        fprintf(stderr, "benchmark scratch already exists or cannot be created: %s (%s)\n",
                scratch.c_str(), scratch_error ? scratch_error.message().c_str() : "existing directory");
#ifdef HD_PHASE_BENCH_MPI
        MPI_Abort(MPI_COMM_WORLD, 2);
#endif
        return 2;
    }
#ifdef HD_PHASE_BENCH_MPI
    if (mpi_sieve_runtime_init(root.c_str(), 256, false, true)) MPI_Abort(MPI_COMM_WORLD, 2);
#endif
    fs::current_path(scratch);
    phase_bench_heartbeat_t heartbeat(dimension);
    for (const char *kind : {".pool", ".bucket", ".sol", ".uid"})
        for (int i = 0; i < hw::ssd_num; ++i) fs::create_directories(fs::path(kind)/hw::ssd_name_list[i]);
    _start_ck_allocator(); srand(1234+rank);
    Lattice_QP basis(input.c_str());
    int result = 0;
    {
        Pool_hd_t pool(&basis);
        if (dimension >= basis.NumRows() || pool.set_sieving_context(basis.NumRows()-dimension, basis.NumRows())) return 2;
        pool.set_num_threads(configured_pool_threads()); pool.set_boost_depth(0);
        const long target = BGJ1_SIZE_RATIO*pow(4./3., dimension*.5)-5;
        const char *reserve_env = getenv("HD_PHASE_BENCH_RESERVE_ONLY");
        const bool reserve_only = reserve_env && atoi(reserve_env);
        if (reserve_only) {
            if (mpi_sieve_active()) return 2;
            const long required = sampling_arena_chunks(target, 0, Pool_hd_t::chunk_max_nvecs,
                pool.pwc_manager->max_cached_chunks(), SWC_DEFAULT_MAX_CACHED_CHUNKS, 256);
            const long capacity = _ensure_regular_chunk_capacity(required);
            printf("[PHASE-RESERVE] csd=%ld target_vectors=%ld required=%ld capacity=%ld\n",
                   dimension,target,required,capacity);
            fflush(stdout);
            if (capacity < required) result = 2;
        } else {
            const auto begin = std::chrono::steady_clock::now();
            if (!rank) {
                printf("[PHASE-BENCH] sampling_start ranks=%d csd=%ld target_vectors=%ld\n",
                       mpi_sieve_world(), dimension, target);
                fflush(stdout);
            }
            if (mpi_sieve_active()) {
                if (pool.sampling(target/2+4096) || mpi_sieve_partition_pool(&pool, target)) result = 2;
            } else if (pool.sampling(target)) result = 2;
            if (!mpi_sieve_min_int(result ? 0 : 1)) {
    #ifdef HD_PHASE_BENCH_MPI
                MPI_Abort(MPI_COMM_WORLD, 2);
    #endif
                return 2;
            }
            const auto sampled = std::chrono::steady_clock::now();
            if (!rank) {
                printf("[PHASE-BENCH] sampling_done seconds=%.6f; sieve_start csd=%ld\n",
                       std::chrono::duration<double>(sampled-begin).count(), dimension);
                fflush(stdout);
            }
            const int sieve_result = result ? -2 : _sieve(&pool);
            const auto finished = std::chrono::steady_clock::now();
            // A stuck/converged return (-1) is part of the sieve stopping criterion.
            if (sieve_result < -1) result = 2;
            const auto vectors = mpi_sieve_global_u64(pool.pwc_manager->num_vec());
            if (!rank) {
                printf("[PHASE-BENCH] ranks=%d csd=%ld sampling_seconds=%.6f sieve_seconds=%.6f vectors=%llu sieve_rc=%d\n",
                       mpi_sieve_world(), dimension,
                       std::chrono::duration<double>(sampled-begin).count(),
                       std::chrono::duration<double>(finished-sampled).count(),
                       (unsigned long long)vectors, sieve_result);
                fflush(stdout);
            }
            if (const char *validate = getenv("HD_PHASE_BENCH_CHECK")) {
                if (atoi(validate)) {
                    const int checked = pool.check(1);
                    long count = 0;
                    long double norm_sum = 0;
                    long minimum = LONG_MAX;
                    const long chunks = pool.pwc_manager->num_chunks();
                    const long samples = std::min(64L, chunks);
                    for (long sample = 0; sample < samples; ++sample) {
                        const long id = sample * chunks / samples;
                        chunk_t *chunk = pool.pwc_manager->fetch(id);
                        if (!chunk) { result = 2; continue; }
                        for (long v=0; v<chunk->size; ++v) {
                            norm_sum += chunk->norm[v];
                            minimum = std::min(minimum, (long)chunk->norm[v]);
                            ++count;
                        }
                        pool.pwc_manager->release(id);
                    }
                    if (checked || !count) result = 2;
                    printf("[PHASE-QUALITY] check_rc=%d sampled_vectors=%ld mean_norm=%.9f min_norm=%ld\n",
                           checked,count,count ? (double)(norm_sum/count) : 0.,minimum);
                    fflush(stdout);
                }
            }
            // Only this disposable, freshly claimed benchmark pool is discarded.
            // Leaving dirty chunks queued with writeback/spill disabled would make
            // its destructor wait forever. This is outside the timed sieve; real
            // BKZ persistence and checkpoint paths are deliberately unchanged.
            phase_bench_pool_access_t::discard(pool);
        }
    }
    _destroy_pool_hd_device_buffers();
    _destory_ck_allocator();
#ifdef HD_PHASE_BENCH_MPI
    mpi_sieve_runtime_finalize(); MPI_Finalize();
#endif
    return result;
}
