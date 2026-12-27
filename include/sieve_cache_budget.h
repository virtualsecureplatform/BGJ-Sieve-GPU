#ifndef BGJ_SIEVE_CACHE_BUDGET_H
#define BGJ_SIEVE_CACHE_BUDGET_H

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <cstdlib>
#include <cstring>

// Sampling creates the complete pool before the first sieve can stage its
// arena. Reserve resident pool slots plus workspace before workers start.
inline long sampling_arena_chunks(long target_vectors, long existing_chunks,
                                  long vectors_per_chunk, long pool_capacity,
                                  long solution_capacity, long headroom) {
    if (target_vectors < 0 || existing_chunks < 0 || vectors_per_chunk <= 0 ||
        pool_capacity <= 0 || solution_capacity < 0 || headroom < 0)
        throw std::invalid_argument("invalid sampling arena budget");
    const long target_chunks = target_vectors / vectors_per_chunk +
                               (target_vectors % vectors_per_chunk != 0);
    return std::min(pool_capacity, std::max(existing_chunks, target_chunks)) +
           solution_capacity + headroom;
}

inline bool bounded_shared_arena() {
    const char *p=std::getenv("HD_MPI_SHARED_ARENA_POLICY");
    if(p && std::strcmp(p,"legacy") && std::strcmp(p,"bounded"))
        throw std::invalid_argument("invalid HD_MPI_SHARED_ARENA_POLICY");
    return p && !std::strcmp(p,"bounded");
}
inline long bounded_solution_slots(long arena, long pool, long auxiliary, long preferred) {
    if(pool<0 || auxiliary<0 || pool>arena || auxiliary>arena-pool || arena-pool-auxiliary<512)
        throw std::runtime_error("shared arena cannot hold pool and minimum solution queue");
    return std::min(preferred,arena-pool-auxiliary);
}

// PWC and SWC allocate from the same regular-chunk arena. At a fixed sieve
// dimension the pool cannot grow beyond its iterator target (or the existing
// pool, if larger). Lend only that phase's unused PWC reservation to SWC.
// This does not increase the combined host budget or change the sieve target.
inline long no_spill_swc_cache_chunks(long pool_capacity, long base_swc,
                                      long phase_pool_chunks, long headroom) {
    const long unused_pool = std::max(0L, pool_capacity - phase_pool_chunks);
    const long desired_swc = phase_pool_chunks + headroom;
    return base_swc + std::min(unused_pool, std::max(0L, desired_swc - base_swc));
}

inline long runtime_bwc_max_cached_chunks(long default_chunks,
                                          uint64_t compact_slot_nbytes,
                                          bool one_time_io) {
    const char *env = std::getenv("HD_BWC_CACHE_GB");
    if (!env || !env[0]) return default_chunks;
    const double gib = std::atof(env);
    const uint64_t chunk_nbytes = 8192ULL * compact_slot_nbytes +
                                  (one_time_io ? 4096ULL : 0ULL);
    const long chunks = gib > 0.0
        ? (long)(gib * (double)(1ULL << 30) / (double)chunk_nbytes)
        : 0;
    const long max_chunks = std::max(default_chunks,
                                     (long)((768ULL << 30) / chunk_nbytes));
    if (chunks < 256 || chunks > max_chunks) return default_chunks;
    return chunks;
}

#endif
