#include "../include/sieve_cache_budget.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>

int main() {
    assert(sampling_arena_chunks(8193, 0, 8192, 16, 4, 2)==8);
    assert(sampling_arena_chunks(8193, 7, 8192, 16, 4, 2)==13);
    assert(sampling_arena_chunks(1000000, 0, 8192, 16, 4, 2)==22);
    bool invalid=false;
    try { sampling_arena_chunks(1,0,0,16,4,2); }
    catch (const std::invalid_argument &) { invalid=true; }
    assert(invalid);

    // Reproduce the actual CSD133 cold-sampling failure: the pool alone is
    // larger than the initial 64-GiB arena. Both it and workspace must fit.
    constexpr long initial=52924, pool_capacity=322496, solutions=13230;
    constexpr long targets[]={317124002L,650992461L,1336365112L};
    for(long target:targets) {
        const long pool=(target+8191)/8192;
        const long required=sampling_arena_chunks(target,0,8192,pool_capacity,solutions,256);
        assert(required>=pool+solutions+256);
        assert(required<=pool_capacity+solutions+256);
        const long swc=no_spill_swc_cache_chunks(pool_capacity,solutions,pool,1336);
        assert(swc>=pool+1336);
        assert(pool+swc+256<=pool_capacity+solutions+256);
    }
    assert((650992461L+8191)/8192>initial);
    puts("PASS: cold-sampling pool/workspace reservation and shared SWC budgets");
}
