#ifndef __UIDTABLE_H
#define __UIDTABLE_H

#include "config.h"

#include <pthread.h>
#include <limits>

#include "../dep/phmap/phmap.h"

struct UidTable {
    // A normalized UID is at most 2^63. Shard and quotient uniquely encode it.
    static constexpr uint64_t ut_split = 53248;
    static_assert((uint64_t(1)<<63)/ut_split < (uint64_t(1)<<48), "UID quotient overflow");
    struct Key {
        unsigned char bytes[6];
        Key() = default;
        explicit Key(uint64_t uid) {
            uint64_t q = uid / ut_split;
            memcpy(bytes,&q,6);
        }
        uint64_t value() const {uint64_t q=0; memcpy(&q,bytes,6); return q;}
        bool operator==(const Key& other) const { return value()==other.value(); }
    };
    static_assert(sizeof(Key)==6 && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__, "requires little endian");
    struct Hash { size_t operator()(const Key& key) const {return phmap::Hash<uint64_t>()(key.value());} };
    typedef uint64_t                        Utype;
    typedef uint64_t                        Usize;
    typedef pthread_spinlock_t              Ulock;
    typedef phmap::flat_hash_set<Key,Hash>  Uset;
    
    UidTable();
    ~UidTable();

    int set_dirname(const char *dirname);
    int set_num_threads(int num_threads);

    inline uint64_t coeff(long i) { return _coeffs[i]; } 
    inline uint64_t normalize(uint64_t uid) { return uid > std::numeric_limits<Utype>::max() / 2  + 1 ? -uid : uid; }
    
    uint64_t size();
    uint64_t hold();

    // approximate resident bytes: sum of phmap capacities × (6B key + 1 ctrl).
    // Used by HD_MEASURE_UT to size the item-3 (UID-free) payoff.
    uint64_t footprint() {
        uint64_t cap = 0;
        for (long i = 0; i < ut_split; i++) if (_tables[i]) cap += _tables[i]->capacity();
        return cap * (sizeof(Key)+1);
    }

    int insert(uint64_t uid);
    int erase(uint64_t uid);
    int check(uint64_t uid);

    int dump_table(long table_id);
    int load_table(long table_id);
    int reset_hash_function(long CSD, const uint64_t *restored = nullptr);

    #if MULTI_SSD
    char _dir[32] = {};
    #else
    char _prefix[32] = {};
    #endif

    Utype   _coeffs[256];
    Usize   _size[ut_split];
    Ulock   _locks[ut_split];
    Uset    *_tables[ut_split];

    int _num_threads = 1;
};

#endif
