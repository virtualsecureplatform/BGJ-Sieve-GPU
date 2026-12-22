#ifndef __UIDTABLE_H
#define __UIDTABLE_H

#include "config.h"

#include <pthread.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <limits>

#include "../dep/phmap/phmap.h"

// Compact 6-byte open-addressing hash set for 48-bit UID suffixes.
// Combined with the 13-bit shard index (ut_split = 8192), each entry stores
// 61 bits of UID with 6.0 bytes/slot, 1.25x growth at 80% load (no power-of-2
// doubling spikes), Lemire fastrange32 indexing, and zero-tombstone
// backward-shift deletion.
struct CompactUset {
    struct __attribute__((packed)) Slot6 {
        uint32_t lo;
        uint16_t hi;
    };
    static_assert(sizeof(Slot6) == 6, "Slot6 must be 6 bytes");

    Slot6 *_slots = nullptr;
    uint32_t _cap = 0;
    uint32_t _size = 0;
    uint32_t _grow_at = 0;

    CompactUset() = default;
    ~CompactUset() { free(_slots); }

    CompactUset(const CompactUset &) = delete;
    CompactUset &operator=(const CompactUset &) = delete;

    static inline uint64_t encode_key(uint64_t uid) {
        uint64_t k = (uid >> 13) & 0xFFFFFFFFFFFFULL;
        return k ? k : 1ULL;
    }
    static inline uint64_t load_slot(const Slot6 &s) {
        return (uint64_t)s.lo | ((uint64_t)s.hi << 32);
    }
    static inline void store_slot(Slot6 &s, uint64_t k) {
        s.lo = (uint32_t)(k & 0xFFFFFFFFULL);
        s.hi = (uint16_t)((k >> 32) & 0xFFFFULL);
    }
    static inline uint32_t slot_home(uint64_t k, uint32_t cap) {
        uint64_t x = k * 0x9e3779b97f4a7c15ULL;
        uint32_t h = (uint32_t)(x ^ (x >> 32));
        return (uint32_t)(((uint64_t)h * (uint64_t)cap) >> 32);
    }

    void clear() {
        free(_slots);
        _slots = nullptr;
        _cap = 0;
        _size = 0;
        _grow_at = 0;
    }

    void reserve_cap(uint32_t new_cap) {
        if (new_cap < 16) new_cap = 16;
        Slot6 *ns = (Slot6 *)calloc(new_cap, sizeof(Slot6));
        if (!ns) {
            fprintf(stderr, "[Error] CompactUset calloc(%u * 6) failed\n", new_cap);
            abort();
        }
        if (_slots) {
            for (uint32_t i = 0; i < _cap; i++) {
                uint64_t k = load_slot(_slots[i]);
                if (!k) continue;
                uint32_t idx = slot_home(k, new_cap);
                while (load_slot(ns[idx]) != 0) {
                    if (++idx == new_cap) idx = 0;
                }
                store_slot(ns[idx], k);
            }
            free(_slots);
        }
        _slots = ns;
        _cap = new_cap;
        _grow_at = (uint32_t)(((uint64_t)_cap * 80ULL) / 100ULL);
        if (_grow_at >= _cap) _grow_at = _cap - 1;
    }

    bool insert(uint64_t uid) {
        if (_size >= _grow_at) {
            uint32_t next_cap = _cap ? (_cap + (_cap >> 2) + 16U) : 1024U;
            reserve_cap(next_cap);
        }
        uint64_t k = encode_key(uid);
        uint32_t idx = slot_home(k, _cap);
        while (true) {
            uint64_t cur = load_slot(_slots[idx]);
            if (cur == 0) {
                store_slot(_slots[idx], k);
                _size++;
                return true;
            }
            if (cur == k) return false;
            if (++idx == _cap) idx = 0;
        }
    }

    bool count(uint64_t uid) const {
        if (!_cap) return false;
        uint64_t k = encode_key(uid);
        uint32_t idx = slot_home(k, _cap);
        while (true) {
            uint64_t cur = load_slot(_slots[idx]);
            if (cur == 0) return false;
            if (cur == k) return true;
            if (++idx == _cap) idx = 0;
        }
    }

    bool erase(uint64_t uid) {
        if (!_cap) return false;
        uint64_t k = encode_key(uid);
        uint32_t idx = slot_home(k, _cap);
        while (true) {
            uint64_t cur = load_slot(_slots[idx]);
            if (cur == 0) return false;
            if (cur == k) break;
            if (++idx == _cap) idx = 0;
        }
        // Backward-shift deletion (zero tombstones)
        uint32_t hole = idx;
        uint32_t scan = (hole + 1 == _cap) ? 0 : (hole + 1);
        while (true) {
            uint64_t ck = load_slot(_slots[scan]);
            if (ck == 0) {
                _slots[hole].lo = 0;
                _slots[hole].hi = 0;
                _size--;
                return true;
            }
            uint32_t home = slot_home(ck, _cap);
            bool can_move = (hole < scan) ? (home <= hole || home > scan)
                                          : (home <= hole && home > scan);
            if (can_move) {
                _slots[hole] = _slots[scan];
                hole = scan;
            }
            if (++scan == _cap) scan = 0;
        }
    }

    uint64_t bytes() const { return (uint64_t)_cap * sizeof(Slot6); }

    bool dump(const char *filename) const {
        FILE *fp = fopen(filename, "wb");
        if (!fp) return false;
        uint32_t hdr[2] = {_cap, _size};
        bool ok = (fwrite(hdr, sizeof(uint32_t), 2, fp) == 2);
        if (ok && _cap > 0) ok = (fwrite(_slots, sizeof(Slot6), _cap, fp) == _cap);
        fclose(fp);
        return ok;
    }

    bool load(const char *filename) {
        FILE *fp = fopen(filename, "rb");
        if (!fp) return false;
        uint32_t hdr[2] = {0, 0};
        if (fread(hdr, sizeof(uint32_t), 2, fp) != 2) {
            fclose(fp);
            return false;
        }
        clear();
        if (hdr[0] > 0) {
            _slots = (Slot6 *)malloc((size_t)hdr[0] * sizeof(Slot6));
            if (!_slots || fread(_slots, sizeof(Slot6), hdr[0], fp) != hdr[0]) {
                fclose(fp);
                clear();
                return false;
            }
            _cap = hdr[0];
            _size = hdr[1];
            _grow_at = (uint32_t)(((uint64_t)_cap * 80ULL) / 100ULL);
            if (_grow_at >= _cap) _grow_at = _cap - 1;
        }
        fclose(fp);
        return true;
    }
};

struct UidTable {
    static constexpr uint64_t ut_split = 8192;
    
    typedef uint64_t                        Utype;
    typedef uint64_t                        Usize;
    typedef pthread_spinlock_t              Ulock;
    typedef phmap::flat_hash_set<uint64_t>  Uset;
    
    UidTable();
    ~UidTable();

    int set_dirname(const char *dirname);
    int set_num_threads(int num_threads);

    inline uint64_t coeff(long i) { return _coeffs[i]; } 
    inline uint64_t normalize(uint64_t uid) { return uid > std::numeric_limits<Utype>::max() / 2  + 1 ? -uid : uid; }
    
    uint64_t size();
    uint64_t hold();
    inline bool is_loaded(long i) const {
        return _use_compact ? (_ctables[i] != nullptr) : (_tables[i] != nullptr);
    }
    inline long est_bytes_per_entry() const { return _use_compact ? 10L : 24L; }

    // approximate resident bytes: phmap capacity × 9B, or CompactUset capacity × 6B.
    uint64_t footprint() {
        uint64_t bytes = 0;
        if (_use_compact) {
            for (long i = 0; i < ut_split; i++) if (_ctables[i]) bytes += _ctables[i]->bytes();
            return bytes;
        }
        for (long i = 0; i < ut_split; i++) if (_tables[i]) bytes += _tables[i]->capacity() * 9ULL;
        return bytes;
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

    Utype        _coeffs[256];
    Usize        _size[ut_split];
    Ulock        _locks[ut_split];
    Uset        *_tables[ut_split];
    CompactUset *_ctables[ut_split];
    bool         _use_compact = false;

    int _num_threads = 1;
};

#endif
