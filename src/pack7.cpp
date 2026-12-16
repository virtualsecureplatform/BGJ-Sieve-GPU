#include "../include/compact_cache.h"
#include <immintrin.h>
namespace compact_cache {
constexpr uint64_t seven=0x7f7f7f7f7f7f7f7fULL;
void pack(const uint8_t *in,size_t n,uint8_t *out,std::vector<uint8_t>& extra){
    if(n%64) return scalar_pack(in,n,out,extra);
    static thread_local std::vector<uint8_t> scratch;
    if(scratch.size()<n) scratch.resize(n);
    size_t k=0;
    const auto bias=_mm512_set1_epi8(63), escape=_mm512_set1_epi8(127);
    for(size_t i=0;i<n;i+=64,out+=56){
        auto raw=_mm512_loadu_si512(in+i);
        auto shifted=_mm512_add_epi8(raw,bias);
        auto mask=_mm512_cmpge_epu8_mask(shifted,escape);
        _mm512_mask_compressstoreu_epi8(scratch.data()+k,mask,raw);
        k+=__builtin_popcountll(mask);
        // Join adjacent 7-bit values into 14, 28 and finally 56 bit groups.
        auto pairs=_mm512_maddubs_epi16(_mm512_set1_epi16(0x8001),_mm512_min_epu8(shifted,escape));
        auto quads=_mm512_madd_epi16(pairs,_mm512_set1_epi32(0x40000001));
        auto octets=_mm512_or_si512(_mm512_and_si512(quads,_mm512_set1_epi64(0xfffffff)),
                    _mm512_srli_epi64(_mm512_and_si512(quads,_mm512_set1_epi64(0xffffffff00000000ULL)),4));
        _mm512_mask_compressstoreu_epi8(out,seven,octets);
    }
    extra.assign(scratch.begin(),scratch.begin()+k);
}
void unpack(const uint8_t *in,size_t n,uint8_t *out,const std::vector<uint8_t>& extra){
    if(n%64) return scalar_unpack(in,n,out,extra);
    size_t k=0;
    const auto bias=_mm512_set1_epi8(63), escape=_mm512_set1_epi8(127);
    for(size_t i=0;i<n;i+=64,in+=56){
        auto octets=_mm512_maskz_expandloadu_epi8(seven,in);
        auto shifted=_mm512_and_si512(escape,_mm512_multishift_epi64_epi8(
            _mm512_set1_epi64(0x312a231c150e0700ULL),octets));
        auto mask=_mm512_cmpeq_epi8_mask(shifted,escape);
        auto raw=_mm512_sub_epi8(shifted,bias);
        if(mask){
            size_t next=k+__builtin_popcountll(mask);
            if(next>extra.size()) abort();
            raw=_mm512_mask_expandloadu_epi8(raw,mask,extra.data()+k);
            k=next;
        }
        _mm512_storeu_si512(out+i,raw);
    }
    if(k!=extra.size()) abort();
}
}
