#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <unistd.h>
#include <sys/stat.h>
#include <cstdlib>
namespace compact_cache {
void pack(const uint8_t*,size_t,uint8_t*,std::vector<uint8_t>&);
void unpack(const uint8_t*,size_t,uint8_t*,const std::vector<uint8_t>&);
// 127 represents an escape. Preserve every byte including unused padding.
inline void scalar_pack(const uint8_t *in, size_t n, uint8_t *out, std::vector<uint8_t>& extra) {
    if(n%8) abort();
    extra.clear();
    for(size_t i=0;i<n;i+=8,out+=7){
        uint64_t bits=0;
        for(unsigned j=0;j<8;j++){
            unsigned x=uint8_t(in[i+j]+63);
            if(x>=127){extra.push_back(in[i+j]); x=127;}
            bits |= uint64_t(x)<<(7*j);
        }
        memcpy(out,&bits,7);
    }
}
inline void scalar_unpack(const uint8_t *in,size_t n,uint8_t *out,const std::vector<uint8_t>& extra){
    if(n%8) abort();
    size_t k=0;
    for(size_t i=0;i<n;i+=8,in+=7){
        uint64_t bits=0;
        memcpy(&bits,in,7);
        for(unsigned j=0;j<8;j++){
            unsigned x=(bits>>(7*j))&127;
            if(x==127 && k==extra.size()) abort();
            out[i+j]=x==127 ? extra[k++] : uint8_t(x-63);
        }
    }
    if(k!=extra.size()) abort();
}
// Compare the entire serialized record on the same descriptor before skipping a write.
inline bool identical(int fd,const void *data,size_t len){
    struct stat st;
    if(fstat(fd,&st)||st.st_size!=off_t(len)) return false;
    void *buf=nullptr;
    if(posix_memalign(&buf,4096,len)) return false;
    bool equal=pread(fd,buf,len,0)==ssize_t(len) && !memcmp(buf,data,len);
    free(buf);
    return equal;
}
}
