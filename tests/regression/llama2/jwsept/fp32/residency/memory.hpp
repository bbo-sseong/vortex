#pragma once
#include <vortex2.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// One immutable checkpoint, one device and one serial queue per process.
// Count explicit buffer payloads, not internal DMA, protocol or cache traffic.
namespace opt {
using U = unsigned long long;
inline U uploads{}, hits{}, matrix_bytes{}, h2d{}, d2h{}, allocs{}, reuse{}, launches{};
inline void check(int rc, const char* what) {
    if (rc) {
        fprintf(stderr, "%s failed (rc=%d). Check device memory and runtime.\n",what,rc);
        std::exit(1);
    }
}
template<class... T> inline auto create(vx_device_h d, uint64_t n, T... rest) {
    ++allocs; return vx_buffer_create(d,n,rest...);
}
template<class... T> inline auto write(vx_queue_h q, vx_buffer_h h, uint64_t off,
                                      const void* src,uint64_t n,T... rest){
    h2d+=n; return vx_enqueue_write(q,h,off,src,n,rest...);
}
template<class... T> inline auto read(vx_queue_h q, void* dst, vx_buffer_h h,
                                     uint64_t off,uint64_t n,T... rest){
    d2h+=n; return vx_enqueue_read(q,dst,h,off,n,rest...);
}
template<class... T> inline auto launch(T... args) {
    ++launches; return vx_enqueue_launch(args...);
}
struct Matrix { const float* host; uint64_t bytes; vx_buffer_h buffer; };
inline std::vector<Matrix> weights;
inline vx_buffer_h matrix(vx_device_h dev,vx_queue_h q,const float* ptr,uint64_t n) {
    if (STAGE>=1) {
        for (const auto& m: weights) if (m.host==ptr && m.bytes==n) {
            ++hits; return m.buffer;
        }
    }
    vx_buffer_h h{};
    check(create(dev,n,VX_MEM_READ,&h),"GEMV weight allocation");
    check(write(q,h,0,ptr,n,0,nullptr,nullptr),"GEMV weight upload");
    ++uploads; matrix_bytes+=n;
    if (STAGE>=1) weights.push_back({ptr,n,h});
    return h;
}
inline void release_matrix(vx_buffer_h h) {
    if (STAGE==0) check(vx_buffer_release(h),"release matrix");
}
// Only transient GEMV/RMSNorm/RoPE buffers enter this pool. A slot is
// returned after the original runtime has waited for its readback.
struct Slot { uint64_t bytes; uint32_t flags; vx_buffer_h h; bool busy; };
inline std::vector<Slot> pool;
inline int acquire(vx_device_h dev,uint64_t n,uint32_t flags,vx_buffer_h* out){
    if (STAGE>=2) for(auto& s:pool) {
        if (!s.busy && s.bytes==n && s.flags==flags) {
            *out=s.h; s.busy=true; ++reuse; return 0;
        }
    }
    int rc=create(dev,n,flags,out);
    if(!rc && STAGE>=2) pool.push_back({n,flags,*out,true});
    return rc;
}
inline int give_back(vx_buffer_h h){
    if(STAGE<2) return vx_buffer_release(h);
    for(auto& s:pool) if(s.h==h && s.busy) { s.busy=false; return 0; }
    check(-1,"unmatched scratch buffer"); return -1;
}
inline void finish(){
    for(auto& s:pool){
        if(s.busy) check(-1,"scratch buffer still active");
        check(vx_buffer_release(s.h),"free pool");
    }
    for(auto& m:weights) check(vx_buffer_release(m.buffer),"free weights");
    pool.clear(); weights.clear();
    printf("\nRESIDENCY stage=%d uploads=%llu hits=%llu weight_bytes=%llu allocs=%llu "
           "reuses=%llu h2d=%llu d2h=%llu launches=%llu\n",
           STAGE,uploads,hits,matrix_bytes,allocs,reuse,h2d,d2h,launches);
}
}
#define vx_buffer_create opt::create
#define vx_enqueue_write opt::write
#define vx_enqueue_read opt::read
#define vx_enqueue_launch opt::launch
