// Stage 3. Device-to-device handoff through device addresses.
// Uses the same five compiled kernels. For clarity, finish each launch
// before reusing buffers. No fusion, asynchronous overlap or ISA change.
#include "memory.hpp"
#include "attention/common.h"
#include "elementwise/common.h"
#define kernel_arg_t GemvArgs
#include "sgemv/common.h"
#undef kernel_arg_t
#define kernel_arg_t RMSArgs
#include "rmsnorm/common.h"
#undef kernel_arg_t
#define kernel_arg_t RopeArgs
#include "rope/common.h"
#undef kernel_arg_t
#include <array>
namespace {
constexpr unsigned D=288,H=768,L=6,S=256,VOC=32000,HEAD=48;
constexpr unsigned bytes(unsigned n){return n*sizeof(float);}
vx_device_h dev{};
vx_queue_h q{};
#define DO(expr) opt::check((expr),#expr)
void wait(vx_event_h e){
    DO(vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE));
    DO(vx_event_release(e));
}
struct Buffer {
    vx_buffer_h handle{};
    uint64_t addr{};
    void init(unsigned n,unsigned flags=VX_MEM_READ_WRITE){
        DO(vx_buffer_create(dev,bytes(n),flags,&handle));
        DO(vx_buffer_address(handle,&addr));
    }
    void upload(const float* src,unsigned n){
        vx_event_h e{};
        DO(vx_enqueue_write(q,handle,0,src,bytes(n),0,nullptr,&e));
        wait(e);
    }
    void release(){ if(handle) DO(vx_buffer_release(handle)); handle=nullptr; }
};
Buffer x,xb,xb2,query,keys,values,hb,hb2,logits;
std::array<Buffer,2*L+1> norms;
struct Kernel {
    vx_module_h mod{};
    vx_kernel_h fn{};
    void open(const char* path){
        DO(vx_module_load_file(dev,path,&mod));
        DO(vx_module_get_kernel(mod,"main",&fn));
    }
    template<class Args> void run(Args& a,unsigned grid,unsigned block,unsigned lmem=0){
        vx_launch_info_t li{};
        li.struct_size=sizeof(li); li.kernel=fn; li.args_host=&a;
        li.args_size=sizeof(a); li.ndim=1; li.grid_dim[0]=grid;
        li.block_dim[0]=block; li.lmem_size=lmem;
        vx_event_h e{};
        DO(vx_enqueue_launch(q,&li,0,nullptr,&e)); wait(e);
    }
    void close(){DO(vx_kernel_release(fn)); DO(vx_module_release(mod));}
};
Kernel gemv,rms,rope,att,ew;
unsigned gates{},adds{},next_pos{};
void mm(uint64_t dst, uint64_t input,const float* w,unsigned n,unsigned m){
    auto h=opt::matrix(dev,q,w,bytes(n*m));
    GemvArgs a{};
    DO(vx_buffer_address(h,&a.A_addr)); a.x_addr=input; a.y_addr=dst;
    a.M=m; a.N=n;
    uint32_t grid[1],block[1];
    DO(vx_device_max_occupancy_grid(dev,1,&a.M,grid,block));
    gemv.run(a,grid[0],block[0]);
}
void normalize(unsigned slot,const float* w) {
    auto& scale=norms.at(slot);
    if(!scale.handle){ scale.init(D,VX_MEM_READ); scale.upload(w,D); }
    RMSArgs a{};
    a.x_addr=x.addr; a.w_addr=scale.addr; a.y_addr=xb.addr; a.size=D;
    rms.run(a,1,16,bytes(16));
}
void apply(Buffer& a,Buffer& b,unsigned n,bool gate){
    ew_args_t p{a.addr,b.addr,n,unsigned(gate)};
    ew.run(p,(n+15)/16,16);
    if(gate) ++gates; else ++adds;
}
}
extern "C" void vortex_init(void){
    DO(vx_device_open(0,&dev));
    vx_queue_info_t qi{sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};
    DO(vx_queue_create(dev,&qi,&q));
    gemv.open("kernel.vxbin"); rms.open("rmsnorm/kernel.vxbin");
    rope.open("rope/kernel.vxbin"); att.open("attention/kernel.vxbin");
    ew.open("elementwise.vxbin");
    x.init(D); xb.init(D); xb2.init(D); query.init(D); keys.init(L*S*D);
    values.init(L*S*D); hb.init(H); hb2.init(H); logits.init(VOC,VX_MEM_WRITE);
}
extern "C" void device_step(unsigned pos,const float* embedding,
    const float* const* w,float* out){
    if(pos!=next_pos++ || pos>=S) opt::check(-1,"nonsequential position");
    x.upload(embedding,D);
    for(unsigned l=0;l<L;++l){
        const auto square=l*D*D, wide=l*D*H;
        const auto base=bytes(l*S*D);
        const auto row=base+bytes(pos*D);
        normalize(2*l,w[0]+l*D);
        mm(query.addr,xb.addr,w[1]+square,D,D);
        mm(keys.addr+row,xb.addr,w[2]+square,D,D);
        mm(values.addr+row,xb.addr,w[3]+square,D,D);
        RopeArgs r{};
        r.q_addr=query.addr; r.k_addr=keys.addr+row;
        r.pos=pos; r.dim=D; r.kv_dim=D; r.head_size=HEAD;
        rope.run(r,(D/2+15)/16,16);
        attention_args_t a{};
        a.q_addr=query.addr; a.k_addr=keys.addr+base; a.v_addr=values.addr+base;
        a.xb_addr=xb.addr; a.steps=pos+1; a.kv_dim=D; a.kv_mul=1; a.head_size=HEAD;
        att.run(a,D/HEAD,ATT_THREADS,bytes(S+ATT_THREADS));
        mm(xb2.addr,xb.addr,w[4]+square,D,D);
        apply(x,xb2,D,false);
        normalize(2*l+1,w[5]+l*D);
        mm(hb.addr,xb.addr,w[6]+wide,D,H);
        mm(hb2.addr,xb.addr,w[7]+wide,D,H);
        apply(hb,hb2,H,true);
        mm(xb.addr,hb.addr,w[8]+wide,H,D);
        apply(x,xb,D,false);
    }
    normalize(2*L,w[9]);
    mm(logits.addr,xb.addr,w[10],D,VOC);
    vx_event_h e{};
    DO(vx_enqueue_read(q,out,logits.handle,0,bytes(VOC),0,nullptr,&e)); wait(e);
}
extern "C" void vortex_cleanup(void){
    printf("Calls SwiGLU=%u Residual=%u\n",gates,adds);
    for(auto& b:norms) b.release();
    for(auto b:{&x,&xb,&xb2,&query,&keys,&values,&hb,&hb2,&logits}) b->release();
    opt::finish();
    for(auto k:{&ew,&att,&rope,&rms,&gemv}) k->close();
    DO(vx_queue_release(q));
    vx_device_dump_perf(dev,stdout);
    DO(vx_device_release(dev));
}
