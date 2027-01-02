#include "ew_host.h"
#include "common.h"
#include <cstdio>
#include <cstdlib>
#define CHECK(f) do { int err=(f); if(err){fprintf(stderr,"%s failed (%d)\n",#f,err);exit(1);} } while(0)

namespace {
vx_queue_h queue;
vx_module_h mod;
vx_kernel_h kernel;
vx_buffer_h A,B;
constexpr unsigned capacity=768;
ew_args_t args{};
unsigned gates=0, adds=0;
}

void ew_open(vx_device_h dev, vx_queue_h q) {
    queue=q;
    gates=adds=0;
    CHECK(vx_module_load_file(dev,"elementwise.vxbin",&mod));
    CHECK(vx_module_get_kernel(mod,"main",&kernel));
    CHECK(vx_buffer_create(dev,capacity*sizeof(float),VX_MEM_READ_WRITE,&A));
    CHECK(vx_buffer_create(dev,capacity*sizeof(float),VX_MEM_READ,&B));
    CHECK(vx_buffer_address(A,&args.a));
    CHECK(vx_buffer_address(B,&args.b));
}

static void apply(float* a,const float* b,int n,bool gate) {
    if(n<=0 || unsigned(n)>capacity){fprintf(stderr,"Invalid size %d\n",n);exit(1);}
    const size_t bytes=n*sizeof(float);
    args.n=n;
    args.swiglu=gate;
    CHECK(vx_enqueue_write(queue,A,0,a,bytes,0,nullptr,nullptr));
    CHECK(vx_enqueue_write(queue,B,0,b,bytes,0,nullptr,nullptr));
    vx_launch_info_t li{};
    li.struct_size=sizeof(li);
    li.kernel=kernel;
    li.args_host=&args;
    li.args_size=sizeof(args);
    li.ndim=1;
    li.grid_dim[0]=(n+15)/16;
    li.block_dim[0]=16;
    vx_event_h done{},read{};
    CHECK(vx_enqueue_launch(queue,&li,0,nullptr,&done));
    CHECK(vx_enqueue_read(queue,a,A,0,bytes,1,&done,&read));
    CHECK(vx_event_wait_value(read,1,VX_TIMEOUT_INFINITE));
    vx_event_release(read);
    vx_event_release(done);
    if(gate) ++gates; else ++adds;
}
extern "C" void vortex_swiglu(float* a,const float* b,int n){apply(a,b,n,true);}
extern "C" void vortex_residual(float* a,const float* b,int n){apply(a,b,n,false);}
void ew_close(){
    printf("Calls SwiGLU=%u Residual=%u\n",gates,adds);
    vx_buffer_release(B);
    vx_buffer_release(A);
    vx_kernel_release(kernel);
    vx_module_release(mod);
}
