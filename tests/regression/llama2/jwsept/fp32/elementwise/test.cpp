#include "ew_host.h"
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>
int main(){
    vx_device_h dev{};
    vx_queue_h queue{};
    vx_queue_info_t qi{sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};
    if(vx_device_open(0,&dev) || vx_queue_create(dev,&qi,&queue)) return 1;
    ew_open(dev,queue);
    int failures=0;
    for(int n: {1,16,17,288,768}) for(bool gate: {false,true}){
        std::vector<float> a(n), b(n), ref(n);
        for(int i=0;i<n;++i){
            a[i]=((i*37+9)%151-75)/8.f;
            b[i]=((i*11)%43-21)/10.f;
            float v=a[i];
            ref[i]=gate ? v*(1.f/(1.f+expf(-v)))*b[i] : v+b[i];
        }
        (gate?vortex_swiglu:vortex_residual)(a.data(),b.data(),n);
        float worst=0;
        bool ok=true;
        for(int i=0;i<n;++i){
            float e=std::fabs(a[i]-ref[i]);
            if(!std::isfinite(e) || e>1e-5f+1e-6f*std::fabs(ref[i])) ok=false;
            worst=std::max(worst,e);
        }
        printf("%s n=%d max_err=%.4g %s\n",gate?"SwiGLU":"Residual",n,worst,ok?"PASS":"FAIL");
        failures+=!ok;
    }
    ew_close();
    vx_queue_release(queue);
    vx_device_dump_perf(dev,stdout);
    vx_device_release(dev);
    printf("%d/10 cases passed\n",10-failures);
    return failures!=0;
}
