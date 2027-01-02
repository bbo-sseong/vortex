#include <vx_spawn2.h>
#include <math.h>
#include "common.h"

// One launch per operation, one thread per output.
__kernel void kernel_main(ew_args_t* __UNIFORM__ arg) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= arg->n) return;
    auto a = reinterpret_cast<float*>(arg->a);
    auto b = reinterpret_cast<const float*>(arg->b);
    if (arg->swiglu) {
        float v = a[i];
        v *= 1.0f / (1.0f + expf(-v));
        a[i] = v * b[i];
    } else {
        a[i] += b[i];
    }
}
