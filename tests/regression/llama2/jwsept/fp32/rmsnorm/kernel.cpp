// Reconstructed from the recorded WSL source. See fp32/README.md.
#include <vx_spawn2.h>
#include <math.h>
#include "common.h"

// Launch one block with a power-of-two thread count.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    auto x = reinterpret_cast<const float*>(arg->x_addr);
    auto w = reinterpret_cast<const float*>(arg->w_addr);
    auto y = reinterpret_cast<float*>(arg->y_addr);
    int tid = threadIdx.x;
    int n = arg->size;
    int threads = blockDim.x;
    auto shared = (volatile float*)__local_mem();

    float ss = 0.0f;
    for (int i = tid; i < n; i += threads)
        ss += x[i] * x[i];
    shared[tid] = ss;
    __syncthreads();

    for (int stride = threads / 2; stride > 0; stride /= 2) {
        if (tid < stride)
            shared[tid] += shared[tid + stride];
        __syncthreads();
    }
    if (tid == 0)
        shared[0] = 1.0f / sqrtf(shared[0] / n + 1e-5f);
    __syncthreads();

    float scale = shared[0];
    for (int i = tid; i < n; i += threads)
        y[i] = w[i] * (scale * x[i]);
}
