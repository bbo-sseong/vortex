// Reconstructed from the WSL snippets and llama2.c forward() RoPE.
#include <vx_spawn2.h>
#include <math.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    auto q = reinterpret_cast<float*>(arg->q_addr);
    auto k = reinterpret_cast<float*>(arg->k_addr);
    int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= (int)arg->dim)
        return;

    int head_dim = i % arg->head_size;
    float freq = 1.0f / powf(10000.0f, head_dim / (float)arg->head_size);
    float angle = arg->pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    float q0 = q[i], q1 = q[i+1];
    q[i]   = q0 * c - q1 * s;
    q[i+1] = q0 * s + q1 * c;
    if (i < (int)arg->kv_dim) {
        float k0 = k[i], k1 = k[i+1];
        k[i]   = k0 * c - k1 * s;
        k[i+1] = k0 * s + k1 * c;
    }
}
