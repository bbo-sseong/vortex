#include <vx_spawn2.h>
#include <float.h>
#include <math.h>
#include "common.h"

// Every thread enters every barrier, even when steps < blockDim.x.
template<bool MAXIMUM>
static inline float reduce_block(volatile float* tmp, unsigned tid, float v) {
    tmp[tid] = v;
    __syncthreads();
    for (unsigned d = ATT_THREADS / 2; d != 0; d /= 2) {
        if (tid < d) {
            float a = tmp[tid], b = tmp[tid + d];
            tmp[tid] = MAXIMUM ? (a > b ? a : b) : a + b;
        }
        __syncthreads();
    }
    float result = tmp[0];
    __syncthreads(); // finish reading before another reduction reuses tmp
    return result;
}

__kernel void kernel_main(attention_args_t* __UNIFORM__ a) {
    const unsigned h = blockIdx.x, tid = threadIdx.x;
    const unsigned D = a->head_size, T = a->steps;
    const unsigned offset = (h / a->kv_mul) * D;
    const float* q = reinterpret_cast<const float*>(a->q_addr) + h * D;
    // The host already added this layer's offset to both cache addresses.
    const float* keys = reinterpret_cast<const float*>(a->k_addr) + offset;
    const float* vals = reinterpret_cast<const float*>(a->v_addr) + offset;
    float* out = reinterpret_cast<float*>(a->xb_addr) + h * D;
    volatile float* tmp = (volatile float*)__local_mem();
    volatile float* att = tmp + ATT_THREADS;

    // 1. Split token positions across threads. Attend to positions 0..pos.
    float max_score = -FLT_MAX;
    const float divisor = sqrtf((float)D);
    for (unsigned t = tid; t < T; t += ATT_THREADS) {
        const float* k = keys + t * a->kv_dim;
        float score = 0.0f;
        for (unsigned j = 0; j < D; ++j)
            score += q[j] * k[j];
        score /= divisor;
        att[t] = score;
        if (score > max_score) max_score = score;
    }
    // 2. Numerically stable softmax over positions within this head.
    const float peak = reduce_block<true>(tmp, tid, max_score);
    float partial = 0.0f;
    for (unsigned t = tid; t < T; t += ATT_THREADS) {
        float e = expf(att[t] - peak);
        att[t] = e;
        partial += e;
    }
    const float total = reduce_block<false>(tmp, tid, partial);
    for (unsigned t = tid; t < T; t += ATT_THREADS) {
        const float p = att[t] / total;
        att[t] = p;
        if (a->prob_addr) // optional compact [heads, steps] for unit tests
            reinterpret_cast<float*>(a->prob_addr)[h * T + t] = p;
    }
    __syncthreads();

    // 3. Split output coordinates across threads. Each thread owns its sum.
    for (unsigned j = tid; j < D; j += ATT_THREADS) {
        float val = 0.0f;
        for (unsigned t = 0; t < T; ++t)
            val += att[t] * vals[t * a->kv_dim + j];
        out[j] = val;
    }
}
