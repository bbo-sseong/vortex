#pragma once
#include <stdint.h>

// One block per query head. The launch and the reduction use the same width.
enum { ATT_THREADS = 16 };
typedef struct {
    uint64_t q_addr, k_addr, v_addr, xb_addr, prob_addr;
    uint32_t steps, kv_dim, kv_mul, head_size;
} attention_args_t;
