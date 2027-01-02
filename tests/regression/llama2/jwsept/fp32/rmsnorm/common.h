// Reconstructed from the recorded WSL source. See fp32/README.md.
#pragma once
#include <stdint.h>

typedef struct {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t y_addr;
    uint32_t size;
} kernel_arg_t;
