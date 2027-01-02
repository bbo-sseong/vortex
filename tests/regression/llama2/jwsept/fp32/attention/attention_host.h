#pragma once
#ifdef __cplusplus
#include <vortex2.h>
void attention_open(vx_device_h device, vx_queue_h queue);
void attention_close();
extern "C" {
#endif
// k and v are host pointers to the start of one layer, not the current token.
// prob is optional. When non-null its layout is [dim/head_size, pos+1].
void vortex_attention(float* xb, const float* q, const float* k, const float* v,
                      int layer, int pos, int layers, int seq_len, int dim,
                      int kv_dim, int kv_mul, int head_size, float* prob);
#ifdef __cplusplus
}
#endif
