#ifndef _COMMON_H_
#define _COMMON_H_

#ifndef TYPE
#define TYPE float
#endif

typedef struct {
  uint64_t A_addr;
  uint64_t x_addr;
  uint64_t y_addr;
  uint32_t M;
  uint32_t N;
} kernel_arg_t;

typedef struct {
  uint64_t q_addr;
  uint64_t k_addr;
  uint64_t v_addr;
  uint64_t att_addr;
  uint64_t xb_addr;
  
  uint32_t pos;
  uint32_t seq_len;
  uint32_t n_heads;
  uint32_t head_size;
  uint32_t kv_dim;
  uint32_t kv_mul;
} attention_arg_t;

#endif
