#include <vx_spawn2.h>
#include <cmath>
#include "common.h"
#include "float4.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto A = reinterpret_cast<float*>(arg->A_addr);
  auto x = reinterpret_cast<float*>(arg->x_addr);
  auto y = reinterpret_cast<float*>(arg->y_addr);
  uint32_t M = arg->M, N = arg->N;

  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= (int)M)
    return;

  float sum = 0.0f;
  for (int col = 0; col < (int)N; col += 4) {
    float4 a = *(float4*)(&A[row * N + col]);
    float4 b = *(float4*)(&x[col]);
    sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  y[row] = sum;
}


__kernel void kernel_att(attention_arg_t* __UNIFORM__ arg){
  auto q = reinterpret_cast<const float*>(arg->q_addr);
  auto k = reinterpret_cast<const float*>(arg->k_addr);
  auto v = reinterpret_cast<const float*>(arg->v_addr);
  auto ratt = reinterpret_cast<float*>(arg->att_addr);
  auto xb = reinterpret_cast<float*>(arg->xb_addr);

  uint32_t pos = arg->pos;
  uint32_t seq_len = arg->seq_len;
  uint32_t n_heads = arg->n_heads;
  uint32_t head_size = arg->head_size;
  uint32_t kv_dim = arg->kv_dim;
  uint32_t kv_mul = arg->kv_mul;

  // Qk mul
  uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
  if(h >= n_heads)return ;

  const float* head = q + h*head_size;
  float* att = ratt + h*seq_len;
  float* xb_h = xb + h*head_size;

  for(uint32_t t = 0 ; t<= pos; t++){
    const float* k_head = k+t*kv_dim +(h/kv_mul)* head_size;

    float score = 0.0f;

    for(uint32_t i = 0 ; i< head_size ; i++){
      score+= head[i] * k_head[i];
    }

    score/= sqrtf(head_size);

    att[t] = score;
  }
  //softmax almost same with cpu version
  float max_val = att[0];
  for(uint32_t t = 0 ; t<= pos; t++){
    if(att[t] > max_val)max_val = att[t];
  }

  float sum = 0.0f;
  for (uint32_t i = 0; i <= pos; i++) {
    att[i] = expf(att[i] - max_val);
    sum += att[i];
  }
  for (uint32_t i = 0; i <= pos; i++) {
    att[i] /= sum;
  }

  //value weighted summation
  for (uint32_t i = 0; i < head_size; i++) {
    float val = 0.0f;
    for (uint32_t t = 0; t <= pos; t++) {
      const float* v_head = v+ t*kv_dim +(h/kv_mul)*head_size;
      val+=att[t] * v_head[i];
    }
    xb_h[i] = val;

  }


}
