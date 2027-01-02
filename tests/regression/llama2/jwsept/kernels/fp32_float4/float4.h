// Vortex tests/regression/sgemv/float4.h (type only)
#pragma once
typedef union {
  struct { float x, y, z, w; };
  struct { float r, g, b, a; };
  struct { float s0, s1, s2, s3; };
  float data[4];
} float4;
