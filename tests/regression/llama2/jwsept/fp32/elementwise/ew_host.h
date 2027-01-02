#pragma once
#ifdef __cplusplus
#include <vortex2.h>
void ew_open(vx_device_h, vx_queue_h);
void ew_close();
extern "C" {
#endif
void vortex_swiglu(float*, const float*, int);
void vortex_residual(float*, const float*, int);
#ifdef __cplusplus
}
#endif
