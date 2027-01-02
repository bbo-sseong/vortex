// Reconstructed from the FP32 GEMV and RMSNorm host code and RoPE launch ABI.
// The WSL measurements predate this reconstruction. See fp32/README.md.
#include <vortex2.h>
#include <cstdio>
#include <cstdlib>
#define kernel_arg_t GemvArgs
#include "sgemv/common.h"
#undef kernel_arg_t
#define kernel_arg_t RMSArgs
#include "rmsnorm/common.h"
#undef kernel_arg_t
#define kernel_arg_t RopeArgs
#include "rope/common.h"
#undef kernel_arg_t

static vx_device_h device{};
static vx_queue_h queue{};
static vx_module_h gemv_module{}, rms_module{}, rope_module{};
static vx_kernel_h gemv_kernel{}, rms_kernel{}, rope_kernel{};

static void check_result(int rc, const char* expr) {
    if (rc != 0) {
        std::fprintf(stderr, "%s failed (%d)\n", expr, rc);
        std::exit(EXIT_FAILURE);
    }
}
#define CHECK(expr) check_result((expr), #expr)

static void load_kernel(const char* file, vx_module_h* mod, vx_kernel_h* fn) {
    CHECK(vx_module_load_file(device, file, mod));
    CHECK(vx_module_get_kernel(*mod, "main", fn));
}

extern "C" void vortex_init() {
    CHECK(vx_device_open(0, &device));
    vx_queue_info_t qi{sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
    CHECK(vx_queue_create(device, &qi, &queue));
    load_kernel("kernel.vxbin", &gemv_module, &gemv_kernel);
    load_kernel("rmsnorm/kernel.vxbin", &rms_module, &rms_kernel);
    load_kernel("rope/kernel.vxbin", &rope_module, &rope_kernel);
}

template<class Args>
static vx_event_h launch(vx_kernel_h fn, Args& args, unsigned grid,
                         unsigned block, unsigned local_bytes = 0) {
    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel = fn;
    li.args_host = &args;
    li.args_size = sizeof(args);
    li.ndim = 1;
    li.grid_dim[0] = grid;
    li.block_dim[0] = block;
    li.lmem_size = local_bytes;
    vx_event_h done{};
    CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &done));
    return done;
}

static void read_back(float* out, vx_buffer_h buffer, size_t bytes, vx_event_h done) {
    vx_event_h read{};
    CHECK(vx_enqueue_read(queue, out, buffer, 0, bytes, 1, &done, &read));
    CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
    CHECK(vx_event_release(read));
}

// Keep the three allocation sites explicit for residency/run.py.
extern "C" void vortex_matmul(float* y, float* x, float* w, int n, int d) {
    if (n <= 0 || n % 4 || d <= 0) check_result(-1, "invalid float4 shape");
    vx_buffer_h A, X, Y;
    GemvArgs arg{};
    arg.M = d;
    arg.N = n;
    size_t A_size = (size_t)d * n * sizeof(float);
    size_t X_size = (size_t)n * sizeof(float);
    size_t Y_size = (size_t)d * sizeof(float);
    CHECK(vx_buffer_create(device, A_size, VX_MEM_READ, &A));
    CHECK(vx_buffer_create(device, X_size, VX_MEM_READ, &X));
    CHECK(vx_buffer_create(device, Y_size, VX_MEM_WRITE, &Y));
    CHECK(vx_buffer_address(A, &arg.A_addr));
    CHECK(vx_buffer_address(X, &arg.x_addr));
    CHECK(vx_buffer_address(Y, &arg.y_addr));
    CHECK(vx_enqueue_write(queue, A, 0, w, A_size, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(queue, X, 0, x, X_size, 0, nullptr, nullptr));

    uint32_t grid[1], block[1];
    CHECK(vx_device_max_occupancy_grid(device, 1, &arg.M, grid, block));
    auto done = launch(gemv_kernel, arg, grid[0], block[0]);
    read_back(y, Y, Y_size, done);
    CHECK(vx_event_release(done));
    vx_buffer_release(A);
    CHECK(vx_buffer_release(X));
    CHECK(vx_buffer_release(Y));
}

extern "C" void vortex_rmsnorm(float* y, const float* x, const float* w, int n) {
    if (n <= 0) check_result(-1, "invalid RMSNorm length");
    vx_buffer_h X, W, Y;
    RMSArgs arg{};
    arg.size = n;
    size_t bytes = (size_t)n * sizeof(float);
    CHECK(vx_buffer_create(device, bytes, VX_MEM_READ, &X));
    CHECK(vx_buffer_create(device, bytes, VX_MEM_READ, &W));
    CHECK(vx_buffer_create(device, bytes, VX_MEM_WRITE, &Y));
    CHECK(vx_buffer_address(X, &arg.x_addr));
    CHECK(vx_buffer_address(W, &arg.w_addr));
    CHECK(vx_buffer_address(Y, &arg.y_addr));
    CHECK(vx_enqueue_write(queue, X, 0, x, bytes, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(queue, W, 0, w, bytes, 0, nullptr, nullptr));

    constexpr unsigned threads = 16;
    auto done = launch(rms_kernel, arg, 1, threads, threads * sizeof(float));
    read_back(y, Y, bytes, done);
    CHECK(vx_event_release(done));
    CHECK(vx_buffer_release(X));
    CHECK(vx_buffer_release(W));
    CHECK(vx_buffer_release(Y));
}

extern "C" void vortex_rope(float* q, float* k, int pos,
                            int dim, int kv_dim, int head_size) {
    if (pos < 0 || head_size <= 0 || head_size % 2 || dim <= 0 || kv_dim <= 0 ||
        kv_dim > dim || dim % head_size || kv_dim % head_size)
        check_result(-1, "invalid RoPE dimensions");

    vx_buffer_h Q, K;
    RopeArgs arg{};
    arg.pos = pos;
    arg.dim = dim;
    arg.kv_dim = kv_dim;
    arg.head_size = head_size;
    size_t qb = (size_t)dim * sizeof(float);
    size_t kb = (size_t)kv_dim * sizeof(float);
    CHECK(vx_buffer_create(device, qb, VX_MEM_READ_WRITE, &Q));
    CHECK(vx_buffer_create(device, kb, VX_MEM_READ_WRITE, &K));
    CHECK(vx_buffer_address(Q, &arg.q_addr));
    CHECK(vx_buffer_address(K, &arg.k_addr));
    CHECK(vx_enqueue_write(queue, Q, 0, q, qb, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(queue, K, 0, k, kb, 0, nullptr, nullptr));

    constexpr unsigned threads = 16;
    auto done = launch(rope_kernel, arg, (dim / 2 + threads - 1) / threads, threads);
    read_back(q, Q, qb, done);
    read_back(k, K, kb, done);
    CHECK(vx_event_release(done));
    CHECK(vx_buffer_release(Q));
    CHECK(vx_buffer_release(K));
}

extern "C" void vortex_cleanup() {
    CHECK(vx_kernel_release(rope_kernel));
    CHECK(vx_kernel_release(rms_kernel));
    CHECK(vx_kernel_release(gemv_kernel));
    CHECK(vx_module_release(rope_module));
    CHECK(vx_module_release(rms_module));
    CHECK(vx_module_release(gemv_module));
    CHECK(vx_queue_release(queue));
    vx_device_dump_perf(device, stdout);
    CHECK(vx_device_release(device));
}
