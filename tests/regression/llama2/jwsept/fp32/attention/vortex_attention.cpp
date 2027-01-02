#include "attention_host.h"
#include "common.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
#define TRY_VX(expr) do { int rc = (expr); if (rc) { \
    std::fprintf(stderr, "attention: %s failed (%d)\n", #expr, rc); \
    std::exit(1); } } while (0)

vx_device_h dev{};
vx_queue_h queue{};
vx_module_h module{};
vx_kernel_h kernel{};

struct Buffer {
    vx_buffer_h handle{};
    uint64_t addr{};
    void alloc(uint64_t bytes, uint32_t access) {
        TRY_VX(vx_buffer_create(dev, bytes, access, &handle));
        TRY_VX(vx_buffer_address(handle, &addr));
    }
    void release() {
        if (handle) TRY_VX(vx_buffer_release(handle));
        handle = nullptr;
        addr = 0;
    }
};
Buffer Q, K, V, XB, P;
struct Shape {
    int layers, seq, dim, kv, mul, head;
    bool operator==(const Shape& b) const {
        return layers == b.layers && seq == b.seq && dim == b.dim &&
               kv == b.kv && mul == b.mul && head == b.head;
    }
};
Shape shape{};
std::vector<int> filled;  // number of valid positions per layer

void free_buffers() {
    Q.release(); K.release(); V.release(); XB.release(); P.release();
    shape = {};
    filled.clear();
}
void wait_and_release(vx_event_h e) {
    TRY_VX(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    TRY_VX(vx_event_release(e));
}
}

void attention_open(vx_device_h device, vx_queue_h q) {
    dev = device;
    queue = q;
    TRY_VX(vx_module_load_file(dev, "attention/kernel.vxbin", &module));
    TRY_VX(vx_module_get_kernel(module, "main", &kernel));
}

void attention_close() {
    free_buffers();
    TRY_VX(vx_kernel_release(kernel));
    TRY_VX(vx_module_release(module));
    kernel = nullptr; module = nullptr; dev = nullptr; queue = nullptr;
}

extern "C" void vortex_attention(float* xb, const float* q, const float* k,
    const float* v, int layer, int pos, int layers, int seq_len, int dim,
    int kv_dim, int kv_mul, int head_size, float* prob) {
    if (!kernel || !xb || !q || !k || !v || layer < 0 || layer >= layers ||
        pos < 0 || pos >= seq_len || dim <= 0 || kv_dim <= 0 ||
        head_size <= 0 || kv_mul <= 0 || dim % head_size || kv_dim % head_size ||
        int64_t(kv_dim) * kv_mul != dim || seq_len > 256) {
        std::fprintf(stderr, "Invalid attention input (Stories15M, max context 256)\n");
        std::exit(1);
    }
    const Shape config{layers, seq_len, dim, kv_dim, kv_mul, head_size};
    const unsigned heads = dim / head_size;
    const size_t row_bytes = size_t(kv_dim) * sizeof(float);
    const size_t layer_bytes = size_t(seq_len) * row_bytes;
    const size_t vec_bytes = size_t(dim) * sizeof(float);
    if (!(config == shape)) {
        free_buffers();
        Q.alloc(vec_bytes, VX_MEM_READ);
        XB.alloc(vec_bytes, VX_MEM_WRITE);
        K.alloc(layers * layer_bytes, VX_MEM_READ);
        V.alloc(layers * layer_bytes, VX_MEM_READ);
        filled.assign(layers, 0);
        shape = config;
    }
    if (prob && !P.handle)
        P.alloc(size_t(heads) * seq_len * sizeof(float), VX_MEM_WRITE);

    // Sequential decoding sends only the current row. When jumping to a
    // different position, re-upload the complete prefix from the CPU cache.
    const int start = filled[layer] == pos ? pos : 0;
    const size_t base = size_t(layer) * layer_bytes;
    const size_t offset = base + start * row_bytes;
    const size_t count = (pos + 1 - start) * row_bytes;
    const size_t first = size_t(start) * kv_dim;
    vx_event_h writes[3]{};
    TRY_VX(vx_enqueue_write(queue, Q.handle, 0, q, vec_bytes, 0, nullptr, &writes[0]));
    TRY_VX(vx_enqueue_write(queue, K.handle, offset, k + first, count, 0, nullptr, &writes[1]));
    TRY_VX(vx_enqueue_write(queue, V.handle, offset, v + first, count, 0, nullptr, &writes[2]));

    attention_args_t a{};
    a.q_addr = Q.addr; a.xb_addr = XB.addr;
    a.k_addr = K.addr + base; a.v_addr = V.addr + base;
    a.prob_addr = prob ? P.addr : 0;
    a.steps = pos + 1; a.kv_dim = kv_dim; a.kv_mul = kv_mul; a.head_size = head_size;

    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel = kernel;
    li.args_host = &a; li.args_size = sizeof(a);
    li.ndim = 1;
    li.grid_dim[0] = heads;
    li.block_dim[0] = ATT_THREADS;
    li.lmem_size = (ATT_THREADS + seq_len) * sizeof(float);
    vx_event_h launch{}, read_xb{}, read_p{};
    TRY_VX(vx_enqueue_launch(queue, &li, 3, writes, &launch));
    TRY_VX(vx_enqueue_read(queue, xb, XB.handle, 0, vec_bytes, 1, &launch, &read_xb));
    if (prob) {
        TRY_VX(vx_enqueue_read(queue, prob, P.handle, 0,
              size_t(heads) * a.steps * sizeof(float), 1, &launch, &read_p));
        wait_and_release(read_p);
    }
    wait_and_release(read_xb);
    TRY_VX(vx_event_release(launch));
    for (auto e : writes) TRY_VX(vx_event_release(e));
    filled[layer] = pos + 1;
}
