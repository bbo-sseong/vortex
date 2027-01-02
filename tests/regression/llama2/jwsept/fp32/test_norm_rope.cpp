// New regression checks for the reconstructed port, separate from the WSL logs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

extern "C" void vortex_init();
extern "C" void vortex_cleanup();
extern "C" void vortex_rmsnorm(float*, const float*, const float*, int);
extern "C" void vortex_rope(float*, float*, int, int, int, int);

using Vec = std::vector<float>;

static void compare(const char* label, const Vec& ref, const Vec& got) {
    float maximum = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float e = std::abs(ref[i] - got[i]);
        if (!std::isfinite(e) || e > 1e-5f) {
            std::fprintf(stderr, "%s[%zu] expected %g, got %g\n", label, i, ref[i], got[i]);
            std::exit(EXIT_FAILURE);
        }
        maximum = std::max(maximum, e);
    }
    std::printf("%s max_err=%.8g\n", label, maximum);
}

static void rotate(Vec& x, int pos, int head) {
    for (int i = 0; i < (int)x.size(); i += 2) {
        float freq = 1.f / powf(10000.f, (i % head) / (float)head);
        float c = cosf(pos * freq), s = sinf(pos * freq);
        float a = x[i], b = x[i+1];
        x[i] = a*c - b*s;
        x[i+1] = a*s + b*c;
    }
}

int main() {
    vortex_init();
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    constexpr int dim = 288, head = 48;
    Vec x(dim), w(dim), expected(dim);
    float ss = 0.f;
    for (int i = 0; i < dim; ++i) {
        x[i] = dist(gen);
        w[i] = dist(gen);
        ss += x[i] * x[i];
    }
    float scale = 1.f / sqrtf(ss / dim + 1e-5f);
    for (int i = 0; i < dim; ++i)
        expected[i] = w[i] * (scale * x[i]);
    Vec y = x;
    vortex_rmsnorm(y.data(), y.data(), w.data(), dim);
    compare("RMSNorm in-place", expected, y);
    for (int kv : {dim, 2 * head}) {
        for (int pos : {0, 1, 10, 100, 255}) {
            Vec q = x, k(w.begin(), w.begin()+kv);
            Vec qr = q, kr = k;
            rotate(qr, pos, head);
            rotate(kr, pos, head);
            vortex_rope(q.data(), k.data(), pos, dim, kv, head);
            std::printf("pos=%d kv_dim=%d ", pos, kv);
            compare("RoPE Q", qr, q);
            compare("RoPE K", kr, k);
        }
    }
    vortex_cleanup();
    std::puts("RMSNorm and RoPE passed");
}
