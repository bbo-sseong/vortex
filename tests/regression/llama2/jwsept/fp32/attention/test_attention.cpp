#include "attention_host.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>
using Vec = std::vector<float>;
using std::size_t;
constexpr int H = 6, D = 48, DIM = H*D, SEQ = 256, LAYERS = 6;
constexpr float tol = 1e-4f;

// Match the order used by run.c: compute scores, normalize, then sum values.
static void reference(const float* q, const float* k, const float* v,
                      int kv_heads, int T, float* prob, float* xb) {
    const int stride = kv_heads*D;
    for (int h=0; h<H; ++h) {
        const int off = h / (H/kv_heads) * D;
        float* p = prob + h*T;
        for (int t=0; t<T; ++t) {
            float score = 0;
            for (int j=0; j<D; ++j)
                score += q[h*D+j] * k[t*stride+off+j];
            p[t] = score / std::sqrt(float(D));
        }
        float peak = *std::max_element(p, p+T);
        float sum = 0;
        for (int t=0; t<T; ++t) { p[t] = std::exp(p[t] - peak); sum += p[t]; }
        for (int t=0; t<T; ++t) {
            p[t] /= sum;
            for (int j=0; j<D; ++j) xb[h*D+j] += p[t] * v[t*stride+off+j];
        }
    }
}

static float max_error(const Vec& a, const Vec& b) {
    float worst = 0;
    for (size_t i=0; i<a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        worst = std::max(worst, std::fabs(a[i]-b[i]));
    }
    return worst;
}

int main() {
    vx_device_h dev{};
    vx_queue_h queue{};
    vx_queue_info_t qi{sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
    if (vx_device_open(0, &dev) || vx_queue_create(dev, &qi, &queue)) {
        std::fprintf(stderr, "Vortex init failed\n"); return 1;
    }
    attention_open(dev, queue);
    int fails = 0, cases = 0;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> rnd(-1.0f, 1.0f);
    for (int kv_heads : {6, 2}) {
        const int kv = kv_heads * D;
        Vec q(DIM), k(LAYERS*SEQ*kv), v(k.size());
        for (float& z : k) z = rnd(rng);
        for (float& z : v) z = rnd(rng);
        auto check = [&](int layer, int pos, bool negative=false, bool debug=true) {
            int T = pos+1;
            float* keys = k.data()+layer*SEQ*kv;
            float* values = v.data()+layer*SEQ*kv;
            for (float& z : q) z = negative ? 1.0f : rnd(rng);
            if (negative)
                for (int i=0; i<T*kv; ++i) keys[i] = -21.0f + rnd(rng);
            Vec cpu(DIM, 0), gpu(DIM, NAN), ref(H*T), p(H*T, NAN);
            reference(q.data(), keys, values, kv_heads, T, ref.data(), cpu.data());
            vortex_attention(gpu.data(), q.data(), keys, values, layer, pos,
                LAYERS, SEQ, DIM, kv, H/kv_heads, D, debug ? p.data() : nullptr);
            float err = max_error(cpu, gpu), pe = 0, se = 0;
            bool ok = err <= tol;
            if (debug) {
                pe = max_error(ref, p);
                for (int h=0; h<H; ++h) {
                    double sum = 0;
                    for (int t=0; t<T; ++t) {
                        float a = p[h*T+t];
                        ok &= a >= 0 && a <= 1;
                        sum += a;
                    }
                    se = std::max(se, (float)std::abs(sum-1));
                }
                ok &= pe <= tol && se <= 1e-5f;
            }
            if (pos==0 && kv_heads==H)
                for (int i=0;i<DIM;++i) ok &= gpu[i] == values[i];
            std::printf("KV=%d layer=%d pos=%3d  xb_err=%.2e  ",kv_heads,layer,pos,err);
            if (debug) std::printf("p_err=%.2e  sum_err=%.2e  ",pe,se);
            else std::printf("output-only  ");
            std::printf("%s%s\n", negative ? "negative  " : "", ok ? "PASS" : "FAIL");
            std::fflush(stdout);
            ++cases;
            if (!ok) ++fails;
        };
        check(0,0); check(5,0); check(0,1); check(5,1); // independent layer caches
        check(0,15); check(0,16); check(0,17); // 16-thread boundary
        check(0,255); check(2,3,true); // full context and very negative scores
        check(0,0,false,false); check(0,1,false,false); // model path, reset at 0
    }
    attention_close();
    vx_queue_release(queue);
    vx_device_dump_perf(dev, stdout);
    vx_device_release(dev);
    std::printf("%d/%d cases passed. %s\n", cases-fails,cases,fails?"FAILED!":"PASSED!");
    return fails ? 1 : 0;
}
