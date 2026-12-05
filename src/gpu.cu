// Qwen4-35B-A3B の GPU カーネル (1トークンずつ)。式は src/model.rs の CPU 版と同じ。
// 重みは .strata の S_K のまま VRAM に置き、カーネルが super-block (256 要素) を展開しながら掛ける。

#define D 2048
#define HC 4
#define HCD 8192
#define EPS 1e-6f
#define FF 512
#define TOPK 8
#define NEXP 256
#define GDIM 128
#define GVH 32
#define GKH 16
#define KEY_DIM 2048
#define VAL_DIM 4096
#define CONV_DIM 8192
#define NH 16
#define NKV 2
#define HD 256
#define ROPE 64

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long long u64;

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float bf(u16 x) { return __int_as_float((unsigned)x << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// ブロック内の総和 (blockDim.x は 32 の倍数、最大 1024)
__device__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) s[w] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t += s[i];
    return t;
}

__device__ __forceinline__ int sb_bytes(int code) {
    return code == 1 ? 58 : (code == 2 || code == 7) ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262;
}

// super-block の 8l..8l+7 番目の重みと x[0..8) の内積 (倍率 eff を掛けたもの)。lane l = 0..31
__device__ __forceinline__ float sb_dot8(int code, const u8* b, int l, const float* x, const u8* e8p) {
    float d = h2f(b[0] | (b[1] << 8));
    float eff = d * (b[2 + (l >> 3)] * (1.0f / 255.0f));
    const u8* p = b + 6;
    float q[8];
    switch (code) {
    case 1:
        for (int j = 0; j < 8; j++) {
            int i = 8 * l + j;
            int v = p[i / 5];
            for (int k = i % 5; k > 0; k--) v /= 3;
            q[j] = (float)(v % 3 - 1);
        }
        break;
    case 2: {
        unsigned w = p[2 * l] | (p[2 * l + 1] << 8);
        for (int j = 0; j < 8; j++) q[j] = (float)((w >> (2 * j)) & 3) - 1.5f;
        break;
    }
    case 3: {
        unsigned w = p[2 * l] | (p[2 * l + 1] << 8), hi = p[64 + l];
        for (int j = 0; j < 8; j++) q[j] = (float)(((w >> (2 * j)) & 3) | (((hi >> j) & 1) << 2)) - 3.5f;
        break;
    }
    case 4:
        for (int j = 0; j < 8; j++) q[j] = (float)((p[4 * l + (j >> 1)] >> (4 * (j & 1))) & 15) - 7.5f;
        break;
    case 5: {
        unsigned hi = p[128 + l];
        for (int j = 0; j < 8; j++) q[j] = (float)(((p[4 * l + (j >> 1)] >> (4 * (j & 1))) & 15) | (((hi >> j) & 1) << 4)) - 15.5f;
        break;
    }
    case 6: {
        unsigned hi = p[128 + 2 * l] | (p[128 + 2 * l + 1] << 8);
        for (int j = 0; j < 8; j++) q[j] = (float)(((p[4 * l + (j >> 1)] >> (4 * (j & 1))) & 15) | (((hi >> (2 * j)) & 3) << 4)) - 31.5f;
        break;
    }
    case 7: {
        int idx = p[2 * l], sg = p[2 * l + 1];
        for (int j = 0; j < 8; j++) {
            float m = (float)e8p[idx * 8 + j];
            q[j] = ((sg >> j) & 1) ? -m : m;
        }
        break;
    }
    default:
        for (int j = 0; j < 8; j++) q[j] = (float)(signed char)p[8 * l + j];
    }
    float s = 0;
    for (int j = 0; j < 8; j++) s += q[j] * x[j];
    return eff * s;
}

// S_K の行と x の内積 (1 warp)
__device__ __forceinline__ float sk_row_dot(int code, const u8* row, const float* x, int cols, const u8* e8p) {
    int l = threadIdx.x & 31, sbb = sb_bytes(code);
    float acc = 0;
    for (int s = 0; s < cols / 256; s++) acc += sb_dot8(code, row + s * sbb, l, x + s * 256 + 8 * l, e8p);
    return warp_sum(acc);
}

// y[r] = W[r]·x。1 warp が 1 行、ブロックは 8 warp
extern "C" __global__ void sk_mv(const u8* W, int code, const float* x, float* y, int rows, int cols, const u8* e8p) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v = sk_row_dot(code, W + (size_t)r * (cols / 256) * sb_bytes(code), x, cols, e8p);
    if ((threadIdx.x & 31) == 0) y[r] = v;
}

extern "C" __global__ void bf16_mv(const u16* W, const float* x, float* y, int rows, int cols) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= rows) return;
    const u16* w = W + (size_t)r * cols;
    float acc = 0;
    for (int i = l; i < cols; i += 32) acc += bf(w[i]) * x[i];
    acc = warp_sum(acc);
    if (l == 0) y[r] = acc;
}

// 128 要素ごとの正規化 Walsh-Hadamard (自分自身が逆変換)。1 ブロック 128 スレッドが 1 区間。src と dst は同じでもよい
extern "C" __global__ void fwht(const float* src, float* dst) {
    __shared__ float v[128];
    int t = threadIdx.x, b = blockIdx.x * 128;
    v[t] = src[b + t];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        float a = v[t], c = v[t ^ h];
        __syncthreads();
        v[t] = (t & h) ? c - a : a + c;
        __syncthreads();
    }
    dst[b + t] = v[t] * 0.08838834764831845f;
}

// group ごとの RMSNorm。(1 + w) を掛ける。1 ブロックが 1 group (blockDim = 256)
extern "C" __global__ void rms_group(const float* x, const float* w, float* out, int group) {
    const float* xs = x + blockIdx.x * group;
    float s = 0;
    for (int i = threadIdx.x; i < group; i += blockDim.x) s += xs[i] * xs[i];
    float r = rsqrtf(block_sum(s) / group + EPS);
    for (int i = threadIdx.x; i < group; i += blockDim.x) out[blockIdx.x * group + i] = xs[i] * r * (1.0f + w[blockIdx.x * group + i]);
}

extern "C" __global__ void silu_div(float* x, int n, float div) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu(x[i] / div);
}

// hyper-connection の入力: mixed[i] = mean_s sigmoid(w[s,i]) * hn[s,i]
extern "C" __global__ void hc_mix(const float* w, const float* hn, float* mixed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float a = 0;
    for (int s = 0; s < HC; s++) a += sigm(w[s * D + i]) * hn[s * D + i];
    mixed[i] = a * 0.25f;
}

// h[s,i] += out[i] * 2 sigmoid(inj[s] / 4)
extern "C" __global__ void hc_inject(float* h, const float* out, const float* inj) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HCD) return;
    h[i] += out[i % D] * 2.0f * sigm(inj[i / D] * 0.25f);
}

// Gated DeltaNet の因果的な畳み込み (幅 4) と silu。hist は [ch][3] で直前3トークン
extern "C" __global__ void gdn_conv(const float* raw, const float* w, float* hist, float* out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CONV_DIM) return;
    const float* k = w + c * 4;
    float* h = hist + c * 3;
    float r = raw[c];
    out[c] = silu(k[0] * h[0] + k[1] * h[1] + k[2] * h[2] + k[3] * r);
    h[0] = h[1];
    h[1] = h[2];
    h[2] = r;
}

// Gated DeltaNet の1ステップ。1 ブロック (128 スレッド) が value head 1 本。スレッド j は状態 S[i][j] の列 j を持つ
extern "C" __global__ void gdn_step(const float* c, const float* a, const float* b, const float* a_neg, const float* dt_bias, float* S, const float* z,
                                    const float* norm, float* out) {
    __shared__ float q[GDIM], k[GDIM];
    int hv = blockIdx.x, hk = hv / (GVH / GKH), j = threadIdx.x;
    float qj = c[hk * GDIM + j], kj = c[KEY_DIM + hk * GDIM + j], vj = c[2 * KEY_DIM + hv * GDIM + j];
    float qn = rsqrtf(block_sum(qj * qj) + 1e-6f) * rsqrtf((float)GDIM);
    float kn = rsqrtf(block_sum(kj * kj) + 1e-6f);
    q[j] = qj * qn;
    k[j] = kj * kn;
    __syncthreads();
    float x = a[hv] + dt_bias[hv];
    float decay = __expf(a_neg[hv] * (x > 20.0f ? x : log1pf(__expf(x))));
    float beta = sigm(b[hv]);
    float* s = S + (size_t)hv * GDIM * GDIM;
    float mem = 0;
    for (int i = 0; i < GDIM; i++) {
        float v = s[i * GDIM + j] * decay;
        s[i * GDIM + j] = v;
        mem += v * k[i];
    }
    float delta = (vj - mem) * beta;
    float o = 0;
    for (int i = 0; i < GDIM; i++) {
        float v = s[i * GDIM + j] + k[i] * delta;
        s[i * GDIM + j] = v;
        o += v * q[i];
    }
    float r = rsqrtf(block_sum(o * o) / GDIM + EPS);
    out[hv * GDIM + j] = o * r * norm[j] * sigm(z[hv * GDIM + j]);
}

// full attention の q, k を頭ごとに RMSNorm (1 + w) し、先頭 64 次元に RoPE をかける。k と v は KV キャッシュの pos 行に書く。
// ブロック 0..NH-1 が q、NH..NH+NKV-1 が k (256 スレッド)
extern "C" __global__ void qk_prep(const float* qg, const float* k, const float* v, const float* qw, const float* kw, float* qs, float* kc, float* vc, const int* pp) {
    int pos = *pp;
    __shared__ float t[HD];
    int hb = blockIdx.x, i = threadIdx.x;
    bool isq = hb < NH;
    int h = isq ? hb : hb - NH;
    float x = isq ? qg[h * 2 * HD + i] : k[h * HD + i];
    float r = rsqrtf(block_sum(x * x) / HD + EPS);
    t[i] = x * r * (1.0f + (isq ? qw[i] : kw[i]));
    __syncthreads();
    float y = t[i];
    if (i < ROPE) {
        int f = i % (ROPE / 2);
        float ang = (float)pos * powf(1.0e7f, -(2.0f * f) / ROPE);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        y = i < ROPE / 2 ? t[i] * cs - t[i + ROPE / 2] * sn : t[i] * cs + t[i - ROPE / 2] * sn;
    }
    if (isq) {
        qs[h * HD + i] = y;
    } else {
        kc[(size_t)pos * NKV * HD + h * HD + i] = y;
        vc[(size_t)pos * NKV * HD + h * HD + i] = v[h * HD + i];
    }
}

// 1 ブロック (256 スレッド) が query の頭 1 本。n は見える位置の数 (n <= 2048)
extern "C" __global__ void attn(const float* qs, const float* kc, const float* vc, const float* qg, float* out, const int* pp) {
    int n = *pp + 1;
    __shared__ float sc[2048];
    __shared__ float q[HD];
    int h = blockIdx.x, kh = h / (NH / NKV), t = threadIdx.x, w = t >> 5, l = t & 31;
    q[t] = qs[h * HD + t];
    __syncthreads();
    for (int p = w; p < n; p += 8) {
        const float* kk = kc + (size_t)p * NKV * HD + kh * HD;
        float s = 0;
        for (int i = l; i < HD; i += 32) s += q[i] * kk[i];
        s = warp_sum(s);
        if (l == 0) sc[p] = s * 0.0625f;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int p = 0; p < n; p++) mx = fmaxf(mx, sc[p]);
    __syncthreads();
    float sum = 0;
    for (int p = t; p < n; p += 256) {
        float e = __expf(sc[p] - mx);
        sc[p] = e;
        sum += e;
    }
    sum = block_sum(sum);
    float o = 0;
    for (int p = 0; p < n; p++) o += sc[p] * vc[(size_t)p * NKV * HD + kh * HD + t];
    out[h * HD + t] = o / sum * sigm(qg[h * 2 * HD + HD + t]);
}

// 256 expert の logits から上位 8 個を選び、softmax の重みを 8 個で正規化する。1 ブロック 256 スレッド
extern "C" __global__ void topk8(const float* logits, int* ids, float* wts) {
    __shared__ float v[NEXP];
    __shared__ float best_v[TOPK];
    __shared__ int best_i[TOPK];
    int t = threadIdx.x;
    v[t] = logits[t];
    __syncthreads();
    if (t == 0) {
        for (int k = 0; k < TOPK; k++) {
            int bi = 0;
            for (int i = 1; i < NEXP; i++)
                if (v[i] > v[bi]) bi = i;
            best_i[k] = bi;
            best_v[k] = v[bi];
            v[bi] = -1e30f;
        }
        float s = 0;
        for (int k = 0; k < TOPK; k++) s += __expf(best_v[k] - best_v[0]);
        for (int k = 0; k < TOPK; k++) {
            ids[k] = best_i[k];
            wts[k] = __expf(best_v[k] - best_v[0]) / s;
        }
    }
}

// expert の gate/up。grid (FF/8, TOPK)、1 warp が act の1要素。act[k][i] = silu(g) u / S_xd[i]
// 表 eoff/edn/ecode は [層 * 256 + expert]。ecode は (gu, dn) の組
extern "C" __global__ void moe_gu(const u8* base, const u64* eoff, const unsigned* edn, const u8* ecode, int layer, const int* ids, const float* xr,
                                  float* act, const u8* e8p) {
    int k = blockIdx.y, i = blockIdx.x * 8 + (threadIdx.x >> 5);
    int e = layer * NEXP + ids[k];
    const u8* body = base + eoff[e];
    int code = ecode[2 * e], rb = D / 256 * sb_bytes(code);
    const u8* w = body + 2 * FF;
    float g = sk_row_dot(code, w + (size_t)i * rb, xr, D, e8p);
    float u = sk_row_dot(code, w + (size_t)(FF + i) * rb, xr, D, e8p);
    if ((threadIdx.x & 31) == 0) act[k * FF + i] = silu(g) * u / h2f(body[2 * i] | (body[2 * i + 1] << 8));
}

// expert の down と重み付きの和。1 warp が出力 1 行で、8 expert を足す
extern "C" __global__ void moe_dn(const u8* base, const u64* eoff, const unsigned* edn, const u8* ecode, int layer, const int* ids, const float* wts,
                                  const float* act, float* y, const u8* e8p) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    float acc = 0;
    for (int k = 0; k < TOPK; k++) {
        int e = layer * NEXP + ids[k];
        int code = ecode[2 * e + 1], rb = FF / 256 * sb_bytes(code);
        acc += wts[k] * sk_row_dot(code, base + eoff[e] + edn[e] + (size_t)r * rb, act + k * FF, FF, e8p);
    }
    if ((threadIdx.x & 31) == 0) y[r] = acc;
}

// y += sigmoid(g[0]) * sh
extern "C" __global__ void add_gated(float* y, const float* sh, const float* g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) y[i] += sigm(g[0]) * sh[i];
}

extern "C" __global__ void swiglu(const float* g, const float* u, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu(g[i]) * u[i];
}

// PLE のゲート。1 ブロック (256 スレッド) が流れ s 1本。gv[s,i] = sigmoid(sign(g) sqrt(max(|g|, 1e-6))) * value[i]
extern "C" __global__ void ple_gate(const float* key, const float* q, const float* value, float* gv) {
    int s = blockIdx.x;
    float a = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) a += key[s * D + i] * q[s * D + i];
    float g = block_sum(a) * rsqrtf((float)D);
    float sg = sigm(sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f));
    for (int i = threadIdx.x; i < D; i += blockDim.x) gv[s * D + i] = sg * value[i];
}

// PLE の畳み込み (幅 4、間隔 3) と残差。hist は [9][HCD] (古い順) の norm_conv 出力。h += gv + silu(conv)
extern "C" __global__ void ple_conv(const float* gv, const float* gvn, const float* w, float* hist, float* h) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    const float* k = w + c * 4;
    float x = k[0] * hist[c] + k[1] * hist[3 * HCD + c] + k[2] * hist[6 * HCD + c] + k[3] * gvn[c];
    h[c] += gv[c] + silu(x);
    for (int r = 0; r < 8; r++) hist[r * HCD + c] = hist[(r + 1) * HCD + c];
    hist[8 * HCD + c] = gvn[c];
}
