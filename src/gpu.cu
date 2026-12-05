// Qwen4-35B-A3B の GPU カーネル。n 行 (n <= NB) のトークンをまとめて処理する。式は src/model.rs の CPU 版と同じ。
// 重みは .strata の S_K のまま VRAM に置き、カーネルが super-block (256 要素) を展開しながら掛ける。
// 行列の入出力は行ごとに詰めて並べる (x は [n][cols]、y は [n][rows])。
// 再帰する状態 (GDN の状態と畳み込みの履歴、PLE の畳み込みの履歴) は順伝播では書き換えず、*keep 行を採ると決まってから *_commit で進める。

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
#define NB 8
#define VOCAB 248320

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

// super-block の 8l..8l+7 番目の重みを q に展開し、倍率を eff に書く。lane l = 0..31
__device__ __forceinline__ void sb_dec8(int code, const u8* b, int l, const u8* e8p, float* q, float& eff) {
    float d = h2f(b[0] | (b[1] << 8));
    eff = d * (b[2 + (l >> 3)] * (1.0f / 255.0f));
    const u8* p = b + 6;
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
}

// S_K の行と x の内積 (1 warp)
__device__ __forceinline__ float sk_row_dot(int code, const u8* row, const float* x, int cols, const u8* e8p) {
    int l = threadIdx.x & 31, sbb = sb_bytes(code);
    float acc = 0;
    for (int s = 0; s < cols / 256; s++) {
        float q[8], eff, t = 0;
        sb_dec8(code, row + s * sbb, l, e8p, q, eff);
        for (int j = 0; j < 8; j++) t += q[j] * x[s * 256 + 8 * l + j];
        acc += eff * t;
    }
    return warp_sum(acc);
}

// y[b][r] = W[r]·x[b] (b < n)。1 warp が 1 行で、展開した重みを n 行で使い回す。ブロックは 8 warp
extern "C" __global__ void sk_mv(const u8* W, int code, const float* x, float* y, int rows, int cols, const u8* e8p, int n) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= rows) return;
    int sbb = sb_bytes(code);
    const u8* row = W + (size_t)r * (cols / 256) * sbb;
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0;
    for (int s = 0; s < cols / 256; s++) {
        float q[8], eff;
        sb_dec8(code, row + s * sbb, l, e8p, q, eff);
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b < n) {
                const float* xb = x + (size_t)b * cols + s * 256 + 8 * l;
                float t = 0;
                for (int j = 0; j < 8; j++) t += q[j] * xb[j];
                acc[b] += eff * t;
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if (b < n) {
            float v = warp_sum(acc[b]);
            if (l == 0) y[(size_t)b * rows + r] = v;
        }
    }
}

extern "C" __global__ void bf16_mv(const u16* W, const float* x, float* y, int rows, int cols, int n) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= rows) return;
    const u16* w = W + (size_t)r * cols;
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0;
    for (int i = l; i < cols; i += 32) {
        float wi = bf(w[i]);
#pragma unroll
        for (int b = 0; b < NB; b++)
            if (b < n) acc[b] += wi * x[(size_t)b * cols + i];
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if (b < n) {
            float v = warp_sum(acc[b]);
            if (l == 0) y[(size_t)b * rows + r] = v;
        }
    }
}

// 128 要素ごとの正規化 Walsh-Hadamard (自分自身が逆変換)。1 ブロック 128 スレッドが 1 区間。src と dst は同じでもよい
extern "C" __global__ void fwht(const float* src, float* dst) {
    __shared__ float v[128];
    int t = threadIdx.x;
    size_t b = (size_t)blockIdx.x * 128;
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

// group ごとの RMSNorm。(1 + w) を掛ける。1 ブロックが 1 group (blockDim = 256)。w は wg 個の group 分で、それを繰り返す
extern "C" __global__ void rms_group(const float* x, const float* w, float* out, int group, int wg) {
    const float* xs = x + (size_t)blockIdx.x * group;
    const float* ws = w + (blockIdx.x % wg) * group;
    float s = 0;
    for (int i = threadIdx.x; i < group; i += blockDim.x) s += xs[i] * xs[i];
    float r = rsqrtf(block_sum(s) / group + EPS);
    for (int i = threadIdx.x; i < group; i += blockDim.x) out[(size_t)blockIdx.x * group + i] = xs[i] * r * (1.0f + ws[i]);
}

extern "C" __global__ void silu_div(float* x, int n, float div) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu(x[i] / div);
}

// hyper-connection の入力: mixed[b][i] = mean_s sigmoid(w[b][s,i]) * hn[b][s,i]
extern "C" __global__ void hc_mix(const float* w, const float* hn, float* mixed, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * D) return;
    int b = i / D, c = i % D;
    float a = 0;
    for (int s = 0; s < HC; s++) a += sigm(w[b * HCD + s * D + c]) * hn[b * HCD + s * D + c];
    mixed[i] = a * 0.25f;
}

// h[b][s,i] += out[b][i] * 2 sigmoid(inj[b][s] / 4)
extern "C" __global__ void hc_inject(float* h, const float* out, const float* inj, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * HCD) return;
    int b = i / HCD, j = i % HCD;
    h[i] += out[b * D + j % D] * 2.0f * sigm(inj[b * HC + j / D] * 0.25f);
}

// Gated DeltaNet の因果的な畳み込み (幅 4) と silu。hist は [ch][3] で直前3トークン。hist は書き換えない
extern "C" __global__ void gdn_conv(const float* raw, const float* w, const float* hist, float* out, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CONV_DIM) return;
    const float* k = w + c * 4;
    float h0 = hist[c * 3], h1 = hist[c * 3 + 1], h2 = hist[c * 3 + 2];
    for (int b = 0; b < n; b++) {
        float r = raw[b * CONV_DIM + c];
        out[b * CONV_DIM + c] = silu(k[0] * h0 + k[1] * h1 + k[2] * h2 + k[3] * r);
        h0 = h1;
        h1 = h2;
        h2 = r;
    }
}

// 畳み込みの履歴を、先頭 *keep 行の分だけ進める
extern "C" __global__ void gdn_conv_commit(const float* raw, float* hist, const int* keep) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CONV_DIM) return;
    float* h = hist + c * 3;
    for (int b = 0; b < *keep; b++) {
        h[0] = h[1];
        h[1] = h[2];
        h[2] = raw[b * CONV_DIM + c];
    }
}

// Gated DeltaNet。1 ブロック (128 スレッド) が value head 1 本。スレッド j は状態 S[i][j] の列 j を持つ。
// 行 b の後の状態を snap[b] に書く (S は書き換えない)。a, b は [n][GVH]、c は [n][CONV_DIM]、z と out は [n][VAL_DIM]
extern "C" __global__ void gdn_step(const float* c, const float* a, const float* bb, const float* a_neg, const float* dt_bias, const float* S, float* snap,
                                    const float* z, const float* norm, float* out, int n) {
    __shared__ float q[GDIM], k[GDIM];
    int hv = blockIdx.x, hk = hv / (GVH / GKH), j = threadIdx.x;
    const size_t SZ = (size_t)GVH * GDIM * GDIM;
    for (int b = 0; b < n; b++) {
        const float* cb = c + (size_t)b * CONV_DIM;
        float qj = cb[hk * GDIM + j], kj = cb[KEY_DIM + hk * GDIM + j], vj = cb[2 * KEY_DIM + hv * GDIM + j];
        float qn = rsqrtf(block_sum(qj * qj) + 1e-6f) * rsqrtf((float)GDIM);
        float kn = rsqrtf(block_sum(kj * kj) + 1e-6f);
        q[j] = qj * qn;
        k[j] = kj * kn;
        __syncthreads();
        float x = a[b * GVH + hv] + dt_bias[hv];
        float decay = __expf(a_neg[hv] * (x > 20.0f ? x : log1pf(__expf(x))));
        float beta = sigm(bb[b * GVH + hv]);
        const float* src = (b == 0 ? S : snap + (b - 1) * SZ) + (size_t)hv * GDIM * GDIM;
        float* s = snap + b * SZ + (size_t)hv * GDIM * GDIM;
        float mem = 0;
        for (int i = 0; i < GDIM; i++) {
            float v = src[i * GDIM + j] * decay;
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
        out[(size_t)b * VAL_DIM + hv * GDIM + j] = o * r * norm[j] * sigm(z[(size_t)b * VAL_DIM + hv * GDIM + j]);
        __syncthreads();
    }
}

// S = snap[*keep - 1] (float4 単位)
extern "C" __global__ void gdn_commit(float4* S, const float4* snap, const int* keep) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t SZ4 = (size_t)GVH * GDIM * GDIM / 4;
    if (i < SZ4) S[i] = snap[(size_t)(*keep - 1) * SZ4 + i];
}

// full attention の q, k を頭ごとに RMSNorm (1 + w) し、先頭 64 次元に RoPE をかける。k と v は KV キャッシュの pos 行に書く。
// grid (NH + NKV, n): ブロック x 0..NH-1 が q、NH..NH+NKV-1 が k (256 スレッド)。行 b の位置は *pp + b
extern "C" __global__ void qk_prep(const float* qg, const float* k, const float* v, const float* qw, const float* kw, float* qs, float* kc, float* vc, const int* pp) {
    __shared__ float t[HD];
    int hb = blockIdx.x, b = blockIdx.y, i = threadIdx.x, pos = *pp + b;
    bool isq = hb < NH;
    int h = isq ? hb : hb - NH;
    float x = isq ? qg[(size_t)b * NH * 2 * HD + h * 2 * HD + i] : k[b * NKV * HD + h * HD + i];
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
        qs[b * NH * HD + h * HD + i] = y;
    } else {
        kc[(size_t)pos * NKV * HD + h * HD + i] = y;
        vc[(size_t)pos * NKV * HD + h * HD + i] = v[b * NKV * HD + h * HD + i];
    }
}

// grid (NH, n)、1 ブロック (256 スレッド) が query の頭 1 本。行 b は位置 0..*pp + b を見る (合計 2048 まで)。
// fixed > 0 なら因果的な制限をせず、どの行も 0..*pp + fixed - 1 を見る (DFly2 の草稿ブロック)
extern "C" __global__ void attn(const float* qs, const float* kc, const float* vc, const float* qg, float* out, const int* pp, int fixed) {
    __shared__ float sc[2048];
    __shared__ float q[HD];
    int h = blockIdx.x, b = blockIdx.y, kh = h / (NH / NKV), t = threadIdx.x, w = t >> 5, l = t & 31;
    int n = *pp + (fixed > 0 ? fixed : b + 1);
    q[t] = qs[b * NH * HD + h * HD + t];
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
    out[b * NH * HD + h * HD + t] = o / sum * sigm(qg[(size_t)b * NH * 2 * HD + h * 2 * HD + HD + t]);
}

// 256 expert の logits から上位 8 個を選び、softmax の重みを 8 個で正規化する。grid n、1 ブロック 256 スレッド
extern "C" __global__ void topk8(const float* logits, int* ids, float* wts) {
    __shared__ float v[NEXP];
    __shared__ float best_v[TOPK];
    __shared__ int best_i[TOPK];
    int t = threadIdx.x, b = blockIdx.x;
    v[t] = logits[b * NEXP + t];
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
            ids[b * TOPK + k] = best_i[k];
            wts[b * TOPK + k] = __expf(best_v[k] - best_v[0]) / s;
        }
    }
}

// expert の gate/up。grid (FF/8, TOPK, n)、1 warp が act の1要素。act[b][k][i] = silu(g) u / S_xd[i]
// 表 eoff/edn/ecode は [層 * 256 + expert]。ecode は (gu, dn) の組
extern "C" __global__ void moe_gu(const u8* base, const u64* eoff, const unsigned* edn, const u8* ecode, int layer, const int* ids, const float* xr,
                                  float* act, const u8* e8p) {
    int k = blockIdx.y, b = blockIdx.z, i = blockIdx.x * 8 + (threadIdx.x >> 5);
    int e = layer * NEXP + ids[b * TOPK + k];
    const u8* body = base + eoff[e];
    int code = ecode[2 * e], rb = D / 256 * sb_bytes(code);
    const u8* w = body + 2 * FF;
    const float* x = xr + b * D;
    float g = sk_row_dot(code, w + (size_t)i * rb, x, D, e8p);
    float u = sk_row_dot(code, w + (size_t)(FF + i) * rb, x, D, e8p);
    if ((threadIdx.x & 31) == 0) act[(b * TOPK + k) * FF + i] = silu(g) * u / h2f(body[2 * i] | (body[2 * i + 1] << 8));
}

// expert の down と重み付きの和。grid (D/8, n)、1 warp が出力 1 行で、8 expert を足す
extern "C" __global__ void moe_dn(const u8* base, const u64* eoff, const unsigned* edn, const u8* ecode, int layer, const int* ids, const float* wts,
                                  const float* act, float* y, const u8* e8p) {
    int b = blockIdx.y, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    float acc = 0;
    for (int k = 0; k < TOPK; k++) {
        int e = layer * NEXP + ids[b * TOPK + k];
        int code = ecode[2 * e + 1], rb = FF / 256 * sb_bytes(code);
        acc += wts[b * TOPK + k] * sk_row_dot(code, base + eoff[e] + edn[e] + (size_t)r * rb, act + (b * TOPK + k) * FF, FF, e8p);
    }
    if ((threadIdx.x & 31) == 0) y[b * D + r] = acc;
}

// y[b] += sigmoid(g[b]) * sh[b]
extern "C" __global__ void add_gated(float* y, const float* sh, const float* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * D) y[i] += sigm(g[i / D]) * sh[i];
}

extern "C" __global__ void swiglu(const float* g, const float* u, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu(g[i]) * u[i];
}

// PLE のゲート。grid HC * n、1 ブロック (256 スレッド) が行 b の流れ s 1本。gv[s,i] = sigmoid(sign(g) sqrt(max(|g|, 1e-6))) * value[i]
extern "C" __global__ void ple_gate(const float* key, const float* q, const float* value, float* gv) {
    int s = blockIdx.x % HC, b = blockIdx.x / HC;
    size_t o = (size_t)b * HCD + s * D;
    float a = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) a += key[o + i] * q[o + i];
    float g = block_sum(a) * rsqrtf((float)D);
    float sg = sigm(sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f));
    for (int i = threadIdx.x; i < D; i += blockDim.x) gv[o + i] = sg * value[b * D + i];
}

// PLE の畳み込み (幅 4、間隔 3) と残差。hist は [9][HCD] (古い順) の norm_conv 出力。h += gv + silu(conv)。hist は書き換えない
// 時刻 t の値: t < 9 なら hist[t]、それ以降は gvn[t - 9]
__device__ __forceinline__ float ple_at(const float* hist, const float* gvn, int t, int c) { return t < 9 ? hist[t * HCD + c] : gvn[(size_t)(t - 9) * HCD + c]; }

extern "C" __global__ void ple_conv(const float* gv, const float* gvn, const float* w, const float* hist, float* h, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    const float* k = w + c * 4;
    for (int b = 0; b < n; b++) {
        float x = k[0] * ple_at(hist, gvn, b, c) + k[1] * ple_at(hist, gvn, b + 3, c) + k[2] * ple_at(hist, gvn, b + 6, c) + k[3] * ple_at(hist, gvn, b + 9, c);
        h[(size_t)b * HCD + c] += gv[(size_t)b * HCD + c] + silu(x);
    }
}

extern "C" __global__ void ple_commit(const float* gvn, float* hist, const int* keep) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float t[9];
    for (int i = 0; i < 9; i++) t[i] = ple_at(hist, gvn, *keep + i, c);
    for (int i = 0; i < 9; i++) hist[i * HCD + c] = t[i];
}

// 行ごとの argmax。grid n、1024 スレッド
extern "C" __global__ void argmax(const float* logits, int* out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* x = logits + (size_t)blockIdx.x * VOCAB;
    float v = -1e30f;
    int idx = 0;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
        if (x[i] > v) v = x[i], idx = i;
    for (int o = 16; o; o >>= 1) {
        float v2 = __shfl_xor_sync(0xffffffff, v, o);
        int i2 = __shfl_xor_sync(0xffffffff, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) bv[w] = v, bi[w] = idx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); k++)
            if (bv[k] > v || (bv[k] == v && bi[k] < idx)) v = bv[k], idx = bi[k];
        out[blockIdx.x] = idx;
    }
}

// ---- DFly2 の草稿モデル (src/dfly.rs) ----

// S_K の行 ids[b] を展開する (回転したまま)。grid (n, cols/256)、1 warp
extern "C" __global__ void embed_rows(const u8* W, int code, const int* ids, float* out, int cols, const u8* e8p) {
    int b = blockIdx.x, s = blockIdx.y, l = threadIdx.x;
    int sbb = sb_bytes(code);
    const u8* row = W + (size_t)ids[b] * (cols / 256) * sbb;
    float q[8], eff;
    sb_dec8(code, row + s * sbb, l, e8p, q, eff);
    for (int j = 0; j < 8; j++) out[(size_t)b * cols + s * 256 + 8 * l + j] = eff * q[j];
}

// x[i] = src[(*keep - 1) * n + i]
extern "C" __global__ void select_row(const float* src, const int* keep, float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = src[(size_t)(*keep - 1) * n + i];
}

// 草稿ブロックの入力 [NB][D]: 行 0 は e0 + fus * gate (MTPFusion)、残りは mask
extern "C" __global__ void dr_init(float* x, const float* e0, const float* fus, const float* gate, const float* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NB * D) return;
    int c = i % D;
    x[i] = i < D ? e0[c] + fus[c] * gate[c] : mask[c];
}

extern "C" __global__ void add(float* y, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

extern "C" __global__ void add3(float* y, const float* a, const float* b, const float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i] + c[i];
}

// 補正の q (NH 頭、詰めた [NH][HD]) と k_blk (NKV 頭) を RMSNorm (1 + w) し、位置 *pp + slot の RoPE をかける。
// grid NH + NKV、256 スレッド。q はその場で、k は kbc[slot] に書く
extern "C" __global__ void dr_qk(float* q, const float* kraw, float* kbc, const float* qw, const float* kw, int slot, const int* pp) {
    __shared__ float t[HD];
    int hb = blockIdx.x, i = threadIdx.x, pos = *pp + slot;
    bool isq = hb < NH;
    int h = isq ? hb : hb - NH;
    float x = isq ? q[h * HD + i] : kraw[h * HD + i];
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
    if (isq) q[h * HD + i] = y;
    else kbc[(slot * NKV + h) * HD + i] = y;
}

// 補正の注意 (AttentiveCorrection)。grid NH、256 スレッド。
// 文脈: 本体の KV キャッシュの位置 0..*pp-1 (ゲートなし)。ブロック内: kbc/vbc の slot 0..slot に相対位置の bias と sink を足し、tanh のゲートを掛ける
extern "C" __global__ void dr_cattn(const float* q, const float* kc, const float* vc, const int* pp, const float* kbc, const float* vbc, int slot,
                                    const float* sink, const float* relb, const float* glin, const float* gbias, float* out) {
    __shared__ float sc[2048];
    __shared__ float qs[HD];
    __shared__ float bs[NB];
    int h = blockIdx.x, kh = h / (NH / NKV), t = threadIdx.x, w = t >> 5, l = t & 31;
    int n = *pp;
    qs[t] = q[h * HD + t];
    __syncthreads();
    for (int p = w; p < n; p += 8) {
        const float* kk = kc + (size_t)p * NKV * HD + kh * HD;
        float s = 0;
        for (int i = l; i < HD; i += 32) s += qs[i] * kk[i];
        s = warp_sum(s);
        if (l == 0) sc[p] = s * 0.0625f;
    }
    for (int j = w; j <= slot; j += 8) {
        const float* kk = kbc + (j * NKV + kh) * HD;
        float s = 0;
        for (int i = l; i < HD; i += 32) s += qs[i] * kk[i];
        s = warp_sum(s);
        if (l == 0) bs[j] = s * 0.0625f + relb[h * 16 + (slot - j)];
    }
    __syncthreads();
    float mx = -1e30f;
    for (int p = 0; p < n; p++) mx = fmaxf(mx, sc[p]);
    float sum = 0;
    for (int p = 0; p < n; p++) sum += __expf(sc[p] - mx);
    float o = 0;
    for (int p = 0; p < n; p++) o += __expf(sc[p] - mx) * vc[(size_t)p * NKV * HD + kh * HD + t];
    o /= sum;
    // ブロック内: probs = exp(s - logaddexp(logsumexp(s), sink))
    float bm = sink[h];
    for (int j = 0; j <= slot; j++) bm = fmaxf(bm, bs[j]);
    float tot = __expf(sink[h] - bm);
    for (int j = 0; j <= slot; j++) tot += __expf(bs[j] - bm);
    float rd = 0;
    for (int j = 0; j <= slot; j++) rd += __expf(bs[j] - bm) / tot * vbc[(j * NKV + kh) * HD + t];
    float g = tanhf(glin[h] + gbias[h * 16 + slot]);
    out[h * HD + t] = o + rd * g;
}
