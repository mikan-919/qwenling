// Qwen4-35B-A3B-Compact + DFly2 の RTX 5060 Ti (sm_120, 36 SM, GDDR7 448 GB/s) 極限チューニング版カーネル。
// - Hyper-Connection: Tensor Core (mma_f16) + Split-K=4 (72 ブロック = 36 SM x 2) + warp-level hc_mix 融合
// - S6_K: 8 行ワープ・コアレスドタイル (+0 B VRAM) + PRMT/HSUB2 2 命令展開 + ソフトウェアパイプライン
// - GDN: 256 スレッド・レジスタ常駐 float4 sr[16] (Dynamic Shared Memory 0 B, 128-bit コアレスド, スピル 0 B)
// - MoE (S1.5/S2_E8P/S3_K/S4_K): 均一 L1 __ldg + バリア 0 回 + バンクコンフリクト 0 の s_acc (スピル 0 B)
// - S8_K: 16 行/ブロック (128 スレッド) で 36 SM wave 最適化
// - DFly2: c_all 前半/後半分割バッチ化 + slot0/1 e0 共有 + 5-bit Bit-Plane __popc 1-bit Coarse-to-Fine lm_head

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
#define IX_NH 4
#define IX_NKV 1
#define IX_HD 128
#define IX_BLK 4
#define IX_BUDGET 2048
#define IX_TOPK 512
#define QKV_STRIDE (NH * 2 * HD + 2 * NKV * HD)
#define QKV_IX_STRIDE (QKV_STRIDE + (IX_NH + IX_NKV) * IX_HD)
#define NB 8
#define PF_MT 64
#define VOCAB 248320
#define INFINITY_F __int_as_float(0x7f800000)

#define PDL() asm volatile("griddepcontrol.wait;\n\tgriddepcontrol.launch_dependents;" ::: "memory")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_LAUNCH() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned short bf16;
typedef unsigned short half_t;
typedef unsigned long long u64;

__constant__ float ROPE_INV[32] = {
    1.0000000000f, 0.6042963902f, 0.3651741273f, 0.2206734069f, 0.1333521432f, 0.0805842188f, 0.0486967525f, 0.0294272718f,
    0.0177827941f, 0.0107460783f, 0.0064938163f, 0.0039241898f, 0.0023713737f, 0.0014330126f, 0.0008659643f, 0.0005232991f,
    0.0003162278f, 0.0001910953f, 0.0001154782f, 0.0000697831f, 0.0000421697f, 0.0000254830f, 0.0000153993f, 0.0000093057f,
    0.0000056234f, 0.0000033982f, 0.0000020535f, 0.0000012409f, 0.0000007499f, 0.0000004532f, 0.0000002738f, 0.0000001655f,
};

// 1.0e7^(-2*i/64) exact double-precision frequencies to prevent FP32 phase cancellation at pos=1M..16M
__constant__ double ROPE_INV_F64[32] = {
    1.0, 0.60429639023813286, 0.36517412725483772, 0.22067340690845899,
    0.1333521432163324, 0.080584218776148187, 0.048696752516586311, 0.029427271762092817,
    0.017782794100389229, 0.010746078283213174, 0.006493816315762113, 0.0039241897584845363,
    0.0023713737056616554, 0.0014330125702369627, 0.00086596432336006539, 0.00052329911468149473,
    0.00031622776601683794, 0.00019109529749704405, 0.00011547819846894582, 6.9783058485986635e-05,
    4.2169650342858222e-05, 2.5482967479793464e-05, 1.5399265260594919e-05, 9.3057204092969904e-06,
    5.6234132519034912e-06, 3.3982083289425593e-06, 2.0535250264571461e-06, 1.2409377607517195e-06,
    7.4989420933245585e-07, 4.5315836376008179e-07, 2.7384196342643614e-07, 1.6548170999431814e-07,
};

__device__ __forceinline__ void rope_sincos(int pos, int rot_idx, float* sn, float* cs) {
    double ang = remainder((double)pos * ROPE_INV_F64[rot_idx & 31], 6.283185307179586476925286766559);
    sincosf((float)ang, sn, cs);
}

struct ExpMeta {
    u64 gu_data;
    u64 dn_data;
    u64 sxd;
    unsigned gu_code;
    unsigned dn_code;
};

struct GdnCommitDesc {
    u64 raw;
    u64 conv_w;
    u64 hist;
    u64 a;
    u64 bb;
    u64 a_neg;
    u64 dt_bias;
    u64 S4;
    u64 done16;
};

struct IxCommitDesc {
    u64 ix_raw;
    u64 ix_kw;
    u64 ix_tail;
    u64 ix_pooled;
};

__device__ __forceinline__ float h2f(half_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ half_t f2h(float f) {
    half_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ unsigned h2pack(float lo, float hi) {
    unsigned d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ float bf(unsigned x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ bf16 f2bf(float f) {
    bf16 r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}
__device__ __forceinline__ float e4m3_f(unsigned b) {
    return __uint_as_float(((b & 0x7fu) << 20) | ((b & 0x80u) << 24)) * 0x1p120f;
}
__device__ __forceinline__ unsigned f2e4m3(float x) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
    return r & 0xffu;
}
__device__ __forceinline__ unsigned e4m3x2_f16(unsigned v) {
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((unsigned short)v));
    return r;
}
__device__ __forceinline__ void mma_f16(float c[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float c[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8(int d[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2_bf(float a, float b) {
    unsigned d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(b), "f"(a));
    return d;
}
__device__ __forceinline__ void split2_bf(float a, float b, unsigned& hi, unsigned& lo) {
    hi = pack2_bf(a, b);
    lo = pack2_bf(a - bf(hi & 0xffffu), b - bf(hi >> 16));
}
__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* glob_ptr, int src_bytes) {
    unsigned smem_addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* glob_ptr, int src_bytes) {
    unsigned smem_addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr, int src_bytes) {
    unsigned smem_addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ float rcp_fast(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ unsigned fma_f16x2(unsigned a, unsigned b, unsigned c) {
    unsigned d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ float h2_sum_f32(unsigned v) {
    return h2f((half_t)(v & 0xffffu)) + h2f((half_t)(v >> 16));
}
__device__ __forceinline__ float sigm(float x) { return rcp_fast(1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * rcp_fast(1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) s[w] = v;
    __syncthreads();
    v = threadIdx.x < (int)(blockDim.x >> 5) ? s[threadIdx.x] : 0.f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    return s[0];
}
__device__ float block_max(float v) {
    __shared__ float s[32];
    v = warp_max(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) s[w] = v;
    __syncthreads();
    v = threadIdx.x < (int)(blockDim.x >> 5) ? s[threadIdx.x] : -INFINITY_F;
    if (w == 0) v = warp_max(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    return s[0];
}

__device__ __forceinline__ float4 fwht128_warp(float4 v) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    int l = threadIdx.x & 31;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        float c0 = __shfl_xor_sync(0xffffffffu, b0, o);
        float c1 = __shfl_xor_sync(0xffffffffu, b1, o);
        float c2 = __shfl_xor_sync(0xffffffffu, b2, o);
        float c3 = __shfl_xor_sync(0xffffffffu, b3, o);
        bool hi = (l & o) != 0;
        b0 = hi ? c0 - b0 : b0 + c0;
        b1 = hi ? c1 - b1 : b1 + c1;
        b2 = hi ? c2 - b2 : b2 + c2;
        b3 = hi ? c3 - b3 : b3 + c3;
    }
    const float sc = 0.08838834764831845f;
    return make_float4(b0 * sc, b1 * sc, b2 * sc, b3 * sc);
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned ld_cs_u1(const unsigned* p) {
    unsigned v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ half_t ld_cs_u16(const half_t* p) {
    half_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ u8 ld_cs_u8(const u8* p) {
    unsigned v;
    asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (u8)v;
}
// 圧縮 S8_K スケール: [nsb][pr] f16 d の直後に [nsb][pr] u8x4 u (6 B/sb/row, ビット完全一致)
__device__ __forceinline__ float s8_eff(const u8* sc, int gi, int r, int pr, int nsb) {
    int sb = gi >> 2, sub = gi & 3;
    const half_t* dp = (const half_t*)sc;
    const unsigned* up = (const unsigned*)(dp + (size_t)nsb * pr);
    float d = h2f(__ldg(dp + (size_t)sb * pr + r)) * (1.f / 255.f);
    unsigned u4 = __ldg(up + (size_t)sb * pr + r);
    return d * (float)((u4 >> (sub * 8)) & 0xffu);
}
__device__ __forceinline__ void s8_sb_load(const u8* sc, int sb, int r, int pr, int nsb, float& d255, unsigned& u4) {
    const half_t* dp = (const half_t*)sc;
    const unsigned* up = (const unsigned*)(dp + (size_t)nsb * pr);
    d255 = h2f(__ldg(dp + (size_t)sb * pr + r)) * (1.f / 255.f);
    u4 = __ldg(up + (size_t)sb * pr + r);
}

__device__ __forceinline__ float q8f(unsigned u, int k) {
    return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7540 | k)) - 8388736.f;
}
__device__ __forceinline__ float q6f(unsigned u, int k) {
    return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7540 | k)) - 8388671.f;
}
__device__ __forceinline__ float q8dot16(uint4 v, const float4* xx) {
    unsigned w[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float4 a = xx[j];
        s += q8f(w[j], 0) * a.x + q8f(w[j], 1) * a.y + q8f(w[j], 2) * a.z + q8f(w[j], 3) * a.w;
    }
    return s;
}
template <bool Q8>
__device__ __forceinline__ unsigned cvt8x2(unsigned u, int hi) {
    if (!Q8) return e4m3x2_f16(hi ? u >> 16 : u);
    unsigned r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(__byte_perm(u ^ 0x80808080u, 0x64646464u, hi ? 0x4342 : 0x4140)), "r"(0x64806480u));
    return r;
}

// ---- GPU タイムスタンプ / シグナル ----
extern "C" __global__ void stamp(u64* t, int i) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0) {
        u64 ns;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
        t[i] = ns;
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

extern "C" __global__ void signal_done(const int* src, int* dst_host, int count, volatile unsigned* flag, unsigned val) {
    PDL();
    int i = threadIdx.x;
    if (src && i < count) dst_host[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (i == 0) *flag = val;
}

// ---- Embed ----
extern "C" __global__ void embed_h_init(const u8* W_emb, const int* toks, float* __restrict__ h) {
    PDL();
    int b = blockIdx.x, c128 = blockIdx.y, l = threadIdx.x;
    int tok = toks[b];
    if ((unsigned)tok >= (unsigned)VOCAB) {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        int off = c128 * 128 + l * 4;
#pragma unroll
        for (int s = 0; s < HC; s++) *(float4*)(h + (size_t)b * HCD + s * D + off) = z;
        return;
    }
    int sb = c128 >> 1, half = c128 & 1;
    const u8* sb_ptr = W_emb + ((size_t)tok * (D / 256) + sb) * 262;
    float d = h2f((half_t)(sb_ptr[0] | (sb_ptr[1] << 8)));
    int g = half * 2 + (l >> 4);
    float eff = d * (float)sb_ptr[2 + g] * (1.f / 255.f);
    const signed char* q = (const signed char*)(sb_ptr + 6 + half * 128 + l * 4);
    float4 v = fwht128_warp(make_float4((float)q[0] * eff, (float)q[1] * eff, (float)q[2] * eff, (float)q[3] * eff));
    int off = c128 * 128 + l * 4;
#pragma unroll
    for (int s = 0; s < HC; s++) *(float4*)(h + (size_t)b * HCD + s * D + off) = v;
}

extern "C" __global__ void embed_one(const u8* W_emb, const int* id_ptr, float* __restrict__ out) {
    PDL_WAIT();
    int c128 = blockIdx.x, l = threadIdx.x;
    int tok = *id_ptr;
    if ((unsigned)tok >= (unsigned)VOCAB) {
        PDL_LAUNCH();
        *(float4*)(out + c128 * 128 + l * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    int sb = c128 >> 1, half = c128 & 1;
    const u8* sb_ptr = W_emb + ((size_t)tok * (D / 256) + sb) * 262;
    float d = h2f((half_t)(sb_ptr[0] | (sb_ptr[1] << 8)));
    int g = half * 2 + (l >> 4);
    float eff = d * (float)sb_ptr[2 + g] * (1.f / 255.f);
    const signed char* q = (const signed char*)(sb_ptr + 6 + half * 128 + l * 4);
    float4 v = fwht128_warp(make_float4((float)q[0] * eff, (float)q[1] * eff, (float)q[2] * eff, (float)q[3] * eff));
    PDL_LAUNCH();
    *(float4*)(out + c128 * 128 + l * 4) = v;
}

// DFly2 slot 2..7 用: embed_one + rms_group(D) 融合 (grid=1, block=256)
extern "C" __global__ void __launch_bounds__(256) embed_one_rms(const u8* W_emb, const int* id_ptr,
                                                                const float* norm_w, float* __restrict__ out) {
    int tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    int o0 = wp * 256 + l * 4, o1 = o0 + 128;
    float4 wa = __ldg((const float4*)(norm_w + o0)), wb = __ldg((const float4*)(norm_w + o1));
    PDL_WAIT();
    int tok = *id_ptr;
    if ((unsigned)tok >= (unsigned)VOCAB) {
        PDL_LAUNCH();
        *(float4*)(out + o0) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(float4*)(out + o1) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    const u8* sb_ptr = W_emb + ((size_t)tok * (D / 256) + wp) * 262;
    float d = h2f((half_t)(sb_ptr[0] | (sb_ptr[1] << 8))) * (1.f / 255.f);
    float e0 = d * (float)sb_ptr[2 + (l >> 4)];
    float e1 = d * (float)sb_ptr[2 + 2 + (l >> 4)];
    const signed char* q0 = (const signed char*)(sb_ptr + 6 + l * 4);
    const signed char* q1 = (const signed char*)(sb_ptr + 6 + 128 + l * 4);
    float4 a = fwht128_warp(make_float4((float)q0[0] * e0, (float)q0[1] * e0, (float)q0[2] * e0, (float)q0[3] * e0));
    float4 b = fwht128_warp(make_float4((float)q1[0] * e1, (float)q1[1] * e1, (float)q1[2] * e1, (float)q1[3] * e1));
    float s = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    float r = rsqrtf(block_sum(s) * (1.f / (float)D) + EPS);
    PDL_LAUNCH();
    *(float4*)(out + o0) = make_float4(a.x * r * (1.f + wa.x), a.y * r * (1.f + wa.y), a.z * r * (1.f + wa.z), a.w * r * (1.f + wa.w));
    *(float4*)(out + o1) = make_float4(b.x * r * (1.f + wb.x), b.y * r * (1.f + wb.y), b.z * r * (1.f + wb.z), b.w * r * (1.f + wb.w));
}

// ---- FWHT & per-64 int8 量子化 ----
extern "C" __global__ void fwht(const float* src, float* __restrict__ dst) {
    PDL();
    size_t off = (size_t)blockIdx.x * 128 + (threadIdx.x & 31) * 4;
    *(float4*)(dst + off) = fwht128_warp(*(const float4*)(src + off));
}

// Prefill 専用 FWHT128 -> FP16 half2 パック出力 (xr/t2 帯域半減 + cp.async 直結!)
extern "C" __global__ void fwht_f16_pf(const float* src, unsigned* __restrict__ dst_h) {
    PDL();
    size_t off = (size_t)blockIdx.x * 128 + (threadIdx.x & 31) * 4;
    float4 v = fwht128_warp(*(const float4*)(src + off));
    *(uint2*)(dst_h + (off >> 1)) = make_uint2(h2pack(v.x, v.y), h2pack(v.z, v.w));
}

// Verify 用 FWHT128 -> FP16 (half2) 直接出力 (TC カーネルの h2pack と xr 帯域を半減!)
extern "C" __global__ void fwht_f16(const float* src, unsigned* __restrict__ dst_h2) {
    PDL_WAIT();
    int l = threadIdx.x & 31;
    size_t off = (size_t)blockIdx.x * 128 + l * 4;
    float4 v = fwht128_warp(*(const float4*)(src + off));
    PDL_LAUNCH();
    *(uint2*)(dst_h2 + (off >> 1)) = make_uint2(h2pack(v.x, v.y), h2pack(v.z, v.w));
}

// 汎用 FWHT128 + per-64 int8 量子化 (xr != nullptr なら回転済み f32 も書き出す)
// grid (cols/128, n_vecs), block 32
extern "C" __global__ void fwht_quant_q8(const float* xin, float* __restrict__ xr,
                                         unsigned* __restrict__ xq, float2* __restrict__ xss, int cols) {
    PDL();
    int c128 = blockIdx.x, b = blockIdx.y, l = threadIdx.x;
    size_t off = (size_t)b * cols + c128 * 128 + l * 4;
    float4 v = fwht128_warp(*(const float4*)(xin + off));
    if (xr) *(float4*)(xr + off) = v;
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sc = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
    float inv = mx > 1e-30f ? 127.f / mx : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    int qsum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    xq[(size_t)b * (cols / 4) + c128 * 32 + l] =
        ((unsigned)q0 & 0xffu) | (((unsigned)q1 & 0xffu) << 8) | (((unsigned)q2 & 0xffu) << 16) | (((unsigned)q3 & 0xffu) << 24);
    if ((l & 15) == 0) {
        xss[(size_t)b * (cols / 64) + c128 * 2 + (l >> 4)] = make_float2(sc, (float)qsum);
    }
}

// Prefill 専用 FWHT128 + per-64 int8 量子化 + FP16 half2 xr_h 出力 (sh_gu の入力を半減!)
extern "C" __global__ void fwht_quant_q8_f16_pf(const float* xin, unsigned* __restrict__ xr_h,
                                                unsigned* __restrict__ xq, float2* __restrict__ xss, int cols) {
    PDL();
    int c128 = blockIdx.x, b = blockIdx.y, l = threadIdx.x;
    size_t off = (size_t)b * cols + c128 * 128 + l * 4;
    float4 v = fwht128_warp(*(const float4*)(xin + off));
    if (xr_h) *(uint2*)(xr_h + (off >> 1)) = make_uint2(h2pack(v.x, v.y), h2pack(v.z, v.w));
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sc = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
    float inv = mx > 1e-30f ? 127.f / mx : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    int qsum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    xq[(size_t)b * (cols / 4) + c128 * 32 + l] =
        ((unsigned)q0 & 0xffu) | (((unsigned)q1 & 0xffu) << 8) | (((unsigned)q2 & 0xffu) << 16) | (((unsigned)q3 & 0xffu) << 24);
    if ((l & 15) == 0) {
        xss[(size_t)b * (cols / 64) + c128 * 2 + (l >> 4)] = make_float2(sc, (float)qsum);
    }
}

__device__ __forceinline__ void quant_q8_128_warp(float4 v, unsigned* __restrict__ xq_dst, float2* __restrict__ xss_dst, int l) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sc = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
    float inv = mx > 1e-30f ? 127.f / mx : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    int qsum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    xq_dst[l] = ((unsigned)q0 & 0xffu) | (((unsigned)q1 & 0xffu) << 8) | (((unsigned)q2 & 0xffu) << 16) | (((unsigned)q3 & 0xffu) << 24);
    if ((l & 15) == 0) xss_dst[l >> 4] = make_float2(sc, (float)qsum);
}

// ---- RMSNorm ----
extern "C" __global__ void rms_fwht_hc(const float* h, const float* w, float* __restrict__ hn, float* __restrict__ xr) {
    PDL();
    int blk = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    const float* xs = h + (size_t)blk * D;
    const float* ws = w + (blk % HC) * D;
    int o0 = wp * 256 + l * 4, o1 = o0 + 128;
    float4 a = *(const float4*)(xs + o0), b = *(const float4*)(xs + o1);
    float4 wa = *(const float4*)(ws + o0), wb = *(const float4*)(ws + o1);
    float s = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    float r = rsqrtf(block_sum(s) * (1.f / (float)D) + EPS);
    a = make_float4(a.x * r * (1.f + wa.x), a.y * r * (1.f + wa.y), a.z * r * (1.f + wa.z), a.w * r * (1.f + wa.w));
    b = make_float4(b.x * r * (1.f + wb.x), b.y * r * (1.f + wb.y), b.z * r * (1.f + wb.z), b.w * r * (1.f + wb.w));
    *(float4*)(hn + (size_t)blk * D + o0) = a;
    *(float4*)(hn + (size_t)blk * D + o1) = b;
    *(float4*)(xr + (size_t)blk * D + o0) = fwht128_warp(a);
    *(float4*)(xr + (size_t)blk * D + o1) = fwht128_warp(b);
}

// Prefill 専用 RMSNorm + FWHT128 -> FP16 half2 パック出力 (1 バリア + xr 帯域半減 33.6 MB -> 16.8 MB!)
extern "C" __global__ void __launch_bounds__(256) rms_fwht_hc_f16_pf(const float* h, const float* w,
                                                                     float* __restrict__ hn, unsigned* __restrict__ xr_h) {
    PDL();
    __shared__ float ws_sum[8];
    int blk = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    const float* xs = h + (size_t)blk * D;
    const float* ws = w + (blk % HC) * D;
    int o0 = wp * 256 + l * 4, o1 = o0 + 128;
    float4 a = *(const float4*)(xs + o0), b = *(const float4*)(xs + o1);
    float4 wa = *(const float4*)(ws + o0), wb = *(const float4*)(ws + o1);
    float s = warp_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w);
    if (l == 0) ws_sum[wp] = s;
    __syncthreads();
    float tot = ((ws_sum[0] + ws_sum[4]) + (ws_sum[2] + ws_sum[6])) + ((ws_sum[1] + ws_sum[5]) + (ws_sum[3] + ws_sum[7]));
    float r = rsqrtf(tot * (1.f / (float)D) + EPS);
    a = make_float4(a.x * r * (1.f + wa.x), a.y * r * (1.f + wa.y), a.z * r * (1.f + wa.z), a.w * r * (1.f + wa.w));
    b = make_float4(b.x * r * (1.f + wb.x), b.y * r * (1.f + wb.y), b.z * r * (1.f + wb.z), b.w * r * (1.f + wb.w));
    *(float4*)(hn + (size_t)blk * D + o0) = a;
    *(float4*)(hn + (size_t)blk * D + o1) = b;
    float4 fa = fwht128_warp(a), fb = fwht128_warp(b);
    *(uint2*)(xr_h + (size_t)blk * (D / 2) + (o0 >> 1)) = make_uint2(h2pack(fa.x, fa.y), h2pack(fa.z, fa.w));
    *(uint2*)(xr_h + (size_t)blk * (D / 2) + (o1 >> 1)) = make_uint2(h2pack(fb.x, fb.y), h2pack(fb.z, fb.w));
}

// Verify 用 RMSNorm + FWHT128 -> FP16 (half2) xr 直接出力 (重み w を PDL_WAIT 前に先読み!)
extern "C" __global__ void __launch_bounds__(256) rms_fwht_hc_f16(const float* h, const float* w,
                                                                  float* __restrict__ hn, unsigned* __restrict__ xr_h2) {
    int blk = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    const float* ws = w + (blk % HC) * D;
    int o0 = wp * 256 + l * 4, o1 = o0 + 128;
    float4 wa = __ldg((const float4*)(ws + o0)), wb = __ldg((const float4*)(ws + o1));
    PDL_WAIT();
    const float* xs = h + (size_t)blk * D;
    float4 a = *(const float4*)(xs + o0), b = *(const float4*)(xs + o1);
    float s = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    float r = rsqrtf(block_sum(s) * (1.f / (float)D) + EPS);
    a = make_float4(a.x * r * (1.f + wa.x), a.y * r * (1.f + wa.y), a.z * r * (1.f + wa.z), a.w * r * (1.f + wa.w));
    b = make_float4(b.x * r * (1.f + wb.x), b.y * r * (1.f + wb.y), b.z * r * (1.f + wb.z), b.w * r * (1.f + wb.w));
    float4 fa = fwht128_warp(a), fb = fwht128_warp(b);
    PDL_LAUNCH();
    *(float4*)(hn + (size_t)blk * D + o0) = a;
    *(float4*)(hn + (size_t)blk * D + o1) = b;
    *(uint2*)(xr_h2 + ((size_t)blk * D + o0) / 2) = make_uint2(h2pack(fa.x, fa.y), h2pack(fa.z, fa.w));
    *(uint2*)(xr_h2 + ((size_t)blk * D + o1) / 2) = make_uint2(h2pack(fb.x, fb.y), h2pack(fb.z, fb.w));
}
extern "C" __global__ void rms_group(const float* x, const float* w, float* __restrict__ out, int group, int wg) {
    PDL();
    const float* xs = x + (size_t)blockIdx.x * group;
    const float* ws = w + (blockIdx.x % wg) * group;
    float s = 0.f;
    for (int i = threadIdx.x * 4; i < group; i += blockDim.x * 4) {
        float4 v = *(const float4*)(xs + i);
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float r = rsqrtf(block_sum(s) / (float)group + EPS);
    float* os = out + (size_t)blockIdx.x * group;
    for (int i = threadIdx.x * 4; i < group; i += blockDim.x * 4) {
        float4 v = *(const float4*)(xs + i);
        float4 ww = *(const float4*)(ws + i);
        *(float4*)(os + i) = make_float4(v.x * r * (1.f + ww.x), v.y * r * (1.f + ww.y), v.z * r * (1.f + ww.z), v.w * r * (1.f + ww.w));
    }
}

// ---- S8_K 行列積 (圧縮スケール d(f16)+u(u8x4) + ld.global.cs ソフトウェアパイプライン + Pre-PDL 先読み) ----
// n == 1 (MODE 0,1,2): 8 行/ブロック (128 スレッド = 8 half-warps, 1 half-warp = 1 行 = 16 threads = 256 要素 = ちょうど 1 superblock!)
template <int MODE>
__device__ __forceinline__ void mv_s8k_n1_impl(const signed char* wq, const u8* wsc, const float* x,
                                               float* __restrict__ y, int logical_rows, int padded_rows, int cols,
                                               float* __restrict__ h, const float* inj) {
    int hw = (blockIdx.x * blockDim.x + threadIdx.x) >> 4, l16 = threadIdx.x & 15, sub = l16 >> 2;
    int r = hw;
    if (r >= logical_rows) { PDL_WAIT(); PDL_LAUNCH(); return; }
    int nsb = cols >> 8;
    const uint4* wr = (const uint4*)(wq + (size_t)r * cols) + l16;
    const half_t* dp = (const half_t*)wsc + r;
    const unsigned* up = (const unsigned*)((const half_t*)wsc + (size_t)nsb * padded_rows) + r;

    uint4 nv = ld_cs_u4(wr);
    float nd = h2f(__ldg(dp)) * (1.f / 255.f);
    unsigned nu = __ldg(up);
    PDL_WAIT();
    float s = 0.f;
    for (int sb = 0; sb < nsb; sb++) {
        uint4 v = nv;
        float d = nd;
        unsigned u = nu;
        if (sb + 1 < nsb) {
            nv = ld_cs_u4(wr + (sb + 1) * 16);
            nd = h2f(__ldg(dp + (size_t)(sb + 1) * padded_rows)) * (1.f / 255.f);
            nu = __ldg(up + (size_t)(sb + 1) * padded_rows);
        }
        float e = d * (float)((u >> (sub * 8)) & 0xffu);
        s += q8dot16(v, (const float4*)(x + sb * 256 + l16 * 16)) * e;
    }
    unsigned hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(hmask, s, o);

    PDL_LAUNCH();
    if constexpr (MODE == 0) {
        if (l16 == 0) y[r] = s;
    } else if constexpr (MODE == 1) {
        if (l16 == 0) {
            float g0 = 2.f * sigm(inj[0] * 0.25f), g1 = 2.f * sigm(inj[1] * 0.25f);
            float g2 = 2.f * sigm(inj[2] * 0.25f), g3 = 2.f * sigm(inj[3] * 0.25f);
            h[0 * D + r] += s * g0; h[1 * D + r] += s * g1; h[2 * D + r] += s * g2; h[3 * D + r] += s * g3;
        }
    } else if constexpr (MODE == 2) {
        float other = __shfl_xor_sync(0xffffffffu, s, 16);
        if (l16 == 0 && (r & 1) == 0) y[r >> 1] = silu(s) * other;
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_n1(const signed char* wq, const u8* wsc, const float* x, float* y, int lr, int pr, int cols) {
    mv_s8k_n1_impl<0>(wq, wsc, x, y, lr, pr, cols, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_n1_inj(const signed char* wq, const u8* wsc, const float* x, float* h, const float* inj, int lr, int pr, int cols) {
    mv_s8k_n1_impl<1>(wq, wsc, x, nullptr, lr, pr, cols, h, inj);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_n1_swiglu(const signed char* wq, const u8* wsc, const float* x, float* y, int lr, int pr, int cols) {
    mv_s8k_n1_impl<2>(wq, wsc, x, y, lr, pr, cols, nullptr, nullptr);
}

// 36-SM Wave 最適化 S8_K n=1: 4 行/ブロック (1 warp/row = 32 threads = 2 superblocks/iter, 8 blocks/SM!)
// out/o (2048x4096): grid=512 (14.2/SM), sh_gu (1024x2048): grid=256 (1 Wave 256<=288!)
template <int MODE>
__device__ __forceinline__ void mv_s8k_n1_w4_impl(const signed char* wq, const u8* wsc, const float* x,
                                                  float* __restrict__ y, int logical_rows, int padded_rows, int cols,
                                                  float* __restrict__ h, const float* inj) {
    __shared__ float sh_sw[4];
    int tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    int r = blockIdx.x * 4 + wp;
    int sb_lane = l >> 4, l16 = l & 15, sub = l16 >> 2;
    int nsb = cols >> 8, n2 = nsb >> 1;
    bool ok = r < logical_rows;
    int rr = ok ? r : 0;
    const uint4* wr = (const uint4*)(wq + (size_t)rr * cols) + l;
    const half_t* dp = (const half_t*)wsc + rr;
    const unsigned* up = (const unsigned*)((const half_t*)wsc + (size_t)nsb * padded_rows) + rr;

    uint4 nv = ok ? ld_cs_u4(wr) : make_uint4(0, 0, 0, 0);
    float nd = ok ? h2f(__ldg(dp + (size_t)sb_lane * padded_rows)) * (1.f / 255.f) : 0.f;
    unsigned nu = ok ? __ldg(up + (size_t)sb_lane * padded_rows) : 0u;
    PDL_WAIT();
    float s = 0.f;
    if (ok) {
        for (int s2 = 0; s2 < n2; s2++) {
            uint4 v = nv;
            float d = nd;
            unsigned u = nu;
            if (s2 + 1 < n2) {
                int nsb_i = (s2 + 1) * 2 + sb_lane;
                nv = ld_cs_u4(wr + (s2 + 1) * 32);
                nd = h2f(__ldg(dp + (size_t)nsb_i * padded_rows)) * (1.f / 255.f);
                nu = __ldg(up + (size_t)nsb_i * padded_rows);
            }
            float e = d * (float)((u >> (sub * 8)) & 0xffu);
            s += q8dot16(v, (const float4*)(x + (s2 * 32 + l) * 16)) * e;
        }
    }
    s = warp_sum(s);
    if constexpr (MODE == 1) {
        PDL_LAUNCH();
        if (ok && l == 0) {
            float g0 = 2.f * sigm(inj[0] * 0.25f), g1 = 2.f * sigm(inj[1] * 0.25f);
            float g2 = 2.f * sigm(inj[2] * 0.25f), g3 = 2.f * sigm(inj[3] * 0.25f);
            h[0 * D + r] += s * g0; h[1 * D + r] += s * g1; h[2 * D + r] += s * g2; h[3 * D + r] += s * g3;
        }
    } else if constexpr (MODE == 2) {
        if (l == 0) sh_sw[wp] = s;
        __syncthreads();
        PDL_LAUNCH();
        if (tid < 2) {
            int out_r = blockIdx.x * 2 + tid;
            if (out_r * 2 + 1 < logical_rows) y[out_r] = silu(sh_sw[tid * 2]) * sh_sw[tid * 2 + 1];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_n1_w4_inj(const signed char* wq, const u8* wsc, const float* x,
                                                                      float* h, const float* inj, int lr, int pr, int cols) {
    mv_s8k_n1_w4_impl<1>(wq, wsc, x, nullptr, lr, pr, cols, h, inj);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_n1_w4_swiglu(const signed char* wq, const u8* wsc, const float* x,
                                                                         float* y, int lr, int pr, int cols) {
    mv_s8k_n1_w4_impl<2>(wq, wsc, x, y, lr, pr, cols, nullptr, nullptr);
}

// Persistent Grid (288 ブロック = 36 SM x 8) で lm_head n=1 を実行: s_x[2048] 常駐 + atomicMax を 62,080 回 -> 288 回に削減!
extern "C" __global__ void __launch_bounds__(256, 4) mv_s8k_n1_lm(const signed char* wq, const u8* wsc, const float* x,
                                                                  float* __restrict__ y, u64* __restrict__ best, int logical_rows, int padded_rows, int cols) {
    PDL();
    __shared__ float s_x[D];
    __shared__ u64 sh_kb[8];
    int tid = threadIdx.x, hw = tid >> 4, l16 = tid & 15, sub = l16 >> 2, wp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < D / 4; i += 256) ((float4*)s_x)[i] = ((const float4*)x)[i];
    __syncthreads();

    int nsb = cols >> 8;
    const half_t* dp_base = (const half_t*)wsc;
    const unsigned* up_base = (const unsigned*)(dp_base + (size_t)nsb * padded_rows);
    u64 kb = 0;
    int step = gridDim.x * 32;
    for (int r0 = blockIdx.x * 32 + hw * 2; r0 < logical_rows; r0 += step) {
        int r1 = r0 + 1;
        bool ok1 = r1 < logical_rows;
        const uint4* wr0 = (const uint4*)(wq + (size_t)r0 * cols) + l16;
        const uint4* wr1 = (const uint4*)(wq + (size_t)(ok1 ? r1 : r0) * cols) + l16;
        uint4 nv0 = ld_cs_u4(wr0), nv1 = ld_cs_u4(wr1);
        float nd0 = h2f(__ldg(dp_base + r0)) * (1.f / 255.f);
        float nd1 = h2f(__ldg(dp_base + (ok1 ? r1 : r0))) * (1.f / 255.f);
        unsigned nu0 = __ldg(up_base + r0), nu1 = __ldg(up_base + (ok1 ? r1 : r0));
        float s0 = 0.f, s1 = 0.f;
        for (int sb = 0; sb < nsb; sb++) {
            uint4 v0 = nv0, v1 = nv1;
            float d0 = nd0, d1 = nd1;
            unsigned u0 = nu0, u1 = nu1;
            if (sb + 1 < nsb) {
                size_t soff = (size_t)(sb + 1) * padded_rows;
                nv0 = ld_cs_u4(wr0 + (sb + 1) * 16);
                nv1 = ld_cs_u4(wr1 + (sb + 1) * 16);
                nd0 = h2f(__ldg(dp_base + soff + r0)) * (1.f / 255.f);
                nd1 = h2f(__ldg(dp_base + soff + (ok1 ? r1 : r0))) * (1.f / 255.f);
                nu0 = __ldg(up_base + soff + r0);
                nu1 = __ldg(up_base + soff + (ok1 ? r1 : r0));
            }
            const float4* xx = (const float4*)(s_x + sb * 256 + l16 * 16);
            s0 += q8dot16(v0, xx) * (d0 * (float)((u0 >> (sub * 8)) & 0xffu));
            s1 += q8dot16(v1, xx) * (d1 * (float)((u1 >> (sub * 8)) & 0xffu));
        }
        unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(hmask, s0, o);
            s1 += __shfl_xor_sync(hmask, s1, o);
        }
        if (l16 == 0) {
            if (y) {
                y[r0] = s0;
                if (ok1) y[r1] = s1;
            }
            if (best) {
                if (isfinite(s0)) {
                    unsigned u = __float_as_uint(s0);
                    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                    kb = max(kb, ((u64)u << 32) | (0xffffffffu - (unsigned)r0));
                }
                if (ok1 && isfinite(s1)) {
                    unsigned u2 = __float_as_uint(s1);
                    u2 = (u2 & 0x80000000u) ? ~u2 : (u2 | 0x80000000u);
                    kb = max(kb, ((u64)u2 << 32) | (0xffffffffu - (unsigned)r1));
                }
            }
        }
    }
    if (best) {
        kb = max(kb, __shfl_xor_sync(0xffffffffu, kb, 16));
        if (lane == 0) sh_kb[wp] = kb;
        __syncthreads();
        if (wp == 0) {
            u64 v = lane < 8 ? sh_kb[lane] : 0ull;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == 0 && v) atomicMax(best, v);
        }
    }
}

// 16 行/ブロック (128 スレッド = 4 warps, 1 M=16 タイル, K を 64 要素 x 4 = 256 ステップ)
// 圧縮スケール + ld.global.cs ソフトウェアパイプライン + Pre-PDL 先読み + FP16 入力対応!
template <int MODE, bool X_F16>
__device__ __forceinline__ void mv_s8k_tc16_impl(const signed char* wq, const u8* wsc, const void* x_raw,
                                                 float* __restrict__ y, int logical_rows, int padded_rows, int cols, int T,
                                                 float* __restrict__ h, const float* inj) {
    __shared__ float red[3][32][4];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3, r0 = blockIdx.x * 16;
    if (r0 >= logical_rows) { PDL_WAIT(); PDL_LAUNCH(); return; }
    int rr0 = min(r0 + g, logical_rows - 1), rr1 = min(r0 + g + 8, logical_rows - 1);
    const u8* wr0 = (const u8*)wq + (size_t)rr0 * cols + 16 * q;
    const u8* wr1 = (const u8*)wq + (size_t)rr1 * cols + 16 * q;
    int nsb = cols >> 8;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)nsb * padded_rows);
    bool tok = g < T;

    int k0 = wp * 64;
    uint4 na0 = ld_cs_u4((const uint4*)(wr0 + k0)), na1 = ld_cs_u4((const uint4*)(wr1 + k0));
    float nd0 = h2f(__ldg(dp + rr0)) * (1.f / 255.f), nd1 = h2f(__ldg(dp + rr1)) * (1.f / 255.f);
    unsigned nu0 = __ldg(up + rr0), nu1 = __ldg(up + rr1);
    PDL_WAIT();
    float c[4] = {};
    for (int sb = 0; sb < nsb; sb++) {
        int k = sb * 256 + k0;
        uint4 a0 = na0, a1 = na1;
        float sc0 = nd0 * (float)((nu0 >> (wp * 8)) & 0xffu);
        float sc1 = nd1 * (float)((nu1 >> (wp * 8)) & 0xffu);
        if (sb + 1 < nsb) {
            int nk = (sb + 1) * 256 + k0;
            size_t soff = (size_t)(sb + 1) * padded_rows;
            na0 = ld_cs_u4((const uint4*)(wr0 + nk));
            na1 = ld_cs_u4((const uint4*)(wr1 + nk));
            nd0 = h2f(__ldg(dp + soff + rr0)) * (1.f / 255.f);
            nd1 = h2f(__ldg(dp + soff + rr1)) * (1.f / 255.f);
            nu0 = __ldg(up + soff + rr0);
            nu1 = __ldg(up + soff + rr1);
        }
        float t[4] = {};
        if constexpr (X_F16) {
            const unsigned* xh = (const unsigned*)x_raw + (size_t)(tok ? g : 0) * (cols >> 1) + ((k + 16 * q) >> 1);
            uint4 b01 = tok ? *(const uint4*)xh : make_uint4(0u, 0u, 0u, 0u);
            uint4 b23 = tok ? *(const uint4*)(xh + 4) : make_uint4(0u, 0u, 0u, 0u);
            unsigned b_arr[8] = {b01.x, b01.y, b01.z, b01.w, b23.x, b23.y, b23.z, b23.w};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
                unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
                mma_f16(t, A, b_arr[2 * s], b_arr[2 * s + 1]);
            }
        } else {
            const float* xr = (const float*)x_raw + (size_t)(tok ? g : 0) * cols + 16 * q;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                float4 v = tok ? *((const float4*)(xr + k) + s) : make_float4(0.f, 0.f, 0.f, 0.f);
                unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
                unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
                unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
                mma_f16(t, A, b0, b1);
            }
        }
        c[0] += t[0] * sc0; c[1] += t[1] * sc0;
        c[2] += t[2] * sc1; c[3] += t[3] * sc1;
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    PDL_LAUNCH();
    if (wp) return;

    if constexpr (MODE == 0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int r = r0 + g + 8 * i;
            if (r >= logical_rows) continue;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < T) {
                    float v = c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
                    y[(size_t)tt * logical_rows + r] = v;
                }
            }
        }
    } else if constexpr (MODE == 1) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            if (tt >= T) continue;
            float g0 = 2.f * sigm(inj[tt * HC + 0] * 0.25f), g1 = 2.f * sigm(inj[tt * HC + 1] * 0.25f);
            float g2 = 2.f * sigm(inj[tt * HC + 2] * 0.25f), g3 = 2.f * sigm(inj[tt * HC + 3] * 0.25f);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int r = r0 + g + 8 * i;
                if (r >= logical_rows) continue;
                float v = c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
                float* hb = h + (size_t)tt * HCD + r;
                hb[0 * D] += v * g0; hb[1 * D] += v * g1; hb[2 * D] += v * g2; hb[3 * D] += v * g3;
            }
        }
    } else if constexpr (MODE == 2) {
        int out_rows = logical_rows >> 1;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int r = r0 + g + 8 * i;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                float v = c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
                float other = __shfl_xor_sync(0xffffffffu, v, 4);
                if (tt < T && r < logical_rows && (g & 1) == 0) y[(size_t)tt * out_rows + (r >> 1)] = silu(v) * other;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_tc(const signed char* wq, const u8* wsc, const float* x, float* y, int lr, int pr, int cols, int T) {
    mv_s8k_tc16_impl<0, false>(wq, wsc, x, y, lr, pr, cols, T, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_tc_inj(const signed char* wq, const u8* wsc, const float* x, float* h, const float* inj, int lr, int pr, int cols, int T) {
    mv_s8k_tc16_impl<1, false>(wq, wsc, x, nullptr, lr, pr, cols, T, h, inj);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_tc_swiglu(const signed char* wq, const u8* wsc, const float* x, float* y, int lr, int pr, int cols, int T) {
    mv_s8k_tc16_impl<2, false>(wq, wsc, x, y, lr, pr, cols, T, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_tc_f16(const signed char* wq, const u8* wsc, const unsigned* x_h2, float* y, int lr, int pr, int cols, int T) {
    mv_s8k_tc16_impl<0, true>(wq, wsc, x_h2, y, lr, pr, cols, T, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_tc_inj_f16(const signed char* wq, const u8* wsc, const unsigned* x_h2, float* h, const float* inj, int lr, int pr, int cols, int T) {
    mv_s8k_tc16_impl<1, true>(wq, wsc, x_h2, nullptr, lr, pr, cols, T, h, inj);
}
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_tc_swiglu_f16(const signed char* wq, const u8* wsc, const unsigned* x_h2, float* y, int lr, int pr, int cols, int T) {
    mv_s8k_tc16_impl<2, true>(wq, wsc, x_h2, y, lr, pr, cols, T, nullptr, nullptr);
}

// out/o (2048x4096) 36-SM Wave 最適化 Split-K=4 (grid=(128, 4)=512 ブロック, 14.2/SM) + FP16 入力!
extern "C" __global__ void __launch_bounds__(128, 8) mv_s8k_tc_sk4_f16(const signed char* wq, const u8* wsc,
                                                                       const unsigned* x_h2, float* __restrict__ part,
                                                                       int logical_rows, int padded_rows, int cols, int T) {
    __shared__ float red[3][32][4];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int r0 = blockIdx.x * 16, ks = blockIdx.y;
    int rr0 = min(r0 + g, logical_rows - 1), rr1 = min(r0 + g + 8, logical_rows - 1);
    int nsb = cols >> 8, nsb_s = nsb >> 2, sb0 = ks * nsb_s;
    const u8* wr0 = (const u8*)wq + (size_t)rr0 * cols + 16 * q;
    const u8* wr1 = (const u8*)wq + (size_t)rr1 * cols + 16 * q;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)nsb * padded_rows);
    bool tok = g < T;

    int k0 = wp * 64;
    int first_k = sb0 * 256 + k0;
    size_t first_soff = (size_t)sb0 * padded_rows;
    uint4 na0 = ld_cs_u4((const uint4*)(wr0 + first_k)), na1 = ld_cs_u4((const uint4*)(wr1 + first_k));
    float nd0 = h2f(__ldg(dp + first_soff + rr0)) * (1.f / 255.f), nd1 = h2f(__ldg(dp + first_soff + rr1)) * (1.f / 255.f);
    unsigned nu0 = __ldg(up + first_soff + rr0), nu1 = __ldg(up + first_soff + rr1);
    PDL_WAIT();
    float c[4] = {};
    for (int ds = 0; ds < nsb_s; ds++) {
        int sb = sb0 + ds, k = sb * 256 + k0;
        uint4 a0 = na0, a1 = na1;
        float sc0 = nd0 * (float)((nu0 >> (wp * 8)) & 0xffu);
        float sc1 = nd1 * (float)((nu1 >> (wp * 8)) & 0xffu);
        if (ds + 1 < nsb_s) {
            int nk = (sb + 1) * 256 + k0;
            size_t soff = (size_t)(sb + 1) * padded_rows;
            na0 = ld_cs_u4((const uint4*)(wr0 + nk));
            na1 = ld_cs_u4((const uint4*)(wr1 + nk));
            nd0 = h2f(__ldg(dp + soff + rr0)) * (1.f / 255.f);
            nd1 = h2f(__ldg(dp + soff + rr1)) * (1.f / 255.f);
            nu0 = __ldg(up + soff + rr0);
            nu1 = __ldg(up + soff + rr1);
        }
        const unsigned* xh = x_h2 + (size_t)(tok ? g : 0) * (cols >> 1) + ((k + 16 * q) >> 1);
        uint4 b01 = tok ? *(const uint4*)xh : make_uint4(0u, 0u, 0u, 0u);
        uint4 b23 = tok ? *(const uint4*)(xh + 4) : make_uint4(0u, 0u, 0u, 0u);
        unsigned b_arr[8] = {b01.x, b01.y, b01.z, b01.w, b23.x, b23.y, b23.z, b23.w};
        float t[4] = {};
#pragma unroll
        for (int s = 0; s < 4; s++) {
            unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
            unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
            mma_f16(t, A, b_arr[2 * s], b_arr[2 * s + 1]);
        }
        c[0] += t[0] * sc0; c[1] += t[1] * sc0;
        c[2] += t[2] * sc1; c[3] += t[3] * sc1;
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    PDL_LAUNCH();
    if (wp) return;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int r = r0 + g + 8 * i;
        if (r >= logical_rows) continue;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            if (tt < T) {
                float v = c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
                part[((size_t)ks * T + tt) * logical_rows + r] = v;
            }
        }
    }
}

// Split-K=4 合算 + HC 残差注入 + 次 HC (mlp_hc) の RMSNorm + FWHT128(FP16) を 1 カーネル融合 (grid=HC*T, block=256)!
extern "C" __global__ void __launch_bounds__(256) inj_rms_fwht_hc_f16(const float* part, const float* inj,
                                                                      float* __restrict__ h, const float* w,
                                                                      float* __restrict__ hn, unsigned* __restrict__ xr_h2, int T) {
    int blk = blockIdx.x, b = blk / HC, s = blk % HC;
    int tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    int o0 = wp * 256 + l * 4, o1 = o0 + 128;
    const float* ws = w + s * D;
    float4 wa = __ldg((const float4*)(ws + o0)), wb = __ldg((const float4*)(ws + o1));
    float* hs = h + (size_t)b * HCD + s * D;
    float4 ha = *(const float4*)(hs + o0), hb = *(const float4*)(hs + o1);
    PDL_WAIT();
    float g = 2.f * sigm(inj[b * HC + s] * 0.25f);
    float4 p0a = *(const float4*)(part + (size_t)(0 * T + b) * D + o0);
    float4 p1a = *(const float4*)(part + (size_t)(1 * T + b) * D + o0);
    float4 p2a = *(const float4*)(part + (size_t)(2 * T + b) * D + o0);
    float4 p3a = *(const float4*)(part + (size_t)(3 * T + b) * D + o0);
    float4 p0b = *(const float4*)(part + (size_t)(0 * T + b) * D + o1);
    float4 p1b = *(const float4*)(part + (size_t)(1 * T + b) * D + o1);
    float4 p2b = *(const float4*)(part + (size_t)(2 * T + b) * D + o1);
    float4 p3b = *(const float4*)(part + (size_t)(3 * T + b) * D + o1);
    float4 a = make_float4(ha.x + (p0a.x + p1a.x + p2a.x + p3a.x) * g, ha.y + (p0a.y + p1a.y + p2a.y + p3a.y) * g,
                           ha.z + (p0a.z + p1a.z + p2a.z + p3a.z) * g, ha.w + (p0a.w + p1a.w + p2a.w + p3a.w) * g);
    float4 bv = make_float4(hb.x + (p0b.x + p1b.x + p2b.x + p3b.x) * g, hb.y + (p0b.y + p1b.y + p2b.y + p3b.y) * g,
                            hb.z + (p0b.z + p1b.z + p2b.z + p3b.z) * g, hb.w + (p0b.w + p1b.w + p2b.w + p3b.w) * g);
    *(float4*)(hs + o0) = a;
    *(float4*)(hs + o1) = bv;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + bv.x * bv.x + bv.y * bv.y + bv.z * bv.z + bv.w * bv.w;
    float r = rsqrtf(block_sum(ss) * (1.f / (float)D) + EPS);
    a = make_float4(a.x * r * (1.f + wa.x), a.y * r * (1.f + wa.y), a.z * r * (1.f + wa.z), a.w * r * (1.f + wa.w));
    bv = make_float4(bv.x * r * (1.f + wb.x), bv.y * r * (1.f + wb.y), bv.z * r * (1.f + wb.z), bv.w * r * (1.f + wb.w));
    float4 fa = fwht128_warp(a), fb = fwht128_warp(bv);
    PDL_LAUNCH();
    *(float4*)(hn + (size_t)blk * D + o0) = a;
    *(float4*)(hn + (size_t)blk * D + o1) = bv;
    *(uint2*)(xr_h2 + ((size_t)blk * D + o0) / 2) = make_uint2(h2pack(fa.x, fa.y), h2pack(fa.z, fa.w));
    *(uint2*)(xr_h2 + ((size_t)blk * D + o1) / 2) = make_uint2(h2pack(fb.x, fb.y), h2pack(fb.z, fb.w));
}

// Prefill MoE 固定小数点 i64 加算スケール (2^28: 正確な 2 冪なので丸め誤差 0、~3.7e-9 精度、最大 1e9 x 9 項でも i64 オーバーフロー 0、100% ビット決定論!)
constexpr float MOE_Q64_SCALE = 268435456.f;
constexpr float MOE_Q64_INV   = 1.f / 268435456.f;
__device__ __forceinline__ long long f32_to_moe_q64(float v) {
    return __float2ll_rn(fminf(fmaxf(v, -1e9f), 1e9f) * MOE_Q64_SCALE);
}

// Prefill バッチ S8_K 行列積: BM=64 x BN=128 x BK=64 (256T = 4 M-warps x 2 N-warps, 2段 cp.async + 0-way LDS.64 + SMEM 転置 128B コアレスド出力!)
// grid = (ceil(T/128), ceil(logical_rows/64)), block = 256, smem = 34,816 B (2 blocks/SM)
template <int MODE, bool X_F16>
__device__ __forceinline__ void mv_s8k_pf_impl(const signed char* wq, const u8* wsc, const void* x_raw,
                                               void* __restrict__ y_raw, int logical_rows, int padded_rows, int cols, int T,
                                               float* __restrict__ h, const float* inj) {
    __shared__ __align__(16) unsigned s_xh[2][128][34]; // 34,816 B (epilogue では float s_out[128][68] = 34,816 B として共用!)
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int wm = wp >> 1, wn = wp & 1;
    int t0 = blockIdx.x * 128, r0 = blockIdx.y * 64;
    int t_warp = t0 + wn * 64, r_warp = r0 + wm * 16;
    PDL();
    int ld_r = tid >> 4, ld_c = tid & 15;
    int rr0 = min(r_warp + g, logical_rows - 1), rr1 = min(r_warp + g + 8, logical_rows - 1);
    const u8* wr0 = (const u8*)wq + (size_t)rr0 * cols + 16 * q;
    const u8* wr1 = (const u8*)wq + (size_t)rr1 * cols + 16 * q;
    int nsb = cols >> 8;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)nsb * padded_rows);
    int nsteps = cols >> 6;

    float c[8][4] = {};
    float d0 = h2f(__ldg(dp + rr0)) * (1.f / 255.f);
    float d1 = h2f(__ldg(dp + rr1)) * (1.f / 255.f);
    unsigned u4_0 = __ldg(up + rr0);
    unsigned u4_1 = __ldg(up + rr1);
    uint4 na0 = __ldg((const uint4*)wr0), na1 = __ldg((const uint4*)wr1);

    if constexpr (X_F16) {
        const unsigned* x_h = (const unsigned*)x_raw;
        auto issue_x = [&](int buf, int k) {
            int kh = k >> 1;
#pragma unroll
            for (int r = 0; r < 8; r++) {
                int lb = r * 16 + ld_r;
                int tb = t0 + lb;
                const unsigned* src = tb < T ? (x_h + (size_t)tb * (cols >> 1) + kh + ld_c * 2) : x_h;
                cp_async_ca_8(&s_xh[buf][lb][ld_c * 2], src, tb < T ? 8 : 0);
            }
            cp_async_commit();
        };
        issue_x(0, 0);
        cp_async_wait<0>();
        __syncthreads();
        for (int step = 0; step < nsteps; step++) {
            int buf = step & 1, sub = step & 3;
            uint4 a0 = na0, a1 = na1;
            float sc0 = d0 * (float)((u4_0 >> (sub * 8)) & 0xffu);
            float sc1 = d1 * (float)((u4_1 >> (sub * 8)) & 0xffu);
            if (step + 1 < nsteps) {
                int nk = (step + 1) * 64;
                issue_x(buf ^ 1, nk);
                na0 = __ldg((const uint4*)(wr0 + nk));
                na1 = __ldg((const uint4*)(wr1 + nk));
                if (((step + 1) & 3) == 0) {
                    size_t soff = (size_t)((step + 1) >> 2) * padded_rows;
                    d0 = h2f(__ldg(dp + soff + rr0)) * (1.f / 255.f);
                    d1 = h2f(__ldg(dp + soff + rr1)) * (1.f / 255.f);
                    u4_0 = __ldg(up + soff + rr0);
                    u4_1 = __ldg(up + soff + rr1);
                }
            }
            if (t_warp < T) {
                float t[8][4] = {};
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
                    unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
                    int scol = 8 * q + 2 * s;
#pragma unroll
                    for (int nt = 0; nt < 8; nt++) {
                        if (t_warp + nt * 8 < T) {
                            int lb = wn * 64 + nt * 8 + g;
                            uint2 bx = *(const uint2*)(&s_xh[buf][lb][scol]);
                            mma_f16(t[nt], A, bx.x, bx.y);
                        }
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    c[nt][0] += t[nt][0] * sc0; c[nt][1] += t[nt][1] * sc0;
                    c[nt][2] += t[nt][2] * sc1; c[nt][3] += t[nt][3] * sc1;
                }
            }
            if (step + 1 < nsteps) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    } else {
        const float* x_f = (const float*)x_raw;
        for (int step = 0; step < nsteps; step++) {
            int buf = step & 1, sub = step & 3, k = step * 64;
#pragma unroll
            for (int r = 0; r < 8; r++) {
                int lb = r * 16 + ld_r;
                int tb = t0 + lb;
                float4 v = tb < T ? *(const float4*)(x_f + (size_t)tb * cols + k + ld_c * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
                *(uint2*)(&s_xh[buf][lb][ld_c * 2]) = make_uint2(h2pack(v.x, v.y), h2pack(v.z, v.w));
            }
            uint4 a0 = na0, a1 = na1;
            float sc0 = d0 * (float)((u4_0 >> (sub * 8)) & 0xffu);
            float sc1 = d1 * (float)((u4_1 >> (sub * 8)) & 0xffu);
            __syncthreads();
            if (step + 1 < nsteps) {
                int nk = (step + 1) * 64;
                na0 = __ldg((const uint4*)(wr0 + nk));
                na1 = __ldg((const uint4*)(wr1 + nk));
                if (((step + 1) & 3) == 0) {
                    size_t soff = (size_t)((step + 1) >> 2) * padded_rows;
                    d0 = h2f(__ldg(dp + soff + rr0)) * (1.f / 255.f);
                    d1 = h2f(__ldg(dp + soff + rr1)) * (1.f / 255.f);
                    u4_0 = __ldg(up + soff + rr0);
                    u4_1 = __ldg(up + soff + rr1);
                }
            }
            if (t_warp < T) {
                float t[8][4] = {};
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
                    unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
                    int scol = 8 * q + 2 * s;
#pragma unroll
                    for (int nt = 0; nt < 8; nt++) {
                        if (t_warp + nt * 8 < T) {
                            int lb = wn * 64 + nt * 8 + g;
                            uint2 bx = *(const uint2*)(&s_xh[buf][lb][scol]);
                            mma_f16(t[nt], A, bx.x, bx.y);
                        }
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    c[nt][0] += t[nt][0] * sc0; c[nt][1] += t[nt][1] * sc0;
                    c[nt][2] += t[nt][2] * sc1; c[nt][3] += t[nt][3] * sc1;
                }
            }
        }
    }

    // Epilogue: s_xh を 0-way bank conflict 転置バッファとして再利用し、128B 完全コアレスド書込 / RMW!
    __syncthreads();
    float* s_out = (float*)s_xh;
    int n_blk = min(128, T - t0);
    if constexpr (MODE == 2) {
        int out_rows = logical_rows >> 1;
        if (t_warp < T) {
            int rl0 = wm * 16 + g;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                if (t_warp + nt * 8 >= T) break;
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    int rl = rl0 + 8 * i;
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        int tl = wn * 64 + nt * 8 + 2 * q + j;
                        float v = c[nt][2 * i + j];
                        float other = __shfl_xor_sync(0xffffffffu, v, 4);
                        if (tl < n_blk && (g & 1) == 0) s_out[tl * 36 + (rl >> 1)] = silu(v) * other;
                    }
                }
            }
        }
        __syncthreads();
        int oc = tid & 31, tl0 = tid >> 5;
        int og = (r0 >> 1) + oc;
        if (og < out_rows) {
            float* yf = (float*)y_raw;
            for (int tl = tl0; tl < n_blk; tl += 8) {
                yf[(size_t)(t0 + tl) * out_rows + og] = s_out[tl * 36 + oc];
            }
        }
    } else {
        if (t_warp < T) {
            int rl0 = wm * 16 + g;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                if (t_warp + nt * 8 >= T) break;
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    int rl = rl0 + 8 * i;
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        int tl = wn * 64 + nt * 8 + 2 * q + j;
                        if (tl < n_blk) s_out[tl * 68 + rl] = c[nt][2 * i + j];
                    }
                }
            }
        }
        __syncthreads();
        int rl = tid & 63, tl0 = tid >> 6;
        int r = r0 + rl;
        if (r < logical_rows) {
            for (int tl = tl0; tl < n_blk; tl += 4) {
                int tt = t0 + tl;
                float v = s_out[tl * 68 + rl];
                if constexpr (MODE == 0) {
                    ((float*)y_raw)[(size_t)tt * logical_rows + r] = v;
                } else if constexpr (MODE == 1) {
                    float g0 = 2.f * sigm(inj[tt * HC + 0] * 0.25f);
                    float g1 = 2.f * sigm(inj[tt * HC + 1] * 0.25f);
                    float g2 = 2.f * sigm(inj[tt * HC + 2] * 0.25f);
                    float g3 = 2.f * sigm(inj[tt * HC + 3] * 0.25f);
                    float* hb = h + (size_t)tt * HCD + r;
                    hb[0 * D] += v * g0; hb[1 * D] += v * g1; hb[2 * D] += v * g2; hb[3 * D] += v * g3;
                } else if constexpr (MODE == 3) {
                    ((long long*)y_raw)[(size_t)tt * logical_rows + r] = f32_to_moe_q64(v * sigm(inj[tt]));
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) mv_s8k_pf(const signed char* wq, const u8* wsc, const unsigned* x_h, float* y, int lr, int pr, int cols, int T) {
    mv_s8k_pf_impl<0, true>(wq, wsc, x_h, y, lr, pr, cols, T, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(256, 2) mv_s8k_pf_inj(const signed char* wq, const u8* wsc, const unsigned* x_h, float* h, const float* inj, int lr, int pr, int cols, int T) {
    mv_s8k_pf_impl<1, true>(wq, wsc, x_h, nullptr, lr, pr, cols, T, h, inj);
}
extern "C" __global__ void __launch_bounds__(256, 2) mv_s8k_pf_f32_inj(const signed char* wq, const u8* wsc, const float* x, float* h, const float* inj, int lr, int pr, int cols, int T) {
    mv_s8k_pf_impl<1, false>(wq, wsc, x, nullptr, lr, pr, cols, T, h, inj);
}
extern "C" __global__ void __launch_bounds__(256, 2) mv_s8k_pf_swiglu(const signed char* wq, const u8* wsc, const unsigned* x_h, float* y, int lr, int pr, int cols, int T) {
    mv_s8k_pf_impl<2, true>(wq, wsc, x_h, y, lr, pr, cols, T, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(256, 2) mv_s8k_pf_sg(const signed char* wq, const u8* wsc, const unsigned* x_h, long long* y_i64, const float* sg, int lr, int pr, int cols, int T) {
    mv_s8k_pf_impl<3, true>(wq, wsc, x_h, y_i64, lr, pr, cols, T, nullptr, sg);
}

// lm_head Tensor Core Persistent Grid (288 ブロック, s_xh[NB][1024] 常駐 + 圧縮スケール + ld.global.cs + atomicMax 288 回!)
extern "C" __global__ void __launch_bounds__(256, 2) mv_s8k_tc_lm(const signed char* wq, const u8* wsc, const float* x,
                                                                  float* __restrict__ y, u64* __restrict__ best, int logical_rows, int padded_rows, int cols, int T) {
    PDL();
    __shared__ unsigned s_xh[NB][D / 2];
    __shared__ float red[7][32][8];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    for (int t = 0; t < T; t++) {
        for (int i = tid; i < D / 4; i += 256) {
            float4 v = *(const float4*)(x + (size_t)t * D + i * 4);
            s_xh[t][i * 2 + 0] = h2pack(v.x, v.y);
            s_xh[t][i * 2 + 1] = h2pack(v.z, v.w);
        }
    }
    __syncthreads();

    int nsb = cols >> 8;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)nsb * padded_rows);
    bool tok = g < T;
    u64 kb0 = 0, kb1 = 0;
    int step = gridDim.x * 32;
    for (int r0 = blockIdx.x * 32; r0 < logical_rows; r0 += step) {
        const u8* wr[4];
        int rr[4];
#pragma unroll
        for (int i = 0; i < 4; i++) { rr[i] = min(r0 + g + 8 * i, logical_rows - 1); wr[i] = (const u8*)wq + (size_t)rr[i] * cols + 16 * q; }
        float c[8] = {};
        for (int k = wp * 64; k < cols; k += 512) {
            int gi = k >> 6, sb = gi >> 2, sub = gi & 3;
            size_t soff = (size_t)sb * padded_rows;
            uint4 a[4]; float sc[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                a[i] = ld_cs_u4((const uint4*)(wr[i] + k));
                float d = h2f(__ldg(dp + soff + rr[i])) * (1.f / 255.f);
                unsigned u4 = __ldg(up + soff + rr[i]);
                sc[i] = d * (float)((u4 >> (sub * 8)) & 0xffu);
            }
            float t[8] = {};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                int sidx = (k + 16 * q + 4 * s) >> 1;
                unsigned b0 = tok ? s_xh[g][sidx] : 0u;
                unsigned b1 = tok ? s_xh[g][sidx + 1] : 0u;
                unsigned u[4] = {(&a[0].x)[s], (&a[1].x)[s], (&a[2].x)[s], (&a[3].x)[s]};
                unsigned A0[4] = {cvt8x2<true>(u[0], 0), cvt8x2<true>(u[1], 0), cvt8x2<true>(u[0], 1), cvt8x2<true>(u[1], 1)};
                unsigned A1[4] = {cvt8x2<true>(u[2], 0), cvt8x2<true>(u[3], 0), cvt8x2<true>(u[2], 1), cvt8x2<true>(u[3], 1)};
                mma_f16(t, A0, b0, b1);
                mma_f16(t + 4, A1, b0, b1);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) { c[2 * i] += t[2 * i] * sc[i]; c[2 * i + 1] += t[2 * i + 1] * sc[i]; }
        }
        if (wp) {
#pragma unroll
            for (int i = 0; i < 8; i++) red[wp - 1][lane][i] = c[i];
        }
        __syncthreads();
        if (wp == 0) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                u64 kb = j == 0 ? kb0 : kb1;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int r = r0 + g + 8 * i;
                    if (r >= logical_rows || tt >= T) continue;
                    float v = c[2 * i + j];
#pragma unroll
                    for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
                    if (y) y[(size_t)tt * logical_rows + r] = v;
                    if (best && isfinite(v)) {
                        unsigned u = __float_as_uint(v);
                        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                        kb = max(kb, ((u64)u << 32) | (0xffffffffu - (unsigned)r));
                    }
                }
                if (j == 0) kb0 = kb; else kb1 = kb;
            }
        }
        __syncthreads();
    }
    if (wp == 0 && best) {
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) {
            kb0 = max(kb0, __shfl_xor_sync(0xffffffffu, kb0, o));
            kb1 = max(kb1, __shfl_xor_sync(0xffffffffu, kb1, o));
        }
        if (g == 0) {
            if (2 * q < T && kb0) atomicMax(best + 2 * q, kb0);
            if (2 * q + 1 < T && kb1) atomicMax(best + 2 * q + 1, kb1);
        }
    }
}

extern "C" __global__ void unpack_argmax(u64* best, int* am, int n) {
    PDL();
    int i = threadIdx.x;
    if (i < n) { u64 v = best[i]; am[i] = v ? (int)(0xffffffffu - (unsigned)(v & 0xffffffffull)) : 0; best[i] = 0; }
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
    float4 v;
    asm("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// ---- Hyper-Connection: hc_down_inj (圧縮スケール + ld.global.cs ソフトウェアパイプライン + Pre-PDL 先読み!) ----
// n == 1 互換版: grid = padded_rows / 4 (= 72 or 64), block = 128 (4 warps = 4 行)
extern "C" __global__ void __launch_bounds__(128, 8) hc_down_inj_n1(const signed char* wq, const u8* wsc,
                                                                    const float* xr, float* __restrict__ t1, float* __restrict__ inj,
                                                                    int logical_rows, int padded_rows) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= logical_rows) { PDL_WAIT(); PDL_LAUNCH(); return; }
    constexpr int NSB = HCD / 256; // 32
    int sb_lane = l >> 4, l16 = l & 15, sub = l16 >> 2;
    const uint4* wr = (const uint4*)(wq + (size_t)r * HCD) + l;
    const half_t* dp = (const half_t*)wsc + r;
    const unsigned* up = (const unsigned*)((const half_t*)wsc + (size_t)NSB * padded_rows) + r;

    uint4 nv = ld_cs_u4(wr);
    float nd = h2f(__ldg(dp + (size_t)sb_lane * padded_rows)) * (1.f / 255.f);
    unsigned nu = __ldg(up + (size_t)sb_lane * padded_rows);
    PDL_WAIT();
    float s = 0.f;
    for (int s2 = 0; s2 < NSB / 2; s2++) {
        uint4 v = nv;
        float d = nd;
        unsigned u = nu;
        if (s2 + 1 < NSB / 2) {
            int nsb = (s2 + 1) * 2 + sb_lane;
            nv = ld_cs_u4(wr + (s2 + 1) * 32);
            nd = h2f(__ldg(dp + (size_t)nsb * padded_rows)) * (1.f / 255.f);
            nu = __ldg(up + (size_t)nsb * padded_rows);
        }
        float e = d * (float)((u >> (sub * 8)) & 0xffu);
        s += q8dot16(v, (const float4*)(xr + (s2 * 32 + l) * 16)) * e;
    }
    s = warp_sum(s);
    PDL_LAUNCH();
    if (l == 0) {
        if (r < 256) t1[r] = s;
        else if (inj) inj[r - 256] = s;
    }
}

// n == 1 1-Wave 高占有率版: 1 行/ブロック (grid = logical_rows = 260/256 <= 288 = 36 SM x 8!, block = 128, 4 warps Split-K=4)
extern "C" __global__ void __launch_bounds__(128, 8) hc_down_inj_n1_r1(const signed char* wq, const u8* wsc,
                                                                       const float* xr, float* __restrict__ t1, float* __restrict__ inj,
                                                                       int logical_rows, int padded_rows) {
    __shared__ float s_red[4];
    int r = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    if (r >= logical_rows) { PDL_WAIT(); PDL_LAUNCH(); return; }
    constexpr int NSB = HCD / 256; // 32 (4 warps x 8 superblocks = 4 iter of 2 sb/warp)
    int sb_lane = l >> 4, l16 = l & 15, sub = l16 >> 2;
    int sb_base = wp * 8;
    const uint4* wr = (const uint4*)(wq + (size_t)r * HCD) + wp * 128 + l;
    const half_t* dp = (const half_t*)wsc + r;
    const unsigned* up = (const unsigned*)((const half_t*)wsc + (size_t)NSB * padded_rows) + r;

    uint4 nv = ld_cs_u4(wr);
    float nd = h2f(__ldg(dp + (size_t)(sb_base + sb_lane) * padded_rows)) * (1.f / 255.f);
    unsigned nu = __ldg(up + (size_t)(sb_base + sb_lane) * padded_rows);
    PDL_WAIT();
    float s = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < 4; s2++) {
        uint4 v = nv;
        float d = nd;
        unsigned u = nu;
        if (s2 + 1 < 4) {
            int nsb = sb_base + (s2 + 1) * 2 + sb_lane;
            nv = ld_cs_u4(wr + (s2 + 1) * 32);
            nd = h2f(__ldg(dp + (size_t)nsb * padded_rows)) * (1.f / 255.f);
            nu = __ldg(up + (size_t)nsb * padded_rows);
        }
        float e = d * (float)((u >> (sub * 8)) & 0xffu);
        s += q8dot16(v, (const float4*)(xr + (wp * 128 + s2 * 32 + l) * 16)) * e;
    }
    s = warp_sum(s);
    if (l == 0) s_red[wp] = s;
    __syncthreads();
    PDL_LAUNCH();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        if (r < 256) t1[r] = tot;
        else if (inj) inj[r - 256] = tot;
    }
}

// n == 2..8 互換版 (Pre-PDL 先読み + r0>=logical_rows 即終了)
extern "C" __global__ void __launch_bounds__(128, 6) hc_down_inj_tc(const signed char* wq, const u8* wsc,
                                                                    const float* xr, float* __restrict__ t1_part, float* __restrict__ inj_part,
                                                                    int logical_rows, int padded_rows, int T) {
    __shared__ float red[3][32][4];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int r0 = blockIdx.x * 16, ks = blockIdx.y, k0 = ks * 2048;
    if (r0 >= logical_rows) { PDL_WAIT(); PDL_LAUNCH(); return; }
    int rr0 = min(r0 + g, logical_rows - 1), rr1 = min(r0 + g + 8, logical_rows - 1);
    const u8* wr0 = (const u8*)wq + (size_t)rr0 * HCD + k0 + 16 * q;
    const u8* wr1 = (const u8*)wq + (size_t)rr1 * HCD + k0 + 16 * q;
    constexpr int NSB = HCD / 256;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)NSB * padded_rows);
    bool tok = g < T;
    const float* xb = xr + (size_t)(tok ? g : 0) * HCD + k0 + 16 * q;

    int sb0 = ks * 8;
    uint4 na0 = ld_cs_u4((const uint4*)(wr0 + wp * 64)), na1 = ld_cs_u4((const uint4*)(wr1 + wp * 64));
    float nd0 = h2f(__ldg(dp + (size_t)sb0 * padded_rows + rr0)) * (1.f / 255.f);
    float nd1 = h2f(__ldg(dp + (size_t)sb0 * padded_rows + rr1)) * (1.f / 255.f);
    unsigned nu0 = __ldg(up + (size_t)sb0 * padded_rows + rr0);
    unsigned nu1 = __ldg(up + (size_t)sb0 * padded_rows + rr1);
    PDL_WAIT();
    float c[4] = {};
    for (int dsb = 0; dsb < 8; dsb++) {
        int dk = dsb * 256 + wp * 64;
        uint4 a0 = na0, a1 = na1;
        float sc0 = nd0 * (float)((nu0 >> (wp * 8)) & 0xffu);
        float sc1 = nd1 * (float)((nu1 >> (wp * 8)) & 0xffu);
        if (dsb + 1 < 8) {
            int ndk = (dsb + 1) * 256 + wp * 64;
            size_t soff = (size_t)(sb0 + dsb + 1) * padded_rows;
            na0 = ld_cs_u4((const uint4*)(wr0 + ndk));
            na1 = ld_cs_u4((const uint4*)(wr1 + ndk));
            nd0 = h2f(__ldg(dp + soff + rr0)) * (1.f / 255.f);
            nd1 = h2f(__ldg(dp + soff + rr1)) * (1.f / 255.f);
            nu0 = __ldg(up + soff + rr0);
            nu1 = __ldg(up + soff + rr1);
        }
        float t[4] = {};
#pragma unroll
        for (int s = 0; s < 4; s++) {
            float4 v = tok ? *((const float4*)(xb + dk) + s) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
            unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
            unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
            mma_f16(t, A, b0, b1);
        }
        c[0] += t[0] * sc0; c[1] += t[1] * sc0;
        c[2] += t[2] * sc1; c[3] += t[3] * sc1;
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    PDL_LAUNCH();
    if (wp) return;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int r = r0 + g + 8 * i;
        if (r >= logical_rows) continue;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            if (tt < T) {
                float v = c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
                if (r < 256) t1_part[((size_t)ks * T + tt) * 256 + r] = v;
                else if (inj_part) inj_part[((size_t)ks * T + tt) * HC + (r - 256)] = v;
            }
        }
    }
}

// Verify 専用: FP16 xr 直読み + grid.x=ceil(lr/16) (17 vs 18) + 最終ブロックで hc_t1_reduce_fwht_pf を完全融合 (-81 launches/verify!)
extern "C" __global__ void __launch_bounds__(128, 6) hc_down_inj_tc_fused_f16(
    const signed char* wq, const u8* wsc, const unsigned* xr_h2,
    float* __restrict__ t1_part, float* __restrict__ inj_part, unsigned* __restrict__ t1_h, float* __restrict__ inj_out,
    unsigned* __restrict__ done, int logical_rows, int padded_rows, int T) {
    __shared__ float red[3][32][4];
    __shared__ bool is_last;
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int r0 = blockIdx.x * 16, ks = blockIdx.y, k0 = ks * 2048;
    int rr0 = min(r0 + g, logical_rows - 1), rr1 = min(r0 + g + 8, logical_rows - 1);
    const u8* wr0 = (const u8*)wq + (size_t)rr0 * HCD + k0 + 16 * q;
    const u8* wr1 = (const u8*)wq + (size_t)rr1 * HCD + k0 + 16 * q;
    constexpr int NSB = HCD / 256;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)NSB * padded_rows);
    bool tok = g < T;

    int sb0 = ks * 8;
    uint4 na0 = ld_cs_u4((const uint4*)(wr0 + wp * 64)), na1 = ld_cs_u4((const uint4*)(wr1 + wp * 64));
    float nd0 = h2f(__ldg(dp + (size_t)sb0 * padded_rows + rr0)) * (1.f / 255.f);
    float nd1 = h2f(__ldg(dp + (size_t)sb0 * padded_rows + rr1)) * (1.f / 255.f);
    unsigned nu0 = __ldg(up + (size_t)sb0 * padded_rows + rr0);
    unsigned nu1 = __ldg(up + (size_t)sb0 * padded_rows + rr1);
    PDL_WAIT();
    float c[4] = {};
    for (int dsb = 0; dsb < 8; dsb++) {
        int dk = dsb * 256 + wp * 64;
        uint4 a0 = na0, a1 = na1;
        float sc0 = nd0 * (float)((nu0 >> (wp * 8)) & 0xffu);
        float sc1 = nd1 * (float)((nu1 >> (wp * 8)) & 0xffu);
        if (dsb + 1 < 8) {
            int ndk = (dsb + 1) * 256 + wp * 64;
            size_t soff = (size_t)(sb0 + dsb + 1) * padded_rows;
            na0 = ld_cs_u4((const uint4*)(wr0 + ndk));
            na1 = ld_cs_u4((const uint4*)(wr1 + ndk));
            nd0 = h2f(__ldg(dp + soff + rr0)) * (1.f / 255.f);
            nd1 = h2f(__ldg(dp + soff + rr1)) * (1.f / 255.f);
            nu0 = __ldg(up + soff + rr0);
            nu1 = __ldg(up + soff + rr1);
        }
        const unsigned* xh = xr_h2 + (size_t)(tok ? g : 0) * (HCD >> 1) + ((k0 + dk + 16 * q) >> 1);
        uint4 b01 = tok ? *(const uint4*)xh : make_uint4(0u, 0u, 0u, 0u);
        uint4 b23 = tok ? *(const uint4*)(xh + 4) : make_uint4(0u, 0u, 0u, 0u);
        unsigned b_arr[8] = {b01.x, b01.y, b01.z, b01.w, b23.x, b23.y, b23.z, b23.w};
        float t[4] = {};
#pragma unroll
        for (int s = 0; s < 4; s++) {
            unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
            unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
            mma_f16(t, A, b_arr[2 * s], b_arr[2 * s + 1]);
        }
        c[0] += t[0] * sc0; c[1] += t[1] * sc0;
        c[2] += t[2] * sc1; c[3] += t[3] * sc1;
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (wp == 0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int r = r0 + g + 8 * i;
            if (r >= logical_rows) continue;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < T) {
                    float v = c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
                    if (r < 256) t1_part[((size_t)ks * T + tt) * 256 + r] = v;
                    else if (inj_part) inj_part[((size_t)ks * T + tt) * HC + (r - 256)] = v;
                }
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) is_last = (atomicAdd(done, 1u) == (gridDim.x * 4u - 1u));
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (tid == 0) *done = 0u;

    // 最終ブロックが全 T トークンの Split-K=4 合算 + silu + fwht128 + half2 パックを実行 (L1 バイパス ld.global.cg!)
    for (int idx = wp; idx < T * 2; idx += 4) {
        int b = idx >> 1, half = idx & 1;
        int off = half * 128 + lane * 4;
        float4 p0 = ld_cg_f4((const float4*)(t1_part + (size_t)(0 * T + b) * 256 + off));
        float4 p1 = ld_cg_f4((const float4*)(t1_part + (size_t)(1 * T + b) * 256 + off));
        float4 p2 = ld_cg_f4((const float4*)(t1_part + (size_t)(2 * T + b) * 256 + off));
        float4 p3 = ld_cg_f4((const float4*)(t1_part + (size_t)(3 * T + b) * 256 + off));
        float4 v = make_float4(silu((p0.x + p1.x + p2.x + p3.x) * 0.25f), silu((p0.y + p1.y + p2.y + p3.y) * 0.25f),
                               silu((p0.z + p1.z + p2.z + p3.z) * 0.25f), silu((p0.w + p1.w + p2.w + p3.w) * 0.25f));
        v = fwht128_warp(v);
        unsigned* dst = t1_h + (size_t)b * 128 + half * 64 + lane * 2;
        dst[0] = h2pack(v.x, v.y);
        dst[1] = h2pack(v.z, v.w);
    }
    if (inj_out && tid < T * HC) {
        inj_out[tid] = __ldcg(inj_part + tid) + __ldcg(inj_part + T * HC + tid)
                     + __ldcg(inj_part + 2 * T * HC + tid) + __ldcg(inj_part + 3 * T * HC + tid);
    }
    PDL_LAUNCH();
}

// Prefill バッチ Hyper-Connection: hc_down_inj_pf (BM=64 x BN=128 x BK=64 + FP16 xr_h 2段 cp.async + 0-way LDS.64 + 128B コアレスド転置書出!)
// grid = (ceil(T/128), ceil(logical_rows/64), split_k), block = 256 (split_k=4 で 36 SM 完全飽和 & 4.2MB L2 共有 & inj 専用 y=4 で straggler 0!)
extern "C" __global__ void __launch_bounds__(256, 2) hc_down_inj_pf(const signed char* wq, const u8* wsc,
                                                                    const unsigned* xr_h, float* __restrict__ t1_part, float* __restrict__ inj_part,
                                                                    int logical_rows, int padded_rows, int T) {
    __shared__ __align__(16) unsigned s_xh[2][128][34]; // 34,816 B (epilogue では float s_out[128][68] = 34,816 B として共用!)
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int wm = wp >> 1, wn = wp & 1;
    int split_k = gridDim.z, k_chunk = HCD / split_k;
    int t0 = blockIdx.x * 128, r0 = blockIdx.y * 64, ks = blockIdx.z, k0 = ks * k_chunk;
    int t_warp = t0 + wn * 64, r_warp = r0 + wm * 16;
    PDL();
    int ld_r = tid >> 4, ld_c = tid & 15; // 16 rows x 16 uint2 (8B) per pass x 8 passes = 128 x 32 u32!
    bool active_m = (r_warp < logical_rows);
    int rr0 = min(r_warp + g, logical_rows - 1), rr1 = min(r_warp + g + 8, logical_rows - 1);
    const u8* wr0 = (const u8*)wq + (size_t)rr0 * HCD + k0 + 16 * q;
    const u8* wr1 = (const u8*)wq + (size_t)rr1 * HCD + k0 + 16 * q;
    constexpr int NSB = HCD / 256;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)NSB * padded_rows);

    auto issue_x = [&](int buf, int dk) {
        int kh = (k0 + dk) >> 1;
#pragma unroll
        for (int r = 0; r < 8; r++) {
            int lb = r * 16 + ld_r;
            int tb = t0 + lb;
            const unsigned* src = tb < T ? (xr_h + (size_t)tb * (HCD / 2) + kh + ld_c * 2) : xr_h;
            cp_async_ca_8(&s_xh[buf][lb][ld_c * 2], src, tb < T ? 8 : 0);
        }
        cp_async_commit();
    };

    issue_x(0, 0);
    int nsteps = k_chunk >> 6;
    float c[8][4] = {};
    float d0 = 0.f, d1 = 0.f;
    unsigned u4_0 = 0u, u4_1 = 0u;
    uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = make_uint4(0u, 0u, 0u, 0u);
    if (active_m) {
        size_t soff0 = (size_t)(k0 >> 8) * padded_rows;
        d0 = h2f(__ldg(dp + soff0 + rr0)) * (1.f / 255.f);
        d1 = h2f(__ldg(dp + soff0 + rr1)) * (1.f / 255.f);
        u4_0 = __ldg(up + soff0 + rr0);
        u4_1 = __ldg(up + soff0 + rr1);
        na0 = __ldg((const uint4*)wr0);
        na1 = __ldg((const uint4*)wr1);
    }
    cp_async_wait<0>();
    __syncthreads();

    for (int step = 0; step < nsteps; step++) {
        int buf = step & 1;
        int gi = (k0 >> 6) + step, sub = gi & 3;
        uint4 a0 = na0, a1 = na1;
        float sc0 = d0 * (float)((u4_0 >> (sub * 8)) & 0xffu);
        float sc1 = d1 * (float)((u4_1 >> (sub * 8)) & 0xffu);

        if (step + 1 < nsteps) {
            int ndk = (step + 1) * 64;
            issue_x(buf ^ 1, ndk);
            if (active_m) {
                na0 = __ldg((const uint4*)(wr0 + ndk));
                na1 = __ldg((const uint4*)(wr1 + ndk));
                if (((gi + 1) & 3) == 0) {
                    size_t soff = (size_t)((gi + 1) >> 2) * padded_rows;
                    d0 = h2f(__ldg(dp + soff + rr0)) * (1.f / 255.f);
                    d1 = h2f(__ldg(dp + soff + rr1)) * (1.f / 255.f);
                    u4_0 = __ldg(up + soff + rr0);
                    u4_1 = __ldg(up + soff + rr1);
                }
            }
        }

        if (active_m && t_warp < T) {
            float t[8][4] = {};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
                unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
                int scol = 8 * q + 2 * s;
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    if (t_warp + nt * 8 < T) {
                        int lb = wn * 64 + nt * 8 + g;
                        uint2 bx = *(const uint2*)(&s_xh[buf][lb][scol]);
                        mma_f16(t[nt], A, bx.x, bx.y);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                c[nt][0] += t[nt][0] * sc0; c[nt][1] += t[nt][1] * sc0;
                c[nt][2] += t[nt][2] * sc1; c[nt][3] += t[nt][3] * sc1;
            }
        }
        if (step + 1 < nsteps) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: 0-way SMEM 転置で t1_part (128B) / inj_part を完全コアレスド書出!
    __syncthreads();
    float* s_out = (float*)s_xh;
    int n_blk = min(128, T - t0);
    if (r0 < 256) {
        if (t_warp < T) {
            int rl0 = wm * 16 + g;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                if (t_warp + nt * 8 >= T) break;
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    int rl = rl0 + 8 * i;
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        int tl = wn * 64 + nt * 8 + 2 * q + j;
                        if (tl < n_blk) s_out[tl * 68 + rl] = c[nt][2 * i + j];
                    }
                }
            }
        }
        __syncthreads();
        int rl = tid & 63, tl0 = tid >> 6;
        for (int tl = tl0; tl < n_blk; tl += 4) {
            t1_part[((size_t)ks * T + t0 + tl) * 256 + r0 + rl] = s_out[tl * 68 + rl];
        }
    } else if (inj_part) {
        if (wm == 0 && t_warp < T && g < 4) {
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                if (t_warp + nt * 8 >= T) break;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int tl = wn * 64 + nt * 8 + 2 * q + j;
                    if (tl < n_blk) s_out[tl * 8 + g] = c[nt][j];
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < n_blk * HC; i += 256) {
            int tl = i >> 2, ci = i & 3;
            inj_part[((size_t)ks * T + t0 + tl) * HC + ci] = s_out[tl * 8 + ci];
        }
    }
}

// ---- Hyper-Connection: hc_up_mix (Pre-PDL 重み先読み + 1-Wave 256 ブロック高占有率!) ----
template <int STEPS>
__device__ __forceinline__ void hc_up_mix_n1_impl(const signed char* wq, const u8* wsc,
                                                  const float* t1, const float* hn, float* __restrict__ xin) {
    __shared__ float xs[256];
    __shared__ float sh_w[STEPS * 2][4];
    int tid = threadIdx.x, wp = tid >> 5, l = tid & 31, hw = tid >> 4, l16 = tid & 15, sub = l16 >> 2;
    int c_blk = blockIdx.x * (STEPS * 2);
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + HCD);
    int cl = hw >> 2, s = hw & 3;
    int r0 = (c_blk + cl) * 4 + s;
    uint4 nv = ld_cs_u4((const uint4*)(wq + (size_t)r0 * 256 + l16 * 16));
    float nd = h2f(__ldg(dp + r0)) * (1.f / 255.f);
    unsigned nu = __ldg(up + r0);
    PDL_WAIT();
    if (wp < 2) {
        float4 v = *(const float4*)(t1 + wp * 128 + l * 4);
        v = make_float4(silu(v.x * 0.25f), silu(v.y * 0.25f), silu(v.z * 0.25f), silu(v.w * 0.25f));
        *(float4*)(&xs[wp * 128 + l * 4]) = fwht128_warp(v);
    }
    __syncthreads();
    const float4* xx = (const float4*)(&xs[l16 * 16]);
#pragma unroll
    for (int step = 0; step < STEPS; step++) {
        int c_off = step * 2 + cl;
        uint4 v = nv;
        float d = nd;
        unsigned u4 = nu;
        if (step + 1 < STEPS) {
            int nr = (c_blk + (step + 1) * 2 + cl) * 4 + s;
            nv = ld_cs_u4((const uint4*)(wq + (size_t)nr * 256 + l16 * 16));
            nd = h2f(__ldg(dp + nr)) * (1.f / 255.f);
            nu = __ldg(up + nr);
        }
        float e = d * (float)((u4 >> (sub * 8)) & 0xffu);
        float p = q8dot16(v, xx) * e;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (l16 == 0) sh_w[c_off][s] = p;
    }
    __syncthreads();
    PDL_LAUNCH();
    if (tid < STEPS * 2) {
        int c = c_blk + tid;
        float a = sigm(sh_w[tid][0]) * hn[0 * D + c] + sigm(sh_w[tid][1]) * hn[1 * D + c]
                + sigm(sh_w[tid][2]) * hn[2 * D + c] + sigm(sh_w[tid][3]) * hn[3 * D + c];
        xin[c] = a * 0.25f;
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) hc_up_mix_n1(const signed char* wq, const u8* wsc,
                                                                  const float* t1, const float* hn, float* __restrict__ xin) {
    hc_up_mix_n1_impl<8>(wq, wsc, t1, hn, xin);
}

// 1-Wave 高占有率版 (grid = 256 <= 288 = 36 SM x 8!, 8 チャネル/ブロック)
extern "C" __global__ void __launch_bounds__(128, 8) hc_up_mix_n1_256(const signed char* wq, const u8* wsc,
                                                                      const float* t1, const float* hn, float* __restrict__ xin) {
    hc_up_mix_n1_impl<4>(wq, wsc, t1, hn, xin);
}

// n == 2..8: grid = 256 <= 288 (36 SM x 8 = 1-Wave 完結!), Pre-PDL 重み先読み + バリア 1 回 & smem 3 KB!
extern "C" __global__ void __launch_bounds__(128, 8) hc_up_mix_tc(const signed char* wq, const u8* wsc,
                                                                  const unsigned* t1_h, const float* hn,
                                                                  float* __restrict__ xin, int T) {
    __shared__ float red[3][32][8];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int r0 = blockIdx.x * 32;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + HCD);
    int gi = wp, k = gi * 64;
    bool tok = g < T;
    const unsigned* tb = t1_h + (size_t)(tok ? g : 0) * 128 + ((k + 16 * q) >> 1);

    uint4 a[4]; float sc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int rr = r0 + g + 8 * i;
        a[i] = ld_cs_u4((const uint4*)(wq + (size_t)rr * 256 + k + 16 * q));
        float d = h2f(__ldg(dp + rr)) * (1.f / 255.f);
        unsigned u4 = __ldg(up + rr);
        sc[i] = d * (float)((u4 >> (gi * 8)) & 0xffu);
    }
    PDL_WAIT();
    uint4 b01 = tok ? *(const uint4*)tb : make_uint4(0u, 0u, 0u, 0u);
    uint4 b23 = tok ? *(const uint4*)(tb + 4) : make_uint4(0u, 0u, 0u, 0u);
    unsigned b_arr[8] = {b01.x, b01.y, b01.z, b01.w, b23.x, b23.y, b23.z, b23.w};
    float t[8] = {};
#pragma unroll
    for (int s = 0; s < 4; s++) {
        unsigned b0 = b_arr[2 * s], b1 = b_arr[2 * s + 1];
        unsigned u[4] = {(&a[0].x)[s], (&a[1].x)[s], (&a[2].x)[s], (&a[3].x)[s]};
        unsigned A0[4] = {cvt8x2<true>(u[0], 0), cvt8x2<true>(u[1], 0), cvt8x2<true>(u[0], 1), cvt8x2<true>(u[1], 1)};
        unsigned A1[4] = {cvt8x2<true>(u[2], 0), cvt8x2<true>(u[3], 0), cvt8x2<true>(u[2], 1), cvt8x2<true>(u[3], 1)};
        mma_f16(t, A0, b0, b1);
        mma_f16(t + 4, A1, b0, b1);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) { t[2 * i] *= sc[i]; t[2 * i + 1] *= sc[i]; }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 8; i++) red[wp - 1][lane][i] = t[i];
    }
    __syncthreads();
    PDL_LAUNCH();
    if (wp) return;

    int s_id = g & 3;
    int c_base = (r0 >> 2) + (g >> 2);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int cc = c_base + 2 * i;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            float v = t[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
            float contrib = tt < T ? sigm(v) * hn[(size_t)tt * HCD + s_id * D + cc] : 0.f;
            contrib += __shfl_xor_sync(0xffffffffu, contrib, 4);
            contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
            if (s_id == 0 && tt < T) xin[(size_t)tt * D + cc] = contrib * 0.25f;
        }
    }
}

// Prefill/Verify 共用: t1_part (4 Split-K) の合算 + silu + fwht128 + half2 パックをトークンあたり 1 回だけ実行!
extern "C" __global__ void __launch_bounds__(64) hc_t1_reduce_fwht_pf(const float* t1_part, const float* inj_part,
                                                                      unsigned* __restrict__ t1_h, float* __restrict__ inj_out, int T) {
    PDL();
    int b = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int off = wp * 128 + lane * 4;
    float4 p0 = *(const float4*)(t1_part + (size_t)(0 * T + b) * 256 + off);
    float4 p1 = *(const float4*)(t1_part + (size_t)(1 * T + b) * 256 + off);
    float4 p2 = *(const float4*)(t1_part + (size_t)(2 * T + b) * 256 + off);
    float4 p3 = *(const float4*)(t1_part + (size_t)(3 * T + b) * 256 + off);
    float4 v = make_float4(silu((p0.x + p1.x + p2.x + p3.x) * 0.25f), silu((p0.y + p1.y + p2.y + p3.y) * 0.25f),
                           silu((p0.z + p1.z + p2.z + p3.z) * 0.25f), silu((p0.w + p1.w + p2.w + p3.w) * 0.25f));
    v = fwht128_warp(v);
    unsigned* dst = t1_h + (size_t)b * 128 + wp * 64 + lane * 2;
    dst[0] = h2pack(v.x, v.y);
    dst[1] = h2pack(v.z, v.w);
    if (b == 0 && inj_out) {
        for (int idx = tid; idx < T * HC; idx += 64) {
            inj_out[idx] = inj_part[idx] + inj_part[T * HC + idx] + inj_part[2 * T * HC + idx] + inj_part[3 * T * HC + idx];
        }
    }
}

// Prefill 専用 可変 Split-K (1/2/4) 対応 t1 合算 + silu + fwht128 + half2 パック (split_k==1 なら inj_part 転送・合算を完全スキップ!)
extern "C" __global__ void __launch_bounds__(64) hc_t1_reduce_fwht_sk_pf(const float* t1_part, const float* inj_part,
                                                                         unsigned* __restrict__ t1_h, float* __restrict__ inj_out,
                                                                         int T, int split_k) {
    PDL();
    int b = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int off = wp * 128 + lane * 4;
    float4 s = *(const float4*)(t1_part + (size_t)b * 256 + off);
    for (int k = 1; k < split_k; k++) {
        float4 p = *(const float4*)(t1_part + (size_t)(k * T + b) * 256 + off);
        s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
    }
    float4 v = make_float4(silu(s.x * 0.25f), silu(s.y * 0.25f), silu(s.z * 0.25f), silu(s.w * 0.25f));
    v = fwht128_warp(v);
    unsigned* dst = t1_h + (size_t)b * 128 + wp * 64 + lane * 2;
    *(uint2*)dst = make_uint2(h2pack(v.x, v.y), h2pack(v.z, v.w));
    if (split_k > 1 && b == 0 && inj_out) {
        for (int idx = tid; idx < T * HC; idx += 64) {
            float iv = inj_part[idx];
            for (int k = 1; k < split_k; k++) iv += inj_part[(size_t)k * T * HC + idx];
            inj_out[idx] = iv;
        }
    }
}

// Prefill バッチ Hyper-Connection: hc_up_mix_pf (BM=64 x BN=128 x BK=64 + 2段 cp.async + 0-way LDS.64 + SMEM 転置で 100% コアレスド hn/xin!)
extern "C" __global__ void __launch_bounds__(256, 2) hc_up_mix_pf(const signed char* wq, const u8* wsc,
                                                                  const unsigned* t1_h, const float* hn,
                                                                  float* __restrict__ xin, int T) {
    __shared__ __align__(16) unsigned s_xh[2][128][34]; // 34,816 B (epilogue では float s_out[128][64] = 32,768 B として共用!)
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int wm = wp >> 1, wn = wp & 1;
    int t0 = blockIdx.x * 128, r0 = blockIdx.y * 64;
    int t_warp = t0 + wn * 64, r_warp = r0 + wm * 16;
    PDL();
    int ld_r = tid >> 4, ld_c = tid & 15;
    int rr0 = r_warp + g, rr1 = r_warp + g + 8;
    const u8* wr0 = (const u8*)wq + (size_t)rr0 * 256 + 16 * q;
    const u8* wr1 = (const u8*)wq + (size_t)rr1 * 256 + 16 * q;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + HCD);
    float d0 = h2f(__ldg(dp + rr0)) * (1.f / 255.f), d1 = h2f(__ldg(dp + rr1)) * (1.f / 255.f);
    unsigned u4_0 = __ldg(up + rr0), u4_1 = __ldg(up + rr1);

    auto issue_x = [&](int buf, int gi) {
#pragma unroll
        for (int r = 0; r < 8; r++) {
            int lb = r * 16 + ld_r;
            int tb = t0 + lb;
            const unsigned* src = tb < T ? (t1_h + (size_t)tb * 128 + gi * 32 + ld_c * 2) : t1_h;
            cp_async_ca_8(&s_xh[buf][lb][ld_c * 2], src, tb < T ? 8 : 0);
        }
        cp_async_commit();
    };

    issue_x(0, 0);
    uint4 na0 = __ldg((const uint4*)wr0), na1 = __ldg((const uint4*)wr1);
    cp_async_wait<0>();
    __syncthreads();
    float c[8][4] = {};
    for (int gi = 0; gi < 4; gi++) {
        int buf = gi & 1;
        uint4 a0 = na0, a1 = na1;
        float sc0 = d0 * (float)((u4_0 >> (gi * 8)) & 0xffu);
        float sc1 = d1 * (float)((u4_1 >> (gi * 8)) & 0xffu);
        if (gi + 1 < 4) {
            issue_x(buf ^ 1, gi + 1);
            na0 = __ldg((const uint4*)(wr0 + (gi + 1) * 64));
            na1 = __ldg((const uint4*)(wr1 + (gi + 1) * 64));
        }
        if (t_warp < T) {
            float t[8][4] = {};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
                unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
                int scol = 8 * q + 2 * s;
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    if (t_warp + nt * 8 < T) {
                        int lb = wn * 64 + nt * 8 + g;
                        uint2 bx = *(const uint2*)(&s_xh[buf][lb][scol]);
                        mma_f16(t[nt], A, bx.x, bx.y);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                c[nt][0] += t[nt][0] * sc0; c[nt][1] += t[nt][1] * sc0;
                c[nt][2] += t[nt][2] * sc1; c[nt][3] += t[nt][3] * sc1;
            }
        }
        if (gi + 1 < 4) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: s_xh を float s_out[128][64] (XOR 0-way bank conflict) に再利用し、hn 16 floats (64B) 完全コアレスド読込 + xin 完全コアレスド書込!
    __syncthreads();
    float* s_out = (float*)s_xh;
    if (t_warp < T) {
        int s_id = g & 3;
        int ch0 = wm * 4 + (g >> 2);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            if (t_warp + nt * 8 >= T) break;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int ch = ch0 + 2 * i;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int tl = wn * 64 + nt * 8 + 2 * q + j;
                    if (t0 + tl < T) {
                        s_out[tl * 64 + ((s_id ^ (tl & 1)) * 16) + ch] = sigm(c[nt][2 * i + j]);
                    }
                }
            }
        }
    }
    __syncthreads();

    int ch = tid & 15, tl0 = tid >> 4;
    int c_base = r0 >> 2;
    for (int tl = tl0; tl < 128; tl += 16) {
        int tt = t0 + tl;
        if (tt >= T) break;
        int flip = tl & 1;
        const float* gb = s_out + tl * 64 + ch;
        const float* hb = hn + (size_t)tt * HCD + c_base + ch;
        float acc = gb[(0 ^ flip) * 16] * hb[0 * D] + gb[(1 ^ flip) * 16] * hb[1 * D]
                  + gb[(2 ^ flip) * 16] * hb[2 * D] + gb[(3 ^ flip) * 16] * hb[3 * D];
        xin[(size_t)tt * D + c_base + ch] = acc * 0.25f;
    }
}

// ---- S6_K 8 行ワープ・コアレスドタイル結合カーネル (GDN qkv + z, +0 B VRAM, n=1..8 共通 Tensor Core + ソフトウェアパイプライン!) ----
// 各 8 行タイル (12672 B): [lo 8192B (32g x 32l x uint2)][hi 4096B (32g x 32l x u32)][u 256B][d 128B]
#define S6_LO_OFF 0
#define S6_HI_OFF 8192
#define S6_U_OFF 12288
#define S6_D_OFF 12544
#define S6_TILE8 12672

__device__ __forceinline__ void s6_unpack16(uint2 lo, unsigned hi, unsigned w[4]) {
    w[0] = ((lo.x & 0x0f0f0f0fu) << 1) | ((hi & 0x03030303u) << 5);
    w[1] = (((lo.x >> 4) & 0x0f0f0f0fu) << 1) | (((hi >> 2) & 0x03030303u) << 5);
    w[2] = ((lo.y & 0x0f0f0f0fu) << 1) | (((hi >> 4) & 0x03030303u) << 5);
    w[3] = (((lo.y >> 4) & 0x0f0f0f0fu) << 1) | (((hi >> 6) & 0x03030303u) << 5);
}
__device__ __forceinline__ unsigned cvt6x2(unsigned u, int hi) {
    unsigned r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(__byte_perm(u, 0x64646464u, hi ? 0x4342 : 0x4140)), "r"(0x643F643Fu));
    return r;
}

// n == 1 互換版 (grid = 384, Pre-PDL 重み先読み + パイプラインスケール!)
extern "C" __global__ void __launch_bounds__(128, 8) gdn_qkvz_s6_n1(const u8* w, const float* x,
                                                                    float* __restrict__ raw, float* __restrict__ z) {
    __shared__ float s_x[D];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int t8 = blockIdx.x * 4 + wp, r = t8 * 8 + g;
    const u8* b = w + (size_t)t8 * S6_TILE8;
    const uint2* lo_p = (const uint2*)(b + S6_LO_OFF);
    const unsigned* hi_p = (const unsigned*)(b + S6_HI_OFF);
    const u8* u_p = b + S6_U_OFF;
    const half_t* d_p = (const half_t*)(b + S6_D_OFF);

    uint2 nlo = ld_cs_u2(lo_p + lane);
    unsigned nhi = ld_cs_u1(hi_p + lane);
    float nd = h2f(__ldg(d_p + g)) * (0.5f / 255.f);
    u8 nu = __ldg(u_p + g);
    PDL_WAIT();
    for (int i = tid; i < D / 4; i += 128) ((float4*)s_x)[i] = ((const float4*)x)[i];
    __syncthreads();

    float d = nd, acc = 0.f;
    for (int gi = 0; gi < D / 64; gi++) {
        uint2 lo = nlo;
        unsigned hi = nhi;
        float sc = d * (float)nu;
        if (gi + 1 < D / 64) {
            int ngi = gi + 1;
            nlo = ld_cs_u2(lo_p + ngi * 32 + lane);
            nhi = ld_cs_u1(hi_p + ngi * 32 + lane);
            nu = __ldg(u_p + ngi * 8 + g);
            if ((ngi & 3) == 0) d = h2f(__ldg(d_p + (ngi >> 2) * 8 + g)) * (0.5f / 255.f);
        }
        unsigned ww[4];
        s6_unpack16(lo, hi, ww);
        const float4* xx = (const float4*)(s_x + gi * 64 + q * 16);
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float4 a = xx[j];
            unsigned u = ww[j];
            dot += q6f(u, 0) * a.x + q6f(u, 1) * a.y + q6f(u, 2) * a.z + q6f(u, 3) * a.w;
        }
        acc += dot * sc;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    PDL_LAUNCH();
    if (q == 0) {
        if (r < CONV_DIM) raw[r] = acc;
        else z[r - CONV_DIM] = acc;
    }
}

// n == 1 最速版 (2 タイル=16 行/ブロック, grid=768, 4-warp Split-K, 2x MLP + Pre-PDL 先読み + 任意 FWHT128 融合!)
// DO_FWHT=true で b.xin を直接読み 30 回の fwht 起動を完全撤廃!
template <bool DO_FWHT>
__device__ __forceinline__ void gdn_qkvz_s6_n1_v2_impl(const u8* w, const float* x,
                                                       float* __restrict__ raw, float* __restrict__ z) {
    __shared__ float s_x[DO_FWHT ? D : 1];
    __shared__ float red[3][16];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int t8 = blockIdx.x * 2, r0 = t8 * 8;
    const u8* b0 = w + (size_t)t8 * S6_TILE8;
    const u8* b1 = b0 + S6_TILE8;
    const uint2* lo0_p = (const uint2*)(b0 + S6_LO_OFF);
    const unsigned* hi0_p = (const unsigned*)(b0 + S6_HI_OFF);
    const u8* u0_p = b0 + S6_U_OFF;
    const half_t* d0_p = (const half_t*)(b0 + S6_D_OFF);
    const uint2* lo1_p = (const uint2*)(b1 + S6_LO_OFF);
    const unsigned* hi1_p = (const unsigned*)(b1 + S6_HI_OFF);
    const u8* u1_p = b1 + S6_U_OFF;
    const half_t* d1_p = (const half_t*)(b1 + S6_D_OFF);

    uint2 nlo0 = ld_cs_u2(lo0_p + wp * 32 + lane), nlo1 = ld_cs_u2(lo1_p + wp * 32 + lane);
    unsigned nhi0 = ld_cs_u1(hi0_p + wp * 32 + lane), nhi1 = ld_cs_u1(hi1_p + wp * 32 + lane);
    float nd0 = h2f(__ldg(d0_p + g)) * (0.5f / 255.f), nd1 = h2f(__ldg(d1_p + g)) * (0.5f / 255.f);
    u8 nu0 = __ldg(u0_p + wp * 8 + g), nu1 = __ldg(u1_p + wp * 8 + g);
    PDL_WAIT();
    if constexpr (DO_FWHT) {
        for (int i = tid; i < D / 4; i += 128) ((float4*)s_x)[i] = fwht128_warp(((const float4*)x)[i]);
        __syncthreads();
    }

    float acc0 = 0.f, acc1 = 0.f;
    for (int gi = wp; gi < D / 64; gi += 4) {
        uint2 lo0 = nlo0, lo1 = nlo1;
        unsigned hi0 = nhi0, hi1 = nhi1;
        float sc0 = nd0 * (float)nu0, sc1 = nd1 * (float)nu1;
        int ngi = gi + 4;
        if (ngi < D / 64) {
            int nsb = ngi >> 2;
            nlo0 = ld_cs_u2(lo0_p + ngi * 32 + lane);
            nlo1 = ld_cs_u2(lo1_p + ngi * 32 + lane);
            nhi0 = ld_cs_u1(hi0_p + ngi * 32 + lane);
            nhi1 = ld_cs_u1(hi1_p + ngi * 32 + lane);
            nd0 = h2f(__ldg(d0_p + nsb * 8 + g)) * (0.5f / 255.f);
            nd1 = h2f(__ldg(d1_p + nsb * 8 + g)) * (0.5f / 255.f);
            nu0 = __ldg(u0_p + ngi * 8 + g);
            nu1 = __ldg(u1_p + ngi * 8 + g);
        }
        unsigned w0[4], w1[4];
        s6_unpack16(lo0, hi0, w0);
        s6_unpack16(lo1, hi1, w1);
        const float4* xx = DO_FWHT ? (const float4*)(s_x + gi * 64 + q * 16) : (const float4*)(x + gi * 64 + q * 16);
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float4 a = xx[j];
            unsigned u0 = w0[j], u1 = w1[j];
            dot0 += q6f(u0, 0) * a.x + q6f(u0, 1) * a.y + q6f(u0, 2) * a.z + q6f(u0, 3) * a.w;
            dot1 += q6f(u1, 0) * a.x + q6f(u1, 1) * a.y + q6f(u1, 2) * a.z + q6f(u1, 3) * a.w;
        }
        acc0 += dot0 * sc0;
        acc1 += dot1 * sc1;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (wp > 0 && q == 0) {
        red[wp - 1][g] = acc0;
        red[wp - 1][8 + g] = acc1;
    }
    __syncthreads();
    PDL_LAUNCH();
    if (wp == 0 && q == 0) {
        float v0 = acc0 + red[0][g] + red[1][g] + red[2][g];
        float v1 = acc1 + red[0][8 + g] + red[1][8 + g] + red[2][8 + g];
        int ra = r0 + g, rb = r0 + 8 + g;
        if (ra < CONV_DIM) raw[ra] = v0; else z[ra - CONV_DIM] = v0;
        if (rb < CONV_DIM) raw[rb] = v1; else z[rb - CONV_DIM] = v1;
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) gdn_qkvz_s6_n1_v2(const u8* w, const float* x,
                                                                       float* __restrict__ raw, float* __restrict__ z) {
    gdn_qkvz_s6_n1_v2_impl<false>(w, x, raw, z);
}
extern "C" __global__ void __launch_bounds__(128, 8) gdn_qkvz_s6_n1_v2_fwht(const u8* w, const float* xin,
                                                                            float* __restrict__ raw, float* __restrict__ z) {
    gdn_qkvz_s6_n1_v2_impl<true>(w, xin, raw, z);
}

// grid = rows / 16 (= 768), block = 128 (4 warps, 1.5 KB smem, 256B/128B 完全コアレスド + Pre-PDL 先読み + FP16 入力対応!)
template <bool X_F16>
__device__ __forceinline__ void gdn_qkvz_s6_tc_impl(const u8* w, const void* x_raw,
                                                    float* __restrict__ raw, float* __restrict__ z, int T) {
    __shared__ float red[3][32][4];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int t8 = blockIdx.x * 2, r0 = t8 * 8;
    const u8* b0 = w + (size_t)t8 * S6_TILE8;
    const u8* b1 = b0 + S6_TILE8;
    const uint2* lo0_p = (const uint2*)(b0 + S6_LO_OFF);
    const unsigned* hi0_p = (const unsigned*)(b0 + S6_HI_OFF);
    const u8* u0_p = b0 + S6_U_OFF;
    const half_t* d0_p = (const half_t*)(b0 + S6_D_OFF);
    const uint2* lo1_p = (const uint2*)(b1 + S6_LO_OFF);
    const unsigned* hi1_p = (const unsigned*)(b1 + S6_HI_OFF);
    const u8* u1_p = b1 + S6_U_OFF;
    const half_t* d1_p = (const half_t*)(b1 + S6_D_OFF);
    bool tok = g < T;

    uint2 nlo0 = ld_cs_u2(lo0_p + wp * 32 + lane), nlo1 = ld_cs_u2(lo1_p + wp * 32 + lane);
    unsigned nhi0 = ld_cs_u1(hi0_p + wp * 32 + lane), nhi1 = ld_cs_u1(hi1_p + wp * 32 + lane);
    float ns0 = h2f(__ldg(d0_p + g)) * (float)__ldg(u0_p + wp * 8 + g) * (0.5f / 255.f);
    float ns1 = h2f(__ldg(d1_p + g)) * (float)__ldg(u1_p + wp * 8 + g) * (0.5f / 255.f);
    PDL_WAIT();
    float c[4] = {};
    for (int gi = wp; gi < D / 64; gi += 4) {
        uint2 lo0 = nlo0, lo1 = nlo1;
        unsigned hi0 = nhi0, hi1 = nhi1;
        float s0 = ns0, s1 = ns1;
        int ngi = gi + 4;
        if (ngi < D / 64) {
            int nsb = ngi >> 2;
            nlo0 = ld_cs_u2(lo0_p + ngi * 32 + lane);
            nlo1 = ld_cs_u2(lo1_p + ngi * 32 + lane);
            nhi0 = ld_cs_u1(hi0_p + ngi * 32 + lane);
            nhi1 = ld_cs_u1(hi1_p + ngi * 32 + lane);
            ns0 = h2f(__ldg(d0_p + nsb * 8 + g)) * (float)__ldg(u0_p + ngi * 8 + g) * (0.5f / 255.f);
            ns1 = h2f(__ldg(d1_p + nsb * 8 + g)) * (float)__ldg(u1_p + ngi * 8 + g) * (0.5f / 255.f);
        }
        unsigned w0[4], w1[4];
        s6_unpack16(lo0, hi0, w0);
        s6_unpack16(lo1, hi1, w1);
        float t[4] = {};
        if constexpr (X_F16) {
            const unsigned* xh = (const unsigned*)x_raw + (size_t)(tok ? g : 0) * (D >> 1) + ((gi * 64 + 16 * q) >> 1);
            uint4 b01 = tok ? *(const uint4*)xh : make_uint4(0u, 0u, 0u, 0u);
            uint4 b23 = tok ? *(const uint4*)(xh + 4) : make_uint4(0u, 0u, 0u, 0u);
            unsigned b_arr[8] = {b01.x, b01.y, b01.z, b01.w, b23.x, b23.y, b23.z, b23.w};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                unsigned A[4] = {cvt6x2(w0[s], 0), cvt6x2(w1[s], 0), cvt6x2(w0[s], 1), cvt6x2(w1[s], 1)};
                mma_f16(t, A, b_arr[2 * s], b_arr[2 * s + 1]);
            }
        } else {
            const float* xr = (const float*)x_raw + (size_t)(tok ? g : 0) * D + 16 * q;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                float4 v = tok ? *((const float4*)(xr + gi * 64) + s) : make_float4(0.f, 0.f, 0.f, 0.f);
                unsigned bx0 = h2pack(v.x, v.y), bx1 = h2pack(v.z, v.w);
                unsigned A[4] = {cvt6x2(w0[s], 0), cvt6x2(w1[s], 0), cvt6x2(w0[s], 1), cvt6x2(w1[s], 1)};
                mma_f16(t, A, bx0, bx1);
            }
        }
        c[0] += t[0] * s0; c[1] += t[1] * s0;
        c[2] += t[2] * s1; c[3] += t[3] * s1;
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    PDL_LAUNCH();
    if (wp) return;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int r = r0 + g + 8 * i;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            if (tt < T) {
                float v = c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j];
                if (r < CONV_DIM) raw[(size_t)tt * CONV_DIM + r] = v;
                else z[(size_t)tt * VAL_DIM + (r - CONV_DIM)] = v;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) gdn_qkvz_s6_tc(const u8* w, const float* x,
                                                                    float* __restrict__ raw, float* __restrict__ z, int T) {
    gdn_qkvz_s6_tc_impl<false>(w, x, raw, z, T);
}
extern "C" __global__ void __launch_bounds__(128, 8) gdn_qkvz_s6_tc_f16(const u8* w, const unsigned* x_h2,
                                                                        float* __restrict__ raw, float* __restrict__ z, int T) {
    gdn_qkvz_s6_tc_impl<true>(w, x_h2, raw, z, T);
}

// Prefill バッチ S6_K 8 行ワープ・コアレスドタイル (BM=64 x BN=128 x BK=64, FP16 x_h + 2段 cp.async + 0-way LDS.64 + d 4回キャッシュ + SMEM 転置 128B 出力!)
extern "C" __global__ void __launch_bounds__(256, 2) gdn_qkvz_s6_pf(const u8* w, const unsigned* x_h,
                                                                    float* __restrict__ raw, float* __restrict__ z, int T) {
    __shared__ __align__(16) unsigned s_xh[2][128][34]; // 34,816 B (epilogue では float s_out[128][68] として共用!)
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int wm = wp >> 1, wn = wp & 1;
    int t0 = blockIdx.x * 128, t8_blk = blockIdx.y * 8;
    int t8 = t8_blk + wm * 2, r0 = t8_blk * 8, t_warp = t0 + wn * 64;
    if (blockIdx.x == 0) {
        const u8* blk_w = w + (size_t)t8_blk * S6_TILE8;
        for (int i = tid * 128; i < 8 * S6_TILE8; i += 256 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(blk_w + i));
    }
    PDL();
    int ld_r = tid >> 4, ld_c = tid & 15;
    const u8* b0 = w + (size_t)t8 * S6_TILE8;
    const u8* b1 = b0 + S6_TILE8;

    auto issue_x = [&](int buf, int gi) {
        int kh = gi * 32;
#pragma unroll
        for (int r = 0; r < 8; r++) {
            int lb = r * 16 + ld_r;
            int tb = t0 + lb;
            const unsigned* src = tb < T ? (x_h + (size_t)tb * (D / 2) + kh + ld_c * 2) : x_h;
            cp_async_ca_8(&s_xh[buf][lb][ld_c * 2], src, tb < T ? 8 : 0);
        }
        cp_async_commit();
    };

    issue_x(0, 0);
    uint2 nlo0 = __ldg((const uint2*)(b0 + S6_LO_OFF) + lane);
    uint2 nlo1 = __ldg((const uint2*)(b1 + S6_LO_OFF) + lane);
    unsigned nhi0 = __ldg((const unsigned*)(b0 + S6_HI_OFF) + lane);
    unsigned nhi1 = __ldg((const unsigned*)(b1 + S6_HI_OFF) + lane);
    float d0 = h2f(__ldg((const half_t*)(b0 + S6_D_OFF) + g)) * (0.5f / 255.f);
    float d1 = h2f(__ldg((const half_t*)(b1 + S6_D_OFF) + g)) * (0.5f / 255.f);
    u8 nu0 = __ldg(b0 + S6_U_OFF + g);
    u8 nu1 = __ldg(b1 + S6_U_OFF + g);
    cp_async_wait<0>();
    __syncthreads();

    float c[8][4] = {};
    for (int gi = 0; gi < D / 64; gi++) {
        int buf = gi & 1;
        uint2 lo0 = nlo0, lo1 = nlo1;
        unsigned hi0 = nhi0, hi1 = nhi1;
        float s0 = d0 * (float)nu0, s1 = d1 * (float)nu1;
        if (gi + 1 < D / 64) {
            int ng = gi + 1;
            issue_x(buf ^ 1, ng);
            nlo0 = __ldg((const uint2*)(b0 + S6_LO_OFF) + ng * 32 + lane);
            nlo1 = __ldg((const uint2*)(b1 + S6_LO_OFF) + ng * 32 + lane);
            nhi0 = __ldg((const unsigned*)(b0 + S6_HI_OFF) + ng * 32 + lane);
            nhi1 = __ldg((const unsigned*)(b1 + S6_HI_OFF) + ng * 32 + lane);
            nu0 = __ldg(b0 + S6_U_OFF + ng * 8 + g);
            nu1 = __ldg(b1 + S6_U_OFF + ng * 8 + g);
            if ((ng & 3) == 0) {
                int sb = ng >> 2;
                d0 = h2f(__ldg((const half_t*)(b0 + S6_D_OFF) + sb * 8 + g)) * (0.5f / 255.f);
                d1 = h2f(__ldg((const half_t*)(b1 + S6_D_OFF) + sb * 8 + g)) * (0.5f / 255.f);
            }
        }
        if (t_warp < T) {
            unsigned w0[4], w1[4];
            s6_unpack16(lo0, hi0, w0);
            s6_unpack16(lo1, hi1, w1);
            float t[8][4] = {};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                unsigned A[4] = {cvt6x2(w0[s], 0), cvt6x2(w1[s], 0), cvt6x2(w0[s], 1), cvt6x2(w1[s], 1)};
                int scol = 8 * q + 2 * s;
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    if (t_warp + nt * 8 < T) {
                        int lb = wn * 64 + nt * 8 + g;
                        uint2 bx = *(const uint2*)(&s_xh[buf][lb][scol]);
                        mma_f16(t[nt], A, bx.x, bx.y);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                c[nt][0] += t[nt][0] * s0; c[nt][1] += t[nt][1] * s0;
                c[nt][2] += t[nt][2] * s1; c[nt][3] += t[nt][3] * s1;
            }
        }
        if (gi + 1 < D / 64) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: 0-way SMEM 転置で raw / z を 128B 完全コアレスド出力! (CONV_DIM=8192 は 64 の倍数なので CTA 単位で raw/z 一意)
    __syncthreads();
    float* s_out = (float*)s_xh;
    int n_blk = min(128, T - t0);
    if (t_warp < T) {
        int rl0 = wm * 16 + g;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            if (t_warp + nt * 8 >= T) break;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int rl = rl0 + 8 * i;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int tl = wn * 64 + nt * 8 + 2 * q + j;
                    if (tl < n_blk) s_out[tl * 68 + rl] = c[nt][2 * i + j];
                }
            }
        }
    }
    __syncthreads();
    int rl = tid & 63, tl0 = tid >> 6;
    if (r0 < CONV_DIM) {
        int r = r0 + rl;
        for (int tl = tl0; tl < n_blk; tl += 4) {
            raw[(size_t)(t0 + tl) * CONV_DIM + r] = s_out[tl * 68 + rl];
        }
    } else {
        int r = (r0 - CONV_DIM) + rl;
        for (int tl = tl0; tl < n_blk; tl += 4) {
            z[(size_t)(t0 + tl) * VAL_DIM + r] = s_out[tl * 68 + rl];
        }
    }
}

// ---- GDN a + b 結合 BF16 (1 warp/row, grid=64, block=32 -> バリア 0 回 & スピル 0 B + Pre-PDL 先読み!) ----
extern "C" __global__ void __launch_bounds__(32, 16) gdn_ab_bf16(const bf16* w, const float* x,
                                                                 float* __restrict__ ga, float* __restrict__ gb, int n) {
    int r = blockIdx.x, lane = threadIdx.x;
    const uint4* wr = (const uint4*)(w + (size_t)r * D);
    uint4 nv = ld_cs_u4(wr + lane);
    PDL_WAIT();
    if (n == 1) {
        float acc = 0.f;
        for (int i = lane; i < D / 8; i += 32) {
            uint4 v = nv;
            if (i + 32 < D / 8) nv = ld_cs_u4(wr + i + 32);
            const float4* xx = (const float4*)(x + i * 8);
            float4 a = xx[0], c = xx[1];
            acc += bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w
                 + bf(v.z & 0xffffu) * c.x + bf(v.z >> 16) * c.y + bf(v.w & 0xffffu) * c.z + bf(v.w >> 16) * c.w;
        }
        float v = warp_sum(acc);
        PDL_LAUNCH();
        if (lane == 0) {
            if (r < GVH) ga[r] = v;
            else gb[r - GVH] = v;
        }
        return;
    }
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0.f;
    for (int i = lane; i < D / 8; i += 32) {
        uint4 v = nv;
        if (i + 32 < D / 8) nv = ld_cs_u4(wr + i + 32);
        float w0 = bf(v.x & 0xffffu), w1 = bf(v.x >> 16), w2 = bf(v.y & 0xffffu), w3 = bf(v.y >> 16);
        float w4 = bf(v.z & 0xffffu), w5 = bf(v.z >> 16), w6 = bf(v.w & 0xffffu), w7 = bf(v.w >> 16);
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b < n) {
                const float4* xx = (const float4*)(x + (size_t)b * D + i * 8);
                float4 a = xx[0], c = xx[1];
                acc[b] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w + w4 * c.x + w5 * c.y + w6 * c.z + w7 * c.w;
            }
        }
    }
    PDL_LAUNCH();
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if (b < n) {
            float v = warp_sum(acc[b]);
            if (lane == 0) {
                if (r < GVH) ga[b * GVH + r] = v;
                else gb[b * GVH + (r - GVH)] = v;
            }
        }
    }
}

// Prefill バッチ GDN a + b 結合 BF16 (Tensor Core mma_bf16 + split2 で厳密 f32 精度, grid = (ceil(T/32), 4), block = 128)
extern "C" __global__ void __launch_bounds__(128, 4) gdn_ab_bf16_pf(const bf16* w, const float* x,
                                                                    float* __restrict__ ga, float* __restrict__ gb, int T) {
    __shared__ float red[3][32][16];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int t0 = blockIdx.x * 32, r0 = blockIdx.y * 16;
    if (blockIdx.x == 0) {
        int nl = 16 * D * 2 / 128;
        for (int i = tid; i < nl; i += 128) asm volatile("prefetch.global.L2 [%0];" :: "l"((const u8*)(w + (size_t)r0 * D) + i * 128));
    }
    PDL();
    float c[4][4] = {};
    for (int k = wp * 64; k < D; k += 256) {
#pragma unroll
        for (int hs = 0; hs < 2; hs++) {
            uint4 aw0 = __ldg((const uint4*)(w + (size_t)(r0 + g) * D + k + 16 * q + hs * 8));
            uint4 aw1 = __ldg((const uint4*)(w + (size_t)(r0 + g + 8) * D + k + 16 * q + hs * 8));
#pragma unroll
            for (int p = 0; p < 2; p++) {
                unsigned A[4] = {(&aw0.x)[2 * p], (&aw1.x)[2 * p], (&aw0.x)[2 * p + 1], (&aw1.x)[2 * p + 1]};
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    if (t0 + nt * 8 < T) {
                        int tb = t0 + nt * 8 + g;
                        float4 xv = tb < T ? *(const float4*)(x + (size_t)tb * D + k + 16 * q + hs * 8 + 4 * p) : make_float4(0.f, 0.f, 0.f, 0.f);
                        unsigned hi0, lo0, hi1, lo1;
                        split2_bf(xv.x, xv.y, hi0, lo0);
                        split2_bf(xv.z, xv.w, hi1, lo1);
                        mma_bf16(c[nt], A, hi0, hi1);
                        mma_bf16(c[nt], A, lo0, lo1);
                    }
                }
            }
        }
    }
    if (wp) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) red[wp - 1][lane][nt * 4 + i] = c[nt][i];
    }
    __syncthreads();
    if (wp == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            if (t0 + nt * 8 >= T) break;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int r = r0 + g + 8 * i;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int tt = t0 + nt * 8 + 2 * q + j;
                    if (tt < T) {
                        int idx = nt * 4 + 2 * i + j;
                        float v = c[nt][2 * i + j] + red[0][lane][idx] + red[1][lane][idx] + red[2][lane][idx];
                        if (r < GVH) ga[(size_t)tt * GVH + r] = v;
                        else gb[(size_t)tt * GVH + (r - GVH)] = v;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ float halfwarp_sum(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float qwarp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ---- GDN 256 スレッド・レジスタ常駐 float4 sr[16] (Pre-PDL S_head/hist/conv_w 先読み + z プリフェッチ!) ----
extern "C" __global__ void __launch_bounds__(256, 1) gdn_step_reg(const float* raw, const float* conv_w, float* __restrict__ hist,
                                                                  const float* a, const float* bb, const float* a_neg,
                                                                  const float* dt_bias, float4* __restrict__ S4, const float* z,
                                                                  const float* norm, float* __restrict__ out_fwht, int n, int commit_inplace,
                                                                  unsigned* __restrict__ done16) {
    __shared__ float sh_q[2][GDIM], sh_k[2][GDIM], sh_o[GDIM];
    __shared__ float sh_w_qk[16], sh_w_o[8];
    __shared__ bool is_last_hk;
    int hv = blockIdx.x, hk = hv >> 1, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int half = lane >> 4, jl = lane & 15, j = wp * 16 + jl;
    int k0 = half * 16, i0 = half * 64;
    float4* S_head = S4 + (size_t)hv * (GDIM * GDIM / 4);

    float4 sr[16];
#pragma unroll
    for (int k = 0; k < 16; k++) sr[k] = S_head[(k0 + k) * GDIM + j];

    int cq = hk * GDIM + j, ck = KEY_DIM + hk * GDIM + j, cv = 2 * KEY_DIM + hv * GDIM + j;
    float4 wq = {}, wk = {}, wv = {};
    float hq0 = 0.f, hq1 = 0.f, hq2 = 0.f, hk0 = 0.f, hk1 = 0.f, hk2 = 0.f, hv0 = 0.f, hv1 = 0.f, hv2 = 0.f;
    if (half == 0) {
        wq = *(const float4*)(conv_w + cq * 4);
        wk = *(const float4*)(conv_w + ck * 4);
        wv = *(const float4*)(conv_w + cv * 4);
        hq0 = hist[cq * 3]; hq1 = hist[cq * 3 + 1]; hq2 = hist[cq * 3 + 2];
        hk0 = hist[ck * 3]; hk1 = hist[ck * 3 + 1]; hk2 = hist[ck * 3 + 2];
        hv0 = hist[cv * 3]; hv1 = hist[cv * 3 + 1]; hv2 = hist[cv * 3 + 2];
    }
    float an = a_neg[hv], dtb = dt_bias[hv], nw = half == 0 ? norm[j] : 0.f;
    PDL_WAIT();
    PDL_LAUNCH();

    // トークン 0 の conv + q/k ノルムを先行計算
    float qj = 0.f, kj = 0.f, vj = 0.f;
    if (half == 0) {
        const float* rb = raw;
        float rq = rb[cq], rk = rb[ck], rv = rb[cv];
        qj = silu(wq.x * hq0 + wq.y * hq1 + wq.z * hq2 + wq.w * rq);
        kj = silu(wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * rk);
        vj = silu(wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * rv);
        hq0 = hq1; hq1 = hq2; hq2 = rq;
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        hv0 = hv1; hv1 = hv2; hv2 = rv;
    }
    {
        float sq = halfwarp_sum(qj * qj), sk = halfwarp_sum(kj * kj);
        if (lane == 0) { sh_w_qk[wp] = sq; sh_w_qk[8 + wp] = sk; }
    }
    __syncthreads();
    if (half == 0) {
        float qn = rsqrtf(sh_w_qk[0] + sh_w_qk[1] + sh_w_qk[2] + sh_w_qk[3] + sh_w_qk[4] + sh_w_qk[5] + sh_w_qk[6] + sh_w_qk[7] + 1e-6f) * 0.08838834764831845f;
        float kn = rsqrtf(sh_w_qk[8] + sh_w_qk[9] + sh_w_qk[10] + sh_w_qk[11] + sh_w_qk[12] + sh_w_qk[13] + sh_w_qk[14] + sh_w_qk[15] + 1e-6f);
        sh_q[0][j] = qj * qn;
        sh_k[0][j] = kj * kn;
    }
    __syncthreads();

    for (int b = 0; b < n; b++) {
        int cur = b & 1, nxt = cur ^ 1;
        float ax = a[b * GVH + hv] + dtb;
        float decay = __expf(an * (ax > 20.f ? ax : log1pf(__expf(ax))));
        float beta = sigm(bb[b * GVH + hv]);
        float zj = half == 0 ? z[(size_t)b * VAL_DIM + hv * GDIM + j] : 0.f;

        float mem_p = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float4 kk = *(const float4*)(sh_k[cur] + i0 + k * 4);
            mem_p += sr[k].x * kk.x + sr[k].y * kk.y + sr[k].z * kk.z + sr[k].w * kk.w;
        }
        float mem = mem_p + __shfl_xor_sync(0xffffffffu, mem_p, 16);
        float delta = (vj - mem * decay) * beta;
        delta = __shfl_sync(0xffffffffu, delta, jl);

        float o_p = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float4 kk = *(const float4*)(sh_k[cur] + i0 + k * 4);
            float4 qq = *(const float4*)(sh_q[cur] + i0 + k * 4);
            float4 v = make_float4(fmaf(sr[k].x, decay, kk.x * delta), fmaf(sr[k].y, decay, kk.y * delta),
                                   fmaf(sr[k].z, decay, kk.z * delta), fmaf(sr[k].w, decay, kk.w * delta));
            sr[k] = v;
            o_p += v.x * qq.x + v.y * qq.y + v.z * qq.z + v.w * qq.w;
        }
        float o = o_p + __shfl_xor_sync(0xffffffffu, o_p, 16);
        {
            float so = halfwarp_sum(o * o);
            if (lane == 0) sh_w_o[wp] = so;
        }
        // 次トークン (b+1) の conv を Barrier A の前に重ねて実行 -> バリアを融合!
        if (b + 1 < n) {
            if (half == 0) {
                const float* rb = raw + (size_t)(b + 1) * CONV_DIM;
                float rq = rb[cq], rk = rb[ck], rv = rb[cv];
                qj = silu(wq.x * hq0 + wq.y * hq1 + wq.z * hq2 + wq.w * rq);
                kj = silu(wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * rk);
                vj = silu(wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * rv);
                hq0 = hq1; hq1 = hq2; hq2 = rq;
                hk0 = hk1; hk1 = hk2; hk2 = rk;
                hv0 = hv1; hv1 = hv2; hv2 = rv;
            }
            float sq = halfwarp_sum(qj * qj), sk = halfwarp_sum(kj * kj);
            if (lane == 0) { sh_w_qk[wp] = sq; sh_w_qk[8 + wp] = sk; }
        }
        __syncthreads();
        if (half == 0) {
            float r = rsqrtf((sh_w_o[0] + sh_w_o[1] + sh_w_o[2] + sh_w_o[3] + sh_w_o[4] + sh_w_o[5] + sh_w_o[6] + sh_w_o[7]) * (1.f / (float)GDIM) + EPS);
            sh_o[j] = o * r * nw * sigm(zj);
            if (b + 1 < n) {
                float qn = rsqrtf(sh_w_qk[0] + sh_w_qk[1] + sh_w_qk[2] + sh_w_qk[3] + sh_w_qk[4] + sh_w_qk[5] + sh_w_qk[6] + sh_w_qk[7] + 1e-6f) * 0.08838834764831845f;
                float kn = rsqrtf(sh_w_qk[8] + sh_w_qk[9] + sh_w_qk[10] + sh_w_qk[11] + sh_w_qk[12] + sh_w_qk[13] + sh_w_qk[14] + sh_w_qk[15] + 1e-6f);
                sh_q[nxt][j] = qj * qn;
                sh_k[nxt][j] = kj * kn;
            }
        }
        __syncthreads();
        if (tid < 32) {
            *(float4*)(out_fwht + (size_t)b * VAL_DIM + hv * GDIM + tid * 4) = fwht128_warp(*(const float4*)(sh_o + tid * 4));
        }
    }

    if (commit_inplace) {
#pragma unroll
        for (int k = 0; k < 16; k++) S_head[(k0 + k) * GDIM + j] = sr[k];
        if (half == 0) {
            hist[cv * 3] = hv0; hist[cv * 3 + 1] = hv1; hist[cv * 3 + 2] = hv2;
        }
        // 両 hv (2*hk, 2*hk+1) が hist[cq]/hist[ck] を読み終えた最後の 1 ブロックだけが書き戻す (完全レースフリー!)
        __syncthreads();
        if (tid == 0) is_last_hk = (atomicAdd(done16 + hk, 1u) == 1u);
        __syncthreads();
        if (is_last_hk) {
            if (tid == 0) done16[hk] = 0u;
            if (half == 0) {
                hist[cq * 3] = hq0; hist[cq * 3 + 1] = hq1; hist[cq * 3 + 2] = hq2;
                hist[ck * 3] = hk0; hist[ck * 3 + 1] = hk1; hist[ck * 3 + 2] = hk2;
            }
        }
    }
}

// ---- GDN 512 スレッド 4-way K-Split (float4 sr[8] = 16 warps/SM + Pre-PDL S_head 先読み + 任意 FP16 FWHT 出力!) ----
template <bool OUT_F16>
__device__ __forceinline__ void gdn_step_reg_k4_impl(const float* raw, const float* conv_w, float* __restrict__ hist,
                                                     const float* a, const float* bb, const float* a_neg,
                                                     const float* dt_bias, float4* __restrict__ S4, const float* z,
                                                     const float* norm, void* __restrict__ out_fwht, int n, int commit_inplace,
                                                     unsigned* __restrict__ done16) {
    __shared__ float sh_q[2][GDIM], sh_k[2][GDIM], sh_o[GDIM];
    __shared__ float sh_w_qk[32], sh_w_o[16];
    __shared__ bool is_last_hk;
    int hv = blockIdx.x, hk = hv >> 1, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int kq = lane >> 3, jl = lane & 7, j = wp * 8 + jl;
    int k0 = kq * 8, i0 = kq * 32;
    float4* S_head = S4 + (size_t)hv * (GDIM * GDIM / 4);

    float4 sr[8];
#pragma unroll
    for (int k = 0; k < 8; k++) sr[k] = S_head[(k0 + k) * GDIM + j];

    int cq = hk * GDIM + j, ck = KEY_DIM + hk * GDIM + j, cv = 2 * KEY_DIM + hv * GDIM + j;
    float hq0 = 0.f, hq1 = 0.f, hq2 = 0.f, hk0 = 0.f, hk1 = 0.f, hk2 = 0.f, hv0 = 0.f, hv1 = 0.f, hv2 = 0.f;
    if (kq == 0) {
        hq0 = hist[cq * 3]; hq1 = hist[cq * 3 + 1]; hq2 = hist[cq * 3 + 2];
        hk0 = hist[ck * 3]; hk1 = hist[ck * 3 + 1]; hk2 = hist[ck * 3 + 2];
        hv0 = hist[cv * 3]; hv1 = hist[cv * 3 + 1]; hv2 = hist[cv * 3 + 2];
    }
    float an = a_neg[hv], dtb = dt_bias[hv], nw = kq == 0 ? norm[j] : 0.f;
    PDL_WAIT();
    PDL_LAUNCH();

    float qj = 0.f, kj = 0.f, vj = 0.f;
    if (kq == 0) {
        float4 wq = __ldg((const float4*)(conv_w + cq * 4));
        float4 wk = __ldg((const float4*)(conv_w + ck * 4));
        float4 wv = __ldg((const float4*)(conv_w + cv * 4));
        const float* rb = raw;
        float rq = rb[cq], rk = rb[ck], rv = rb[cv];
        qj = silu(wq.x * hq0 + wq.y * hq1 + wq.z * hq2 + wq.w * rq);
        kj = silu(wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * rk);
        vj = silu(wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * rv);
        hq0 = hq1; hq1 = hq2; hq2 = rq;
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        hv0 = hv1; hv1 = hv2; hv2 = rv;
    }
    {
        float sq = qwarp_sum(qj * qj), sk = qwarp_sum(kj * kj);
        if (lane == 0) { sh_w_qk[wp] = sq; sh_w_qk[16 + wp] = sk; }
    }
    __syncthreads();
    if (kq == 0) {
        float qtot = 0.f, ktot = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) { qtot += sh_w_qk[i]; ktot += sh_w_qk[16 + i]; }
        float qn = rsqrtf(qtot + 1e-6f) * 0.08838834764831845f;
        float kn = rsqrtf(ktot + 1e-6f);
        sh_q[0][j] = qj * qn;
        sh_k[0][j] = kj * kn;
    }
    __syncthreads();

    for (int b = 0; b < n; b++) {
        int cur = b & 1, nxt = cur ^ 1;
        float ax = a[b * GVH + hv] + dtb;
        float decay = __expf(an * (ax > 20.f ? ax : log1pf(__expf(ax))));
        float beta = sigm(bb[b * GVH + hv]);
        float zj = kq == 0 ? z[(size_t)b * VAL_DIM + hv * GDIM + j] : 0.f;

        float mem_p = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float4 kk = *(const float4*)(sh_k[cur] + i0 + k * 4);
            mem_p += sr[k].x * kk.x + sr[k].y * kk.y + sr[k].z * kk.z + sr[k].w * kk.w;
        }
        mem_p += __shfl_xor_sync(0xffffffffu, mem_p, 8);
        mem_p += __shfl_xor_sync(0xffffffffu, mem_p, 16);
        float delta = (vj - mem_p * decay) * beta;
        delta = __shfl_sync(0xffffffffu, delta, jl);

        float o_p = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float4 kk = *(const float4*)(sh_k[cur] + i0 + k * 4);
            float4 qq = *(const float4*)(sh_q[cur] + i0 + k * 4);
            float4 v = make_float4(fmaf(sr[k].x, decay, kk.x * delta), fmaf(sr[k].y, decay, kk.y * delta),
                                   fmaf(sr[k].z, decay, kk.z * delta), fmaf(sr[k].w, decay, kk.w * delta));
            sr[k] = v;
            o_p += v.x * qq.x + v.y * qq.y + v.z * qq.z + v.w * qq.w;
        }
        o_p += __shfl_xor_sync(0xffffffffu, o_p, 8);
        float o = o_p + __shfl_xor_sync(0xffffffffu, o_p, 16);
        {
            float so = qwarp_sum(o * o);
            if (lane == 0) sh_w_o[wp] = so;
        }
        if (b + 1 < n) {
            if (kq == 0) {
                float4 wq = __ldg((const float4*)(conv_w + cq * 4));
                float4 wk = __ldg((const float4*)(conv_w + ck * 4));
                float4 wv = __ldg((const float4*)(conv_w + cv * 4));
                const float* rb = raw + (size_t)(b + 1) * CONV_DIM;
                float rq = rb[cq], rk = rb[ck], rv = rb[cv];
                qj = silu(wq.x * hq0 + wq.y * hq1 + wq.z * hq2 + wq.w * rq);
                kj = silu(wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * rk);
                vj = silu(wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * rv);
                hq0 = hq1; hq1 = hq2; hq2 = rq;
                hk0 = hk1; hk1 = hk2; hk2 = rk;
                hv0 = hv1; hv1 = hv2; hv2 = rv;
            }
            float sq = qwarp_sum(qj * qj), sk = qwarp_sum(kj * kj);
            if (lane == 0) { sh_w_qk[wp] = sq; sh_w_qk[16 + wp] = sk; }
        }
        __syncthreads();
        if (kq == 0) {
            float otot = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) otot += sh_w_o[i];
            float r = rsqrtf(otot * (1.f / (float)GDIM) + EPS);
            sh_o[j] = o * r * nw * sigm(zj);
            if (b + 1 < n) {
                float qtot = 0.f, ktot = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) { qtot += sh_w_qk[i]; ktot += sh_w_qk[16 + i]; }
                float qn = rsqrtf(qtot + 1e-6f) * 0.08838834764831845f;
                float kn = rsqrtf(ktot + 1e-6f);
                sh_q[nxt][j] = qj * qn;
                sh_k[nxt][j] = kj * kn;
            }
        }
        __syncthreads();
        if (tid < 32) {
            float4 fv = fwht128_warp(*(const float4*)(sh_o + tid * 4));
            if constexpr (OUT_F16) {
                *(uint2*)((unsigned*)out_fwht + (size_t)b * (VAL_DIM >> 1) + (hv * GDIM >> 1) + tid * 2) =
                    make_uint2(h2pack(fv.x, fv.y), h2pack(fv.z, fv.w));
            } else {
                *(float4*)((float*)out_fwht + (size_t)b * VAL_DIM + hv * GDIM + tid * 4) = fv;
            }
        }
    }

    if (commit_inplace) {
#pragma unroll
        for (int k = 0; k < 8; k++) S_head[(k0 + k) * GDIM + j] = sr[k];
        if (kq == 0) {
            hist[cv * 3] = hv0; hist[cv * 3 + 1] = hv1; hist[cv * 3 + 2] = hv2;
        }
        __syncthreads();
        if (tid == 0) is_last_hk = (atomicAdd(done16 + hk, 1u) == 1u);
        __syncthreads();
        if (is_last_hk) {
            if (tid == 0) done16[hk] = 0u;
            if (kq == 0) {
                hist[cq * 3] = hq0; hist[cq * 3 + 1] = hq1; hist[cq * 3 + 2] = hq2;
                hist[ck * 3] = hk0; hist[ck * 3 + 1] = hk1; hist[ck * 3 + 2] = hk2;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) gdn_step_reg_k4(const float* raw, const float* conv_w, float* __restrict__ hist,
                                                                     const float* a, const float* bb, const float* a_neg,
                                                                     const float* dt_bias, float4* __restrict__ S4, const float* z,
                                                                     const float* norm, float* __restrict__ out_fwht, int n, int commit_inplace,
                                                                     unsigned* __restrict__ done16) {
    gdn_step_reg_k4_impl<false>(raw, conv_w, hist, a, bb, a_neg, dt_bias, S4, z, norm, out_fwht, n, commit_inplace, done16);
}
extern "C" __global__ void __launch_bounds__(512, 1) gdn_step_reg_k4_f16(const float* raw, const float* conv_w, float* __restrict__ hist,
                                                                         const float* a, const float* bb, const float* a_neg,
                                                                         const float* dt_bias, float4* __restrict__ S4, const float* z,
                                                                         const float* norm, unsigned* __restrict__ out_fwht_h2, int n, int commit_inplace,
                                                                         unsigned* __restrict__ done16) {
    gdn_step_reg_k4_impl<true>(raw, conv_w, hist, a, bb, a_neg, dt_bias, S4, z, norm, out_fwht_h2, n, commit_inplace, done16);
}

// GDN Commit 共通実装 (V-Split=4 + Pre-PDL S_head/hist/conv_w 先読み)
__device__ __forceinline__ void gdn_commit_reg_impl(const float* raw, const float* conv_w, float* __restrict__ hist,
                                                    const float* a, const float* bb, const float* a_neg,
                                                    const float* dt_bias, float4* __restrict__ S4, const int* keep_ptr,
                                                    unsigned* __restrict__ done16) {
    __shared__ float sh_k[NB][GDIM];
    __shared__ float sh_v[NB][32];
    __shared__ float sh_w[NB][4];
    __shared__ float sh_decay[NB], sh_beta[NB];
    __shared__ bool is_last_hk;
    int hv = blockIdx.x, vb = blockIdx.y, hk = hv >> 1;
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    float4* S_head = S4 + (size_t)hv * (GDIM * GDIM / 4);
    int kq = lane >> 3, jl = lane & 7;
    int j_local = wp * 8 + jl, j_col = vb * 32 + j_local;
    int k0 = kq * 8, i0 = kq * 32;

    float4 sr[8];
#pragma unroll
    for (int k = 0; k < 8; k++) sr[k] = S_head[(k0 + k) * GDIM + j_col];

    int ck = KEY_DIM + hk * GDIM + tid;
    float4 wk = *(const float4*)(conv_w + ck * 4);
    float hk0 = hist[ck * 3], hk1 = hist[ck * 3 + 1], hk2 = hist[ck * 3 + 2];

    int cv = 2 * KEY_DIM + hv * GDIM + vb * 32 + tid;
    float4 wv = {};
    float hv0 = 0.f, hv1 = 0.f, hv2 = 0.f;
    if (tid < 32) {
        wv = *(const float4*)(conv_w + cv * 4);
        hv0 = hist[cv * 3]; hv1 = hist[cv * 3 + 1]; hv2 = hist[cv * 3 + 2];
    }
    float an = a_neg[hv], dtb = dt_bias[hv];
    PDL_WAIT();
    PDL_LAUNCH();
    int keep = *keep_ptr;

    for (int b = 0; b < keep; b++) {
        const float* rb = raw + (size_t)b * CONV_DIM;
        float rk = rb[ck];
        float kj = silu(wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * rk);
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        sh_k[b][tid] = kj;
        float sk = warp_sum(kj * kj);
        if (lane == 0) sh_w[b][wp] = sk;
        if (tid < 32) {
            float rv = rb[cv];
            sh_v[b][tid] = silu(wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * rv);
            hv0 = hv1; hv1 = hv2; hv2 = rv;
        }
    }
    if (tid < keep) {
        float ax = a[tid * GVH + hv] + dtb;
        sh_decay[tid] = __expf(an * (ax > 20.f ? ax : log1pf(__expf(ax))));
        sh_beta[tid] = sigm(bb[tid * GVH + hv]);
    }
    __syncthreads();
    // 全 8 ブロック (2 hv x 4 vb) が hist[ck] を読み終えた最後の 1 ブロックだけが hist[ck]/hist[cq] を更新 (完全レースフリー!)
    if (tid == 0) is_last_hk = (atomicAdd(done16 + hk, 1u) == 7u);
    for (int b = 0; b < keep; b++) {
        sh_k[b][tid] *= rsqrtf(sh_w[b][0] + sh_w[b][1] + sh_w[b][2] + sh_w[b][3] + 1e-6f);
    }
    __syncthreads();

    // S 状態更新ループ: バリア 0 回 + 2 回の warp shuffle のみ!
    for (int b = 0; b < keep; b++) {
        float decay = sh_decay[b], beta = sh_beta[b];
        const float* kb = sh_k[b] + i0;
        float mem_p = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float4 kk = *(const float4*)(kb + k * 4);
            mem_p += sr[k].x * kk.x + sr[k].y * kk.y + sr[k].z * kk.z + sr[k].w * kk.w;
        }
        mem_p += __shfl_xor_sync(0xffffffffu, mem_p, 8);
        mem_p += __shfl_xor_sync(0xffffffffu, mem_p, 16);
        float delta = (sh_v[b][j_local] - mem_p * decay) * beta;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float4 kk = *(const float4*)(kb + k * 4);
            sr[k] = make_float4(fmaf(sr[k].x, decay, kk.x * delta), fmaf(sr[k].y, decay, kk.y * delta),
                                fmaf(sr[k].z, decay, kk.z * delta), fmaf(sr[k].w, decay, kk.w * delta));
        }
    }
#pragma unroll
    for (int k = 0; k < 8; k++) S_head[(k0 + k) * GDIM + j_col] = sr[k];
    if (tid < 32) {
        hist[cv * 3] = hv0; hist[cv * 3 + 1] = hv1; hist[cv * 3 + 2] = hv2;
    }
    if (is_last_hk) {
        if (tid == 0) done16[hk] = 0u;
        int cq = hk * GDIM + tid;
        float hq0 = hist[cq * 3], hq1 = hist[cq * 3 + 1], hq2 = hist[cq * 3 + 2];
        for (int b = 0; b < keep; b++) {
            hq0 = hq1; hq1 = hq2; hq2 = raw[(size_t)b * CONV_DIM + cq];
        }
        hist[cq * 3] = hq0; hist[cq * 3 + 1] = hq1; hist[cq * 3 + 2] = hq2;
        hist[ck * 3] = hk0; hist[ck * 3 + 1] = hk1; hist[ck * 3 + 2] = hk2;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) gdn_commit_reg(const float* raw, const float* conv_w, float* __restrict__ hist,
                                                                    const float* a, const float* bb, const float* a_neg,
                                                                    const float* dt_bias, float4* __restrict__ S4, const int* keep_ptr,
                                                                    unsigned* __restrict__ done16) {
    gdn_commit_reg_impl(raw, conv_w, hist, a, bb, a_neg, dt_bias, S4, keep_ptr, done16);
}

// 全 30 GDN 層を 1 カーネルでバッチ Commit! (grid=(32, 4, n_gdn), block=128)
extern "C" __global__ void __launch_bounds__(128, 4) gdn_commit_batch(const GdnCommitDesc* descs, const int* keep_ptr) {
    GdnCommitDesc d = descs[blockIdx.z];
    gdn_commit_reg_impl((const float*)d.raw, (const float*)d.conv_w, (float*)d.hist,
                        (const float*)d.a, (const float*)d.bb, (const float*)d.a_neg,
                        (const float*)d.dt_bias, (float4*)d.S4, keep_ptr, (unsigned*)d.done16);
}

// ---- Chunkwise Parallel Gated DeltaNet Prefill (C = 64, WY 表現 + Tensor Core mma_f16) ----
// Kernel 1: 全 (hv=0..31, chunk=0..nchunks-1) を完全並列で Conv1d + L2-norm + A/L + 2x2階層ブロック逆行列 (I+L)^-1 + WY (W, U) 計算!
// XOR スウィズル 0-way bank conflict + k-outer/ni-inner で SMEM 読込 & h2pack を 4x〜8x 削減!
// grid = (32, ceil(T/64)), block = 256, dynamic smem = 49664 B (48.5 KB -> 2 blocks/SM!)
__device__ __forceinline__ int swiz128(int r, int col) { return col ^ ((r & 7) << 3); }
__device__ __forceinline__ int swiz64_f(int r, int col) { return col ^ ((r & 3) << 3); }

extern "C" __global__ void __launch_bounds__(256, 2) gdn_pf_wy(
    const float* raw, const float* conv_w, const float* hist,
    const float* a, const float* bb, const float* a_neg, const float* dt_bias,
    half_t* __restrict__ buf_q, half_t* __restrict__ buf_k, half_t* __restrict__ buf_w, half_t* __restrict__ buf_u,
    half_t* __restrict__ buf_a, float* __restrict__ buf_g, int T) {
    extern __shared__ u8 smem_wy[];
    half_t* s_k = (half_t*)smem_wy;                   // 64 * 128 * 2 = 16384 B (swiz128 0-way!)
    float* s_L  = (float*)(smem_wy + 16384);          // 64 * 64 * 4  = 16384 B (Phase 1-2 では s_q として共用, Phase 5 では上三角を scratch 共用!)
    half_t* s_q = (half_t*)(smem_wy + 16384);         // 16384 B (swiz128 0-way!)
    float* s_M  = (float*)(smem_wy + 32768);          // 64 * 64 * 4  = 16384 B (swiz64_f 0-way!)
    float* s_G  = (float*)(smem_wy + 49152);          // 64 * 4       =   256 B
    float* s_bt = (float*)(smem_wy + 49408);          // 64 * 4       =   256 B
    PDL();

    int hv = blockIdx.x, hk = hv >> 1, c = blockIdx.y;
    int t0 = c * 64, len = min(64, T - t0);
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int wm = wp >> 1, wn = wp & 1, g = lane >> 2, q = lane & 3;
    float an = a_neg[hv], dtb = dt_bias[hv];

    // 1. G[0..63] (チャンク内累積 log-decay) と beta[0..63] を並列計算
    if (wp < 2) {
        int r = tid; // 0..63
        float gt = 0.f, bt = 0.f;
        if (r < len) {
            float ax = a[(size_t)(t0 + r) * GVH + hv] + dtb;
            gt = an * (ax > 20.f ? ax : log1pf(__expf(ax)));
            bt = sigm(bb[(size_t)(t0 + r) * GVH + hv]);
        }
        s_bt[r] = bt;
        float p = gt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, p, o);
            if (lane >= o) p += up;
        }
        s_G[r] = p;
    }
    __syncthreads();
    if (tid >= 32 && tid < 64) s_G[tid] += s_G[31];
    __syncthreads();
    if (tid < len) buf_g[(size_t)(t0 + tid) * GVH + hv] = s_G[tid];

    // 2. Conv1d (width 4) + SiLU + L2-norm (swiz128 で 0-way bank conflict 格納!)
    auto get_raw = [&](int pos, int ch) -> float {
        return pos < 0 ? hist[ch * 3 + (pos + 3)] : raw[(size_t)pos * CONV_DIM + ch];
    };
    int d0 = lane * 4;
    int cq0 = hk * GDIM + d0, ck0 = KEY_DIM + hk * GDIM + d0, cv0 = 2 * KEY_DIM + hv * GDIM + d0;
    float4 wq[4], wk[4], wv[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        wq[i] = *(const float4*)(conv_w + (cq0 + i) * 4);
        wk[i] = *(const float4*)(conv_w + (ck0 + i) * 4);
        wv[i] = *(const float4*)(conv_w + (cv0 + i) * 4);
    }
    for (int r = wp; r < 64; r += 8) {
        int sd0 = swiz128(r, d0);
        if (r < len) {
            int pos = t0 + r;
            float qv[4], kv[4], vv[4];
            float sq = 0.f, sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float rq = wq[i].x * get_raw(pos - 3, cq0 + i) + wq[i].y * get_raw(pos - 2, cq0 + i)
                         + wq[i].z * get_raw(pos - 1, cq0 + i) + wq[i].w * get_raw(pos, cq0 + i);
                float rk = wk[i].x * get_raw(pos - 3, ck0 + i) + wk[i].y * get_raw(pos - 2, ck0 + i)
                         + wk[i].z * get_raw(pos - 1, ck0 + i) + wk[i].w * get_raw(pos, ck0 + i);
                float rv = wv[i].x * get_raw(pos - 3, cv0 + i) + wv[i].y * get_raw(pos - 2, cv0 + i)
                         + wv[i].z * get_raw(pos - 1, cv0 + i) + wv[i].w * get_raw(pos, cv0 + i);
                qv[i] = silu(rq); kv[i] = silu(rk); vv[i] = silu(rv);
                sq += qv[i] * qv[i]; sk += kv[i] * kv[i];
            }
            float qn = rsqrtf(warp_sum(sq) + 1e-6f) * 0.08838834764831845f;
            float kn = rsqrtf(warp_sum(sk) + 1e-6f);
            unsigned qh0 = h2pack(qv[0] * qn, qv[1] * qn), qh1 = h2pack(qv[2] * qn, qv[3] * qn);
            unsigned kh0 = h2pack(kv[0] * kn, kv[1] * kn), kh1 = h2pack(kv[2] * kn, kv[3] * kn);
            unsigned vh0 = h2pack(vv[0], vv[1]), vh1 = h2pack(vv[2], vv[3]);
            *(uint2*)(s_q + r * GDIM + sd0) = make_uint2(qh0, qh1);
            *(uint2*)(s_k + r * GDIM + sd0) = make_uint2(kh0, kh1);
            if ((hv & 1) == 0) {
                *(uint2*)(buf_q + ((size_t)pos * GKH + hk) * GDIM + d0) = make_uint2(qh0, qh1);
                *(uint2*)(buf_k + ((size_t)pos * GKH + hk) * GDIM + d0) = make_uint2(kh0, kh1);
            }
            *(uint2*)(buf_u + ((size_t)pos * GVH + hv) * GDIM + d0) = make_uint2(vh0, vh1);
        } else {
            *(uint2*)(s_q + r * GDIM + sd0) = make_uint2(0u, 0u);
            *(uint2*)(s_k + r * GDIM + sd0) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 3. A[t, r] = exp(G[t] - G[r]) * (q_t . k_r) (r <= t, k-outer / ni-inner で s_q 読込 4x 削減 + swiz128 0-way!)
    {
        int m0 = wm * 16, n0 = wn * 32;
        half_t* a_dst = buf_a + ((size_t)c * GVH + hv) * (64 * 64);
        float acc[4][4] = {};
        for (int k = 0; k < GDIM; k += 16) {
            int k0 = k + 2 * q, k1 = k + 8 + 2 * q;
            int sg0 = swiz128(g, k0), sg1 = swiz128(g, k1);
            unsigned A[4] = {
                *(const unsigned*)(s_q + (m0 + g) * GDIM + sg0),
                *(const unsigned*)(s_q + (m0 + g + 8) * GDIM + sg0),
                *(const unsigned*)(s_q + (m0 + g) * GDIM + sg1),
                *(const unsigned*)(s_q + (m0 + g + 8) * GDIM + sg1),
            };
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int kr = n0 + ni * 8 + g;
                unsigned b0 = *(const unsigned*)(s_k + kr * GDIM + sg0);
                unsigned b1 = *(const unsigned*)(s_k + kr * GDIM + sg1);
                mma_f16(acc[ni], A, b0, b1);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int r = m0 + g + 8 * i;
            float gr = s_G[r];
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int nc = n0 + ni * 8;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int col = nc + 2 * q + j;
                    float val = (r < len && col <= r) ? acc[ni][2 * i + j] * __expf(gr - s_G[col]) : 0.f;
                    a_dst[r * 64 + col] = f2h(val);
                }
            }
        }
    }
    __syncthreads();

    // 4. L[t, r] = beta[t] * exp(G[t] - G[r]) * (k_t . k_r) (r < t 狭義下三角, k-outer / ni-inner で s_k A 読込 4x 削減!)
    {
        int m0 = wm * 16, n0 = wn * 32;
        float acc[4][4] = {};
        for (int k = 0; k < GDIM; k += 16) {
            int k0 = k + 2 * q, k1 = k + 8 + 2 * q;
            int sg0 = swiz128(g, k0), sg1 = swiz128(g, k1);
            unsigned A[4] = {
                *(const unsigned*)(s_k + (m0 + g) * GDIM + sg0),
                *(const unsigned*)(s_k + (m0 + g + 8) * GDIM + sg0),
                *(const unsigned*)(s_k + (m0 + g) * GDIM + sg1),
                *(const unsigned*)(s_k + (m0 + g + 8) * GDIM + sg1),
            };
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int kr = n0 + ni * 8 + g;
                unsigned b0 = *(const unsigned*)(s_k + kr * GDIM + sg0);
                unsigned b1 = *(const unsigned*)(s_k + kr * GDIM + sg1);
                mma_f16(acc[ni], A, b0, b1);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int r = m0 + g + 8 * i;
            float br = s_bt[r], gr = s_G[r];
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int nc = n0 + ni * 8;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int col = nc + 2 * q + j;
                    s_L[r * 64 + col] = (r < len && col < r) ? br * __expf(gr - s_G[col]) * acc[ni][2 * i + j] : 0.f;
                }
            }
        }
    }
    __syncthreads();

    // 5. M = (I + L)^{-1}: 厳密 FP32 2x2 階層ブロック逆行列 (4x 16x16 -> 2x 32x32 -> 64x64, 全 256T 稼働で最長依存鎖 2016 -> 286 FMA!)
    // 5a. 上三角ゼロ化 + 4 個の 16x16 対角ブロックを完全並列前進代入 (最大ループ長 15!)
    for (int i = tid; i < 64 * 64; i += 256) {
        int r = i >> 6, col = i & 63;
        if (col > r) s_M[r * 64 + swiz64_f(r, col)] = 0.f;
    }
    if (tid < 64) {
        int b = tid >> 4, lc = tid & 15, col = b * 16 + lc, r_end = b * 16 + 16;
        s_M[col * 64 + swiz64_f(col, col)] = 1.f;
        for (int r = col + 1; r < r_end; r++) {
            float s = 0.f;
            if (r < len) {
                const float* Lr = s_L + r * 64;
                for (int m = col; m < r; m++) s -= Lr[m] * s_M[m * 64 + swiz64_f(m, col)];
            }
            s_M[r * 64 + swiz64_f(r, col)] = s;
        }
    }
    __syncthreads();

    // 5b. 2 個の 32x32 逆行列へ結合: M21 = -M22 * (L21 * M11) (全 256T x 2 要素, s_L 上右 [0..31][32..63] を scratch 共用!)
    for (int it = 0; it < 2; it++) {
        int idx = it * 256 + tid;
        int p = idx >> 8, lr = (idx >> 4) & 15, lc = idx & 15;
        int c0 = p * 32, r = c0 + 16 + lr, col = c0 + lc;
        float sum = 0.f;
        if (r < len) {
            const float* Lr = s_L + r * 64 + c0;
            for (int k = lc; k < 16; k++) sum += Lr[k] * s_M[(c0 + k) * 64 + swiz64_f(c0 + k, col)];
        }
        s_L[(p * 16 + lr) * 64 + 32 + lc] = sum;
    }
    __syncthreads();
    for (int it = 0; it < 2; it++) {
        int idx = it * 256 + tid;
        int p = idx >> 8, lr = (idx >> 4) & 15, lc = idx & 15;
        int c0 = p * 32, r = c0 + 16 + lr, col = c0 + lc;
        float sum = 0.f;
        if (r < len) {
            for (int k = 0; k <= lr; k++) sum -= s_M[r * 64 + swiz64_f(r, c0 + 16 + k)] * s_L[(p * 16 + k) * 64 + 32 + lc];
        }
        s_M[r * 64 + swiz64_f(r, col)] = sum;
    }
    __syncthreads();

    // 5c. 64x64 逆行列へ結合: M_bl = -M_br * (L_bl * M_tl) (全 256T x 4 要素!)
    for (int it = 0; it < 4; it++) {
        int idx = it * 256 + tid;
        int lr = idx >> 5, lc = idx & 31, r = 32 + lr;
        float sum = 0.f;
        if (r < len) {
            const float* Lr = s_L + r * 64;
            for (int k = lc; k < 32; k++) sum += Lr[k] * s_M[k * 64 + swiz64_f(k, lc)];
        }
        s_L[lr * 64 + 32 + lc] = sum;
    }
    __syncthreads();
    for (int it = 0; it < 4; it++) {
        int idx = it * 256 + tid;
        int lr = idx >> 5, lc = idx & 31, r = 32 + lr;
        float sum = 0.f;
        if (r < len) {
            for (int k = 0; k <= lr; k++) sum -= s_M[r * 64 + swiz64_f(r, 32 + k)] * s_L[k * 64 + 32 + lc];
        }
        s_M[r * 64 + swiz64_f(r, lc)] = sum;
    }
    __syncthreads();

    // 6. W = M * diag(beta * exp(G)) * K -> buf_w (k-outer / ni-inner で s_M 読込 & h2pack を 8x 削減!)
    for (int i = tid; i < 64 * (GDIM / 2); i += 256) {
        int r = i >> 6, d2 = (i & 63) * 2;
        float sc = r < len ? s_bt[r] * __expf(s_G[r]) : 0.f;
        half_t h0 = s_k[r * GDIM + d2], h1 = s_k[r * GDIM + d2 + 1];
        *(unsigned*)(s_k + r * GDIM + d2) = h2pack(h2f(h0) * sc, h2f(h1) * sc);
    }
    __syncthreads();
    {
        int m0 = wm * 16, n0 = wn * 64;
        int mr0 = m0 + g, mr1 = m0 + g + 8;
        float acc[8][4] = {};
        for (int k = 0; k < 64; k += 16) {
            int mc0 = k + 2 * q, mc1 = k + 8 + 2 * q;
            float2 mv0 = *(const float2*)(s_M + mr0 * 64 + swiz64_f(mr0, mc0));
            float2 mv1 = *(const float2*)(s_M + mr1 * 64 + swiz64_f(mr1, mc0));
            float2 mv2 = *(const float2*)(s_M + mr0 * 64 + swiz64_f(mr0, mc1));
            float2 mv3 = *(const float2*)(s_M + mr1 * 64 + swiz64_f(mr1, mc1));
            unsigned A[4] = {h2pack(mv0.x, mv0.y), h2pack(mv1.x, mv1.y), h2pack(mv2.x, mv2.y), h2pack(mv3.x, mv3.y)};
            int r0 = k + 2 * q, r1 = r0 + 1, r2 = k + 8 + 2 * q, r3 = r2 + 1;
#pragma unroll
            for (int ni = 0; ni < 8; ni++) {
                int col = n0 + ni * 8 + g;
                unsigned b0 = (unsigned)s_k[r0 * GDIM + swiz128(r0, col)] | ((unsigned)s_k[r1 * GDIM + swiz128(r1, col)] << 16);
                unsigned b1 = (unsigned)s_k[r2 * GDIM + swiz128(r2, col)] | ((unsigned)s_k[r3 * GDIM + swiz128(r3, col)] << 16);
                mma_f16(acc[ni], A, b0, b1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            int nc = n0 + ni * 8;
            if (mr0 < len) *(unsigned*)(buf_w + ((size_t)(t0 + mr0) * GVH + hv) * GDIM + nc + 2 * q) = h2pack(acc[ni][0], acc[ni][1]);
            if (mr1 < len) *(unsigned*)(buf_w + ((size_t)(t0 + mr1) * GVH + hv) * GDIM + nc + 2 * q) = h2pack(acc[ni][2], acc[ni][3]);
        }
    }
    __syncthreads();

    // 7. U = M * diag(beta) * V -> buf_u (swiz128 格納 + k-outer / ni-inner で s_M 読込 & h2pack を 8x 削減!)
    for (int i = tid; i < 64 * (GDIM / 2); i += 256) {
        int r = i >> 6, d2 = (i & 63) * 2;
        int sd2 = swiz128(r, d2);
        if (r < len) {
            float sc = s_bt[r];
            unsigned u2 = *(const unsigned*)(buf_u + ((size_t)(t0 + r) * GVH + hv) * GDIM + d2);
            *(unsigned*)(s_k + r * GDIM + sd2) = h2pack(h2f((half_t)(u2 & 0xffffu)) * sc, h2f((half_t)(u2 >> 16)) * sc);
        } else {
            *(unsigned*)(s_k + r * GDIM + sd2) = 0u;
        }
    }
    __syncthreads();
    {
        int m0 = wm * 16, n0 = wn * 64;
        int mr0 = m0 + g, mr1 = m0 + g + 8;
        float acc[8][4] = {};
        for (int k = 0; k < 64; k += 16) {
            int mc0 = k + 2 * q, mc1 = k + 8 + 2 * q;
            float2 mv0 = *(const float2*)(s_M + mr0 * 64 + swiz64_f(mr0, mc0));
            float2 mv1 = *(const float2*)(s_M + mr1 * 64 + swiz64_f(mr1, mc0));
            float2 mv2 = *(const float2*)(s_M + mr0 * 64 + swiz64_f(mr0, mc1));
            float2 mv3 = *(const float2*)(s_M + mr1 * 64 + swiz64_f(mr1, mc1));
            unsigned A[4] = {h2pack(mv0.x, mv0.y), h2pack(mv1.x, mv1.y), h2pack(mv2.x, mv2.y), h2pack(mv3.x, mv3.y)};
            int r0 = k + 2 * q, r1 = r0 + 1, r2 = k + 8 + 2 * q, r3 = r2 + 1;
#pragma unroll
            for (int ni = 0; ni < 8; ni++) {
                int col = n0 + ni * 8 + g;
                unsigned b0 = (unsigned)s_k[r0 * GDIM + swiz128(r0, col)] | ((unsigned)s_k[r1 * GDIM + swiz128(r1, col)] << 16);
                unsigned b1 = (unsigned)s_k[r2 * GDIM + swiz128(r2, col)] | ((unsigned)s_k[r3 * GDIM + swiz128(r3, col)] << 16);
                mma_f16(acc[ni], A, b0, b1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            int nc = n0 + ni * 8;
            if (mr0 < len) *(unsigned*)(buf_u + ((size_t)(t0 + mr0) * GVH + hv) * GDIM + nc + 2 * q) = h2pack(acc[ni][0], acc[ni][1]);
            if (mr1 < len) *(unsigned*)(buf_u + ((size_t)(t0 + mr1) * GVH + hv) * GDIM + nc + 2 * q) = h2pack(acc[ni][2], acc[ni][3]);
        }
    }
}

// Kernel 2: v-split 2x 並列 (grid=(32, 2)=64 blocks, 44.5 KB SMEM -> 2 blks/SM で全 36 SM 飽和!)
// W*S & Q*S 単一ループ融合 + レジスタ常駐 Delta (グローバル Delta 往復 0B!) + 事前計算 s_exp[64]!
extern "C" __global__ void __launch_bounds__(256, 2) gdn_pf_state_tc(
    const half_t* buf_q, const half_t* buf_k,
    const half_t* buf_w, const half_t* buf_u,
    const half_t* buf_a, const float* buf_g,
    const float* raw, float* __restrict__ hist, float4* __restrict__ S4,
    float* __restrict__ out_raw, int T, unsigned* __restrict__ done16) {
    constexpr int S_STR = 68; // 64 + 4 float padding -> 0-way bank conflict!
    constexpr int D_STR = 72; // 64 + 8 half_t padding -> 0-way bank conflict!
    extern __shared__ u8 smem_st[];
    float* s_S   = (float*)smem_st;                    // 128 * 68 * 4 = 34,816 B (FP32 半分状態常駐!)
    half_t* s_D  = (half_t*)(smem_st + 34816);         //  64 * 72 * 2 =  9,216 B (Delta FP16 スケール付き)
    float* s_G   = (float*)(smem_st + 44032);          //  64 * 4      =    256 B
    float* s_exp = (float*)(smem_st + 44288);          //  64 * 4      =    256 B (計 44,544 B -> 2 blks/SM!)
    __shared__ bool is_last_hk;
    int hv = blockIdx.x, hk = hv >> 1, vh = blockIdx.y, v0 = vh * 64;
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int wm = wp >> 1, wn = wp & 1, g = lane >> 2, q = lane & 3;
    float4* S_head = S4 + (size_t)hv * (GDIM * GDIM / 4);
    PDL();

    // S_head [32][v0..v0+63] float4 -> s_S[128][S_STR] FP32 へ展開
    for (int i = tid; i < 32 * 64; i += 256) {
        int k4 = i >> 6, vl = i & 63;
        float4 sv = S_head[k4 * GDIM + v0 + vl];
        s_S[(k4 * 4 + 0) * S_STR + vl] = sv.x;
        s_S[(k4 * 4 + 1) * S_STR + vl] = sv.y;
        s_S[(k4 * 4 + 2) * S_STR + vl] = sv.z;
        s_S[(k4 * 4 + 3) * S_STR + vl] = sv.w;
    }
    __syncthreads();

    int m0 = wm * 16, n0 = wn * 32;
    int r0 = m0 + g, r1 = m0 + g + 8;
    int nchunks = (T + 63) >> 6;
    for (int c = 0; c < nchunks; c++) {
        int t0 = c * 64, len = min(64, T - t0);
        if (tid < 64) s_G[tid] = tid < len ? buf_g[(size_t)(t0 + tid) * GVH + hv] : buf_g[(size_t)(t0 + len - 1) * GVH + hv];
        float smax = 0.f;
        for (int i = tid; i < GDIM * 64; i += 256) smax = fmaxf(smax, fabsf(s_S[(i >> 6) * S_STR + (i & 63)]));
        smax = block_max(smax);
        float s_sc = fmaxf(smax * (1.f / 16.f), 1e-12f), s_inv = 1.f / s_sc;

        // 1. W_c * S と Q_c * S を単一 k ループに融合 (s_S 読込 & h2pack 2x 削減!) + レジスタ直接 Delta 算出 (グローバル往復 0B!)
        float acc_ws[4][4] = {};
        float acc_qs[4][4] = {};
        for (int k = 0; k < GDIM; k += 16) {
            unsigned Aw[4] = {
                r0 < len ? *((const unsigned*)(buf_w + ((size_t)(t0 + r0) * GVH + hv) * GDIM + k + 2 * q)) : 0u,
                r1 < len ? *((const unsigned*)(buf_w + ((size_t)(t0 + r1) * GVH + hv) * GDIM + k + 2 * q)) : 0u,
                r0 < len ? *((const unsigned*)(buf_w + ((size_t)(t0 + r0) * GVH + hv) * GDIM + k + 8 + 2 * q)) : 0u,
                r1 < len ? *((const unsigned*)(buf_w + ((size_t)(t0 + r1) * GVH + hv) * GDIM + k + 8 + 2 * q)) : 0u,
            };
            unsigned Aq[4] = {
                r0 < len ? *((const unsigned*)(buf_q + ((size_t)(t0 + r0) * GKH + hk) * GDIM + k + 2 * q)) : 0u,
                r1 < len ? *((const unsigned*)(buf_q + ((size_t)(t0 + r1) * GKH + hk) * GDIM + k + 2 * q)) : 0u,
                r0 < len ? *((const unsigned*)(buf_q + ((size_t)(t0 + r0) * GKH + hk) * GDIM + k + 8 + 2 * q)) : 0u,
                r1 < len ? *((const unsigned*)(buf_q + ((size_t)(t0 + r1) * GKH + hk) * GDIM + k + 8 + 2 * q)) : 0u,
            };
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int col = n0 + ni * 8 + g;
                unsigned b0 = h2pack(s_S[(k + 2 * q) * S_STR + col] * s_inv, s_S[(k + 2 * q + 1) * S_STR + col] * s_inv);
                unsigned b1 = h2pack(s_S[(k + 8 + 2 * q) * S_STR + col] * s_inv, s_S[(k + 8 + 2 * q + 1) * S_STR + col] * s_inv);
                mma_f16(acc_ws[ni], Aw, b0, b1);
                mma_f16(acc_qs[ni], Aq, b0, b1);
            }
        }
        float local_dmax = 0.f;
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int nc = n0 + ni * 8;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int r = m0 + g + 8 * i;
                if (r < len) {
                    unsigned u2 = *((const unsigned*)(buf_u + ((size_t)(t0 + r) * GVH + hv) * GDIM + v0 + nc + 2 * q));
                    float d0 = h2f((half_t)(u2 & 0xffffu)) - acc_ws[ni][2 * i + 0] * s_sc;
                    float d1 = h2f((half_t)(u2 >> 16))     - acc_ws[ni][2 * i + 1] * s_sc;
                    acc_ws[ni][2 * i + 0] = d0;
                    acc_ws[ni][2 * i + 1] = d1;
                    local_dmax = fmaxf(local_dmax, fmaxf(fabsf(d0), fabsf(d1)));
                } else {
                    acc_ws[ni][2 * i + 0] = 0.f;
                    acc_ws[ni][2 * i + 1] = 0.f;
                }
            }
        }
        float dmax = block_max(local_dmax);
        float d_sc = fmaxf(dmax * (1.f / 16.f), 1e-12f), d_inv = 1.f / d_sc;
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int nc = n0 + ni * 8;
            *(unsigned*)(s_D + r0 * D_STR + nc + 2 * q) = h2pack(acc_ws[ni][0] * d_inv, acc_ws[ni][1] * d_inv);
            *(unsigned*)(s_D + r1 * D_STR + nc + 2 * q) = h2pack(acc_ws[ni][2] * d_inv, acc_ws[ni][3] * d_inv);
        }
        __syncthreads();

        // 2. O_c = diag(exp(G)) * (Q_c * S) + A_c * Delta -> out_raw (b.t2, 16.8 MB L2 常駐!)
        {
            const half_t* a_src = buf_a + ((size_t)c * GVH + hv) * (64 * 64);
            float eg0 = r0 < len ? __expf(s_G[r0]) * s_sc : 0.f;
            float eg1 = r1 < len ? __expf(s_G[r1]) * s_sc : 0.f;
            float acc_ad[4][4] = {};
            for (int k = 0; k < 64; k += 16) {
                unsigned A[4] = {
                    *((const unsigned*)(a_src + r0 * 64 + k + 2 * q)),
                    *((const unsigned*)(a_src + r1 * 64 + k + 2 * q)),
                    *((const unsigned*)(a_src + r0 * 64 + k + 8 + 2 * q)),
                    *((const unsigned*)(a_src + r1 * 64 + k + 8 + 2 * q)),
                };
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int col = n0 + ni * 8 + g;
                    unsigned b0 = (unsigned)s_D[(k + 2 * q) * D_STR + col] | ((unsigned)s_D[(k + 2 * q + 1) * D_STR + col] << 16);
                    unsigned b1 = (unsigned)s_D[(k + 8 + 2 * q) * D_STR + col] | ((unsigned)s_D[(k + 8 + 2 * q + 1) * D_STR + col] << 16);
                    mma_f16(acc_ad[ni], A, b0, b1);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int nc = n0 + ni * 8;
                if (r0 < len) {
                    float* dst = out_raw + ((size_t)(t0 + r0) * GVH + hv) * GDIM + v0 + nc + 2 * q;
                    *(float2*)dst = make_float2(acc_qs[ni][0] * eg0 + acc_ad[ni][0] * d_sc, acc_qs[ni][1] * eg0 + acc_ad[ni][1] * d_sc);
                }
                if (r1 < len) {
                    float* dst = out_raw + ((size_t)(t0 + r1) * GVH + hv) * GDIM + v0 + nc + 2 * q;
                    *(float2*)dst = make_float2(acc_qs[ni][2] * eg1 + acc_ad[ni][2] * d_sc, acc_qs[ni][3] * eg1 + acc_ad[ni][3] * d_sc);
                }
            }
        }

        // 3. S <- exp(G_end) * S + K_decay^T * Delta (s_exp[64] 事前計算で __expf 16x 削減!)
        {
            float g_end = s_G[len - 1];
            float decay_end = __expf(g_end);
            if (tid < 64) s_exp[tid] = tid < len ? __expf(g_end - s_G[tid]) : 0.f;
            for (int i = tid; i < GDIM * 64; i += 256) s_S[(i >> 6) * S_STR + (i & 63)] *= decay_end;
            __syncthreads();
            for (int mi_blk = 0; mi_blk < 2; mi_blk++) {
                int m_s = wm * 32 + mi_blk * 16;
                int dm0 = m_s + g, dm1 = m_s + g + 8;
                float acc[4][4] = {};
                for (int k = 0; k < 64; k += 16) {
                    int k0 = k + 2 * q, k1 = k0 + 1, k2 = k + 8 + 2 * q, k3 = k2 + 1;
                    float e0 = s_exp[k0], e1 = s_exp[k1], e2 = s_exp[k2], e3 = s_exp[k3];
                    unsigned A[4] = {
                        h2pack(k0 < len ? h2f(buf_k[((size_t)(t0 + k0) * GKH + hk) * GDIM + dm0]) * e0 : 0.f,
                               k1 < len ? h2f(buf_k[((size_t)(t0 + k1) * GKH + hk) * GDIM + dm0]) * e1 : 0.f),
                        h2pack(k0 < len ? h2f(buf_k[((size_t)(t0 + k0) * GKH + hk) * GDIM + dm1]) * e0 : 0.f,
                               k1 < len ? h2f(buf_k[((size_t)(t0 + k1) * GKH + hk) * GDIM + dm1]) * e1 : 0.f),
                        h2pack(k2 < len ? h2f(buf_k[((size_t)(t0 + k2) * GKH + hk) * GDIM + dm0]) * e2 : 0.f,
                               k3 < len ? h2f(buf_k[((size_t)(t0 + k3) * GKH + hk) * GDIM + dm0]) * e3 : 0.f),
                        h2pack(k2 < len ? h2f(buf_k[((size_t)(t0 + k2) * GKH + hk) * GDIM + dm1]) * e2 : 0.f,
                               k3 < len ? h2f(buf_k[((size_t)(t0 + k3) * GKH + hk) * GDIM + dm1]) * e3 : 0.f),
                    };
#pragma unroll
                    for (int ni = 0; ni < 4; ni++) {
                        int col = n0 + ni * 8 + g;
                        unsigned b0 = (unsigned)s_D[k0 * D_STR + col] | ((unsigned)s_D[k1 * D_STR + col] << 16);
                        unsigned b1 = (unsigned)s_D[k2 * D_STR + col] | ((unsigned)s_D[k3 * D_STR + col] << 16);
                        mma_f16(acc[ni], A, b0, b1);
                    }
                }
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int nc = n0 + ni * 8;
                    s_S[(m_s + g) * S_STR + nc + 2 * q + 0]     += acc[ni][0] * d_sc;
                    s_S[(m_s + g) * S_STR + nc + 2 * q + 1]     += acc[ni][1] * d_sc;
                    s_S[(m_s + g + 8) * S_STR + nc + 2 * q + 0] += acc[ni][2] * d_sc;
                    s_S[(m_s + g + 8) * S_STR + nc + 2 * q + 1] += acc[ni][3] * d_sc;
                }
            }
            __syncthreads();
        }
    }

    // 最終状態 S4 書き戻し + hist 更新 (vh == 0 のみ hist/done16 更新 -> 完全レースフリー!)
    for (int i = tid; i < 32 * 64; i += 256) {
        int k4 = i >> 6, vl = i & 63;
        S_head[k4 * GDIM + v0 + vl] = make_float4(s_S[(k4 * 4 + 0) * S_STR + vl], s_S[(k4 * 4 + 1) * S_STR + vl],
                                                  s_S[(k4 * 4 + 2) * S_STR + vl], s_S[(k4 * 4 + 3) * S_STR + vl]);
    }
    if (vh == 0) {
        auto shift_hist3 = [&](int ch) {
            float h0 = T >= 3 ? raw[(size_t)(T - 3) * CONV_DIM + ch] : hist[ch * 3 + T];
            float h1 = T >= 2 ? raw[(size_t)(T - 2) * CONV_DIM + ch] : hist[ch * 3 + T + 1];
            float h2 = T >= 1 ? raw[(size_t)(T - 1) * CONV_DIM + ch] : hist[ch * 3 + 2];
            hist[ch * 3 + 0] = h0; hist[ch * 3 + 1] = h1; hist[ch * 3 + 2] = h2;
        };
        if (tid < GDIM) shift_hist3(2 * KEY_DIM + hv * GDIM + tid);
        __syncthreads();
        if (tid == 0) is_last_hk = (atomicAdd(done16 + hk, 1u) == 1u);
        __syncthreads();
        if (is_last_hk) {
            if (tid == 0) done16[hk] = 0u;
            if (tid < GDIM) {
                shift_hist3(hk * GDIM + tid);
                shift_hist3(KEY_DIM + hk * GDIM + tid);
            }
        }
    }
}

// Kernel 3: 軽量 GDN Prefill エピローグ (RMSNorm + sigm(z) + FWHT-128 -> FP16 b.hn 出力で mv_s8k_pf_inj へ cp.async 直結!)
// grid = ceil(T * 32 / 8), block = 256 (1 warp = 1 (tok, hv) ベクトル 128 要素)
template <bool OUT_F16>
__device__ __forceinline__ void gdn_pf_out_impl(const float* out_raw, const float* z,
                                                const float* norm, void* __restrict__ out_dst, int total_vecs) {
    PDL();
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int vec = blockIdx.x * 8 + wp;
    if (vec >= total_vecs) return;
    float4 nwv = *(const float4*)(norm + lane * 4);
    size_t off = (size_t)vec * GDIM + lane * 4;
    float4 ov = *(const float4*)(out_raw + off);
    float so = warp_sum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
    float rn = rsqrtf(so * (1.f / (float)GDIM) + EPS);
    float4 zv = *(const float4*)(z + off);
    ov = make_float4(ov.x * rn * nwv.x * sigm(zv.x), ov.y * rn * nwv.y * sigm(zv.y),
                     ov.z * rn * nwv.z * sigm(zv.z), ov.w * rn * nwv.w * sigm(zv.w));
    ov = fwht128_warp(ov);
    if constexpr (OUT_F16) {
        *(uint2*)((unsigned*)out_dst + (off >> 1)) = make_uint2(h2pack(ov.x, ov.y), h2pack(ov.z, ov.w));
    } else {
        *(float4*)((float*)out_dst + off) = ov;
    }
}

extern "C" __global__ void __launch_bounds__(256) gdn_pf_out_f16(const float* out_raw, const float* z, const float* norm,
                                                                 unsigned* out_h, int total_vecs) {
    gdn_pf_out_impl<true>(out_raw, z, norm, out_h, total_vecs);
}

extern "C" __global__ void __launch_bounds__(256) gdn_pf_out_f32(const float* out_raw, const float* z, const float* norm,
                                                                 float* out_f, int total_vecs) {
    gdn_pf_out_impl<false>(out_raw, z, norm, out_f, total_vecs);
}

// ---- Full Attention + QSA Indexer + BF16/Q8 KV ----
__device__ __forceinline__ float q8_dot8(uint2 u, float4 qa, float4 qb) {
    int a = (int)u.x, b = (int)u.y;
    return (float)(signed char)(a & 0xff) * qa.x
         + (float)(signed char)((a >> 8) & 0xff) * qa.y
         + (float)(signed char)((a >> 16) & 0xff) * qa.z
         + (float)(signed char)(a >> 24) * qa.w
         + (float)(signed char)(b & 0xff) * qb.x
         + (float)(signed char)((b >> 8) & 0xff) * qb.y
         + (float)(signed char)((b >> 16) & 0xff) * qb.z
         + (float)(signed char)(b >> 24) * qb.w;
}

__device__ __forceinline__ uint4 q8_unpack8_bf16(uint2 u, float sc) {
    int a = (int)u.x, b = (int)u.y;
    return make_uint4(
        pack2_bf((float)(signed char)(a & 0xff) * sc, (float)(signed char)((a >> 8) & 0xff) * sc),
        pack2_bf((float)(signed char)((a >> 16) & 0xff) * sc, (float)(signed char)(a >> 24) * sc),
        pack2_bf((float)(signed char)(b & 0xff) * sc, (float)(signed char)((b >> 8) & 0xff) * sc),
        pack2_bf((float)(signed char)((b >> 16) & 0xff) * sc, (float)(signed char)(b >> 24) * sc));
}

template <bool KV_Q8>
__device__ __forceinline__ void qk_prep_impl(const float* qkv, const float* qw, const float* kw,
                                             const float* ix_qw, float* __restrict__ qs, void* __restrict__ kc_raw, void* __restrict__ vc_raw,
                                             half_t* __restrict__ ks, half_t* __restrict__ vs, float* __restrict__ ix_q,
                                             const int* pp, int qkv_stride) {
    PDL();
    __shared__ float t[HD];
    __shared__ float sh_kmax[8], sh_vmax[8];
    int hb = blockIdx.x, b = blockIdx.y, i = threadIdx.x, pos = *pp + b;
    const float* row = qkv + (size_t)b * qkv_stride;
    if (hb >= NH + NKV) {
        // Indexer Query head (ih = 0..3, IX_HD = 128)
        int ih = hb - (NH + NKV);
        float x = i < IX_HD ? row[QKV_STRIDE + ih * IX_HD + i] : 0.f;
        float r = rsqrtf(block_sum(x * x) * (1.f / (float)IX_HD) + EPS);
        if (i < IX_HD) t[i] = x * r * (1.f + ix_qw[i]);
        __syncthreads();
        if (i < IX_HD) {
            float y = t[i];
            if (i < ROPE) {
                float sn, cs;
                rope_sincos(pos, i & 31, &sn, &cs);
                y = i < 32 ? t[i] * cs - t[i + 32] * sn : t[i] * cs + t[i - 32] * sn;
            }
            ix_q[((size_t)b * IX_NH + ih) * IX_HD + i] = y;
        }
        return;
    }
    bool isq = hb < NH;
    int h = isq ? hb : hb - NH;
    float x = isq ? row[h * 2 * HD + i] : row[NH * 2 * HD + h * HD + i];
    float r = rsqrtf(block_sum(x * x) * (1.f / (float)HD) + EPS);
    t[i] = x * r * (1.f + (isq ? qw[i] : kw[i]));
    __syncthreads();
    float y = t[i];
    if (i < ROPE) {
        float sn, cs;
        rope_sincos(pos, i & 31, &sn, &cs);
        y = i < 32 ? t[i] * cs - t[i + 32] * sn : t[i] * cs + t[i - 32] * sn;
    }
    if (isq) {
        qs[(size_t)b * NH * HD + h * HD + i] = y;
    } else if constexpr (!KV_Q8) {
        ((bf16*)kc_raw)[(size_t)pos * NKV * HD + h * HD + i] = f2bf(y);
        ((bf16*)vc_raw)[(size_t)pos * NKV * HD + h * HD + i] = f2bf(row[NH * 2 * HD + NKV * HD + h * HD + i]);
    } else {
        float vv = row[NH * 2 * HD + NKV * HD + h * HD + i];
        int w = i >> 5, grp = i >> 6;
        float km = warp_max(fabsf(y));
        float vm = warp_max(fabsf(vv));
        if ((i & 31) == 0) {
            sh_kmax[w] = km;
            sh_vmax[w] = vm;
        }
        __syncthreads();
        float amax_k = fmaxf(sh_kmax[grp * 2], sh_kmax[grp * 2 + 1]);
        float amax_v = fmaxf(sh_vmax[grp * 2], sh_vmax[grp * 2 + 1]);
        float sc_k = amax_k > 0.f ? amax_k * (1.f / 127.f) : 0.f;
        float inv_k = amax_k > 0.f ? 127.f / amax_k : 0.f;
        float sc_v = amax_v > 0.f ? amax_v * (1.f / 127.f) : 0.f;
        float inv_v = amax_v > 0.f ? 127.f / amax_v : 0.f;
        int qk = max(-127, min(127, __float2int_rn(y * inv_k)));
        int qv = max(-127, min(127, __float2int_rn(vv * inv_v)));
        ((signed char*)kc_raw)[(size_t)pos * NKV * HD + h * HD + i] = (signed char)qk;
        ((signed char*)vc_raw)[(size_t)pos * NKV * HD + h * HD + i] = (signed char)qv;
        if ((i & 63) == 0) {
            ks[((size_t)pos * NKV + h) * 4 + grp] = f2h(sc_k);
            vs[((size_t)pos * NKV + h) * 4 + grp] = f2h(sc_v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) qk_prep_bf16(const float* qkv, const float* qw, const float* kw,
                                                               const float* ix_qw, float* __restrict__ qs, bf16* __restrict__ kc,
                                                               bf16* __restrict__ vc, half_t* __restrict__ ks, half_t* __restrict__ vs,
                                                               float* __restrict__ ix_q, const int* pp, int qkv_stride) {
    qk_prep_impl<false>(qkv, qw, kw, ix_qw, qs, kc, vc, ks, vs, ix_q, pp, qkv_stride);
}

extern "C" __global__ void __launch_bounds__(256) qk_prep_q8(const float* qkv, const float* qw, const float* kw,
                                                             const float* ix_qw, float* __restrict__ qs, signed char* __restrict__ kc,
                                                             signed char* __restrict__ vc, half_t* __restrict__ ks, half_t* __restrict__ vs,
                                                             float* __restrict__ ix_q, const int* pp, int qkv_stride) {
    qk_prep_impl<true>(qkv, qw, kw, ix_qw, qs, kc, vc, ks, vs, ix_q, pp, qkv_stride);
}

// QSA Indexer Key 圧縮 (4 トークン平均 -> k_layernorm -> ブロック先頭位置 RoPE -> BF16 ix_pooled)
__device__ __forceinline__ void ix_key_append_impl(const float* src, int src_stride, int src_off, const float* ix_kw,
                                                   float* __restrict__ ix_tail, float* __restrict__ ix_raw_save, bf16* __restrict__ ix_pooled,
                                                   int pos0, int n, int commit_inplace) {
    __shared__ float sh[IX_HD];
    int d = threadIdx.x;
    int rem = pos0 & 3;
    float buf[3];
    for (int j = 0; j < rem; j++) buf[j] = ix_tail[j * IX_HD + d];
    for (int t = 0; t < n; t++) {
        float v = src[(size_t)t * src_stride + src_off + d];
        if (!commit_inplace && ix_raw_save) ix_raw_save[(size_t)t * IX_HD + d] = v;
        int p = pos0 + t;
        if (rem < 3) {
            buf[rem++] = v;
        } else {
            float m = 0.25f * (buf[0] + buf[1] + buf[2] + v);
            float r = rsqrtf(block_sum(m * m) * (1.f / (float)IX_HD) + EPS);
            sh[d] = m * r * (1.f + ix_kw[d]);
            __syncthreads();
            float y = sh[d];
            if (d < ROPE) {
                int blk_pos = p - 3;
                float sn, cs;
                rope_sincos(blk_pos, d & 31, &sn, &cs);
                y = d < 32 ? sh[d] * cs - sh[d + 32] * sn : sh[d] * cs + sh[d - 32] * sn;
            }
            ix_pooled[(size_t)(p >> 2) * IX_HD + d] = f2bf(y);
            __syncthreads();
            rem = 0;
        }
    }
    if (commit_inplace) {
        for (int j = 0; j < rem; j++) ix_tail[j * IX_HD + d] = buf[j];
    }
}

extern "C" __global__ void __launch_bounds__(128) ix_key_append(const float* src, int src_stride, int src_off, const float* ix_kw,
                                                                float* __restrict__ ix_tail, float* __restrict__ ix_raw_save, bf16* __restrict__ ix_pooled,
                                                                const int* pp, int n, int commit_inplace) {
    PDL();
    ix_key_append_impl(src, src_stride, src_off, ix_kw, ix_tail, ix_raw_save, ix_pooled, *pp, n, commit_inplace);
}

// Prefill 専用 並列 QSA Indexer Key 圧縮 (全 4-token ブロックを grid = ceil(n/4) で完全並列化, ix_tail は block 0 が読後に安全更新!)
extern "C" __global__ void __launch_bounds__(128) ix_key_append_pf(const float* src, int src_stride, int src_off, const float* ix_kw,
                                                                   float* __restrict__ ix_tail, bf16* __restrict__ ix_pooled,
                                                                   const int* pp, int n) {
    PDL();
    __shared__ float sh[IX_HD];
    __shared__ float wsum[4];
    int b = blockIdx.x, d = threadIdx.x, wp = d >> 5, lane = d & 31;
    int pos0 = *pp;
    int blk_start = pos0 >> 2;
    int end_pos = pos0 + n;
    int blk_end = end_pos >> 2;
    int n_blks = blk_end - blk_start;
    int rem_end = end_pos & 3;

    if (b < n_blks) {
        int blk = blk_start + b;
        int p0 = blk * 4;
        float v0 = (p0 + 0 < pos0) ? ix_tail[0 * IX_HD + d] : src[(size_t)(p0 + 0 - pos0) * src_stride + src_off + d];
        float v1 = (p0 + 1 < pos0) ? ix_tail[1 * IX_HD + d] : src[(size_t)(p0 + 1 - pos0) * src_stride + src_off + d];
        float v2 = (p0 + 2 < pos0) ? ix_tail[2 * IX_HD + d] : src[(size_t)(p0 + 2 - pos0) * src_stride + src_off + d];
        float v3 = src[(size_t)(p0 + 3 - pos0) * src_stride + src_off + d];
        float m = 0.25f * (v0 + v1 + v2 + v3);
        float s = warp_sum(m * m);
        if (lane == 0) wsum[wp] = s;
        __syncthreads();
        float tot = (wsum[0] + wsum[2]) + (wsum[1] + wsum[3]);
        float r = rsqrtf(tot * (1.f / (float)IX_HD) + EPS);
        sh[d] = m * r * (1.f + ix_kw[d]);
        __syncthreads();
        float y = sh[d];
        if (d < ROPE) {
            float sn, cs;
            rope_sincos(p0, d & 31, &sn, &cs);
            y = d < 32 ? sh[d] * cs - sh[d + 32] * sn : sh[d] * cs + sh[d - 32] * sn;
        }
        ix_pooled[(size_t)blk * IX_HD + d] = f2bf(y);
    }
    if (b == 0) {
        int tail_p0 = blk_end * 4;
        for (int j = 0; j < rem_end; j++) {
            int p = tail_p0 + j;
            if (p >= pos0) ix_tail[j * IX_HD + d] = src[(size_t)(p - pos0) * src_stride + src_off + d];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) ix_key_commit(const float* ix_raw, const float* ix_kw,
                                                                float* __restrict__ ix_tail, bf16* __restrict__ ix_pooled,
                                                                const int* pp, const int* keep_ptr) {
    PDL();
    ix_key_append_impl(ix_raw, IX_HD, 0, ix_kw, ix_tail, nullptr, ix_pooled, *pp, *keep_ptr, 1);
}

// 全 10 Attn 層の QSA Indexer Key Commit を 1 カーネルでバッチ実行! (grid=n_attn, block=128)
extern "C" __global__ void __launch_bounds__(128) ix_key_commit_batch(const IxCommitDesc* descs,
                                                                      const int* pp, const int* keep_ptr) {
    const IxCommitDesc* d = descs + blockIdx.x;
    const float* ix_raw = (const float*)d->ix_raw;
    const float* ix_kw = (const float*)d->ix_kw;
    float* ix_tail = (float*)d->ix_tail;
    bf16* ix_pooled = (bf16*)d->ix_pooled;
    PDL_WAIT();
    PDL_LAUNCH();
    ix_key_append_impl(ix_raw, IX_HD, 0, ix_kw, ix_tail, nullptr, ix_pooled, *pp, *keep_ptr, 1);
}

// QSA Indexer スコア計算 (Decode / Verify: n <= NB, 固定グリッドで CUDA Graph 対応、2051 未満は即終了)
extern "C" __global__ void __launch_bounds__(256) qsa_score_decode(const float* ix_q, const bf16* ix_pooled,
                                                                   const int* pp, int n, int max_blocks, float* __restrict__ scores) {
    PDL();
    int pos0 = *pp;
    int n_blk_max = (pos0 + n) >> 2;
    if (n_blk_max <= IX_TOPK) return;

    __shared__ float s_q[NB][IX_NH][IX_HD];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int total_q = n * IX_NH * IX_HD;
    for (int i = tid; i < total_q; i += 256) {
        int d = i & (IX_HD - 1), rem = i >> 7, h = rem & (IX_NH - 1), b = rem >> 2;
        s_q[b][h][d] = ix_q[i];
    }
    __syncthreads();

    int gw = blockIdx.x * 8 + wp, stride_w = gridDim.x * 8;
    for (int blk = gw; blk < n_blk_max; blk += stride_w) {
        uint2 ku = *((const uint2*)(ix_pooled + (size_t)blk * IX_HD + lane * 4));
        float k0 = bf(ku.x & 0xffffu), k1 = bf(ku.x >> 16), k2 = bf(ku.y & 0xffffu), k3 = bf(ku.y >> 16);
        for (int b = 0; b < n; b++) {
            int n_blk_b = (pos0 + b + 1) >> 2;
            if (n_blk_b <= IX_TOPK || blk >= n_blk_b) continue;
            float acc = 0.f;
#pragma unroll
            for (int h = 0; h < IX_NH; h++) {
                float4 qv = *(const float4*)(&s_q[b][h][lane * 4]);
                float d = warp_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3);
                acc += fmaxf(d, 0.f);
            }
            if (lane == 0) scores[(size_t)b * max_blocks + blk] = acc * 0.0883883476f;
        }
    }
}

// QSA Indexer スコア計算 (Prefill サブチャンク: BQ=32, BKV=32, レジスタ内 4-head ReLU 合算 -> s_S 撤廃 & XOR スウィズル 0-way bank conflict!)
// grid = (36, ceil(sb/32)), block = 128 (2 M-warps x 2 N-warps, smem = 40 KB -> 2 blocks/SM, ix_pooled 帯域半減!)
extern "C" __global__ void __launch_bounds__(128, 2) qsa_score_pf(const float* ix_q, const bf16* ix_pooled,
                                                                  const int* pp, int q_off, int sb, int max_blocks,
                                                                  float* __restrict__ scores) {
    PDL();
    int pos0 = *pp;
    int n_blk_max = (pos0 + q_off + sb) >> 2;
    if (n_blk_max <= IX_TOPK) return;
    int q0 = blockIdx.y * 32, qlen = min(32, sb - q0);
    if (qlen <= 0) return;

    __shared__ __align__(16) bf16 s_Q[IX_NH][32][IX_HD]; // 32 KB (XOR swizzle: col ^ ((r & 7) << 3))
    __shared__ __align__(16) bf16 s_K[32][IX_HD];        //  8 KB (XOR swizzle: col ^ ((r & 7) << 3))
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int wm = wp >> 1, wn = wp & 1;

    for (int i = tid; i < IX_NH * 32 * (IX_HD / 4); i += 128) {
        int c4 = (i & 31) * 4, rem = i >> 5, r = rem & 31, h = rem >> 5;
        int sc4 = c4 ^ ((r & 7) << 3);
        if (r < qlen) {
            float4 qv = *(const float4*)(ix_q + ((size_t)(q_off + q0 + r) * IX_NH + h) * IX_HD + c4);
            *(uint2*)(&s_Q[h][r][sc4]) = make_uint2(pack2_bf(qv.x, qv.y), pack2_bf(qv.z, qv.w));
        } else {
            *(uint2*)(&s_Q[h][r][sc4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    int r_m0 = wm * 16 + g, r_m1 = r_m0 + 8;
    int nb_r0 = r_m0 < qlen ? ((pos0 + q_off + q0 + r_m0 + 1) >> 2) : 0;
    int nb_r1 = r_m1 < qlen ? ((pos0 + q_off + q0 + r_m1 + 1) >> 2) : 0;

    for (int blk0 = blockIdx.x * 32; blk0 < n_blk_max; blk0 += gridDim.x * 32) {
        for (int i = tid; i < 32 * (IX_HD / 8); i += 128) {
            int r = i >> 4, c8 = (i & 15) * 8, blk = blk0 + r;
            int sc8 = c8 ^ ((r & 7) << 3);
            *(uint4*)(&s_K[r][sc8]) = (blk < n_blk_max) ? *((const uint4*)(ix_pooled + (size_t)blk * IX_HD + c8)) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float sum[2][4] = {};
#pragma unroll
        for (int h = 0; h < IX_NH; h++) {
            float acc[2][4] = {};
            for (int k = 0; k < IX_HD; k += 16) {
                int k0 = (k + 2 * q) ^ ((g & 7) << 3);
                int k1 = (k + 8 + 2 * q) ^ ((g & 7) << 3);
                unsigned A[4] = {
                    *(const unsigned*)(&s_Q[h][r_m0][k0]),
                    *(const unsigned*)(&s_Q[h][r_m1][k0]),
                    *(const unsigned*)(&s_Q[h][r_m0][k1]),
                    *(const unsigned*)(&s_Q[h][r_m1][k1]),
                };
#pragma unroll
                for (int ni = 0; ni < 2; ni++) {
                    int krow = wn * 16 + ni * 8 + g;
                    unsigned b0 = *(const unsigned*)(&s_K[krow][k0]);
                    unsigned b1 = *(const unsigned*)(&s_K[krow][k1]);
                    mma_bf16(acc[ni], A, b0, b1);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                sum[ni][0] += fmaxf(acc[ni][0], 0.f);
                sum[ni][1] += fmaxf(acc[ni][1], 0.f);
                sum[ni][2] += fmaxf(acc[ni][2], 0.f);
                sum[ni][3] += fmaxf(acc[ni][3], 0.f);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            int c0 = blk0 + wn * 16 + ni * 8 + 2 * q, c1 = c0 + 1;
            if (nb_r0 > IX_TOPK) {
                if (c0 < nb_r0) scores[(size_t)(q0 + r_m0) * max_blocks + c0] = sum[ni][0] * 0.0883883476f;
                if (c1 < nb_r0) scores[(size_t)(q0 + r_m0) * max_blocks + c1] = sum[ni][1] * 0.0883883476f;
            }
            if (nb_r1 > IX_TOPK) {
                if (c0 < nb_r1) scores[(size_t)(q0 + r_m1) * max_blocks + c0] = sum[ni][2] * 0.0883883476f;
                if (c1 < nb_r1) scores[(size_t)(q0 + r_m1) * max_blocks + c1] = sum[ni][3] * 0.0883883476f;
            }
        }
        __syncthreads();
    }
}

// QSA Top-512 厳密選択 (11-11-10 bit Radix Select + __match_any_sync ワープ集約ヒストグラム + float4 + ワープ内シャッフル Bitonic Sort!)
extern "C" __global__ void __launch_bounds__(256) qsa_topk_512(const float* scores, const int* pp,
                                                               int q_off, int max_blocks, int* __restrict__ out_sel) {
    PDL();
    int b = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int q_pos = *pp + q_off + b;
    int n_blk = (q_pos + 1) >> 2;
    if (n_blk <= IX_TOPK) return;

    const float* row = scores + (size_t)b * max_blocks;
    int* dst = out_sel + (size_t)b * IX_TOPK;

    __shared__ unsigned s_hist[2048];
    __shared__ unsigned s_wsum[8];
    __shared__ unsigned s_prefix, s_rem, s_bkt, s_above, s_gt_cnt, s_eq_cnt;
    __shared__ int s_idx[IX_TOPK];

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = IX_TOPK;
    }
    __syncthreads();

    bool aligned4 = ((((u64)row) & 15ull) == 0ull);
    int n4 = aligned4 ? (n_blk >> 2) : 0;
    int tail0 = n4 << 2;

    for (int pass = 0; pass < 3; pass++) {
        int shift = (pass == 0) ? 21 : (pass == 1 ? 10 : 0);
        int nbkt = (pass == 2) ? 1024 : 2048;
        unsigned bmask = (unsigned)(nbkt - 1);
        unsigned pmask = (pass == 0) ? 0u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u);
        unsigned pref = s_prefix, rem = s_rem;

        for (int i = tid; i < nbkt; i += 256) s_hist[i] = 0u;
        __syncthreads();

        auto hist_one = [&](float v) {
            unsigned k = (v > 0.f) ? __float_as_uint(v) : 0u;
            bool hit = ((k & pmask) == pref);
            unsigned active = __ballot_sync(0xffffffffu, hit);
            if (hit) {
                unsigned bkt = (k >> shift) & bmask;
                unsigned same = __match_any_sync(active, bkt);
                if (lane == (__ffs(same) - 1)) atomicAdd(&s_hist[bkt], (unsigned)__popc(same));
            }
        };

        int n4_full = (n4 / 256) * 256;
        for (int i4 = tid; i4 < n4_full; i4 += 256) {
            float4 fv = *(((const float4*)row) + i4);
            hist_one(fv.x);
            hist_one(fv.y);
            hist_one(fv.z);
            hist_one(fv.w);
        }
        for (int i4 = n4_full + tid; i4 < n4; i4 += 256) {
            float4 fv = *(((const float4*)row) + i4);
            float vs[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned k = (vs[j] > 0.f) ? __float_as_uint(vs[j]) : 0u;
                if ((k & pmask) == pref) atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
            }
        }
        for (int i = tail0 + tid; i < n_blk; i += 256) {
            float v = row[i];
            unsigned k = (v > 0.f) ? __float_as_uint(v) : 0u;
            if ((k & pmask) == pref) atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
        }
        __syncthreads();

        int per = nbkt >> 8;
        int hi = nbkt - 1 - tid * per;
        int lo = hi - per + 1;
        unsigned my_sum = 0u;
        for (int j = hi; j >= lo; j--) my_sum += s_hist[j];

        unsigned w_inc = my_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            unsigned prev = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= off) w_inc += prev;
        }
        if (lane == 31) s_wsum[wp] = w_inc;
        __syncthreads();
        unsigned w_base = 0u;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            if (k < wp) w_base += s_wsum[k];
        }
        unsigned inc = w_base + w_inc;
        unsigned exc = inc - my_sum;
        if (exc < rem && inc >= rem) {
            unsigned cur = exc;
            for (int j = hi; j >= lo; j--) {
                unsigned c = s_hist[j];
                if (cur + c >= rem) {
                    s_bkt = (unsigned)j;
                    s_above = cur;
                    break;
                }
                cur += c;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_prefix = pref | (s_bkt << shift);
            s_rem = rem - s_above;
        }
        __syncthreads();
    }

    unsigned thresh = s_prefix;
    unsigned eq_need = s_rem;
    unsigned gt_total = IX_TOPK - eq_need;
    if (tid == 0) {
        s_gt_cnt = 0u;
        s_eq_cnt = 0u;
    }
    __syncthreads();

    // Pass 1: collect all strictly-greater blocks (k > thresh); downstream bitonic sort orders s_idx[0..IX_TOPK].
    auto emit_gt = [&](int idx, float v) {
        unsigned k = (v > 0.f) ? __float_as_uint(v) : 0u;
        bool is_gt = (k > thresh);
        unsigned gt_m = __ballot_sync(0xffffffffu, is_gt);
        if (gt_m) {
            int ldr = __ffs(gt_m) - 1;
            unsigned base = 0u;
            if (lane == ldr) base = atomicAdd(&s_gt_cnt, (unsigned)__popc(gt_m));
            base = __shfl_sync(0xffffffffu, base, ldr);
            if (is_gt) {
                unsigned p = base + (unsigned)__popc(gt_m & ((1u << lane) - 1u));
                if (p < gt_total) s_idx[p] = idx;
            }
        }
    };

    int n4_full = (n4 / 256) * 256;
    for (int i4 = tid; i4 < n4_full; i4 += 256) {
        float4 fv = *(((const float4*)row) + i4);
        int b4 = i4 << 2;
        emit_gt(b4 + 0, fv.x);
        emit_gt(b4 + 1, fv.y);
        emit_gt(b4 + 2, fv.z);
        emit_gt(b4 + 3, fv.w);
    }
    for (int i4 = n4_full + tid; i4 < n4; i4 += 256) {
        float4 fv = *(((const float4*)row) + i4);
        float vs[4] = {fv.x, fv.y, fv.z, fv.w};
        int b4 = i4 << 2;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned k = (vs[j] > 0.f) ? __float_as_uint(vs[j]) : 0u;
            if (k > thresh) {
                unsigned p = atomicAdd(&s_gt_cnt, 1u);
                if (p < gt_total) s_idx[p] = b4 + j;
            }
        }
    }
    for (int i = tail0 + tid; i < n_blk; i += 256) {
        float v = row[i];
        unsigned k = (v > 0.f) ? __float_as_uint(v) : 0u;
        if (k > thresh) {
            unsigned p = atomicAdd(&s_gt_cnt, 1u);
            if (p < gt_total) s_idx[p] = i;
        }
    }
    __syncthreads();

    // Pass 2: deterministic ascending block-index tie-break for k == thresh (matches CPU model.rs:344).
    if (eq_need > 0u) {
        __shared__ unsigned s_eq_wcnt[8];
        int w_id = tid >> 5;
        for (int base = 0; base < n_blk && s_eq_cnt < eq_need; base += 256) {
            int b = base + tid;
            bool is_eq = (b < n_blk) && (((row[b] > 0.f) ? __float_as_uint(row[b]) : 0u) == thresh);
            unsigned eq_m = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) s_eq_wcnt[w_id] = (unsigned)__popc(eq_m);
            __syncthreads();
            unsigned w_off = 0u;
            unsigned total_batch = 0u;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned c = s_eq_wcnt[j];
                if (j < w_id) w_off += c;
                total_batch += c;
            }
            unsigned written = s_eq_cnt;
            if (is_eq) {
                unsigned rank = w_off + (unsigned)__popc(eq_m & ((1u << lane) - 1u));
                if (written + rank < eq_need) {
                    s_idx[gt_total + written + rank] = b;
                }
            }
            __syncthreads();
            if (tid == 0) s_eq_cnt = written + total_batch;
            __syncthreads();
        }
    }

    // 512 要素 昇順 Bitonic Sort (k=2..64 はレジスタ内 __shfl_xor_sync でバリア 0 回, k=128..512 も j<=16 をシャッフル化 -> 45回 -> 12回!)
    auto warp_bitonic = [&](int& v, int idx, int k, int j_start) {
        for (int j = j_start; j > 0; j >>= 1) {
            int other = __shfl_xor_sync(0xffffffffu, v, j);
            bool asc = ((idx & k) == 0);
            bool want_min = asc ^ ((lane & j) != 0);
            v = want_min ? min(v, other) : max(v, other);
        }
    };
    int base = wp * 64;
    int va = s_idx[base + lane];
    int vb = s_idx[base + 32 + lane];
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        warp_bitonic(va, base + lane, k, k >> 1);
        warp_bitonic(vb, base + 32 + lane, k, k >> 1);
    }
    {
        bool asc64 = ((base & 64) == 0);
        int lo = min(va, vb), hi = max(va, vb);
        va = asc64 ? lo : hi;
        vb = asc64 ? hi : lo;
        warp_bitonic(va, base + lane, 64, 16);
        warp_bitonic(vb, base + 32 + lane, 64, 16);
    }
    s_idx[base + lane] = va;
    s_idx[base + 32 + lane] = vb;
    __syncthreads();

    for (int k = 128; k <= IX_TOPK; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            int i = (tid & ~(j - 1)) * 2 + (tid & (j - 1));
            int ixj = i ^ j;
            bool asc = ((i & k) == 0);
            int a = s_idx[i], bv = s_idx[ixj];
            if ((a > bv) == asc) {
                s_idx[i] = bv;
                s_idx[ixj] = a;
            }
            __syncthreads();
        }
        va = s_idx[base + lane];
        vb = s_idx[base + 32 + lane];
        warp_bitonic(va, base + lane, k, 16);
        warp_bitonic(vb, base + 32 + lane, k, 16);
        if (k < IX_TOPK) {
            s_idx[base + lane] = va;
            s_idx[base + 32 + lane] = vb;
            __syncthreads();
        } else {
            dst[base + lane] = va;
            dst[base + 32 + lane] = vb;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) copy_sel_row(const int* src, int src_row, int* __restrict__ dst) {
    PDL();
    int i = threadIdx.x;
    const int* s = src + (size_t)src_row * IX_TOPK;
    dst[i] = s[i];
    dst[i + 256] = s[i + 256];
}

template <bool DO_FWHT, bool KV_Q8, bool OUT_F16 = false>
__device__ __forceinline__ void attn_decode_impl(const float* qs, const void* kc_raw, const void* vc_raw,
                                                 const half_t* ks, const half_t* vs,
                                                 const float* qg, int qg_stride, const int* sel_blk,
                                                 const int* keep_ptr, void* __restrict__ out, const int* pp, int fixed) {
    PDL_WAIT();
    PDL_LAUNCH();
    __shared__ float q[HD];
    __shared__ float sh_m[8], sh_l[8];
    __shared__ float sh_o[8][HD];
    __shared__ int s_sel[IX_TOPK];
    int h = blockIdx.x, b = blockIdx.y, kh = h / (NH / NKV), t = threadIdx.x, w = t >> 5, l = t & 31;
    int pos0 = *pp;
    int n_ctx = (fixed > 0) ? pos0 : (pos0 + b + 1);
    int n_blk = n_ctx >> 2;
    bool sparse = (n_blk > IX_TOPK);
    int n_tail = n_ctx & 3;
    int tail_base = n_blk << 2;
    int total = sparse ? (IX_BUDGET + n_tail + fixed) : (n_ctx + fixed);

    if (sparse) {
        int sel_row = (fixed > 0) ? (*keep_ptr - 1) : b;
        const int* sr = sel_blk + (size_t)sel_row * IX_TOPK;
        s_sel[t] = sr[t];
        s_sel[t + 256] = sr[t + 256];
    }
    q[t] = qs[(size_t)b * NH * HD + h * HD + t];
    __syncthreads();

    auto map_pos = [&](int idx) -> int {
        if (!sparse) return idx;
        if (idx < IX_BUDGET) return (s_sel[idx >> 2] << 2) + (idx & 3);
        if (idx < IX_BUDGET + n_tail) return tail_base + (idx - IX_BUDGET);
        return pos0 + (idx - IX_BUDGET - n_tail);
    };

    float mw = -INFINITY_F, lw = 0.f;
    float ov[8] = {};
    float4 qa = *(const float4*)(q + l * 8), qb = *(const float4*)(q + l * 8 + 4);

    if constexpr (!KV_Q8) {
        const bf16* kc = (const bf16*)kc_raw;
        const bf16* vc = (const bf16*)vc_raw;
        uint4 nku = {}, nvu = {};
        if (w < total) {
            int p0 = map_pos(w);
            size_t kv0 = (size_t)p0 * NKV * HD + kh * HD + l * 8;
            nku = *((const uint4*)(kc + kv0));
            nvu = *((const uint4*)(vc + kv0));
        }
        for (int idx = w; idx < total; idx += 8) {
            uint4 ku = nku, vu = nvu;
            if (idx + 8 < total) {
                int pn = map_pos(idx + 8);
                size_t kv_next = (size_t)pn * NKV * HD + kh * HD + l * 8;
                nku = *((const uint4*)(kc + kv_next));
                nvu = *((const uint4*)(vc + kv_next));
            }
            float s = bf(ku.x & 0xffffu) * qa.x + bf(ku.x >> 16) * qa.y + bf(ku.y & 0xffffu) * qa.z + bf(ku.y >> 16) * qa.w
                    + bf(ku.z & 0xffffu) * qb.x + bf(ku.z >> 16) * qb.y + bf(ku.w & 0xffffu) * qb.z + bf(ku.w >> 16) * qb.w;
            s = warp_sum(s) * 0.0625f;
            float mn = fmaxf(mw, s);
            float alpha = mw > -1e29f ? __expf(mw - mn) : 0.f;
            float ex = __expf(s - mn);
            lw = fmaf(lw, alpha, ex);
            mw = mn;
            ov[0] = fmaf(ov[0], alpha, ex * bf(vu.x & 0xffffu)); ov[1] = fmaf(ov[1], alpha, ex * bf(vu.x >> 16));
            ov[2] = fmaf(ov[2], alpha, ex * bf(vu.y & 0xffffu)); ov[3] = fmaf(ov[3], alpha, ex * bf(vu.y >> 16));
            ov[4] = fmaf(ov[4], alpha, ex * bf(vu.z & 0xffffu)); ov[5] = fmaf(ov[5], alpha, ex * bf(vu.z >> 16));
            ov[6] = fmaf(ov[6], alpha, ex * bf(vu.w & 0xffffu)); ov[7] = fmaf(ov[7], alpha, ex * bf(vu.w >> 16));
        }
    } else {
        const signed char* kc = (const signed char*)kc_raw;
        const signed char* vc = (const signed char*)vc_raw;
        int grp = l >> 3;
        uint2 nku = {}, nvu = {};
        float nksc = 0.f, nvsc = 0.f;
        if (w < total) {
            int p0 = map_pos(w);
            size_t kv0 = (size_t)p0 * NKV * HD + kh * HD + l * 8;
            nku = *((const uint2*)(kc + kv0));
            nvu = *((const uint2*)(vc + kv0));
            nksc = h2f(ks[((size_t)p0 * NKV + kh) * 4 + grp]);
            nvsc = h2f(vs[((size_t)p0 * NKV + kh) * 4 + grp]);
        }
        for (int idx = w; idx < total; idx += 8) {
            uint2 ku = nku, vu = nvu;
            float ksc = nksc, vsc = nvsc;
            if (idx + 8 < total) {
                int pn = map_pos(idx + 8);
                size_t kv_next = (size_t)pn * NKV * HD + kh * HD + l * 8;
                nku = *((const uint2*)(kc + kv_next));
                nvu = *((const uint2*)(vc + kv_next));
                nksc = h2f(ks[((size_t)pn * NKV + kh) * 4 + grp]);
                nvsc = h2f(vs[((size_t)pn * NKV + kh) * 4 + grp]);
            }
            float s = warp_sum(q8_dot8(ku, qa, qb) * ksc) * 0.0625f;
            float mn = fmaxf(mw, s);
            float alpha = mw > -1e29f ? __expf(mw - mn) : 0.f;
            float ex = __expf(s - mn);
            lw = fmaf(lw, alpha, ex);
            mw = mn;
            float ev = ex * vsc;
            int va = (int)vu.x, vb = (int)vu.y;
            ov[0] = fmaf(ov[0], alpha, ev * (float)(signed char)(va & 0xff));
            ov[1] = fmaf(ov[1], alpha, ev * (float)(signed char)((va >> 8) & 0xff));
            ov[2] = fmaf(ov[2], alpha, ev * (float)(signed char)((va >> 16) & 0xff));
            ov[3] = fmaf(ov[3], alpha, ev * (float)(signed char)(va >> 24));
            ov[4] = fmaf(ov[4], alpha, ev * (float)(signed char)(vb & 0xff));
            ov[5] = fmaf(ov[5], alpha, ev * (float)(signed char)((vb >> 8) & 0xff));
            ov[6] = fmaf(ov[6], alpha, ev * (float)(signed char)((vb >> 16) & 0xff));
            ov[7] = fmaf(ov[7], alpha, ev * (float)(signed char)(vb >> 24));
        }
    }

    if (l == 0) { sh_m[w] = mw; sh_l[w] = lw; }
    *(float4*)(&sh_o[w][l * 8]) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(ov[4], ov[5], ov[6], ov[7]);
    __syncthreads();

    float mg = -INFINITY_F;
#pragma unroll
    for (int i = 0; i < 8; i++) mg = fmaxf(mg, sh_m[i]);
    float lg = 0.f, val = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float sc = sh_m[i] > -1e29f ? __expf(sh_m[i] - mg) : 0.f;
        lg += sh_l[i] * sc;
        val += sh_o[i][t] * sc;
    }
    float res = (val / lg) * sigm(qg[(size_t)b * qg_stride + h * 2 * HD + HD + t]);
    if constexpr (DO_FWHT) {
        q[t] = res;
        __syncthreads();
        if (w < 2) {
            float4 fv = fwht128_warp(*(const float4*)(q + w * 128 + l * 4));
            if constexpr (OUT_F16) {
                *(uint2*)((unsigned*)out + (((size_t)b * NH * HD + h * HD + w * 128) >> 1) + l * 2) =
                    make_uint2(h2pack(fv.x, fv.y), h2pack(fv.z, fv.w));
            } else {
                *(float4*)((float*)out + (size_t)b * NH * HD + h * HD + w * 128 + l * 4) = fv;
            }
        }
    } else {
        ((float*)out)[(size_t)b * NH * HD + h * HD + t] = res;
    }
}

extern "C" __global__ void __launch_bounds__(256) attn_bf16_fwht(const float* qs, const bf16* kc, const bf16* vc, const half_t* ks, const half_t* vs,
                                                                 const float* qkv, int qkv_stride, const int* sel_blk, float* out, const int* pp) {
    attn_decode_impl<true, false, false>(qs, kc, vc, ks, vs, qkv, qkv_stride, sel_blk, nullptr, out, pp, 0);
}
extern "C" __global__ void __launch_bounds__(256) attn_q8_fwht(const float* qs, const signed char* kc, const signed char* vc, const half_t* ks,
                                                               const half_t* vs, const float* qkv, int qkv_stride, const int* sel_blk,
                                                               float* out, const int* pp) {
    attn_decode_impl<true, true, false>(qs, kc, vc, ks, vs, qkv, qkv_stride, sel_blk, nullptr, out, pp, 0);
}
extern "C" __global__ void __launch_bounds__(256) attn_bf16_fwht_f16(const float* qs, const bf16* kc, const bf16* vc, const half_t* ks, const half_t* vs,
                                                                     const float* qkv, int qkv_stride, const int* sel_blk, unsigned* out_h2, const int* pp) {
    attn_decode_impl<true, false, true>(qs, kc, vc, ks, vs, qkv, qkv_stride, sel_blk, nullptr, out_h2, pp, 0);
}
extern "C" __global__ void __launch_bounds__(256) attn_q8_fwht_f16(const float* qs, const signed char* kc, const signed char* vc, const half_t* ks,
                                                                   const half_t* vs, const float* qkv, int qkv_stride, const int* sel_blk,
                                                                   unsigned* out_h2, const int* pp) {
    attn_decode_impl<true, true, true>(qs, kc, vc, ks, vs, qkv, qkv_stride, sel_blk, nullptr, out_h2, pp, 0);
}
extern "C" __global__ void __launch_bounds__(256) dr_attn_bf16(const float* qs, const bf16* kc, const bf16* vc, const half_t* ks, const half_t* vs,
                                                               const float* qkv, const int* sel_blk, const int* keep_ptr,
                                                               float* out, const int* pp, int fixed) {
    attn_decode_impl<false, false, false>(qs, kc, vc, ks, vs, qkv, QKV_STRIDE, sel_blk, keep_ptr, out, pp, fixed);
}
extern "C" __global__ void __launch_bounds__(256) dr_attn_q8(const float* qs, const signed char* kc, const signed char* vc, const half_t* ks,
                                                             const half_t* vs, const float* qkv, const int* sel_blk, const int* keep_ptr,
                                                             float* out, const int* pp, int fixed) {
    attn_decode_impl<false, true, false>(qs, kc, vc, ks, vs, qkv, QKV_STRIDE, sel_blk, keep_ptr, out, pp, fixed);
}

__device__ __forceinline__ int swiz_hd(int r, int col) { return col ^ ((r & 7) << 3); }
__device__ __forceinline__ int swiz_s32(int r, int col) { return col ^ (((r & 6) << 2) | (r & 1)); }

// Prefill 専用 FlashAttention-2 Tensor Core (pos0 + T <= 2051 の密領域用: mma_bf16, 2-GQA共有, BQ=16, BKV=32, HD=256, 0-way bank conflict!)
// grid = (ceil(T/16), 8), block = 128 (2 GQA heads x 2 warps/head, smem = 43.9 KB -> 2 blocks/SM)
template <bool KV_Q8>
__device__ __forceinline__ void attn_prefill_tc_impl(const float* qs, const void* kc_raw, const void* vc_raw,
                                                     const half_t* ks, const half_t* vs,
                                                     const float* qkv, int qkv_stride, float* __restrict__ out,
                                                     const int* pp, int T) {
    PDL();
    __shared__ __align__(16) bf16 s_Q[2][16][HD];
    __shared__ __align__(16) union {
        bf16 kv[32][HD];
        float o[16][HD];
    } s_u;
    __shared__ __align__(16) float s_s[2][16][2][32];
    __shared__ __align__(16) bf16 s_p[2][16][40];
    __shared__ float s_m[2][16], s_l[2][16], s_alpha[2][16];

    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int wh = wp >> 1, wk = wp & 1;
    int q_start = blockIdx.x * 16, q_len = min(16, T - q_start);
    int h0 = blockIdx.y * 2, kh = blockIdx.y >> 2, pos0 = *pp;
    int d0 = wk * 128;

    for (int i = tid; i < 2 * 16 * (HD / 4); i += 128) {
        int c4 = (i & 63) * 4, rem = i >> 6, r = rem & 15, hh = rem >> 4;
        int sc4 = swiz_hd(r, c4);
        if (r < q_len) {
            float4 qv = *(const float4*)(qs + ((size_t)(q_start + r) * NH + h0 + hh) * HD + c4);
            *(uint2*)(&s_Q[hh][r][sc4]) = make_uint2(pack2_bf(qv.x, qv.y), pack2_bf(qv.z, qv.w));
        } else {
            *(uint2*)(&s_Q[hh][r][sc4]) = make_uint2(0u, 0u);
        }
    }
    if (tid < 32) {
        s_m[tid >> 4][tid & 15] = -INFINITY_F;
        s_l[tid >> 4][tid & 15] = 0.f;
    }
    __syncthreads();

    float o_acc[16][4] = {};
    int kv_end = pos0 + q_start + q_len;
    for (int kv0 = 0; kv0 < kv_end; kv0 += 32) {
        for (int i = tid; i < 32 * (HD / 8); i += 128) {
            int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
            int kpos = kv0 + r;
            if (kpos < kv_end) {
                if constexpr (!KV_Q8) {
                    *(uint4*)(&s_u.kv[r][sc8]) = *((const uint4*)((const bf16*)kc_raw + ((size_t)kpos * NKV + kh) * HD + c8));
                } else {
                    uint2 ku = *((const uint2*)((const signed char*)kc_raw + ((size_t)kpos * NKV + kh) * HD + c8));
                    float sc = h2f(*(ks + ((size_t)kpos * NKV + kh) * 4 + (c8 >> 6)));
                    *(uint4*)(&s_u.kv[r][sc8]) = q8_unpack8_bf16(ku, sc);
                }
            } else {
                *(uint4*)(&s_u.kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sp[4][4] = {};
        for (int dk = 0; dk < 128; dk += 16) {
            int k = d0 + dk, k0 = k + 2 * q, k1 = k + 8 + 2 * q;
            int sg0 = swiz_hd(g, k0), sg1 = swiz_hd(g, k1);
            unsigned A[4] = {
                *(const unsigned*)(&s_Q[wh][g][sg0]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg0]),
                *(const unsigned*)(&s_Q[wh][g][sg1]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg1]),
            };
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int krow = ni * 8 + g;
                unsigned b0 = *(const unsigned*)(&s_u.kv[krow][sg0]);
                unsigned b1 = *(const unsigned*)(&s_u.kv[krow][sg1]);
                mma_bf16(sp[ni], A, b0, b1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int c0 = swiz_s32(g, ni * 8 + 2 * q + 0);
            int c1 = swiz_s32(g, ni * 8 + 2 * q + 1);
            s_s[wh][g][wk][c0]     = sp[ni][0];
            s_s[wh][g][wk][c1]     = sp[ni][1];
            s_s[wh][g + 8][wk][c0] = sp[ni][2];
            s_s[wh][g + 8][wk][c1] = sp[ni][3];
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 8; ri++) {
            int r = wk * 8 + ri;
            int kpos = kv0 + lane, qpos = pos0 + q_start + r;
            int sl = swiz_s32(r, lane);
            float s = (r < q_len && kpos <= qpos) ? (s_s[wh][r][0][sl] + s_s[wh][r][1][sl]) * 0.0625f : -INFINITY_F;
            float m_tile = warp_max(s);
            float m_old = s_m[wh][r];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = m_old > -1e29f ? __expf(m_old - m_new) : 0.f;
            float p = s > -1e29f ? __expf(s - m_new) : 0.f;
            float l_tile = warp_sum(p);
            s_p[wh][r][lane] = f2bf(p);
            if (lane == 0) {
                s_m[wh][r] = m_new;
                s_l[wh][r] = fmaf(s_l[wh][r], alpha, l_tile);
                s_alpha[wh][r] = alpha;
            }
        }

        for (int i = tid; i < 32 * (HD / 8); i += 128) {
            int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
            int kpos = kv0 + r;
            if (kpos < kv_end) {
                if constexpr (!KV_Q8) {
                    *(uint4*)(&s_u.kv[r][sc8]) = *((const uint4*)((const bf16*)vc_raw + ((size_t)kpos * NKV + kh) * HD + c8));
                } else {
                    uint2 vu = *((const uint2*)((const signed char*)vc_raw + ((size_t)kpos * NKV + kh) * HD + c8));
                    float sc = h2f(*(vs + ((size_t)kpos * NKV + kh) * 4 + (c8 >> 6)));
                    *(uint4*)(&s_u.kv[r][sc8]) = q8_unpack8_bf16(vu, sc);
                }
            } else {
                *(uint4*)(&s_u.kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float a0 = s_alpha[wh][g], a1 = s_alpha[wh][g + 8];
#pragma unroll
        for (int ni = 0; ni < 16; ni++) {
            o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
        }
#pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned A[4] = {
                *(const unsigned*)(&s_p[wh][g][k + 2 * q]),
                *(const unsigned*)(&s_p[wh][g + 8][k + 2 * q]),
                *(const unsigned*)(&s_p[wh][g][k + 8 + 2 * q]),
                *(const unsigned*)(&s_p[wh][g + 8][k + 8 + 2 * q]),
            };
            int r0 = k + 2 * q, r1 = r0 + 1, r2 = k + 8 + 2 * q, r3 = r2 + 1;
#pragma unroll
            for (int ni = 0; ni < 16; ni++) {
                int col = d0 + ni * 8 + g;
                unsigned b0 = (unsigned)s_u.kv[r0][swiz_hd(r0, col)] | ((unsigned)s_u.kv[r1][swiz_hd(r1, col)] << 16);
                unsigned b1 = (unsigned)s_u.kv[r2][swiz_hd(r2, col)] | ((unsigned)s_u.kv[r3][swiz_hd(r3, col)] << 16);
                mma_bf16(o_acc[ni], A, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = g < q_len ? 1.f / s_l[wh][g] : 0.f;
    float inv_l1 = (g + 8) < q_len ? 1.f / s_l[wh][g + 8] : 0.f;
    for (int hh = 0; hh < 2; hh++) {
        int h = h0 + hh;
        if (wh == hh) {
#pragma unroll
            for (int ni = 0; ni < 16; ni++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int col = d0 + ni * 8 + 2 * q + j;
                    if (g < q_len) {
                        float gv = sigm(qkv[(size_t)(q_start + g) * qkv_stride + h * 2 * HD + HD + col]);
                        s_u.o[g][col] = o_acc[ni][j] * inv_l0 * gv;
                    }
                    if (g + 8 < q_len) {
                        float gv = sigm(qkv[(size_t)(q_start + g + 8) * qkv_stride + h * 2 * HD + HD + col]);
                        s_u.o[g + 8][col] = o_acc[ni][2 + j] * inv_l1 * gv;
                    }
                }
            }
        }
        __syncthreads();
        for (int i = wp; i < q_len * 2; i += 4) {
            int r = i >> 1, half = i & 1;
            float4 fv = *(const float4*)(&s_u.o[r][half * 128 + lane * 4]);
            *(float4*)(out + ((size_t)(q_start + r) * NH + h) * HD + half * 128 + lane * 4) = fwht128_warp(fv);
        }
        if (hh == 0) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) attn_prefill_tc(
    const float* qs, const bf16* kc, const bf16* vc,
    const half_t* ks, const half_t* vs,
    const float* qkv, int qkv_stride, float* __restrict__ out, const int* pp, int T) {
    attn_prefill_tc_impl<false>(qs, kc, vc, ks, vs, qkv, qkv_stride, out, pp, T);
}

extern "C" __global__ void __launch_bounds__(128, 2) attn_prefill_tc_q8(
    const float* qs, const signed char* kc, const signed char* vc,
    const half_t* ks, const half_t* vs,
    const float* qkv, int qkv_stride, float* __restrict__ out, const int* pp, int T) {
    attn_prefill_tc_impl<true>(qs, kc, vc, ks, vs, qkv, qkv_stride, out, pp, T);
}

// Prefill 長文 (pos0 + T > 2051) 専用 GQA 8x 共有 Tensor Core QSA Sparse Attention
// 転置 MMA (K x Q^T, V^T x P^T -> m16n8k16 100% 充填 = 2.0x TC 効率!) + XOR スウィズル 0-way bank conflict + cp.async K/V オーバーラップ!
// grid = (T, NKV=2), block = 256 (8 warps x 32 dims, smem = 47.97 KB -> 2 blocks/SM = 512T/SM)
template <bool KV_Q8>
__device__ __forceinline__ void attn_prefill_qsa_impl(const float* qs, const void* kc_raw, const void* vc_raw,
                                                      const half_t* ks, const half_t* vs,
                                                      const float* qkv, int qkv_stride, const int* pf_sel,
                                                      float* __restrict__ out, const int* pp, int T) {
    PDL();
    __shared__ __align__(16) bf16 s_Q[8][HD];
    __shared__ __align__(16) union {
        bf16 k[32][HD];
        float o[8][HD];
    } s_K;
    __shared__ __align__(16) bf16 s_V[32][HD];
    __shared__ __align__(16) float s_s[8][260]; // 260 mod 32 = 4 -> 0-way bank conflict on QK^T store & softmax read!
    __shared__ __align__(16) bf16 s_p[8][40];   // 40 bf16 = 20 u32 -> 0-way bank conflict on V^T x P^T B loads!
    __shared__ int s_sel[IX_TOPK];
    __shared__ float s_m[8], s_l[8], s_alpha[8];

    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int r = blockIdx.x, kh = blockIdx.y, pos0 = *pp, d0 = wp * 32;
    if (r >= T) return;

    int q_pos = pos0 + r;
    int n_ctx = q_pos + 1;
    int n_blk = n_ctx >> 2;
    bool sparse = (n_blk > IX_TOPK);
    int n_tail = n_ctx & 3;
    int tail_base = n_blk << 2;
    int total_kv = sparse ? (IX_BUDGET + n_tail) : n_ctx;

    for (int i = tid; i < 8 * (HD / 4); i += 256) {
        int hh = i >> 6, c4 = (i & 63) * 4;
        float4 qv = *(const float4*)(qs + ((size_t)r * NH + kh * 8 + hh) * HD + c4);
        *(uint2*)(&s_Q[hh][swiz_hd(hh, c4)]) = make_uint2(pack2_bf(qv.x, qv.y), pack2_bf(qv.z, qv.w));
    }
    if (sparse) {
        const int* sr = pf_sel + (size_t)r * IX_TOPK;
        s_sel[tid] = sr[tid];
        s_sel[tid + 256] = sr[tid + 256];
    }
    if (tid < 8) { s_m[tid] = -INFINITY_F; s_l[tid] = 0.f; }
    __syncthreads();

    auto issue_bf16 = [&](bf16 dst[32][HD], const bf16* src, int kv0) {
#pragma unroll
        for (int i = tid; i < 32 * (HD / 8); i += 256) {
            int kr = i >> 5, c8 = (i & 31) * 8, idx = kv0 + kr;
            bf16* dp = &dst[kr][swiz_hd(kr, c8)];
            if (idx < total_kv) {
                int kpos = !sparse ? idx : (idx < IX_BUDGET ? ((s_sel[idx >> 2] << 2) + (idx & 3)) : (tail_base + (idx - IX_BUDGET)));
                cp_async_ca_16(dp, src + ((size_t)kpos * NKV + kh) * HD + c8, 16);
            } else {
                cp_async_ca_16(dp, src, 0);
            }
        }
        cp_async_commit();
    };
    auto load_q8 = [&](bf16 dst[32][HD], const signed char* src, const half_t* sc_p, int kv0) {
#pragma unroll
        for (int i = tid; i < 32 * (HD / 8); i += 256) {
            int kr = i >> 5, c8 = (i & 31) * 8, idx = kv0 + kr;
            uint4* dp = (uint4*)&dst[kr][swiz_hd(kr, c8)];
            if (idx < total_kv) {
                int kpos = !sparse ? idx : (idx < IX_BUDGET ? ((s_sel[idx >> 2] << 2) + (idx & 3)) : (tail_base + (idx - IX_BUDGET)));
                uint2 u = *((const uint2*)(src + ((size_t)kpos * NKV + kh) * HD + c8));
                float sc = h2f(*(sc_p + ((size_t)kpos * NKV + kh) * 4 + (c8 >> 6)));
                *dp = q8_unpack8_bf16(u, sc);
            } else {
                *dp = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if constexpr (!KV_Q8) {
        issue_bf16(s_K.k, (const bf16*)kc_raw, 0);
        cp_async_wait<0>();
        __syncthreads();
    }

    float o_acc[2][4] = {};
    for (int kv0 = 0; kv0 < total_kv; kv0 += 32) {
        if constexpr (!KV_Q8) {
            issue_bf16(s_V, (const bf16*)vc_raw, kv0);
        } else {
            load_q8(s_K.k, (const signed char*)kc_raw, ks, kv0);
            __syncthreads();
        }

        // K x Q^T: [32 x 32] x [32 x 8] -> 2 full m16n8k16 tiles (0 zero-padding!)
        float sp[2][4] = {};
#pragma unroll
        for (int dk = 0; dk < 32; dk += 16) {
            int k = d0 + dk, k0 = k + 2 * q, k1 = k + 8 + 2 * q;
            int sg0 = swiz_hd(g, k0), sg1 = swiz_hd(g, k1);
            unsigned b0 = *(const unsigned*)(&s_Q[g][sg0]);
            unsigned b1 = *(const unsigned*)(&s_Q[g][sg1]);
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int r0 = mi * 16 + g, r1 = r0 + 8;
                unsigned A[4] = {
                    *(const unsigned*)(&s_K.k[r0][sg0]),
                    *(const unsigned*)(&s_K.k[r1][sg0]),
                    *(const unsigned*)(&s_K.k[r0][sg1]),
                    *(const unsigned*)(&s_K.k[r1][sg1]),
                };
                mma_bf16(sp[mi], A, b0, b1);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            int r0 = mi * 16 + g, r1 = r0 + 8;
            s_s[2 * q + 0][wp * 32 + r0] = sp[mi][0];
            s_s[2 * q + 1][wp * 32 + r0] = sp[mi][1];
            s_s[2 * q + 0][wp * 32 + r1] = sp[mi][2];
            s_s[2 * q + 1][wp * 32 + r1] = sp[mi][3];
        }
        __syncthreads();

        // 8 warps = 1 warp/head parallel online softmax!
        {
            int idx = kv0 + lane;
            float s = -INFINITY_F;
            if (idx < total_kv) {
                float sum = s_s[wp][0 * 32 + lane] + s_s[wp][1 * 32 + lane] + s_s[wp][2 * 32 + lane] + s_s[wp][3 * 32 + lane]
                          + s_s[wp][4 * 32 + lane] + s_s[wp][5 * 32 + lane] + s_s[wp][6 * 32 + lane] + s_s[wp][7 * 32 + lane];
                s = sum * 0.0625f;
            }
            float m_tile = warp_max(s);
            float m_old = s_m[wp];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = m_old > -1e29f ? __expf(m_old - m_new) : 0.f;
            float p = s > -1e29f ? __expf(s - m_new) : 0.f;
            float l_tile = warp_sum(p);
            s_p[wp][lane] = f2bf(p);
            if (lane == 0) {
                s_m[wp] = m_new;
                s_l[wp] = fmaf(s_l[wp], alpha, l_tile);
                s_alpha[wp] = alpha;
            }
        }

        if constexpr (!KV_Q8) {
            cp_async_wait<0>();
            __syncthreads();
            if (kv0 + 32 < total_kv) issue_bf16(s_K.k, (const bf16*)kc_raw, kv0 + 32);
        } else {
            load_q8(s_V, (const signed char*)vc_raw, vs, kv0);
            __syncthreads();
        }

        // V^T x P^T: [32 x 32] x [32 x 8] -> 2 full m16n8k16 tiles per warp!
        float a0 = s_alpha[2 * q], a1 = s_alpha[2 * q + 1];
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            o_acc[mi][0] *= a0; o_acc[mi][1] *= a1;
            o_acc[mi][2] *= a0; o_acc[mi][3] *= a1;
        }
#pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned b0 = *(const unsigned*)(&s_p[g][k + 2 * q]);
            unsigned b1 = *(const unsigned*)(&s_p[g][k + 8 + 2 * q]);
            int r0 = k + 2 * q, r1 = r0 + 1, r2 = k + 8 + 2 * q, r3 = r2 + 1;
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int c0 = d0 + mi * 16 + g, c1 = c0 + 8;
                unsigned A[4] = {
                    (unsigned)s_V[r0][swiz_hd(r0, c0)] | ((unsigned)s_V[r1][swiz_hd(r1, c0)] << 16),
                    (unsigned)s_V[r0][swiz_hd(r0, c1)] | ((unsigned)s_V[r1][swiz_hd(r1, c1)] << 16),
                    (unsigned)s_V[r2][swiz_hd(r2, c0)] | ((unsigned)s_V[r3][swiz_hd(r3, c0)] << 16),
                    (unsigned)s_V[r2][swiz_hd(r2, c1)] | ((unsigned)s_V[r3][swiz_hd(r3, c1)] << 16),
                };
                mma_bf16(o_acc[mi], A, b0, b1);
            }
        }
        if constexpr (!KV_Q8) {
            if (kv0 + 32 < total_kv) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    float inv_l0 = 1.f / s_l[2 * q], inv_l1 = 1.f / s_l[2 * q + 1];
    int h0 = kh * 8 + 2 * q, h1 = h0 + 1;
#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int col = d0 + mi * 16 + g + 8 * i;
            float gv0 = sigm(qkv[(size_t)r * qkv_stride + h0 * 2 * HD + HD + col]);
            float gv1 = sigm(qkv[(size_t)r * qkv_stride + h1 * 2 * HD + HD + col]);
            s_K.o[2 * q + 0][col] = o_acc[mi][2 * i + 0] * inv_l0 * gv0;
            s_K.o[2 * q + 1][col] = o_acc[mi][2 * i + 1] * inv_l1 * gv1;
        }
    }
    __syncthreads();
    for (int i = wp; i < 8 * 2; i += 8) {
        int hh = i >> 1, half = i & 1;
        float4 fv = *(const float4*)(&s_K.o[hh][half * 128 + lane * 4]);
        *(float4*)(out + ((size_t)r * NH + kh * 8 + hh) * HD + half * 128 + lane * 4) = fwht128_warp(fv);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) attn_prefill_qsa_bf16(
    const float* qs, const bf16* kc, const bf16* vc,
    const half_t* ks, const half_t* vs,
    const float* qkv, int qkv_stride, const int* pf_sel,
    float* __restrict__ out, const int* pp, int T) {
    attn_prefill_qsa_impl<false>(qs, kc, vc, ks, vs, qkv, qkv_stride, pf_sel, out, pp, T);
}

extern "C" __global__ void __launch_bounds__(256, 2) attn_prefill_qsa_q8(
    const float* qs, const signed char* kc, const signed char* vc,
    const half_t* ks, const half_t* vs,
    const float* qkv, int qkv_stride, const int* pf_sel,
    float* __restrict__ out, const int* pp, int T) {
    attn_prefill_qsa_impl<true>(qs, kc, vc, ks, vs, qkv, qkv_stride, pf_sel, out, pp, T);
}

// ---- Router (256) + Shared Gate (1) + Warp TopK-8 + Expert Grouping (+ 任意 FWHT128/Q8 融合!) ----
template <bool MULTI, bool FUSE_Q8 = false, bool XR_F16 = false>
__device__ __forceinline__ void router_topk_sort_impl(const bf16* w, const float* x,
                                                      int* __restrict__ ids, float* __restrict__ wts, float* __restrict__ sg_out,
                                                      int* __restrict__ order, int* __restrict__ off, int* __restrict__ act_list, int* __restrict__ act_cnt,
                                                      unsigned* __restrict__ done, float* __restrict__ part, int n,
                                                      void* __restrict__ xr_out, unsigned* __restrict__ xq_out, float2* __restrict__ xss_out) {
    __shared__ float red[2][3][32][4];
    __shared__ float rls[NB][NEXP];
    __shared__ int cnt[NEXP], at[NEXP];
    __shared__ bool last;
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    int bid = blockIdx.x, mt = bid & 7, ks = bid >> 3;
    int r0 = mt * 32, k0 = ks * 512;
    for (int i = tid * 128; i < 32 * 512 * 2; i += 256 * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"((const u8*)(w + (size_t)r0 * D) + k0 * 2 + (i / 1024) * (D * 2) + (i % 1024)));
    PDL_WAIT();
    PDL_LAUNCH();

    if constexpr (!MULTI) {
        const float4* x0 = (const float4*)(x + k0 + lane * 8);
        const float4* x1 = (const float4*)(x + k0 + (32 + lane) * 8);
        float4 p0 = x0[0], p1 = x0[1], q0 = x1[0], q1 = x1[1];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = r0 + wp * 4 + i;
            const uint4* wr = (const uint4*)(w + (size_t)row * D + k0);
            uint4 v0 = __ldg(wr + lane), v1 = __ldg(wr + 32 + lane);
            float s = bf(v0.x & 0xffffu) * p0.x + bf(v0.x >> 16) * p0.y + bf(v0.y & 0xffffu) * p0.z + bf(v0.y >> 16) * p0.w
                    + bf(v0.z & 0xffffu) * p1.x + bf(v0.z >> 16) * p1.y + bf(v0.w & 0xffffu) * p1.z + bf(v0.w >> 16) * p1.w
                    + bf(v1.x & 0xffffu) * q0.x + bf(v1.x >> 16) * q0.y + bf(v1.y & 0xffffu) * q0.z + bf(v1.y >> 16) * q0.w
                    + bf(v1.z & 0xffffu) * q1.x + bf(v1.z >> 16) * q1.y + bf(v1.w & 0xffffu) * q1.z + bf(v1.w >> 16) * q1.w;
            s = warp_sum(s);
            if (lane == 0) part[(size_t)ks * (NEXP + 1) + row] = s;
        }
        if (mt == 0 && wp == 0) {
            const uint4* wr = (const uint4*)(w + (size_t)NEXP * D + k0);
            uint4 v0 = __ldg(wr + lane), v1 = __ldg(wr + 32 + lane);
            float s = bf(v0.x & 0xffffu) * p0.x + bf(v0.x >> 16) * p0.y + bf(v0.y & 0xffffu) * p0.z + bf(v0.y >> 16) * p0.w
                    + bf(v0.z & 0xffffu) * p1.x + bf(v0.z >> 16) * p1.y + bf(v0.w & 0xffffu) * p1.z + bf(v0.w >> 16) * p1.w
                    + bf(v1.x & 0xffffu) * q0.x + bf(v1.x >> 16) * q0.y + bf(v1.y & 0xffffu) * q0.z + bf(v1.y >> 16) * q0.w
                    + bf(v1.z & 0xffffu) * q1.x + bf(v1.z >> 16) * q1.y + bf(v1.w & 0xffffu) * q1.z + bf(v1.w >> 16) * q1.w;
            s = warp_sum(s);
            if (lane == 0) part[(size_t)ks * (NEXP + 1) + NEXP] = s;
        }
    } else {
        // Tensor Core mma_bf16 + split2 (f32 精度)! 8 warps = 2 M=16 タイル x 4 K=128 分割
        int g = lane >> 2, q = lane & 3, wm = wp >> 2, wk = wp & 3, rm = r0 + wm * 16, kb = k0 + wk * 128;
        bool tok = g < n;
        float c[4] = {};
        for (int dk = 0; dk < 128; dk += 64) {
            const float* xr = x + (size_t)(tok ? g : 0) * D + kb + dk + 16 * q;
#pragma unroll
            for (int hs = 0; hs < 2; hs++) {
                uint4 aw0 = __ldg((const uint4*)(w + (size_t)(rm + g) * D + kb + dk + 16 * q + hs * 8));
                uint4 aw1 = __ldg((const uint4*)(w + (size_t)(rm + g + 8) * D + kb + dk + 16 * q + hs * 8));
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    float4 xv = tok ? *(const float4*)(xr + hs * 8 + 4 * p) : make_float4(0.f, 0.f, 0.f, 0.f);
                    unsigned hi0, lo0, hi1, lo1;
                    split2_bf(xv.x, xv.y, hi0, lo0);
                    split2_bf(xv.z, xv.w, hi1, lo1);
                    unsigned A[4] = {(&aw0.x)[2 * p], (&aw1.x)[2 * p], (&aw0.x)[2 * p + 1], (&aw1.x)[2 * p + 1]};
                    mma_bf16(c, A, hi0, hi1);
                    mma_bf16(c, A, lo0, lo1);
                }
            }
        }
        if (wk) {
#pragma unroll
            for (int i = 0; i < 4; i++) red[wm][wk - 1][lane][i] = c[i];
        }
        __syncthreads();
        if (!wk) {
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int tt = 2 * q + j;
                    if (tt < n) {
                        float v = c[2 * i + j] + red[wm][0][lane][2 * i + j] + red[wm][1][lane][2 * i + j] + red[wm][2][lane][2 * i + j];
                        part[((size_t)ks * n + tt) * (NEXP + 1) + rm + g + 8 * i] = v;
                    }
                }
        }
        if (mt == 0 && wp == 0) {
            const uint4* wr = (const uint4*)(w + (size_t)NEXP * D + k0);
            uint4 v0 = __ldg(wr + lane), v1 = __ldg(wr + 32 + lane);
            for (int t = 0; t < n; t++) {
                const float4* x0 = (const float4*)(x + (size_t)t * D + k0 + lane * 8);
                const float4* x1 = (const float4*)(x + (size_t)t * D + k0 + (32 + lane) * 8);
                float4 p0 = x0[0], p1 = x0[1], q0 = x1[0], q1 = x1[1];
                float s = bf(v0.x & 0xffffu) * p0.x + bf(v0.x >> 16) * p0.y + bf(v0.y & 0xffffu) * p0.z + bf(v0.y >> 16) * p0.w
                        + bf(v0.z & 0xffffu) * p1.x + bf(v0.z >> 16) * p1.y + bf(v0.w & 0xffffu) * p1.z + bf(v0.w >> 16) * p1.w
                        + bf(v1.x & 0xffffu) * q0.x + bf(v1.x >> 16) * q0.y + bf(v1.y & 0xffffu) * q0.z + bf(v1.y >> 16) * q0.w
                        + bf(v1.z & 0xffffu) * q1.x + bf(v1.z >> 16) * q1.y + bf(v1.w & 0xffffu) * q1.z + bf(v1.w >> 16) * q1.w;
                s = warp_sum(s);
                if (lane == 0) part[((size_t)ks * n + t) * (NEXP + 1) + NEXP] = s;
            }
        }
    }

    if constexpr (FUSE_Q8) {
        if (bid < D / 128) {
            if constexpr (!MULTI) {
                if (wp == 0) {
                    size_t off_x = (size_t)bid * 128 + lane * 4;
                    float4 fv = fwht128_warp(*(const float4*)(x + off_x));
                    if (xr_out) *(float4*)((float*)xr_out + off_x) = fv;
                    quant_q8_128_warp(fv, xq_out + bid * 32, xss_out + bid * 2, lane);
                }
            } else {
                if (wp < n) {
                    size_t off_x = (size_t)wp * D + bid * 128 + lane * 4;
                    float4 fv = fwht128_warp(*(const float4*)(x + off_x));
                    if (xr_out) {
                        if constexpr (XR_F16) {
                            *(uint2*)((unsigned*)xr_out + (off_x >> 1)) = make_uint2(h2pack(fv.x, fv.y), h2pack(fv.z, fv.w));
                        } else {
                            *(float4*)((float*)xr_out + off_x) = fv;
                        }
                    }
                    quant_q8_128_warp(fv, xq_out + (size_t)wp * (D / 4) + bid * 32, xss_out + (size_t)wp * (D / 64) + bid * 2, lane);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == 31u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) *done = 0;

    for (int t = 0; t < n; t++) {
        rls[t][tid] = __ldcg(part + (0 * n + t) * (NEXP + 1) + tid) + __ldcg(part + (1 * n + t) * (NEXP + 1) + tid)
                    + __ldcg(part + (2 * n + t) * (NEXP + 1) + tid) + __ldcg(part + (3 * n + t) * (NEXP + 1) + tid);
    }
    if (tid < n) {
        sg_out[tid] = __ldcg(part + (0 * n + tid) * (NEXP + 1) + NEXP) + __ldcg(part + (1 * n + tid) * (NEXP + 1) + NEXP)
                    + __ldcg(part + (2 * n + tid) * (NEXP + 1) + NEXP) + __ldcg(part + (3 * n + tid) * (NEXP + 1) + NEXP);
    }
    if constexpr (MULTI) cnt[tid] = 0;
    __syncthreads();

    if (wp < n) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = rls[wp][lane * 8 + j];
        float bv[TOPK]; int bi[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
            float lm = -INFINITY_F; int li = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) if (v[j] > lm) { lm = v[j]; li = lane * 8 + j; }
            float gm = lm; int gi = li;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float vm = __shfl_xor_sync(0xffffffffu, gm, o);
                int vi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (vm > gm || (vm == gm && vi < gi)) { gm = vm; gi = vi; }
            }
            bv[k] = gm; bi[k] = gi;
            if ((gi >> 3) == lane) v[gi & 7] = -INFINITY_F;
        }
        if (lane == 0) {
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < TOPK; k++) sum += __expf(bv[k] - bv[0]);
            float inv_sum = rcp_fast(sum);
#pragma unroll
            for (int k = 0; k < TOPK; k++) { ids[wp * TOPK + k] = bi[k]; wts[wp * TOPK + k] = __expf(bv[k] - bv[0]) * inv_sum; }
        }
    }
    if constexpr (!MULTI) return;
    __syncthreads();
    int total = n * TOPK;
    if (tid < total) atomicAdd(&cnt[ids[tid]], 1);
    __syncthreads();
    if (wp == 0) {
        // cnt >= 2 の重い expert を act_list の先頭に並べて MoE の末尾 wave 遅延を解消!
        int e0 = lane * 8, cv[8], cs = 0, ch = 0, cl = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            cv[j] = cnt[e0 + j];
            cs += cv[j];
            ch += (cv[j] >= 2);
            cl += (cv[j] == 1);
        }
        int ss = cs, sh = ch, sl = cl;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int ps = __shfl_up_sync(0xffffffffu, ss, o);
            int ph = __shfl_up_sync(0xffffffffu, sh, o);
            int pl = __shfl_up_sync(0xffffffffu, sl, o);
            if (lane >= o) { ss += ps; sh += ph; sl += pl; }
        }
        int total_h = __shfl_sync(0xffffffffu, sh, 31);
        int bs = ss - cs, bh = sh - ch, bl = total_h + sl - cl;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            off[e0 + j] = at[e0 + j] = bs;
            bs += cv[j];
            if (cv[j] >= 2) act_list[bh++] = e0 + j;
            else if (cv[j] == 1) act_list[bl++] = e0 + j;
        }
        if (lane == 31) { off[NEXP] = ss; *act_cnt = total_h + sl; }
    }
    __syncthreads();
    if (tid < total) order[atomicAdd(&at[ids[tid]], 1)] = tid;
}

extern "C" __global__ void __launch_bounds__(256) router_topk_n1(const bf16* w, const float* x, int* ids, float* wts, float* sg_out, unsigned* done, float* part) {
    router_topk_sort_impl<false, false, false>(w, x, ids, wts, sg_out, nullptr, nullptr, nullptr, nullptr, done, part, 1, nullptr, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(256) router_topk_sort(const bf16* w, const float* x, int* ids, float* wts, float* sg_out,
                                                                   int* order, int* off, int* act_list, int* act_cnt, unsigned* done, float* part, int n) {
    router_topk_sort_impl<true, false, false>(w, x, ids, wts, sg_out, order, off, act_list, act_cnt, done, part, n, nullptr, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(256) router_topk_n1_fused(const bf16* w, const float* x, int* ids, float* wts, float* sg_out,
                                                                       unsigned* done, float* part, float* xr, unsigned* xq, float2* xss) {
    router_topk_sort_impl<false, true, false>(w, x, ids, wts, sg_out, nullptr, nullptr, nullptr, nullptr, done, part, 1, xr, xq, xss);
}
extern "C" __global__ void __launch_bounds__(256) router_topk_sort_fused(const bf16* w, const float* x, int* ids, float* wts, float* sg_out,
                                                                         int* order, int* off, int* act_list, int* act_cnt, unsigned* done, float* part, int n,
                                                                         unsigned* xr_h2, unsigned* xq, float2* xss) {
    router_topk_sort_impl<true, true, true>(w, x, ids, wts, sg_out, order, off, act_list, act_cnt, done, part, n, xr_h2, xq, xss);
}

// Prefill バッチ Router GEMM (mma_bf16 + split2 で厳密 f32 精度, grid = (ceil(T/32), 16), block = 128)
extern "C" __global__ void __launch_bounds__(128, 4) router_gemm_pf(const bf16* w, const float* x,
                                                                    float* __restrict__ rls, int T) {
    __shared__ float red[3][32][16];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int t0 = blockIdx.x * 32, r0 = blockIdx.y * 16;
    if (blockIdx.x == 0) {
        int nl = 16 * D * 2 / 128;
        for (int i = tid; i < nl; i += 128) asm volatile("prefetch.global.L2 [%0];" :: "l"((const u8*)(w + (size_t)r0 * D) + i * 128));
    }
    PDL();
    float c[4][4] = {};
    for (int k = wp * 64; k < D; k += 256) {
#pragma unroll
        for (int hs = 0; hs < 2; hs++) {
            uint4 aw0 = __ldg((const uint4*)(w + (size_t)(r0 + g) * D + k + 16 * q + hs * 8));
            uint4 aw1 = __ldg((const uint4*)(w + (size_t)(r0 + g + 8) * D + k + 16 * q + hs * 8));
#pragma unroll
            for (int p = 0; p < 2; p++) {
                unsigned A[4] = {(&aw0.x)[2 * p], (&aw1.x)[2 * p], (&aw0.x)[2 * p + 1], (&aw1.x)[2 * p + 1]};
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    if (t0 + nt * 8 < T) {
                        int tb = t0 + nt * 8 + g;
                        float4 xv = tb < T ? *(const float4*)(x + (size_t)tb * D + k + 16 * q + hs * 8 + 4 * p) : make_float4(0.f, 0.f, 0.f, 0.f);
                        unsigned hi0, lo0, hi1, lo1;
                        split2_bf(xv.x, xv.y, hi0, lo0);
                        split2_bf(xv.z, xv.w, hi1, lo1);
                        mma_bf16(c[nt], A, hi0, hi1);
                        mma_bf16(c[nt], A, lo0, lo1);
                    }
                }
            }
        }
    }
    if (wp) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) red[wp - 1][lane][nt * 4 + i] = c[nt][i];
    }
    __syncthreads();
    if (wp == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            if (t0 + nt * 8 >= T) break;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int r = r0 + g + 8 * i;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int tt = t0 + nt * 8 + 2 * q + j;
                    if (tt < T) {
                        int idx = nt * 4 + 2 * i + j;
                        float v = c[nt][2 * i + j] + red[0][lane][idx] + red[1][lane][idx] + red[2][lane][idx];
                        rls[(size_t)tt * (NEXP + 1) + r] = v;
                    }
                }
            }
        }
    }
    if (blockIdx.y == 0) {
        const uint4* wr = (const uint4*)(w + (size_t)NEXP * D);
        for (int dt = wp; dt < 32; dt += 4) {
            int tt = t0 + dt;
            if (tt >= T) continue;
            float s = 0.f;
            for (int i = lane; i < D / 8; i += 32) {
                uint4 v = __ldg(wr + i);
                const float4* xx = (const float4*)(x + (size_t)tt * D + i * 8);
                float4 a = xx[0], b = xx[1];
                s += bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w
                   + bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w;
            }
            s = warp_sum(s);
            if (lane == 0) rls[(size_t)tt * (NEXP + 1) + NEXP] = s;
        }
    }
}

// Prefill マルチブロック TopK-8 (grid = ceil(T/8), block = 256 -> 全 36 SM フル並列!)
extern "C" __global__ void __launch_bounds__(256) router_topk_pf(const float* rls,
                                                                 int* __restrict__ ids, float* __restrict__ wts,
                                                                 float* __restrict__ sg_out, int T) {
    PDL();
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int t = blockIdx.x * 8 + wp;
    if (t >= T) return;
    const float* row = rls + (size_t)t * (NEXP + 1);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = row[lane * 8 + j];
    float bv[TOPK]; int bi[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float lm = -INFINITY_F; int li = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) if (v[j] > lm) { lm = v[j]; li = lane * 8 + j; }
        float gm = lm; int gi = li;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0xffffffffu, gm, o);
            int vi = __shfl_xor_sync(0xffffffffu, gi, o);
            if (vm > gm || (vm == gm && vi < gi)) { gm = vm; gi = vi; }
        }
        bv[k] = gm; bi[k] = gi;
        if ((gi >> 3) == lane) v[gi & 7] = -INFINITY_F;
    }
    if (lane == 0) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; k++) sum += __expf(bv[k] - bv[0]);
#pragma unroll
        for (int k = 0; k < TOPK; k++) { ids[t * TOPK + k] = bi[k]; wts[t * TOPK + k] = __expf(bv[k] - bv[0]) / sum; }
        sg_out[t] = row[NEXP];
    }
}

// Prefill Expert Grouping + PF_MT=64 タスクリスト生成 (grid = 1, block = 256)
// ゼロ atomic の 8-warp 連続スライス決定論的スキャッタ (各 expert 内で厳密昇順トークン順 -> L1/L2 局所性向上 & 100% 決定論!) + 3-tier 降順タスク優先度!
extern "C" __global__ void __launch_bounds__(256) router_sort_pf(const int* ids,
                                                                 int* __restrict__ order, int* __restrict__ off,
                                                                 int* __restrict__ task_e, int* __restrict__ task_beg,
                                                                 int* __restrict__ task_cnt, int* __restrict__ ntasks, int T) {
    PDL();
    __shared__ unsigned short wcnt[8][NEXP]; // 4,096 B
    __shared__ int cnt[NEXP], off_s[NEXP];   // 2,048 B
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int w = 0; w < 8; w++) wcnt[w][tid] = 0;
    __syncthreads();

    int total = T * TOPK;
    int chunk = (total + 7) >> 3;
    int w_beg = min(wp * chunk, total);
    int w_end = min(w_beg + chunk, total);
    for (int base = w_beg; base < w_end; base += 32) {
        int i = base + lane;
        int e = (i < w_end) ? ids[i] : -1;
        unsigned m = __match_any_sync(0xffffffffu, e);
        if (i < w_end && lane == (__ffs(m) - 1)) {
            wcnt[wp][e] += (unsigned short)__popc(m);
        }
        __syncwarp();
    }
    __syncthreads();

    int pfx = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) {
        int c = (int)wcnt[w][tid];
        wcnt[w][tid] = (unsigned short)pfx;
        pfx += c;
    }
    cnt[tid] = pfx;
    __syncthreads();

    if (wp == 0) {
        int e0 = lane * 8, cv[8], cs = 0, ct0 = 0, ct1 = 0, ct2 = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int c = cnt[e0 + j];
            cv[j] = c;
            cs += c;
            for (int d = 0; d < c; d += PF_MT) {
                int tc = min(PF_MT, c - d);
                if (tc > 32) ct0++;
                else if (tc > 16) ct1++;
                else ct2++;
            }
        }
        int ss = cs, s0 = ct0, s1 = ct1, s2 = ct2;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int ps = __shfl_up_sync(0xffffffffu, ss, o);
            int p0 = __shfl_up_sync(0xffffffffu, s0, o);
            int p1 = __shfl_up_sync(0xffffffffu, s1, o);
            int p2 = __shfl_up_sync(0xffffffffu, s2, o);
            if (lane >= o) { ss += ps; s0 += p0; s1 += p1; s2 += p2; }
        }
        int tot0 = __shfl_sync(0xffffffffu, s0, 31);
        int tot1 = __shfl_sync(0xffffffffu, s1, 31);
        int bs = ss - cs;
        int b0 = s0 - ct0;
        int b1 = tot0 + (s1 - ct1);
        int b2 = tot0 + tot1 + (s2 - ct2);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int c = cv[j];
            off[e0 + j] = off_s[e0 + j] = bs;
            for (int d = 0; d < c; d += PF_MT) {
                int tc = min(PF_MT, c - d);
                int bt = (tc > 32) ? b0++ : (tc > 16 ? b1++ : b2++);
                task_e[bt] = e0 + j;
                task_beg[bt] = bs + d;
                task_cnt[bt] = tc;
            }
            bs += c;
        }
        if (lane == 31) { off[NEXP] = ss; *ntasks = tot0 + tot1 + s2; }
    }
    __syncthreads();

    int base_e = off_s[tid];
#pragma unroll
    for (int w = 0; w < 8; w++) wcnt[w][tid] = (unsigned short)(base_e + (int)wcnt[w][tid]);
    __syncthreads();

    for (int base = w_beg; base < w_end; base += 32) {
        int i = base + lane;
        int e = (i < w_end) ? ids[i] : -1;
        unsigned m = __match_any_sync(0xffffffffu, e);
        int ldr = __ffs(m) - 1;
        int wpos = 0;
        if (i < w_end && lane == ldr) {
            wpos = (int)wcnt[wp][e];
            wcnt[wp][e] = (unsigned short)(wpos + __popc(m));
        }
        wpos = __shfl_sync(0xffffffffu, wpos, ldr);
        if (i < w_end) {
            int rank = __popc(m & ((1u << lane) - 1u));
            order[wpos + rank] = i;
        }
    }
}

// Prefill バッチ TopK-8 + Expert Grouping 互換ラッパ (grid = 1, block = 256)
extern "C" __global__ void __launch_bounds__(256) router_topk_sort_pf(const float* rls,
                                                                      int* __restrict__ ids, float* __restrict__ wts, float* __restrict__ sg_out,
                                                                      int* __restrict__ order, int* __restrict__ off,
                                                                      int* __restrict__ task_e, int* __restrict__ task_beg,
                                                                      int* __restrict__ task_cnt, int* __restrict__ ntasks, int T) {
    PDL();
    __shared__ int cnt[NEXP], at[NEXP];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    for (int t = wp; t < T; t += 8) {
        const float* row = rls + (size_t)t * (NEXP + 1);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = row[lane * 8 + j];
        float bv[TOPK]; int bi[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
            float lm = -INFINITY_F; int li = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) if (v[j] > lm) { lm = v[j]; li = lane * 8 + j; }
            float gm = lm; int gi = li;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float vm = __shfl_xor_sync(0xffffffffu, gm, o);
                int vi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (vm > gm || (vm == gm && vi < gi)) { gm = vm; gi = vi; }
            }
            bv[k] = gm; bi[k] = gi;
            if ((gi >> 3) == lane) v[gi & 7] = -INFINITY_F;
        }
        if (lane == 0) {
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < TOPK; k++) sum += __expf(bv[k] - bv[0]);
#pragma unroll
            for (int k = 0; k < TOPK; k++) { ids[t * TOPK + k] = bi[k]; wts[t * TOPK + k] = __expf(bv[k] - bv[0]) / sum; }
            sg_out[t] = row[NEXP];
        }
    }
    cnt[tid] = 0;
    __syncthreads();
    int total = T * TOPK;
    for (int i = tid; i < total; i += 256) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (wp == 0) {
        int e0 = lane * 8, cv[8], cs = 0, ct = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            cv[j] = cnt[e0 + j];
            cs += cv[j];
            ct += (cv[j] + PF_MT - 1) / PF_MT;
        }
        int ss = cs, st = ct;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int ps = __shfl_up_sync(0xffffffffu, ss, o);
            int pt = __shfl_up_sync(0xffffffffu, st, o);
            if (lane >= o) { ss += ps; st += pt; }
        }
        int bs = ss - cs, bt = st - ct;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int c = cv[j];
            off[e0 + j] = at[e0 + j] = bs;
            for (int d = 0; d < c; d += PF_MT) {
                task_e[bt] = e0 + j;
                task_beg[bt] = bs + d;
                task_cnt[bt] = min(PF_MT, c - d);
                bt++;
            }
            bs += c;
        }
        if (lane == 31) { off[NEXP] = ss; *ntasks = st; }
    }
    __syncthreads();
    for (int i = tid; i < total; i += 256) order[atomicAdd(&at[ids[i]], 1)] = i;
}

// ---- MoE 4 形式 (Split-K + ld.global.cs + 全4形式 2段パイプライン + 均一 L1 __ldg + レジスタ r_acc[4], スピル 0 B!) ----

__device__ __forceinline__ unsigned apply_sign4(unsigned mag, unsigned s4) {
    unsigned nz = ((mag + 0x7f7f7f7fu) & 0x80808080u) >> 7;
    unsigned sm = (((s4 * 0x00204081u) & 0x01010101u) & nz);
    return (mag ^ (sm * 0xffu)) + sm;
}

__device__ __forceinline__ unsigned s15_w1(uint2 e0, uint2 e1) {
    return __byte_perm(e0.y, e1.x, 0x6540u);
}
__device__ __forceinline__ unsigned s15_w2(uint2 e1, uint2 e2) {
    return __byte_perm(__byte_perm(e1.x, e1.y, 0x0043u), e2.x, 0x5410u);
}
__device__ __forceinline__ unsigned s15_w3(uint2 e2, uint2 e3) {
    return __byte_perm(__byte_perm(e2.x, e2.y, 0x0432u), e3.x, 0x4210u);
}
__device__ __forceinline__ unsigned s15_w4(uint2 e3) {
    return __byte_perm(e3.x, e3.y, 0x4321u);
}

__device__ __forceinline__ int s15_dp4a5_reg(unsigned w, const uint2* lut,
                                             unsigned x0, unsigned x1, unsigned x2, unsigned x3, unsigned x4, int ig) {
    uint2 e0 = lut[w & 0xffu], e1 = lut[(w >> 8) & 0xffu], e2 = lut[(w >> 16) & 0xffu], e3 = lut[w >> 24];
    ig = __dp4a((int)e0.x, (int)x0, ig);
    ig = __dp4a((int)s15_w1(e0, e1), (int)x1, ig);
    ig = __dp4a((int)s15_w2(e1, e2), (int)x2, ig);
    ig = __dp4a((int)s15_w3(e2, e3), (int)x3, ig);
    ig = __dp4a((int)s15_w4(e3), (int)x4, ig);
    return ig;
}

template <int XQS, int NG>
__device__ __forceinline__ void group16_dp4a_multi_reg(
    const unsigned qw[16], const unsigned* xq, const float2* xss,
    const int s_tok[NB], int gi, float wsc, float half_f, int cnt,
    float r_acc[4], float s_acc[4][128]) {
    int base = gi * 16;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        if (c < cnt) {
            int tok = s_tok[c];
            const uint4* xp = (const uint4*)(xq + (size_t)tok * XQS + base);
            int ig = 0;
            uint4 x0 = xp[0];
            ig = __dp4a((int)qw[0],  (int)x0.x, ig); ig = __dp4a((int)qw[1],  (int)x0.y, ig);
            ig = __dp4a((int)qw[2],  (int)x0.z, ig); ig = __dp4a((int)qw[3],  (int)x0.w, ig);
            uint4 x1 = xp[1];
            ig = __dp4a((int)qw[4],  (int)x1.x, ig); ig = __dp4a((int)qw[5],  (int)x1.y, ig);
            ig = __dp4a((int)qw[6],  (int)x1.z, ig); ig = __dp4a((int)qw[7],  (int)x1.w, ig);
            uint4 x2 = xp[2];
            ig = __dp4a((int)qw[8],  (int)x2.x, ig); ig = __dp4a((int)qw[9],  (int)x2.y, ig);
            ig = __dp4a((int)qw[10], (int)x2.z, ig); ig = __dp4a((int)qw[11], (int)x2.w, ig);
            uint4 x3 = xp[3];
            ig = __dp4a((int)qw[12], (int)x3.x, ig); ig = __dp4a((int)qw[13], (int)x3.y, ig);
            ig = __dp4a((int)qw[14], (int)x3.z, ig); ig = __dp4a((int)qw[15], (int)x3.w, ig);
            float2 xs = xss[(size_t)tok * NG + gi];
            r_acc[c] += (half_f == 0.f ? (float)ig : ((float)ig - half_f * xs.y)) * (wsc * xs.x);
        }
    }
    if (cnt > 4) {
        int tid = threadIdx.x;
#pragma unroll 1
        for (int c = 4; c < cnt; c++) {
            int tok = s_tok[c];
            const uint4* xp = (const uint4*)(xq + (size_t)tok * XQS + base);
            int ig = 0;
            uint4 x0 = xp[0];
            ig = __dp4a((int)qw[0],  (int)x0.x, ig); ig = __dp4a((int)qw[1],  (int)x0.y, ig);
            ig = __dp4a((int)qw[2],  (int)x0.z, ig); ig = __dp4a((int)qw[3],  (int)x0.w, ig);
            uint4 x1 = xp[1];
            ig = __dp4a((int)qw[4],  (int)x1.x, ig); ig = __dp4a((int)qw[5],  (int)x1.y, ig);
            ig = __dp4a((int)qw[6],  (int)x1.z, ig); ig = __dp4a((int)qw[7],  (int)x1.w, ig);
            uint4 x2 = xp[2];
            ig = __dp4a((int)qw[8],  (int)x2.x, ig); ig = __dp4a((int)qw[9],  (int)x2.y, ig);
            ig = __dp4a((int)qw[10], (int)x2.z, ig); ig = __dp4a((int)qw[11], (int)x2.w, ig);
            uint4 x3 = xp[3];
            ig = __dp4a((int)qw[12], (int)x3.x, ig); ig = __dp4a((int)qw[13], (int)x3.y, ig);
            ig = __dp4a((int)qw[14], (int)x3.z, ig); ig = __dp4a((int)qw[15], (int)x3.w, ig);
            float2 xs = xss[(size_t)tok * NG + gi];
            s_acc[c - 4][tid] += (half_f == 0.f ? (float)ig : ((float)ig - half_f * xs.y)) * (wsc * xs.x);
        }
    }
}

__device__ __forceinline__ void s15_unpack5(unsigned w, const uint2* lut, unsigned* dst) {
    uint2 e0 = lut[w & 0xffu], e1 = lut[(w >> 8) & 0xffu], e2 = lut[(w >> 16) & 0xffu], e3 = lut[w >> 24];
    dst[0] = e0.x;
    dst[1] = s15_w1(e0, e1);
    dst[2] = s15_w2(e1, e2);
    dst[3] = s15_w3(e2, e3);
    dst[4] = s15_w4(e3);
}

// 1 行 x 1 トークン (Split-K 対応 + uint4 xsb + __byte_perm S1.5 + 任意 Pre-PDL 先読み!)
template <int ROWS, int COLS, int NSB_LOOP, bool PRE_PDL = false>
__device__ __forceinline__ float exp_dot_n1_sb(int code, const u8* data, int row, const uint2* lut,
                                               const unsigned* xq_row, const float2* xs_row, int sb_beg) {
    constexpr int NSB = COLS / 256, NG = COLS / 64, NG_LOOP = NSB_LOOP * 4;
    float acc = 0.f;

    if (code == 1) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 52;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* p012 = (const uint4*)data;
        const unsigned* p3 = (const unsigned*)(data + (size_t)NSB * 3 * ROWS * 16);
        uint4 nc0 = ld_cs_u4(p012 + (size_t)(sb_beg * 3 + 0) * ROWS + row);
        uint4 nc1 = ld_cs_u4(p012 + (size_t)(sb_beg * 3 + 1) * ROWS + row);
        uint4 nc2 = ld_cs_u4(p012 + (size_t)(sb_beg * 3 + 2) * ROWS + row);
        unsigned nu12 = ld_cs_u1(p3 + (size_t)sb_beg * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        unsigned nup = (unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 0) * ROWS + row)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 1) * ROWS + row) << 8)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 2) * ROWS + row) << 16)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 3) * ROWS + row) << 24);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int ls = 0; ls < NSB_LOOP; ls++) {
            int s = sb_beg + ls;
            uint4 c0 = nc0, c1 = nc1, c2 = nc2; unsigned u12 = nu12, up = nup; float d = nd;
            if constexpr (NSB_LOOP > 1) {
                if (ls + 1 < NSB_LOOP) {
                    int ns = s + 1;
                    nc0 = ld_cs_u4(p012 + (size_t)(ns * 3 + 0) * ROWS + row);
                    nc1 = ld_cs_u4(p012 + (size_t)(ns * 3 + 1) * ROWS + row);
                    nc2 = ld_cs_u4(p012 + (size_t)(ns * 3 + 2) * ROWS + row);
                    nu12 = ld_cs_u1(p3 + (size_t)ns * ROWS + row);
                    nd = h2f(ld_cs_u16(d_plane + (size_t)ns * ROWS + row)) * (1.f / 255.f);
                    nup = (unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 0) * ROWS + row)
                        | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 1) * ROWS + row) << 8)
                        | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 2) * ROWS + row) << 16)
                        | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 3) * ROWS + row) << 24);
                }
            }
            const uint4* xp = (const uint4*)(xq_row + s * 64);

            uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            int ig = s15_dp4a5_reg(c0.x, lut, x0.x, x0.y, x0.z, x0.w, x1.x, 0);
            ig = s15_dp4a5_reg(c0.y, lut, x1.y, x1.z, x1.w, x2.x, x2.y, ig);
            ig = s15_dp4a5_reg(c0.z, lut, x2.z, x2.w, x3.x, x3.y, x3.z, ig);
            uint2 e12 = lut[c0.w & 0xffu];
            ig = __dp4a((int)e12.x, (int)x3.w, ig);
            acc += (float)ig * (d * (float)(up & 0xffu) * xs_row[s * 4 + 0].x);

            x0 = xp[4]; x1 = xp[5]; x2 = xp[6]; x3 = xp[7];
            uint2 e13 = lut[(c0.w >> 8) & 0xffu], e14 = lut[(c0.w >> 16) & 0xffu], e15 = lut[c0.w >> 24];
            ig = __dp4a((int)s15_w1(e12, e13), (int)x0.x, 0);
            ig = __dp4a((int)s15_w2(e13, e14), (int)x0.y, ig);
            ig = __dp4a((int)s15_w3(e14, e15), (int)x0.z, ig);
            ig = __dp4a((int)s15_w4(e15), (int)x0.w, ig);
            ig = s15_dp4a5_reg(c1.x, lut, x1.x, x1.y, x1.z, x1.w, x2.x, ig);
            ig = s15_dp4a5_reg(c1.y, lut, x2.y, x2.z, x2.w, x3.x, x3.y, ig);
            uint2 e24 = lut[c1.z & 0xffu], e25 = lut[(c1.z >> 8) & 0xffu];
            ig = __dp4a((int)e24.x, (int)x3.z, ig);
            ig = __dp4a((int)s15_w1(e24, e25), (int)x3.w, ig);
            acc += (float)ig * (d * (float)((up >> 8) & 0xffu) * xs_row[s * 4 + 1].x);

            x0 = xp[8]; x1 = xp[9]; x2 = xp[10]; x3 = xp[11];
            uint2 e26 = lut[(c1.z >> 16) & 0xffu], e27 = lut[c1.z >> 24];
            ig = __dp4a((int)s15_w2(e25, e26), (int)x0.x, 0);
            ig = __dp4a((int)s15_w3(e26, e27), (int)x0.y, ig);
            ig = __dp4a((int)s15_w4(e27), (int)x0.z, ig);
            ig = s15_dp4a5_reg(c1.w, lut, x0.w, x1.x, x1.y, x1.z, x1.w, ig);
            ig = s15_dp4a5_reg(c2.x, lut, x2.x, x2.y, x2.z, x2.w, x3.x, ig);
            uint2 e36 = lut[c2.y & 0xffu], e37 = lut[(c2.y >> 8) & 0xffu], e38 = lut[(c2.y >> 16) & 0xffu];
            ig = __dp4a((int)e36.x, (int)x3.y, ig);
            ig = __dp4a((int)s15_w1(e36, e37), (int)x3.z, ig);
            ig = __dp4a((int)s15_w2(e37, e38), (int)x3.w, ig);
            acc += (float)ig * (d * (float)((up >> 16) & 0xffu) * xs_row[s * 4 + 2].x);

            x0 = xp[12]; x1 = xp[13]; x2 = xp[14]; x3 = xp[15];
            uint2 e39 = lut[c2.y >> 24];
            ig = __dp4a((int)s15_w3(e38, e39), (int)x0.x, 0);
            ig = __dp4a((int)s15_w4(e39), (int)x0.y, ig);
            ig = s15_dp4a5_reg(c2.z, lut, x0.z, x0.w, x1.x, x1.y, x1.z, ig);
            ig = s15_dp4a5_reg(c2.w, lut, x1.w, x2.x, x2.y, x2.z, x2.w, ig);
            uint2 e48 = lut[u12 & 0xffu], e49 = lut[(u12 >> 8) & 0xffu], e50 = lut[(u12 >> 16) & 0xffu], e51 = lut[u12 >> 24];
            ig = __dp4a((int)e48.x, (int)x3.x, ig);
            ig = __dp4a((int)s15_w1(e48, e49), (int)x3.y, ig);
            ig = __dp4a((int)s15_w2(e49, e50), (int)x3.z, ig);
            ig = __dp4a((int)s15_w3(e50, e51), (int)x3.w, ig);
            acc += (float)ig * (d * (float)(up >> 24) * xs_row[s * 4 + 3].x);
        }
    } else if (code == 7) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 64;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* pp = (const uint4*)data;
        int g0 = sb_beg * 4;
        uint4 np = ld_cs_u4(pp + (size_t)g0 * ROWS + row);
        u8 nu = ld_cs_u8(u_plane + (size_t)g0 * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int lg = 0; lg < NG_LOOP; lg++) {
            int gi = g0 + lg;
            uint4 p = np; u8 uv = nu; float d = nd;
            if (lg + 1 < NG_LOOP) {
                int ng = gi + 1;
                np = ld_cs_u4(pp + (size_t)ng * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ws[4] = {p.x, p.y, p.z, p.w};
            const uint4* xp = (const uint4*)(xq_row + gi * 16);
            int ig = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned u = ws[k];
                uint2 m0 = lut[u & 0xffu]; unsigned sg0 = (u >> 8) & 0xffu;
                uint2 m1 = lut[(u >> 16) & 0xffu]; unsigned sg1 = u >> 24;
                uint4 xv = xp[k];
                ig = __dp4a((int)apply_sign4(m0.x, sg0 & 15u), (int)xv.x, ig);
                ig = __dp4a((int)apply_sign4(m0.y, sg0 >> 4),  (int)xv.y, ig);
                ig = __dp4a((int)apply_sign4(m1.x, sg1 & 15u), (int)xv.z, ig);
                ig = __dp4a((int)apply_sign4(m1.y, sg1 >> 4),  (int)xv.w, ig);
            }
            acc += (float)ig * (d * (float)uv * xs_row[gi].x);
        }
    } else if (code == 3) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 96;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        const uint2* hi_p = (const uint2*)(data + (size_t)NG * ROWS * 16);
        int g0 = sb_beg * 4;
        uint4 nlv = ld_cs_u4(lo_p + (size_t)g0 * ROWS + row);
        uint2 nhv = ld_cs_u2(hi_p + (size_t)g0 * ROWS + row);
        u8 nu = ld_cs_u8(u_plane + (size_t)g0 * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int lg = 0; lg < NG_LOOP; lg++) {
            int gi = g0 + lg;
            uint4 lv = nlv; uint2 hv = nhv; u8 uv = nu; float d = nd;
            if (lg + 1 < NG_LOOP) {
                int ng = gi + 1;
                nlv = ld_cs_u4(lo_p + (size_t)ng * ROWS + row);
                nhv = ld_cs_u2(hi_p + (size_t)ng * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ls[4] = {lv.x, lv.y, lv.z, lv.w}, hs[4] = {hv.x & 0xffffu, hv.x >> 16, hv.y & 0xffffu, hv.y >> 16};
            const uint4* xp = (const uint4*)(xq_row + gi * 16);
            int ig = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned lw = ls[k], hw = hs[k];
                uint4 xv = xp[k];
                ig = __dp4a((int)((lw & 0x03030303u) | ((((hw & 15u) * 0x00204081u) & 0x01010101u) << 2)), (int)xv.x, ig);
                ig = __dp4a((int)(((lw >> 2) & 0x03030303u) | (((((hw >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 2)), (int)xv.y, ig);
                ig = __dp4a((int)(((lw >> 4) & 0x03030303u) | (((((hw >> 8) & 15u) * 0x00204081u) & 0x01010101u) << 2)), (int)xv.z, ig);
                ig = __dp4a((int)(((lw >> 6) & 0x03030303u) | ((((hw >> 12) * 0x00204081u) & 0x01010101u) << 2)), (int)xv.w, ig);
            }
            float2 xs = xs_row[gi];
            acc += ((float)ig - 3.5f * xs.y) * (d * (float)uv * xs.x);
        }
    } else {
        const u8* u_plane = data + (size_t)ROWS * NSB * 128;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        int g0 = sb_beg * 4;
        uint4 nlv0 = ld_cs_u4(lo_p + (size_t)(g0 * 2 + 0) * ROWS + row);
        uint4 nlv1 = ld_cs_u4(lo_p + (size_t)(g0 * 2 + 1) * ROWS + row);
        u8 nu = ld_cs_u8(u_plane + (size_t)g0 * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int lg = 0; lg < NG_LOOP; lg++) {
            int gi = g0 + lg;
            uint4 lv0 = nlv0, lv1 = nlv1; u8 uv = nu; float d = nd;
            if (lg + 1 < NG_LOOP) {
                int ng = gi + 1;
                nlv0 = ld_cs_u4(lo_p + (size_t)(ng * 2 + 0) * ROWS + row);
                nlv1 = ld_cs_u4(lo_p + (size_t)(ng * 2 + 1) * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ls[8] = {lv0.x, lv0.y, lv0.z, lv0.w, lv1.x, lv1.y, lv1.z, lv1.w};
            const uint2* xp = (const uint2*)(xq_row + gi * 16);
            int ig = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint2 xv = xp[k];
                ig = __dp4a((int)(ls[k] & 0x0f0f0f0fu), (int)xv.x, ig);
                ig = __dp4a((int)((ls[k] >> 4) & 0x0f0f0f0fu), (int)xv.y, ig);
            }
            float2 xs = xs_row[gi];
            acc += ((float)ig - 7.5f * xs.y) * (d * (float)uv * xs.x);
        }
    }
    return acc;
}

// 1 行 x cnt トークン (cnt >= 2: Split-K 対応 + ld.global.cs 全4形式 2段パイプライン + 均一 L1 __ldg + レジスタ r_acc[4]!)
template <int ROWS, int COLS, int NSB_LOOP>
__device__ __forceinline__ void exp_dot_multi_sb(
    int code, const u8* data, int row, const uint2* lut,
    const unsigned* xq, const float2* xss,
    const int s_tok[NB], int cnt, int sb_beg, float r_acc[4], float s_acc[4][128]) {
    constexpr int NSB = COLS / 256, NG = COLS / 64, XQS = COLS / 4, NG_LOOP = NSB_LOOP * 4;

    if (code == 1) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 52;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* p012 = (const uint4*)data;
        const unsigned* p3 = (const unsigned*)(data + (size_t)NSB * 3 * ROWS * 16);
        uint4 nc0 = ld_cs_u4(p012 + (size_t)(sb_beg * 3 + 0) * ROWS + row);
        uint4 nc1 = ld_cs_u4(p012 + (size_t)(sb_beg * 3 + 1) * ROWS + row);
        uint4 nc2 = ld_cs_u4(p012 + (size_t)(sb_beg * 3 + 2) * ROWS + row);
        unsigned nu12 = ld_cs_u1(p3 + (size_t)sb_beg * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        unsigned nup = (unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 0) * ROWS + row)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 1) * ROWS + row) << 8)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 2) * ROWS + row) << 16)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)(sb_beg * 4 + 3) * ROWS + row) << 24);
        for (int ls = 0; ls < NSB_LOOP; ls++) {
            int s = sb_beg + ls;
            uint4 c0 = nc0, c1 = nc1, c2 = nc2; unsigned u12 = nu12, up = nup; float d = nd;
            if constexpr (NSB_LOOP > 1) {
                if (ls + 1 < NSB_LOOP) {
                    int ns = s + 1;
                    nc0 = ld_cs_u4(p012 + (size_t)(ns * 3 + 0) * ROWS + row);
                    nc1 = ld_cs_u4(p012 + (size_t)(ns * 3 + 1) * ROWS + row);
                    nc2 = ld_cs_u4(p012 + (size_t)(ns * 3 + 2) * ROWS + row);
                    nu12 = ld_cs_u1(p3 + (size_t)ns * ROWS + row);
                    nd = h2f(ld_cs_u16(d_plane + (size_t)ns * ROWS + row)) * (1.f / 255.f);
                    nup = (unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 0) * ROWS + row)
                        | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 1) * ROWS + row) << 8)
                        | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 2) * ROWS + row) << 16)
                        | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 3) * ROWS + row) << 24);
                }
            }
            unsigned qw[16];
            s15_unpack5(c0.x, lut, qw + 0); s15_unpack5(c0.y, lut, qw + 5); s15_unpack5(c0.z, lut, qw + 10);
            uint2 e12 = lut[c0.w & 0xffu]; qw[15] = e12.x;
            group16_dp4a_multi_reg<XQS, NG>(qw, xq, xss, s_tok, s * 4 + 0, d * (float)(up & 0xffu), 0.f, cnt, r_acc, s_acc);

            uint2 e13 = lut[(c0.w >> 8) & 0xffu], e14 = lut[(c0.w >> 16) & 0xffu], e15 = lut[c0.w >> 24];
            qw[0] = e12.y | (e13.x << 8); qw[1] = (e13.x >> 24) | (e13.y << 8) | (e14.x << 16);
            qw[2] = (e14.x >> 16) | (e14.y << 16) | (e15.x << 24); qw[3] = (e15.x >> 8) | (e15.y << 24);
            s15_unpack5(c1.x, lut, qw + 4); s15_unpack5(c1.y, lut, qw + 9);
            uint2 e24 = lut[c1.z & 0xffu], e25 = lut[(c1.z >> 8) & 0xffu];
            qw[14] = e24.x; qw[15] = e24.y | (e25.x << 8);
            group16_dp4a_multi_reg<XQS, NG>(qw, xq, xss, s_tok, s * 4 + 1, d * (float)((up >> 8) & 0xffu), 0.f, cnt, r_acc, s_acc);

            uint2 e26 = lut[(c1.z >> 16) & 0xffu], e27 = lut[c1.z >> 24];
            qw[0] = (e25.x >> 24) | (e25.y << 8) | (e26.x << 16); qw[1] = (e26.x >> 16) | (e26.y << 16) | (e27.x << 24);
            qw[2] = (e27.x >> 8) | (e27.y << 24);
            s15_unpack5(c1.w, lut, qw + 3); s15_unpack5(c2.x, lut, qw + 8);
            uint2 e36 = lut[c2.y & 0xffu], e37 = lut[(c2.y >> 8) & 0xffu], e38 = lut[(c2.y >> 16) & 0xffu];
            qw[13] = e36.x; qw[14] = e36.y | (e37.x << 8); qw[15] = (e37.x >> 24) | (e37.y << 8) | (e38.x << 16);
            group16_dp4a_multi_reg<XQS, NG>(qw, xq, xss, s_tok, s * 4 + 2, d * (float)((up >> 16) & 0xffu), 0.f, cnt, r_acc, s_acc);

            uint2 e39 = lut[c2.y >> 24];
            qw[0] = (e38.x >> 16) | (e38.y << 16) | (e39.x << 24); qw[1] = (e39.x >> 8) | (e39.y << 24);
            s15_unpack5(c2.z, lut, qw + 2); s15_unpack5(c2.w, lut, qw + 7);
            uint2 e48 = lut[u12 & 0xffu], e49 = lut[(u12 >> 8) & 0xffu], e50 = lut[(u12 >> 16) & 0xffu], e51 = lut[u12 >> 24];
            qw[12] = e48.x; qw[13] = e48.y | (e49.x << 8);
            qw[14] = (e49.x >> 24) | (e49.y << 8) | (e50.x << 16); qw[15] = (e50.x >> 16) | (e50.y << 16) | (e51.x << 24);
            group16_dp4a_multi_reg<XQS, NG>(qw, xq, xss, s_tok, s * 4 + 3, d * (float)(up >> 24), 0.f, cnt, r_acc, s_acc);
        }
    } else if (code == 7) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 64;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* pp = (const uint4*)data;
        int g0 = sb_beg * 4;
        uint4 np = ld_cs_u4(pp + (size_t)g0 * ROWS + row);
        u8 nu = ld_cs_u8(u_plane + (size_t)g0 * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        for (int lg = 0; lg < NG_LOOP; lg++) {
            int gi = g0 + lg;
            uint4 p = np; u8 uv = nu; float d = nd;
            if (lg + 1 < NG_LOOP) {
                int ng = gi + 1;
                np = ld_cs_u4(pp + (size_t)ng * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ws[4] = {p.x, p.y, p.z, p.w}, qw[16];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned u = ws[k];
                uint2 m0 = lut[u & 0xffu]; unsigned sg0 = (u >> 8) & 0xffu;
                uint2 m1 = lut[(u >> 16) & 0xffu]; unsigned sg1 = u >> 24;
                qw[k * 4 + 0] = apply_sign4(m0.x, sg0 & 15u); qw[k * 4 + 1] = apply_sign4(m0.y, sg0 >> 4);
                qw[k * 4 + 2] = apply_sign4(m1.x, sg1 & 15u); qw[k * 4 + 3] = apply_sign4(m1.y, sg1 >> 4);
            }
            group16_dp4a_multi_reg<XQS, NG>(qw, xq, xss, s_tok, gi, d * (float)uv, 0.f, cnt, r_acc, s_acc);
        }
    } else if (code == 3) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 96;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        const uint2* hi_p = (const uint2*)(data + (size_t)NG * ROWS * 16);
        int g0 = sb_beg * 4;
        uint4 nlv = ld_cs_u4(lo_p + (size_t)g0 * ROWS + row);
        uint2 nhv = ld_cs_u2(hi_p + (size_t)g0 * ROWS + row);
        u8 nu = ld_cs_u8(u_plane + (size_t)g0 * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        for (int lg = 0; lg < NG_LOOP; lg++) {
            int gi = g0 + lg;
            uint4 lv = nlv; uint2 hv = nhv; u8 uv = nu; float d = nd;
            if (lg + 1 < NG_LOOP) {
                int ng = gi + 1;
                nlv = ld_cs_u4(lo_p + (size_t)ng * ROWS + row);
                nhv = ld_cs_u2(hi_p + (size_t)ng * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ls[4] = {lv.x, lv.y, lv.z, lv.w}, hs[4] = {hv.x & 0xffffu, hv.x >> 16, hv.y & 0xffffu, hv.y >> 16}, qw[16];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned lw = ls[k], hw = hs[k];
                qw[k * 4 + 0] = (lw & 0x03030303u) | ((((hw & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 1] = ((lw >> 2) & 0x03030303u) | (((((hw >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 2] = ((lw >> 4) & 0x03030303u) | (((((hw >> 8) & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 3] = ((lw >> 6) & 0x03030303u) | ((((hw >> 12) * 0x00204081u) & 0x01010101u) << 2);
            }
            group16_dp4a_multi_reg<XQS, NG>(qw, xq, xss, s_tok, gi, d * (float)uv, 3.5f, cnt, r_acc, s_acc);
        }
    } else {
        const u8* u_plane = data + (size_t)ROWS * NSB * 128;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        int g0 = sb_beg * 4;
        uint4 nlv0 = ld_cs_u4(lo_p + (size_t)(g0 * 2 + 0) * ROWS + row);
        uint4 nlv1 = ld_cs_u4(lo_p + (size_t)(g0 * 2 + 1) * ROWS + row);
        u8 nu = ld_cs_u8(u_plane + (size_t)g0 * ROWS + row);
        float nd = h2f(ld_cs_u16(d_plane + (size_t)sb_beg * ROWS + row)) * (1.f / 255.f);
        for (int lg = 0; lg < NG_LOOP; lg++) {
            int gi = g0 + lg;
            uint4 lv0 = nlv0, lv1 = nlv1; u8 uv = nu; float d = nd;
            if (lg + 1 < NG_LOOP) {
                int ng = gi + 1;
                nlv0 = ld_cs_u4(lo_p + (size_t)(ng * 2 + 0) * ROWS + row);
                nlv1 = ld_cs_u4(lo_p + (size_t)(ng * 2 + 1) * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ls[8] = {lv0.x, lv0.y, lv0.z, lv0.w, lv1.x, lv1.y, lv1.z, lv1.w}, qw[16];
#pragma unroll
            for (int k = 0; k < 8; k++) { qw[k * 2] = ls[k] & 0x0f0f0f0fu; qw[k * 2 + 1] = (ls[k] >> 4) & 0x0f0f0f0fu; }
            group16_dp4a_multi_reg<XQS, NG>(qw, xq, xss, s_tok, gi, d * (float)uv, 7.5f, cnt, r_acc, s_acc);
        }
    }
}

// Verify バッチ MoE 用 INT8 Tensor Core (N=8 単一タイル, 単一 swizzled s_w[NW][32][8] 再利用 -> 1152 B/warp, int32 bit-exact!)
template <int XQS, int NG, int NW>
__device__ __forceinline__ void group16_tc8(const unsigned qw[16], unsigned s_w[NW][32][8], float s_wsc[NW][32],
                                            const unsigned* xq, const float2* xss, const int s_tok[NB],
                                            int gi, float wsc, float half_f, int cnt, float acc[2][4]) {
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int base = gi * 16;
    s_wsc[wp][lane] = wsc;
    int rmask = lane & 7;
    int m0 = g, m1 = g + 8, m2 = g + 16, m3 = g + 24;
    int c0 = q ^ g, c1 = (4 + q) ^ g;

#pragma unroll
    for (int k = 0; k < 8; k++) s_w[wp][lane][k ^ rmask] = qw[k];
    __syncwarp();
    unsigned a0[4] = { s_w[wp][m0][c0], s_w[wp][m1][c0], s_w[wp][m0][c1], s_w[wp][m1][c1] };
    unsigned a1[4] = { s_w[wp][m2][c0], s_w[wp][m3][c0], s_w[wp][m2][c1], s_w[wp][m3][c1] };
    unsigned b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    if (g < cnt) {
        const unsigned* xrow = xq + (size_t)s_tok[g] * XQS + base;
        b0 = xrow[q];
        b1 = xrow[4 + q];
        b2 = xrow[8 + q];
        b3 = xrow[12 + q];
    }
    int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
    mma_s8(d0, a0, b0, b1);
    mma_s8(d1, a1, b0, b1);
    __syncwarp();

#pragma unroll
    for (int k = 0; k < 8; k++) s_w[wp][lane][k ^ rmask] = qw[8 + k];
    __syncwarp();
    unsigned a2[4] = { s_w[wp][m0][c0], s_w[wp][m1][c0], s_w[wp][m0][c1], s_w[wp][m1][c1] };
    unsigned a3[4] = { s_w[wp][m2][c0], s_w[wp][m3][c0], s_w[wp][m2][c1], s_w[wp][m3][c1] };
    mma_s8(d0, a2, b2, b3);
    mma_s8(d1, a3, b2, b3);

    float w0 = s_wsc[wp][m0], w1 = s_wsc[wp][m1], w2 = s_wsc[wp][m2], w3 = s_wsc[wp][m3];
    int t0 = 2 * q, t1 = t0 + 1;
    if (t0 < cnt) {
        float2 xs0 = xss[(size_t)s_tok[t0] * NG + gi];
        float sub = half_f * xs0.y;
        acc[0][0] += (half_f == 0.f ? (float)d0[0] : ((float)d0[0] - sub)) * (w0 * xs0.x);
        acc[0][2] += (half_f == 0.f ? (float)d0[2] : ((float)d0[2] - sub)) * (w1 * xs0.x);
        acc[1][0] += (half_f == 0.f ? (float)d1[0] : ((float)d1[0] - sub)) * (w2 * xs0.x);
        acc[1][2] += (half_f == 0.f ? (float)d1[2] : ((float)d1[2] - sub)) * (w3 * xs0.x);
    }
    if (t1 < cnt) {
        float2 xs1 = xss[(size_t)s_tok[t1] * NG + gi];
        float sub = half_f * xs1.y;
        acc[0][1] += (half_f == 0.f ? (float)d0[1] : ((float)d0[1] - sub)) * (w0 * xs1.x);
        acc[0][3] += (half_f == 0.f ? (float)d0[3] : ((float)d0[3] - sub)) * (w1 * xs1.x);
        acc[1][1] += (half_f == 0.f ? (float)d1[1] : ((float)d1[1] - sub)) * (w2 * xs1.x);
        acc[1][3] += (half_f == 0.f ? (float)d1[3] : ((float)d1[3] - sub)) * (w3 * xs1.x);
    }
    __syncwarp();
}

template <int ROWS, int COLS, int NW, bool PRE_PDL = false>
__device__ __forceinline__ void exp_dot_tc8(int code, const u8* data, int row, const uint2* lut,
                                            unsigned s_w[NW][32][8], float s_wsc[NW][32],
                                            const unsigned* xq, const float2* xss,
                                            const int s_tok[NB], int cnt, float acc[2][4]) {
    constexpr int NSB = COLS / 256, NG = COLS / 64, XQS = COLS / 4;

    if (code == 1) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 52;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* p012 = (const uint4*)data;
        const unsigned* p3 = (const unsigned*)(data + (size_t)NSB * 3 * ROWS * 16);
        uint4 nc0 = ld_cs_u4(p012 + row), nc1 = ld_cs_u4(p012 + (size_t)ROWS + row), nc2 = ld_cs_u4(p012 + (size_t)2 * ROWS + row);
        unsigned nu12 = ld_cs_u1(p3 + row);
        float nd = h2f(ld_cs_u16(d_plane + row)) * (1.f / 255.f);
        unsigned nup = (unsigned)ld_cs_u8(u_plane + (size_t)0 * ROWS + row)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)1 * ROWS + row) << 8)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)2 * ROWS + row) << 16)
                     | ((unsigned)ld_cs_u8(u_plane + (size_t)3 * ROWS + row) << 24);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int s = 0; s < NSB; s++) {
            uint4 c0 = nc0, c1 = nc1, c2 = nc2; unsigned u12 = nu12, up = nup; float d = nd;
            if (s + 1 < NSB) {
                int ns = s + 1;
                nc0 = ld_cs_u4(p012 + (size_t)(ns * 3 + 0) * ROWS + row);
                nc1 = ld_cs_u4(p012 + (size_t)(ns * 3 + 1) * ROWS + row);
                nc2 = ld_cs_u4(p012 + (size_t)(ns * 3 + 2) * ROWS + row);
                nu12 = ld_cs_u1(p3 + (size_t)ns * ROWS + row);
                nd = h2f(ld_cs_u16(d_plane + (size_t)ns * ROWS + row)) * (1.f / 255.f);
                nup = (unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 0) * ROWS + row)
                    | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 1) * ROWS + row) << 8)
                    | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 2) * ROWS + row) << 16)
                    | ((unsigned)ld_cs_u8(u_plane + (size_t)(ns * 4 + 3) * ROWS + row) << 24);
            }
            unsigned qw[16];
            s15_unpack5(c0.x, lut, qw + 0); s15_unpack5(c0.y, lut, qw + 5); s15_unpack5(c0.z, lut, qw + 10);
            uint2 e12 = lut[c0.w & 0xffu]; qw[15] = e12.x;
            group16_tc8<XQS, NG, NW>(qw, s_w, s_wsc, xq, xss, s_tok, s * 4 + 0, d * (float)(up & 0xffu), 0.f, cnt, acc);

            uint2 e13 = lut[(c0.w >> 8) & 0xffu], e14 = lut[(c0.w >> 16) & 0xffu], e15 = lut[c0.w >> 24];
            qw[0] = s15_w1(e12, e13); qw[1] = s15_w2(e13, e14); qw[2] = s15_w3(e14, e15); qw[3] = s15_w4(e15);
            s15_unpack5(c1.x, lut, qw + 4); s15_unpack5(c1.y, lut, qw + 9);
            uint2 e24 = lut[c1.z & 0xffu], e25 = lut[(c1.z >> 8) & 0xffu];
            qw[14] = e24.x; qw[15] = s15_w1(e24, e25);
            group16_tc8<XQS, NG, NW>(qw, s_w, s_wsc, xq, xss, s_tok, s * 4 + 1, d * (float)((up >> 8) & 0xffu), 0.f, cnt, acc);

            uint2 e26 = lut[(c1.z >> 16) & 0xffu], e27 = lut[c1.z >> 24];
            qw[0] = s15_w2(e25, e26); qw[1] = s15_w3(e26, e27); qw[2] = s15_w4(e27);
            s15_unpack5(c1.w, lut, qw + 3); s15_unpack5(c2.x, lut, qw + 8);
            uint2 e36 = lut[c2.y & 0xffu], e37 = lut[(c2.y >> 8) & 0xffu], e38 = lut[(c2.y >> 16) & 0xffu];
            qw[13] = e36.x; qw[14] = s15_w1(e36, e37); qw[15] = s15_w2(e37, e38);
            group16_tc8<XQS, NG, NW>(qw, s_w, s_wsc, xq, xss, s_tok, s * 4 + 2, d * (float)((up >> 16) & 0xffu), 0.f, cnt, acc);

            uint2 e39 = lut[c2.y >> 24];
            qw[0] = s15_w3(e38, e39); qw[1] = s15_w4(e39);
            s15_unpack5(c2.z, lut, qw + 2); s15_unpack5(c2.w, lut, qw + 7);
            uint2 e48 = lut[u12 & 0xffu], e49 = lut[(u12 >> 8) & 0xffu], e50 = lut[(u12 >> 16) & 0xffu], e51 = lut[u12 >> 24];
            qw[12] = e48.x; qw[13] = s15_w1(e48, e49); qw[14] = s15_w2(e49, e50); qw[15] = s15_w3(e50, e51);
            group16_tc8<XQS, NG, NW>(qw, s_w, s_wsc, xq, xss, s_tok, s * 4 + 3, d * (float)(up >> 24), 0.f, cnt, acc);
        }
    } else if (code == 7) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 64;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* pp = (const uint4*)data;
        uint4 np = ld_cs_u4(pp + row);
        u8 nu = ld_cs_u8(u_plane + row);
        float nd = h2f(ld_cs_u16(d_plane + row)) * (1.f / 255.f);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int gi = 0; gi < NG; gi++) {
            uint4 p = np; u8 uv = nu; float d = nd;
            if (gi + 1 < NG) {
                int ng = gi + 1;
                np = ld_cs_u4(pp + (size_t)ng * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ws[4] = {p.x, p.y, p.z, p.w}, qw[16];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned u = ws[k];
                uint2 m0 = lut[u & 0xffu]; unsigned sg0 = (u >> 8) & 0xffu;
                uint2 m1 = lut[(u >> 16) & 0xffu]; unsigned sg1 = u >> 24;
                qw[k * 4 + 0] = apply_sign4(m0.x, sg0 & 15u); qw[k * 4 + 1] = apply_sign4(m0.y, sg0 >> 4);
                qw[k * 4 + 2] = apply_sign4(m1.x, sg1 & 15u); qw[k * 4 + 3] = apply_sign4(m1.y, sg1 >> 4);
            }
            group16_tc8<XQS, NG, NW>(qw, s_w, s_wsc, xq, xss, s_tok, gi, d * (float)uv, 0.f, cnt, acc);
        }
    } else if (code == 3) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 96;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        const uint2* hi_p = (const uint2*)(data + (size_t)NG * ROWS * 16);
        uint4 nlv = ld_cs_u4(lo_p + row);
        uint2 nhv = ld_cs_u2(hi_p + row);
        u8 nu = ld_cs_u8(u_plane + row);
        float nd = h2f(ld_cs_u16(d_plane + row)) * (1.f / 255.f);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int gi = 0; gi < NG; gi++) {
            uint4 lv = nlv; uint2 hv = nhv; u8 uv = nu; float d = nd;
            if (gi + 1 < NG) {
                int ng = gi + 1;
                nlv = ld_cs_u4(lo_p + (size_t)ng * ROWS + row);
                nhv = ld_cs_u2(hi_p + (size_t)ng * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ls[4] = {lv.x, lv.y, lv.z, lv.w}, hs[4] = {hv.x & 0xffffu, hv.x >> 16, hv.y & 0xffffu, hv.y >> 16}, qw[16];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned lw = ls[k], hw = hs[k];
                qw[k * 4 + 0] = (lw & 0x03030303u) | ((((hw & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 1] = ((lw >> 2) & 0x03030303u) | (((((hw >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 2] = ((lw >> 4) & 0x03030303u) | (((((hw >> 8) & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 3] = ((lw >> 6) & 0x03030303u) | ((((hw >> 12) * 0x00204081u) & 0x01010101u) << 2);
            }
            group16_tc8<XQS, NG, NW>(qw, s_w, s_wsc, xq, xss, s_tok, gi, d * (float)uv, 3.5f, cnt, acc);
        }
    } else {
        const u8* u_plane = data + (size_t)ROWS * NSB * 128;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        uint4 nlv0 = ld_cs_u4(lo_p + row);
        uint4 nlv1 = ld_cs_u4(lo_p + (size_t)ROWS + row);
        u8 nu = ld_cs_u8(u_plane + row);
        float nd = h2f(ld_cs_u16(d_plane + row)) * (1.f / 255.f);
        if constexpr (PRE_PDL) { PDL_WAIT(); PDL_LAUNCH(); }
        for (int gi = 0; gi < NG; gi++) {
            uint4 lv0 = nlv0, lv1 = nlv1; u8 uv = nu; float d = nd;
            if (gi + 1 < NG) {
                int ng = gi + 1;
                nlv0 = ld_cs_u4(lo_p + (size_t)(ng * 2 + 0) * ROWS + row);
                nlv1 = ld_cs_u4(lo_p + (size_t)(ng * 2 + 1) * ROWS + row);
                nu = ld_cs_u8(u_plane + (size_t)ng * ROWS + row);
                if ((ng & 3) == 0) nd = h2f(ld_cs_u16(d_plane + (size_t)(ng >> 2) * ROWS + row)) * (1.f / 255.f);
            }
            unsigned ls[8] = {lv0.x, lv0.y, lv0.z, lv0.w, lv1.x, lv1.y, lv1.z, lv1.w}, qw[16];
#pragma unroll
            for (int k = 0; k < 8; k++) { qw[k * 2] = ls[k] & 0x0f0f0f0fu; qw[k * 2 + 1] = (ls[k] >> 4) & 0x0f0f0f0fu; }
            group16_tc8<XQS, NG, NW>(qw, s_w, s_wsc, xq, xss, s_tok, gi, d * (float)uv, 7.5f, cnt, acc);
        }
    }
}

// n=1 MoE Gate/Up: Split-K=4 (grid=(32, 8)=256 ブロック, block=128, 8 blocks/SM=288 -> 全256ブロック 1 Wave 完全並列!)
extern "C" __global__ void __launch_bounds__(128, 8) moe_gu_n1(const ExpMeta* meta, int layer, const int* ids,
                                                               const unsigned* xq, const float2* xss,
                                                               float* __restrict__ act,
                                                               const uint2* s15_lut_g, const uint2* e8p_lut_g) {
    PDL_WAIT();
    PDL_LAUNCH();
    __shared__ uint2 lut[256];
    __shared__ float s_red[3][32];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, asg = blockIdx.y, e = ids[asg];
    const ExpMeta m = meta[layer * NEXP + e];
    if (m.gu_code == 1) { lut[tid] = __ldg(s15_lut_g + tid); lut[tid + 128] = __ldg(s15_lut_g + tid + 128); }
    else if (m.gu_code == 7) { lut[tid] = __ldg(e8p_lut_g + tid); lut[tid + 128] = __ldg(e8p_lut_g + tid + 128); }
    __syncthreads();
    int row = blockIdx.x * 32 + lane;
    float val = exp_dot_n1_sb<2 * FF, D, 2>(m.gu_code, (const u8*)m.gu_data, row, lut, xq, xss, wp * 2);
    if (wp > 0) s_red[wp - 1][lane] = val;
    __syncthreads();
    if (wp == 0) {
        val += s_red[0][lane] + s_red[1][lane] + s_red[2][lane];
        float other = __shfl_xor_sync(0xffffffffu, val, 1);
        if ((lane & 1) == 0) {
            int out_i = blockIdx.x * 16 + (lane >> 1);
            act[(size_t)asg * FF + out_i] = silu(val) * other * rcp_fast(h2f(__ldg((const half_t*)m.sxd + out_i)));
        }
    }
}

// Verify MoE Gate/Up: Split-K=2 (互換エントリ, grid=(16, n*8), block=128)
extern "C" __global__ void __launch_bounds__(128, 6) moe_gu_t(const ExpMeta* meta, int layer,
                                                              const int* order, const int* off,
                                                              const int* act_list, const int* act_cnt,
                                                              const unsigned* xq, const float2* xss,
                                                              float* __restrict__ act,
                                                              const uint2* s15_lut_g, const uint2* e8p_lut_g) {
    PDL_WAIT();
    PDL_LAUNCH();
    __shared__ uint2 lut[256];       // 2048 B
    __shared__ float s_acc[4][128];  // 2048 B (cnt > 4 専用)
    __shared__ float s_red[4][64];   // 1024 B (Split-K リダクション)
    __shared__ int s_asgs[NB], s_tok[NB];
    if ((int)blockIdx.y >= *act_cnt) return;
    int tid = threadIdx.x, kh = tid >> 6, rl = tid & 63;
    int e = act_list[blockIdx.y], beg = off[e], cnt = off[e + 1] - beg;
    const ExpMeta m = meta[layer * NEXP + e];
    if (m.gu_code == 1) { lut[tid] = __ldg(s15_lut_g + tid); lut[tid + 128] = __ldg(s15_lut_g + tid + 128); }
    else if (m.gu_code == 7) { lut[tid] = __ldg(e8p_lut_g + tid); lut[tid + 128] = __ldg(e8p_lut_g + tid + 128); }
    if (tid < cnt) {
        int a = order[beg + tid];
        s_asgs[tid] = a;
        s_tok[tid] = a / TOPK;
    }
    if (cnt > 4) {
        for (int c = 4; c < cnt; c++) s_acc[c - 4][tid] = 0.f;
    }
    __syncthreads();

    int row = blockIdx.x * 64 + rl;
    int out_i = blockIdx.x * 32 + (rl >> 1);
    float inv_sxd = (kh == 0 && (rl & 1) == 0) ? rcp_fast(h2f(__ldg((const half_t*)m.sxd + out_i))) : 1.f;
    if (cnt == 1) {
        int tok = s_tok[0];
        float val = exp_dot_n1_sb<2 * FF, D, 4>(m.gu_code, (const u8*)m.gu_data, row, lut,
                                                xq + (size_t)tok * (D / 4), xss + (size_t)tok * (D / 64), kh * 4);
        if (kh == 1) s_red[0][rl] = val;
        __syncthreads();
        if (kh == 0) {
            val += s_red[0][rl];
            float other = __shfl_xor_sync(0xffffffffu, val, 1);
            if ((rl & 1) == 0) act[(size_t)s_asgs[0] * FF + out_i] = silu(val) * other * inv_sxd;
        }
        return;
    }
    float r_acc[4] = {0.f, 0.f, 0.f, 0.f};
    exp_dot_multi_sb<2 * FF, D, 4>(m.gu_code, (const u8*)m.gu_data, row, lut, xq, xss, s_tok, cnt, kh * 4, r_acc, s_acc);
    if (kh == 1) {
#pragma unroll
        for (int c = 0; c < 4; c++) if (c < cnt) s_red[c][rl] = r_acc[c];
    }
    __syncthreads();
    if (kh == 0) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c < cnt) {
                float val = r_acc[c] + s_red[c][rl];
                float other = __shfl_xor_sync(0xffffffffu, val, 1);
                if ((rl & 1) == 0) act[(size_t)s_asgs[c] * FF + out_i] = silu(val) * other * inv_sxd;
            }
        }
        for (int c = 4; c < cnt; c++) {
            float val = s_acc[c - 4][rl] + s_acc[c - 4][64 + rl];
            float other = __shfl_xor_sync(0xffffffffu, val, 1);
            if ((rl & 1) == 0) act[(size_t)s_asgs[c] * FF + out_i] = silu(val) * other * inv_sxd;
        }
    }
}

// Verify 最速 MoE Gate/Up + FWHT128 + Q8 融合! (grid=(4, n*8), block=256, cnt>=2 は INT8 mma_s8, b.act DRAM 読み書き 0!)
extern "C" __global__ void __launch_bounds__(256, 2) moe_gu_t_fused(const ExpMeta* meta, int layer,
                                                                    const int* order, const int* off,
                                                                    const int* act_list, const int* act_cnt,
                                                                    const unsigned* xq, const float2* xss,
                                                                    unsigned* __restrict__ aq, float2* __restrict__ ass,
                                                                    const uint2* s15_lut_g, const uint2* e8p_lut_g) {
    PDL_WAIT();
    PDL_LAUNCH();
    __shared__ uint2 lut[256];
    __shared__ union {
        unsigned w[8][32][8];
        float out[NB][128];
    } s_u;
    __shared__ float s_wsc[8][32];
    __shared__ int s_asgs[NB], s_tok[NB];
    if ((int)blockIdx.y >= *act_cnt) return;
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int e = act_list[blockIdx.y], beg = off[e], cnt = off[e + 1] - beg;
    const ExpMeta m = meta[layer * NEXP + e];
    if (m.gu_code == 1) lut[tid] = __ldg(s15_lut_g + tid);
    else if (m.gu_code == 7) lut[tid] = __ldg(e8p_lut_g + tid);
    if (tid < cnt) {
        int a = order[beg + tid];
        s_asgs[tid] = a;
        s_tok[tid] = a / TOPK;
    }
    __syncthreads();

    int c128 = blockIdx.x;
    int row = c128 * 256 + tid;
    const half_t* sxd_ptr = (const half_t*)m.sxd;
    if (cnt == 1) {
        int tok = s_tok[0];
        float val = exp_dot_n1_sb<2 * FF, D, 8>(m.gu_code, (const u8*)m.gu_data, row, lut,
                                                xq + (size_t)tok * (D / 4), xss + (size_t)tok * (D / 64), 0);
        float other = __shfl_xor_sync(0xffffffffu, val, 1);
        if ((tid & 1) == 0) {
            int out_local = tid >> 1;
            int out_i = c128 * 128 + out_local;
            s_u.out[0][out_local] = silu(val) * other * rcp_fast(h2f(__ldg(sxd_ptr + out_i)));
        }
        __syncthreads();
        if (wp == 0) {
            int asg = s_asgs[0];
            float4 fv = fwht128_warp(*(const float4*)(s_u.out[0] + lane * 4));
            quant_q8_128_warp(fv, aq + (size_t)asg * (FF / 4) + c128 * 32, ass + (size_t)asg * (FF / 64) + c128 * 2, lane);
        }
        return;
    }

    float acc[2][4] = {};
    exp_dot_tc8<2 * FF, D, 8, false>(m.gu_code, (const u8*)m.gu_data, row, lut, s_u.w, s_wsc, xq, xss, s_tok, cnt, acc);
    __syncthreads();

    int row_base_local = wp * 32;
#pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        int rl = row_base_local + g + 8 * mi;
        int out_local = rl >> 1;
        float inv_sxd = (g & 1) == 0 ? rcp_fast(h2f(__ldg(sxd_ptr + c128 * 128 + out_local))) : 1.f;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            float val = acc[mi >> 1][(mi & 1) * 2 + j];
            float other = __shfl_xor_sync(0xffffffffu, val, 4);
            if (tt < cnt && (g & 1) == 0) s_u.out[tt][out_local] = silu(val) * other * inv_sxd;
        }
    }
    __syncthreads();
    if (wp < cnt) {
        int asg = s_asgs[wp];
        float4 fv = fwht128_warp(*(const float4*)(s_u.out[wp] + lane * 4));
        quant_q8_128_warp(fv, aq + (size_t)asg * (FF / 4) + c128 * 32, ass + (size_t)asg * (FF / 64) + c128 * 2, lane);
    }
}

// n=1 MoE Down: Split-K=2 + Pre-PDL LUT & 第1重み先読み! (grid=(32, 8)=256 ブロック, block=128)
extern "C" __global__ void __launch_bounds__(128, 8) moe_dn_n1(const ExpMeta* meta, int layer, const int* ids,
                                                               const unsigned* aq, const float2* ass,
                                                               float* __restrict__ yd,
                                                               const uint2* s15_lut_g, const uint2* e8p_lut_g) {
    __shared__ uint2 lut[256];
    __shared__ float s_red[64];
    int tid = threadIdx.x, kh = tid >> 6, rl = tid & 63, asg = blockIdx.y, e = ids[asg];
    const ExpMeta m = meta[layer * NEXP + e];
    if (m.dn_code == 1) { lut[tid] = __ldg(s15_lut_g + tid); lut[tid + 128] = __ldg(s15_lut_g + tid + 128); }
    else if (m.dn_code == 7) { lut[tid] = __ldg(e8p_lut_g + tid); lut[tid + 128] = __ldg(e8p_lut_g + tid + 128); }
    __syncthreads();
    int row = blockIdx.x * 64 + rl;
    float val = exp_dot_n1_sb<D, FF, 1, true>(m.dn_code, (const u8*)m.dn_data, row, lut,
                                              aq + (size_t)asg * (FF / 4), ass + (size_t)asg * (FF / 64), kh);
    if (kh == 1) s_red[rl] = val;
    __syncthreads();
    if (kh == 0) yd[(size_t)asg * D + row] = val + s_red[rl];
}

// Verify MoE Down: 128 行/ブロック + Pre-PDL LUT & 第1重み先読み + cnt>=2 INT8 mma_s8! (grid=(16, n*8), block=128)
extern "C" __global__ void __launch_bounds__(128, 6) moe_dn_t(const ExpMeta* meta, int layer,
                                                              const int* order, const int* off,
                                                              const int* act_list, const int* act_cnt,
                                                              const unsigned* aq, const float2* ass,
                                                              float* __restrict__ yd,
                                                              const uint2* s15_lut_g, const uint2* e8p_lut_g) {
    __shared__ uint2 lut[256];       // 2048 B
    __shared__ unsigned s_w[4][32][8]; // 4096 B
    __shared__ float s_wsc[4][32];   // 512 B
    __shared__ int s_idx[NB];
    if ((int)blockIdx.y >= *act_cnt) { PDL_WAIT(); PDL_LAUNCH(); return; }
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int e = act_list[blockIdx.y], beg = off[e], cnt = off[e + 1] - beg;
    const ExpMeta m = meta[layer * NEXP + e];
    if (m.dn_code == 1) { lut[tid] = __ldg(s15_lut_g + tid); lut[tid + 128] = __ldg(s15_lut_g + tid + 128); }
    else if (m.dn_code == 7) { lut[tid] = __ldg(e8p_lut_g + tid); lut[tid + 128] = __ldg(e8p_lut_g + tid + 128); }
    if (tid < cnt) s_idx[tid] = order[beg + tid];
    __syncthreads();

    int row = blockIdx.x * 128 + tid;
    if (cnt == 1) {
        int asg = s_idx[0];
        yd[(size_t)asg * D + row] = exp_dot_n1_sb<D, FF, 2, true>(m.dn_code, (const u8*)m.dn_data, row, lut,
                                                                  aq + (size_t)asg * (FF / 4), ass + (size_t)asg * (FF / 64), 0);
        return;
    }
    float acc[2][4] = {};
    exp_dot_tc8<D, FF, 4, true>(m.dn_code, (const u8*)m.dn_data, row, lut, s_w, s_wsc, aq, ass, s_idx, cnt, acc);
    int row_base = blockIdx.x * 128 + wp * 32;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int tt = 2 * q + j;
        if (tt < cnt) {
            size_t base = (size_t)s_idx[tt] * D + row_base + g;
            yd[base + 0]  = acc[0][0 + j];
            yd[base + 8]  = acc[0][2 + j];
            yd[base + 16] = acc[1][0 + j];
            yd[base + 24] = acc[1][2 + j];
        }
    }
}

// Prefill バッチ MoE 用 INT8 Tensor Core (mma.sync.aligned.m16n8k32.s32.s8.s8.s32)
// 256T/CTA (4 M-warps x 2 N-warps), BM=128, PF_MT=64, 協調 uint4 SMEM ステージング (0-way bank conflict stride 20!)
// cnt > 32 は 2 N-warps で重み展開を共有、cnt <= 32 は Split-K=2 で全 8 warps 100% 稼働!
__device__ __forceinline__ uint4 ld_w_u4(const uint4* p, bool l2) { return l2 ? __ldg(p) : ld_cs_u4(p); }
__device__ __forceinline__ uint2 ld_w_u2(const uint2* p, bool l2) { return l2 ? __ldg(p) : ld_cs_u2(p); }
__device__ __forceinline__ unsigned ld_w_u1(const unsigned* p, bool l2) { return l2 ? __ldg(p) : ld_cs_u1(p); }
__device__ __forceinline__ half_t ld_w_u16(const half_t* p, bool l2) { return l2 ? __ldg(p) : ld_cs_u16(p); }
__device__ __forceinline__ u8 ld_w_u8(const u8* p, bool l2) { return l2 ? __ldg(p) : ld_cs_u8(p); }

template <int XQS, int NG>
__device__ __forceinline__ void group16_tc_multi_256(
    const unsigned qw[16], unsigned s_w0[2][4][32][8], unsigned s_w1[2][4][32][8], float s_wsc[2][4][32],
    unsigned s_xq[2][PF_MT][20], float2 s_xss[2][PF_MT],
    const unsigned* xq, const float2* xss, const int s_tok[PF_MT],
    int gi0, int gi1, float wsc, float half_f, int cnt, float acc[8][4]) {
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int half = tid >> 7, wp4 = (tid >> 5) & 3;
    int rmask = lane & 7;

    // 1. 全 256 スレッドで 2 グループ (gi0, gi1) の重みを並列書込
    s_wsc[half][wp4][lane] = wsc;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        s_w0[half][wp4][lane][k ^ rmask] = qw[k];
        s_w1[half][wp4][lane][k ^ rmask] = qw[8 + k];
    }

    // 2. 全 256 スレッド (64 tok x 4 uint4 = 256 Exact!) で xq & xss を 100% コアレスド SMEM ステージング!
    int t_idx = tid >> 2, k4 = tid & 3;
    if (t_idx < cnt) {
        int tok = s_tok[t_idx];
        const uint4* xp = (const uint4*)(xq + (size_t)tok * XQS);
        *(uint4*)(&s_xq[0][t_idx][k4 * 4]) = xp[gi0 * 4 + k4];
        *(uint4*)(&s_xq[1][t_idx][k4 * 4]) = xp[gi1 * 4 + k4];
    }
    if (tid < cnt) {
        s_xss[0][tid] = xss[(size_t)s_tok[tid] * NG + gi0];
    } else if (tid >= 128 && (tid - 128) < cnt) {
        int ti = tid - 128;
        s_xss[1][ti] = xss[(size_t)s_tok[ti] * NG + gi1];
    }
    __syncthreads();

    // 3. INT8 Tensor Core mma_s8: cnt > 32 は 2 N-warps で両グループ計算、cnt <= 32 は Split-K=2!
    int wm = wp >> 1, wn = wp & 1;
    int m0 = g, m1 = g + 8, m2 = g + 16, m3 = g + 24;
    int c0 = q ^ g, c1 = (4 + q) ^ g;

    auto run_slot = [&](int p, int tok_base, int n_loc) {
        unsigned a0[4] = { s_w0[p][wm][m0][c0], s_w0[p][wm][m1][c0], s_w0[p][wm][m0][c1], s_w0[p][wm][m1][c1] };
        unsigned a1[4] = { s_w0[p][wm][m2][c0], s_w0[p][wm][m3][c0], s_w0[p][wm][m2][c1], s_w0[p][wm][m3][c1] };
        unsigned a2[4] = { s_w1[p][wm][m0][c0], s_w1[p][wm][m1][c0], s_w1[p][wm][m0][c1], s_w1[p][wm][m1][c1] };
        unsigned a3[4] = { s_w1[p][wm][m2][c0], s_w1[p][wm][m3][c0], s_w1[p][wm][m2][c1], s_w1[p][wm][m3][c1] };
        float w0 = s_wsc[p][wm][m0], w1 = s_wsc[p][wm][m1], w2 = s_wsc[p][wm][m2], w3 = s_wsc[p][wm][m3];

#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            if (nt * 8 < n_loc) {
                int gt = tok_base + nt * 8 + g;
                unsigned b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                if (nt * 8 + g < n_loc) {
                    const unsigned* xr = s_xq[p][gt];
                    b0 = xr[0 + q];
                    b1 = xr[4 + q];
                    b2 = xr[8 + q];
                    b3 = xr[12 + q];
                }
                int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                mma_s8(d0, a0, b0, b1);
                mma_s8(d1, a1, b0, b1);
                mma_s8(d0, a2, b2, b3);
                mma_s8(d1, a3, b2, b3);

                int t0 = nt * 8 + 2 * q, t1 = t0 + 1;
                if (t0 < n_loc) {
                    float2 xs0 = s_xss[p][tok_base + t0];
                    float sub = half_f * xs0.y;
                    acc[nt * 2 + 0][0] += (half_f == 0.f ? (float)d0[0] : ((float)d0[0] - sub)) * (w0 * xs0.x);
                    acc[nt * 2 + 0][2] += (half_f == 0.f ? (float)d0[2] : ((float)d0[2] - sub)) * (w1 * xs0.x);
                    acc[nt * 2 + 1][0] += (half_f == 0.f ? (float)d1[0] : ((float)d1[0] - sub)) * (w2 * xs0.x);
                    acc[nt * 2 + 1][2] += (half_f == 0.f ? (float)d1[2] : ((float)d1[2] - sub)) * (w3 * xs0.x);
                }
                if (t1 < n_loc) {
                    float2 xs1 = s_xss[p][tok_base + t1];
                    float sub = half_f * xs1.y;
                    acc[nt * 2 + 0][1] += (half_f == 0.f ? (float)d0[1] : ((float)d0[1] - sub)) * (w0 * xs1.x);
                    acc[nt * 2 + 0][3] += (half_f == 0.f ? (float)d0[3] : ((float)d0[3] - sub)) * (w1 * xs1.x);
                    acc[nt * 2 + 1][1] += (half_f == 0.f ? (float)d1[1] : ((float)d1[1] - sub)) * (w2 * xs1.x);
                    acc[nt * 2 + 1][3] += (half_f == 0.f ? (float)d1[3] : ((float)d1[3] - sub)) * (w3 * xs1.x);
                }
            }
        }
    };

    if (cnt > 32) {
        int tok_base = wn * 32;
        int n_loc = min(32, cnt - tok_base);
        run_slot(0, tok_base, n_loc);
        run_slot(1, tok_base, n_loc);
    } else {
        run_slot(wn, 0, cnt);
    }
    __syncthreads();
}

template <int ROWS, int COLS>
__device__ __forceinline__ void exp_dot_tc_multi_256(
    int code, const u8* data, int row, const uint2* lut,
    unsigned s_w0[2][4][32][8], unsigned s_w1[2][4][32][8], float s_wsc[2][4][32],
    unsigned s_xq[2][PF_MT][20], float2 s_xss[2][PF_MT],
    const unsigned* xq, const float2* xss,
    const int s_tok[PF_MT], int cnt, float acc[8][4]) {
    constexpr int NSB = COLS / 256, NG = COLS / 64, XQS = COLS / 4;
    int half = threadIdx.x >> 7; // 0: even s/gi, 1: odd s/gi
    bool l2 = (cnt == PF_MT);    // ホット多チャンク expert は L2 キャッシュを活用!

    if (code == 1) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 52;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* p012 = (const uint4*)data;
        const unsigned* p3 = (const unsigned*)(data + (size_t)NSB * 3 * ROWS * 16);
        int s_init = half;
        uint4 nc0 = ld_w_u4(p012 + (size_t)(s_init * 3 + 0) * ROWS + row, l2);
        uint4 nc1 = ld_w_u4(p012 + (size_t)(s_init * 3 + 1) * ROWS + row, l2);
        uint4 nc2 = ld_w_u4(p012 + (size_t)(s_init * 3 + 2) * ROWS + row, l2);
        unsigned nu12 = ld_w_u1(p3 + (size_t)s_init * ROWS + row, l2);
        float nd = h2f(ld_w_u16(d_plane + (size_t)s_init * ROWS + row, l2)) * (1.f / 255.f);
        unsigned nup = (unsigned)ld_w_u8(u_plane + (size_t)(s_init * 4 + 0) * ROWS + row, l2)
                     | ((unsigned)ld_w_u8(u_plane + (size_t)(s_init * 4 + 1) * ROWS + row, l2) << 8)
                     | ((unsigned)ld_w_u8(u_plane + (size_t)(s_init * 4 + 2) * ROWS + row, l2) << 16)
                     | ((unsigned)ld_w_u8(u_plane + (size_t)(s_init * 4 + 3) * ROWS + row, l2) << 24);
        for (int sp = 0; sp < NSB; sp += 2) {
            uint4 c0 = nc0, c1 = nc1, c2 = nc2; unsigned u12 = nu12, up = nup; float d = nd;
            int g0 = sp * 4, g1 = (sp + 1) * 4;
            unsigned qw[16];
            s15_unpack5(c0.x, lut, qw + 0); s15_unpack5(c0.y, lut, qw + 5); s15_unpack5(c0.z, lut, qw + 10);
            uint2 e12 = lut[c0.w & 0xffu]; qw[15] = e12.x;
            group16_tc_multi_256<XQS, NG>(qw, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, g0 + 0, g1 + 0, d * (float)(up & 0xffu), 0.f, cnt, acc);

            uint2 e13 = lut[(c0.w >> 8) & 0xffu], e14 = lut[(c0.w >> 16) & 0xffu], e15 = lut[c0.w >> 24];
            qw[0] = e12.y | (e13.x << 8); qw[1] = (e13.x >> 24) | (e13.y << 8) | (e14.x << 16);
            qw[2] = (e14.x >> 16) | (e14.y << 16) | (e15.x << 24); qw[3] = (e15.x >> 8) | (e15.y << 24);
            s15_unpack5(c1.x, lut, qw + 4); s15_unpack5(c1.y, lut, qw + 9);
            uint2 e24 = lut[c1.z & 0xffu], e25 = lut[(c1.z >> 8) & 0xffu];
            qw[14] = e24.x; qw[15] = e24.y | (e25.x << 8);
            group16_tc_multi_256<XQS, NG>(qw, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, g0 + 1, g1 + 1, d * (float)((up >> 8) & 0xffu), 0.f, cnt, acc);

            uint2 e26 = lut[(c1.z >> 16) & 0xffu], e27 = lut[c1.z >> 24];
            qw[0] = (e25.x >> 24) | (e25.y << 8) | (e26.x << 16); qw[1] = (e26.x >> 16) | (e26.y << 16) | (e27.x << 24);
            qw[2] = (e27.x >> 8) | (e27.y << 24);
            s15_unpack5(c1.w, lut, qw + 3); s15_unpack5(c2.x, lut, qw + 8);
            uint2 e36 = lut[c2.y & 0xffu], e37 = lut[(c2.y >> 8) & 0xffu], e38 = lut[(c2.y >> 16) & 0xffu];
            qw[13] = e36.x; qw[14] = e36.y | (e37.x << 8); qw[15] = (e37.x >> 24) | (e37.y << 8) | (e38.x << 16);
            group16_tc_multi_256<XQS, NG>(qw, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, g0 + 2, g1 + 2, d * (float)((up >> 16) & 0xffu), 0.f, cnt, acc);

            uint2 e39 = lut[c2.y >> 24];
            qw[0] = (e38.x >> 16) | (e38.y << 16) | (e39.x << 24); qw[1] = (e39.x >> 8) | (e39.y << 24);
            s15_unpack5(c2.z, lut, qw + 2); s15_unpack5(c2.w, lut, qw + 7);
            uint2 e48 = lut[u12 & 0xffu], e49 = lut[(u12 >> 8) & 0xffu], e50 = lut[(u12 >> 16) & 0xffu], e51 = lut[u12 >> 24];
            qw[12] = e48.x; qw[13] = e48.y | (e49.x << 8);
            qw[14] = (e49.x >> 24) | (e49.y << 8) | (e50.x << 16); qw[15] = (e50.x >> 16) | (e50.y << 16) | (e51.x << 24);
            float wsc3 = d * (float)(up >> 24);
            // c0/c1/c2/u12 解放後に次 superblock をプリフェッチ -> レジスタ圧迫ゼロ (0B spill) & 第4グループと完全オーバーラップ!
            if (sp + 2 < NSB) {
                int ns = sp + 2 + half;
                nc0 = ld_w_u4(p012 + (size_t)(ns * 3 + 0) * ROWS + row, l2);
                nc1 = ld_w_u4(p012 + (size_t)(ns * 3 + 1) * ROWS + row, l2);
                nc2 = ld_w_u4(p012 + (size_t)(ns * 3 + 2) * ROWS + row, l2);
                nu12 = ld_w_u1(p3 + (size_t)ns * ROWS + row, l2);
                nd = h2f(ld_w_u16(d_plane + (size_t)ns * ROWS + row, l2)) * (1.f / 255.f);
                nup = (unsigned)ld_w_u8(u_plane + (size_t)(ns * 4 + 0) * ROWS + row, l2)
                    | ((unsigned)ld_w_u8(u_plane + (size_t)(ns * 4 + 1) * ROWS + row, l2) << 8)
                    | ((unsigned)ld_w_u8(u_plane + (size_t)(ns * 4 + 2) * ROWS + row, l2) << 16)
                    | ((unsigned)ld_w_u8(u_plane + (size_t)(ns * 4 + 3) * ROWS + row, l2) << 24);
            }
            group16_tc_multi_256<XQS, NG>(qw, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, g0 + 3, g1 + 3, wsc3, 0.f, cnt, acc);
        }
    } else if (code == 7) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 64;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* pp = (const uint4*)data;
        uint4 np = ld_w_u4(pp + (size_t)half * ROWS + row, l2);
        u8 nu = ld_w_u8(u_plane + (size_t)half * ROWS + row, l2);
        float nd = h2f(ld_w_u16(d_plane + row, l2)) * (1.f / 255.f);
        for (int gp = 0; gp < NG; gp += 2) {
            uint4 p = np; u8 uv = nu; float d = nd;
            if (gp + 2 < NG) {
                int ng = gp + 2 + half;
                np = ld_w_u4(pp + (size_t)ng * ROWS + row, l2);
                nu = ld_w_u8(u_plane + (size_t)ng * ROWS + row, l2);
                if (((gp + 2) & 3) == 0) nd = h2f(ld_w_u16(d_plane + (size_t)((gp + 2) >> 2) * ROWS + row, l2)) * (1.f / 255.f);
            }
            unsigned ws[4] = {p.x, p.y, p.z, p.w}, qw[16];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned u = ws[k];
                uint2 m0 = lut[u & 0xffu]; unsigned sg0 = (u >> 8) & 0xffu;
                uint2 m1 = lut[(u >> 16) & 0xffu]; unsigned sg1 = u >> 24;
                qw[k * 4 + 0] = apply_sign4(m0.x, sg0 & 15u); qw[k * 4 + 1] = apply_sign4(m0.y, sg0 >> 4);
                qw[k * 4 + 2] = apply_sign4(m1.x, sg1 & 15u); qw[k * 4 + 3] = apply_sign4(m1.y, sg1 >> 4);
            }
            group16_tc_multi_256<XQS, NG>(qw, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, gp, gp + 1, d * (float)uv, 0.f, cnt, acc);
        }
    } else if (code == 3) {
        const u8* u_plane = data + (size_t)ROWS * NSB * 96;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        const uint2* hi_p = (const uint2*)(data + (size_t)NG * ROWS * 16);
        uint4 nlv = ld_w_u4(lo_p + (size_t)half * ROWS + row, l2);
        uint2 nhv = ld_w_u2(hi_p + (size_t)half * ROWS + row, l2);
        u8 nu = ld_w_u8(u_plane + (size_t)half * ROWS + row, l2);
        float nd = h2f(ld_w_u16(d_plane + row, l2)) * (1.f / 255.f);
        for (int gp = 0; gp < NG; gp += 2) {
            uint4 lv = nlv; uint2 hv = nhv; u8 uv = nu; float d = nd;
            if (gp + 2 < NG) {
                int ng = gp + 2 + half;
                nlv = ld_w_u4(lo_p + (size_t)ng * ROWS + row, l2);
                nhv = ld_w_u2(hi_p + (size_t)ng * ROWS + row, l2);
                nu = ld_w_u8(u_plane + (size_t)ng * ROWS + row, l2);
                if (((gp + 2) & 3) == 0) nd = h2f(ld_w_u16(d_plane + (size_t)((gp + 2) >> 2) * ROWS + row, l2)) * (1.f / 255.f);
            }
            unsigned ls[4] = {lv.x, lv.y, lv.z, lv.w}, hs[4] = {hv.x & 0xffffu, hv.x >> 16, hv.y & 0xffffu, hv.y >> 16}, qw[16];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned lw = ls[k], hw = hs[k];
                qw[k * 4 + 0] = (lw & 0x03030303u) | ((((hw & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 1] = ((lw >> 2) & 0x03030303u) | (((((hw >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 2] = ((lw >> 4) & 0x03030303u) | (((((hw >> 8) & 15u) * 0x00204081u) & 0x01010101u) << 2);
                qw[k * 4 + 3] = ((lw >> 6) & 0x03030303u) | ((((hw >> 12) * 0x00204081u) & 0x01010101u) << 2);
            }
            group16_tc_multi_256<XQS, NG>(qw, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, gp, gp + 1, d * (float)uv, 3.5f, cnt, acc);
        }
    } else {
        const u8* u_plane = data + (size_t)ROWS * NSB * 128;
        const half_t* d_plane = (const half_t*)(u_plane + (size_t)NG * ROWS);
        const uint4* lo_p = (const uint4*)data;
        uint4 nlv0 = ld_w_u4(lo_p + (size_t)(half * 2 + 0) * ROWS + row, l2);
        uint4 nlv1 = ld_w_u4(lo_p + (size_t)(half * 2 + 1) * ROWS + row, l2);
        u8 nu = ld_w_u8(u_plane + (size_t)half * ROWS + row, l2);
        float nd = h2f(ld_w_u16(d_plane + row, l2)) * (1.f / 255.f);
        for (int gp = 0; gp < NG; gp += 2) {
            uint4 lv0 = nlv0, lv1 = nlv1; u8 uv = nu; float d = nd;
            if (gp + 2 < NG) {
                int ng = gp + 2 + half;
                nlv0 = ld_w_u4(lo_p + (size_t)(ng * 2 + 0) * ROWS + row, l2);
                nlv1 = ld_w_u4(lo_p + (size_t)(ng * 2 + 1) * ROWS + row, l2);
                nu = ld_w_u8(u_plane + (size_t)ng * ROWS + row, l2);
                if (((gp + 2) & 3) == 0) nd = h2f(ld_w_u16(d_plane + (size_t)((gp + 2) >> 2) * ROWS + row, l2)) * (1.f / 255.f);
            }
            unsigned ls[8] = {lv0.x, lv0.y, lv0.z, lv0.w, lv1.x, lv1.y, lv1.z, lv1.w}, qw[16];
#pragma unroll
            for (int k = 0; k < 8; k++) { qw[k * 2] = ls[k] & 0x0f0f0f0fu; qw[k * 2 + 1] = (ls[k] >> 4) & 0x0f0f0f0fu; }
            group16_tc_multi_256<XQS, NG>(qw, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, gp, gp + 1, d * (float)uv, 7.5f, cnt, acc);
        }
    }
}

// Prefill バッチ MoE Gate/Up (256T/CTA, PF_MT=64, 協調 uint4 SMEM xq + Split-K=2 フォールバック + 100% コアレスド act 書出!)
extern "C" __global__ void __launch_bounds__(256, 2) moe_gu_pf(const ExpMeta* meta, int layer,
                                                               const int* order,
                                                               const int* task_e, const int* task_beg,
                                                               const int* task_cnt, const int* ntasks,
                                                               const unsigned* xq, const float2* xss,
                                                               float* __restrict__ act,
                                                               const uint2* s15_lut_g, const uint2* e8p_lut_g) {
    PDL();
    __shared__ uint2 lut[256];
    __shared__ __align__(16) unsigned s_w0[2][4][32][8];
    __shared__ __align__(16) unsigned s_w1[2][4][32][8];
    __shared__ float s_wsc[2][4][32];
    __shared__ __align__(16) unsigned s_xq[2][PF_MT][20];
    __shared__ float2 s_xss[2][PF_MT];
    __shared__ int s_asgs[PF_MT], s_tok[PF_MT];
    if ((int)blockIdx.x >= *ntasks) return;
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int wm = wp >> 1, wn = wp & 1;
    int e = task_e[blockIdx.x], beg = task_beg[blockIdx.x], cnt = task_cnt[blockIdx.x];
    int gu_code = meta[layer * NEXP + e].gu_code;
    const u8* gu_data = (const u8*)meta[layer * NEXP + e].gu_data;
    if (gu_code == 1) lut[tid] = __ldg(s15_lut_g + tid);
    else if (gu_code == 7) lut[tid] = __ldg(e8p_lut_g + tid);
    if (tid < cnt) {
        int a = order[beg + tid];
        s_asgs[tid] = a;
        s_tok[tid] = a / TOPK;
    }
    __syncthreads();

    int row = blockIdx.y * 128 + (tid & 127);
    float acc[8][4] = {};
    exp_dot_tc_multi_256<2 * FF, D>(gu_code, gu_data, row, lut, s_w0, s_w1, s_wsc, s_xq, s_xss, xq, xss, s_tok, cnt, acc);

    // Split-K=2 リダクション (cnt <= 32): wn==1 の部分和を s_w0 (wm=0,1) / s_w1 (wm=2,3) 経由で wn==0 に合算
    float* s_red0 = (float*)s_w0;   // 8,192 B (wm=0,1 用)
    float* s_red1 = (float*)s_w1;   // 8,192 B (wm=2,3 用)
    float* s_ep_out = (float*)s_xq; // 10,240 B >= 32 * 68 * 4 = 8,704 B (0-way bank conflict & 100% コアレスド転置書出用!)
    if (cnt <= 32) {
        if (wn == 1) {
            float* sr = (wm < 2) ? s_red0 : s_red1;
            int wml = wm & 1;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                if (nt * 8 < cnt) {
#pragma unroll
                    for (int k = 0; k < 2; k++) {
#pragma unroll
                        for (int j = 0; j < 4; j++) sr[((wml * 32 + lane) * 8 + nt * 2 + k) * 4 + j] = acc[nt * 2 + k][j];
                    }
                }
            }
        }
        __syncthreads();
        if (wn == 0) {
            float* sr = (wm < 2) ? s_red0 : s_red1;
            int wml = wm & 1;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                if (nt * 8 < cnt) {
#pragma unroll
                    for (int k = 0; k < 2; k++) {
#pragma unroll
                        for (int j = 0; j < 4; j++) acc[nt * 2 + k][j] += sr[((wml * 32 + lane) * 8 + nt * 2 + k) * 4 + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    const half_t* sxd_ptr = (const half_t*)meta[layer * NEXP + task_e[blockIdx.x]].sxd;
    int out_base = blockIdx.y * 64;
    int npass = cnt > 32 ? 2 : 1;
    for (int pass = 0; pass < npass; pass++) {
        int t_off = pass * 32, n_loc = min(32, cnt - t_off);
        if (wn == pass) {
            int row_local_base = wm * 32;
#pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                int out_l = (row_local_base + g + 8 * mi) >> 1;
                float sxd_v = (g & 1) == 0 ? h2f(__ldg(sxd_ptr + out_base + out_l)) : 1.f;
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    if (nt * 8 < n_loc) {
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            int tl = nt * 8 + 2 * q + j;
                            float val = acc[nt * 2 + (mi >> 1)][(mi & 1) * 2 + j];
                            float other = __shfl_xor_sync(0xffffffffu, val, 4);
                            if (tl < n_loc && (g & 1) == 0) s_ep_out[tl * 68 + out_l] = silu(val) * other / sxd_v;
                        }
                    }
                }
            }
        }
        __syncthreads();
        int oc = tid & 63, tl0 = tid >> 6;
        for (int tl = tl0; tl < n_loc; tl += 4) {
            act[(size_t)s_asgs[t_off + tl] * FF + out_base + oc] = s_ep_out[tl * 68 + oc];
        }
        if (pass + 1 < npass) __syncthreads();
    }
}

// Prefill バッチ MoE Down (256T/CTA, PF_MT=64, 協調 uint4 SMEM aq + 1-pass 32-tok 転置 + wts!=nullptr 時は 100% ビット決定論 i64 atomicAdd で 67MB yd を完全撤廃!)
extern "C" __global__ void __launch_bounds__(256, 2) moe_dn_pf(const ExpMeta* meta, int layer,
                                                               const int* order,
                                                               const int* task_e, const int* task_beg,
                                                               const int* task_cnt, const int* ntasks,
                                                               const unsigned* aq, const float2* ass,
                                                               void* __restrict__ y_out, const float* wts,
                                                               const uint2* s15_lut_g, const uint2* e8p_lut_g) {
    PDL();
    __shared__ uint2 lut[256];
    __shared__ __align__(16) union {
        struct {
            unsigned w0[2][4][32][8];
            unsigned w1[2][4][32][8];
            unsigned xq[2][PF_MT][20];
        } st;
        float ep[32][132]; // 16,896 B <= 26,624 B -> 32 トークン一括 0-way 転置 (バリア半減!)
    } sh;
    __shared__ float s_wsc[2][4][32];
    __shared__ float2 s_xss[2][PF_MT];
    __shared__ int s_idx[PF_MT];
    __shared__ float s_wt[PF_MT];
    if ((int)blockIdx.x >= *ntasks) return;
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int wm = wp >> 1, wn = wp & 1;
    int e = task_e[blockIdx.x], beg = task_beg[blockIdx.x], cnt = task_cnt[blockIdx.x];
    const ExpMeta m = meta[layer * NEXP + e];
    if (m.dn_code == 1) lut[tid] = __ldg(s15_lut_g + tid);
    else if (m.dn_code == 7) lut[tid] = __ldg(e8p_lut_g + tid);
    if (tid < cnt) {
        int a = order[beg + tid];
        s_idx[tid] = a;
        if (wts) s_wt[tid] = wts[a];
    }
    __syncthreads();

    int row = blockIdx.y * 128 + (tid & 127);
    float acc[8][4] = {};
    exp_dot_tc_multi_256<D, FF>(m.dn_code, (const u8*)m.dn_data, row, lut, sh.st.w0, sh.st.w1, s_wsc, sh.st.xq, s_xss, aq, ass, s_idx, cnt, acc);

    // Split-K=2 リダクション (cnt <= 32)
    float* s_red0 = (float*)sh.st.w0; // 8,192 B (wm=0,1 用)
    float* s_red1 = (float*)sh.st.w1; // 8,192 B (wm=2,3 用)
    if (cnt <= 32) {
        if (wn == 1) {
            float* sr = (wm < 2) ? s_red0 : s_red1;
            int wml = wm & 1;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                if (nt * 8 < cnt) {
#pragma unroll
                    for (int k = 0; k < 2; k++) {
#pragma unroll
                        for (int j = 0; j < 4; j++) sr[((wml * 32 + lane) * 8 + nt * 2 + k) * 4 + j] = acc[nt * 2 + k][j];
                    }
                }
            }
        }
        __syncthreads();
        if (wn == 0) {
            float* sr = (wm < 2) ? s_red0 : s_red1;
            int wml = wm & 1;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                if (nt * 8 < cnt) {
#pragma unroll
                    for (int k = 0; k < 2; k++) {
#pragma unroll
                        for (int j = 0; j < 4; j++) acc[nt * 2 + k][j] += sr[((wml * 32 + lane) * 8 + nt * 2 + k) * 4 + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    // 100% コアレスド 1-pass 32-tok 転置エピローグ (stride 132 -> 0-way!) + 決定論的固定小数点 i64 atomicAdd!
    int col_base = blockIdx.y * 128;
    int npass = cnt > 32 ? 2 : 1;
    for (int pass = 0; pass < npass; pass++) {
        int t_off = pass * 32, n_loc = min(32, cnt - t_off);
        if (wn == pass) {
            int r0 = wm * 32 + g;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                if (nt * 8 < n_loc) {
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        int tl = nt * 8 + 2 * q + j;
                        if (tl < n_loc) {
                            float wt = wts ? s_wt[t_off + tl] : 1.f;
                            float* dst = &sh.ep[tl][r0];
                            dst[0]  = acc[nt * 2 + 0][0 + j] * wt;
                            dst[8]  = acc[nt * 2 + 0][2 + j] * wt;
                            dst[16] = acc[nt * 2 + 1][0 + j] * wt;
                            dst[24] = acc[nt * 2 + 1][2 + j] * wt;
                        }
                    }
                }
            }
        }
        __syncthreads();
        int cl = tid & 127, tl0 = tid >> 7;
        if (wts) {
            unsigned long long* y_u64 = (unsigned long long*)y_out;
            for (int tl = tl0; tl < n_loc; tl += 2) {
                int tok = s_idx[t_off + tl] / TOPK;
                long long q64 = f32_to_moe_q64(sh.ep[tl][cl]);
                atomicAdd(y_u64 + (size_t)tok * D + col_base + cl, (unsigned long long)q64);
            }
        } else {
            float* y_f = (float*)y_out;
            for (int tl = tl0; tl < n_loc; tl += 2) {
                int asg = s_idx[t_off + tl];
                y_f[(size_t)asg * D + col_base + cl] = sh.ep[tl][cl];
            }
        }
        if (pass + 1 < npass) __syncthreads();
    }
}

// Prefill 専用 MoE 最終注入 (L2 常駐 16.8MB i64 バッファ b.t1 を longlong2 コアレスド読込 -> 100% ビット決定論 & 67MB yd 完全撤廃!)
extern "C" __global__ void __launch_bounds__(256) moe_finish_inject_pf(const long long* y_tot, const float* inj,
                                                                       float* __restrict__ h, int n) {
    PDL();
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int total4 = n * (D / 4);
    if (i4 >= total4) return;
    int b = i4 / (D / 4), c4 = (i4 % (D / 4)) * 4;
    const longlong2* yp = (const longlong2*)(y_tot + (size_t)b * D + c4);
    longlong2 q01 = yp[0], q23 = yp[1];
    float4 y = make_float4((float)q01.x * MOE_Q64_INV, (float)q01.y * MOE_Q64_INV,
                           (float)q23.x * MOE_Q64_INV, (float)q23.y * MOE_Q64_INV);
    const float* ib = inj + b * HC;
    float* hb = h + (size_t)b * HCD + c4;
#pragma unroll
    for (int s = 0; s < HC; s++) {
        float g = 2.f * sigm(ib[s] * 0.25f);
        float4 hv = *(const float4*)(hb + s * D);
        hv.x += y.x * g; hv.y += y.y * g; hv.z += y.z * g; hv.w += y.w * g;
        *(float4*)(hb + s * D) = hv;
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_finish_inject(const float* yd, const float* wts,
                                                                    const float* sh, const float* sg,
                                                                    const float* inj, float* __restrict__ h, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * D) return;
    int b = i / D, c = i % D;
    float y = sigm(sg[b]) * sh[i];
    const float* wb = wts + b * TOPK;
#pragma unroll
    for (int k = 0; k < TOPK; k++) y += wb[k] * yd[(size_t)(b * TOPK + k) * D + c];
    const float* ib = inj + b * HC;
    float* hb = h + (size_t)b * HCD + c;
#pragma unroll
    for (int s = 0; s < HC; s++) hb[s * D] += y * 2.f * sigm(ib[s] * 0.25f);
}

// MoE Finish Inject + 次層 RMSNorm + FWHT128 融合! (grid = HC * n, block = 256, float4 ベクトルロード + Pre-PDL h/w 先読み!)
template <bool XR_F16>
__device__ __forceinline__ void moe_finish_inject_rms_fwht_impl(
    const float* yd, const float* wts,
    const float* sh, const float* sg,
    const float* inj, float* __restrict__ h,
    const float* w_next, float* __restrict__ hn, void* __restrict__ xr) {
    int blk = blockIdx.x, b = blk / HC, s = blk % HC;
    int tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    int o0 = wp * 256 + l * 4, o1 = o0 + 128;
    const float* ws = w_next + s * D;
    float* hs = h + (size_t)blk * D;
    float4 wa = __ldg((const float4*)(ws + o0)), wb = __ldg((const float4*)(ws + o1));
    float4 ha = *(const float4*)(hs + o0), hb = *(const float4*)(hs + o1);
    PDL_WAIT();
    float g_sh = sigm(sg[b]);
    float inj_s = 2.f * sigm(inj[b * HC + s] * 0.25f);
    float4 ya = *(const float4*)(sh + (size_t)b * D + o0);
    float4 yb = *(const float4*)(sh + (size_t)b * D + o1);
    ya = make_float4(g_sh * ya.x, g_sh * ya.y, g_sh * ya.z, g_sh * ya.w);
    yb = make_float4(g_sh * yb.x, g_sh * yb.y, g_sh * yb.z, g_sh * yb.w);
    const float* wb_tok = wts + b * TOPK;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float wk = wb_tok[k];
        const float* yk = yd + (size_t)(b * TOPK + k) * D;
        float4 va = *(const float4*)(yk + o0);
        float4 vb = *(const float4*)(yk + o1);
        ya.x = fmaf(wk, va.x, ya.x); ya.y = fmaf(wk, va.y, ya.y); ya.z = fmaf(wk, va.z, ya.z); ya.w = fmaf(wk, va.w, ya.w);
        yb.x = fmaf(wk, vb.x, yb.x); yb.y = fmaf(wk, vb.y, yb.y); yb.z = fmaf(wk, vb.z, yb.z); yb.w = fmaf(wk, vb.w, yb.w);
    }
    ha = make_float4(fmaf(ya.x, inj_s, ha.x), fmaf(ya.y, inj_s, ha.y), fmaf(ya.z, inj_s, ha.z), fmaf(ya.w, inj_s, ha.w));
    hb = make_float4(fmaf(yb.x, inj_s, hb.x), fmaf(yb.y, inj_s, hb.y), fmaf(yb.z, inj_s, hb.z), fmaf(yb.w, inj_s, hb.w));
    *(float4*)(hs + o0) = ha;
    *(float4*)(hs + o1) = hb;
    float sq = ha.x * ha.x + ha.y * ha.y + ha.z * ha.z + ha.w * ha.w
             + hb.x * hb.x + hb.y * hb.y + hb.z * hb.z + hb.w * hb.w;
    float r = rsqrtf(block_sum(sq) * (1.f / (float)D) + EPS);
    ha = make_float4(ha.x * r * (1.f + wa.x), ha.y * r * (1.f + wa.y), ha.z * r * (1.f + wa.z), ha.w * r * (1.f + wa.w));
    hb = make_float4(hb.x * r * (1.f + wb.x), hb.y * r * (1.f + wb.y), hb.z * r * (1.f + wb.z), hb.w * r * (1.f + wb.w));
    float4 fa = fwht128_warp(ha), fb = fwht128_warp(hb);
    PDL_LAUNCH();
    *(float4*)(hn + (size_t)blk * D + o0) = ha;
    *(float4*)(hn + (size_t)blk * D + o1) = hb;
    if constexpr (XR_F16) {
        *(uint2*)((unsigned*)xr + (((size_t)blk * D + o0) >> 1)) = make_uint2(h2pack(fa.x, fa.y), h2pack(fa.z, fa.w));
        *(uint2*)((unsigned*)xr + (((size_t)blk * D + o1) >> 1)) = make_uint2(h2pack(fb.x, fb.y), h2pack(fb.z, fb.w));
    } else {
        *(float4*)((float*)xr + (size_t)blk * D + o0) = fa;
        *(float4*)((float*)xr + (size_t)blk * D + o1) = fb;
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_finish_inject_rms_fwht(
    const float* yd, const float* wts,
    const float* sh, const float* sg,
    const float* inj, float* __restrict__ h,
    const float* w_next, float* __restrict__ hn, float* __restrict__ xr) {
    moe_finish_inject_rms_fwht_impl<false>(yd, wts, sh, sg, inj, h, w_next, hn, xr);
}

extern "C" __global__ void __launch_bounds__(256) moe_finish_inject_rms_fwht_f16(
    const float* yd, const float* wts,
    const float* sh, const float* sg,
    const float* inj, float* __restrict__ h,
    const float* w_next, float* __restrict__ hn, unsigned* __restrict__ xr_h2) {
    moe_finish_inject_rms_fwht_impl<true>(yd, wts, sh, sg, inj, h, w_next, hn, xr_h2);
}

// ---- PLE ----
extern "C" __global__ void ple_gate(const float* key, const float* q, const float* value, float* __restrict__ gv) {
    PDL();
    int s = blockIdx.x % HC, b = blockIdx.x / HC;
    size_t o = (size_t)b * HCD + s * D;
    float a = 0.f;
    for (int i = threadIdx.x * 4; i < D; i += blockDim.x * 4) {
        float4 kv = *(const float4*)(key + o + i), qv = *(const float4*)(q + o + i);
        a += kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
    }
    float g = block_sum(a) * rsqrtf((float)D);
    float sg = sigm(sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0.f ? 1.f : g < 0.f ? -1.f : 0.f));
    for (int i = threadIdx.x * 4; i < D; i += blockDim.x * 4) {
        float4 vv = *(const float4*)(value + (size_t)b * D + i);
        *(float4*)(gv + o + i) = make_float4(sg * vv.x, sg * vv.y, sg * vv.z, sg * vv.w);
    }
}

__device__ __forceinline__ float ple_at(const float* hist, const float* gvn, int t, int c) {
    return t < 9 ? hist[(size_t)t * HCD + c] : gvn[(size_t)(t - 9) * HCD + c];
}
extern "C" __global__ void ple_conv(const float* gv, const float* gvn, const float* w,
                                    float* __restrict__ hist, float* __restrict__ h, int n, int commit_inplace) {
    PDL();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float4 k = *(const float4*)(w + c * 4);
    float r[9];
#pragma unroll
    for (int i = 0; i < 9; i++) r[i] = hist[(size_t)i * HCD + c];
    for (int b = 0; b < n; b++) {
        float cur = gvn[(size_t)b * HCD + c];
        float x = k.x * r[0] + k.y * r[3] + k.z * r[6] + k.w * cur;
        h[(size_t)b * HCD + c] += gv[(size_t)b * HCD + c] + silu(x);
        r[0] = r[1]; r[1] = r[2]; r[2] = r[3]; r[3] = r[4]; r[4] = r[5]; r[5] = r[6]; r[6] = r[7]; r[7] = r[8]; r[8] = cur;
    }
    if (commit_inplace) {
#pragma unroll
        for (int i = 0; i < 9; i++) hist[(size_t)i * HCD + c] = r[i];
    }
}
extern "C" __global__ void ple_commit(const float* gvn, float* __restrict__ hist, const int* keep) {
    PDL();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    int k = *keep;
    float t[9];
#pragma unroll
    for (int i = 0; i < 9; i++) t[i] = ple_at(hist, gvn, k + i, c);
#pragma unroll
    for (int i = 0; i < 9; i++) hist[(size_t)i * HCD + c] = t[i];
}

// ---- DFly2 カーネル (ロード専用カーネルは非同期 HtoD との PDL 重複を防ぐため PDL なし) ----
extern "C" __global__ void quant_rows_bf16(const bf16* src, int cols, u8* __restrict__ dst, float* __restrict__ scale) {
    const bf16* r = src + (size_t)blockIdx.x * cols;
    float m = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, fabsf(bf(r[c])));
    m = block_max(m);
    float s = m > 0.f ? m / 448.f : 1.f, inv = 1.f / s;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[(size_t)blockIdx.x * cols + c] = (u8)f2e4m3(bf(r[c]) * inv);
    if (threadIdx.x == 0) scale[blockIdx.x] = s;
}

// Blackwell HW cvt.rn.f16x2.e4m3x2 + fma.rn.f16x2 + SMEM half2 x (|x_scaled|<=16 で FP16 オーバーフロー完全防止 + Pre-PDL 重み先読み!)
// IN_MODE: 0=通常x, 1=silu(g)*u融合; OUT_MODE: 0=(base?base:0)+s, 1=base+base2+s
template <int IN_MODE, int OUT_MODE>
__device__ __forceinline__ void mv_fp8_n1_impl(const u8* w, const float* sc,
                                               const float* x0_p, const float* x1_p,
                                               const float* base, const float* base2,
                                               float* __restrict__ y, int rows, int cols) {
    __shared__ __align__(16) unsigned s_xh[2048]; // max cols=4096 -> 8 KB SMEM
    int tid = threadIdx.x;
    int hw = (blockIdx.x * 128 + tid) >> 4, l16 = tid & 15;
    int r0 = hw * 2, r1 = r0 + 1;
    bool ok0 = r0 < rows, ok1 = r1 < rows;
    const uint4* wr0 = (const uint4*)(w + (size_t)(ok0 ? r0 : 0) * cols);
    const uint4* wr1 = (const uint4*)(w + (size_t)(ok1 ? r1 : 0) * cols);
    int n16 = cols >> 4;
    uint4 nv0 = l16 < n16 ? __ldg(wr0 + l16) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nv1 = l16 < n16 ? __ldg(wr1 + l16) : make_uint4(0u, 0u, 0u, 0u);
    PDL_WAIT();

    int n4 = cols >> 2;
    float mx = 0.f;
    for (int i = tid; i < n4; i += 128) {
        float4 a;
        if constexpr (IN_MODE == 1) {
            float4 g = *((const float4*)x0_p + i), u = *((const float4*)x1_p + i);
            a = make_float4(silu(g.x) * u.x, silu(g.y) * u.y, silu(g.z) * u.z, silu(g.w) * u.w);
        } else {
            a = *((const float4*)x0_p + i);
        }
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    mx = block_max(mx);
    float x_scale = mx > 1e-30f ? mx * (1.f / 16.f) : 1.f;
    float inv_xs = mx > 1e-30f ? 16.f / mx : 0.f;
    for (int i = tid; i < n4; i += 128) {
        float4 a;
        if constexpr (IN_MODE == 1) {
            float4 g = *((const float4*)x0_p + i), u = *((const float4*)x1_p + i);
            a = make_float4(silu(g.x) * u.x, silu(g.y) * u.y, silu(g.z) * u.z, silu(g.w) * u.w);
        } else {
            a = *((const float4*)x0_p + i);
        }
        ((uint2*)s_xh)[i] = make_uint2(h2pack(a.x * inv_xs, a.y * inv_xs), h2pack(a.z * inv_xs, a.w * inv_xs));
    }
    __syncthreads();

    auto dot16_h2 = [](uint4 v, uint4 x0, uint4 x1) -> float {
        unsigned h0 = 0u, h1 = 0u;
        h0 = fma_f16x2(e4m3x2_f16(v.x),       x0.x, h0);
        h1 = fma_f16x2(e4m3x2_f16(v.x >> 16), x0.y, h1);
        h0 = fma_f16x2(e4m3x2_f16(v.y),       x0.z, h0);
        h1 = fma_f16x2(e4m3x2_f16(v.y >> 16), x0.w, h1);
        h0 = fma_f16x2(e4m3x2_f16(v.z),       x1.x, h0);
        h1 = fma_f16x2(e4m3x2_f16(v.z >> 16), x1.y, h1);
        h0 = fma_f16x2(e4m3x2_f16(v.w),       x1.z, h0);
        h1 = fma_f16x2(e4m3x2_f16(v.w >> 16), x1.w, h1);
        return h2_sum_f32(h0) + h2_sum_f32(h1);
    };
    float s0 = 0.f, s1 = 0.f;
    for (int i = l16; i < n16; i += 16) {
        uint4 v0 = nv0, v1 = nv1;
        if (i + 16 < n16) {
            nv0 = __ldg(wr0 + i + 16);
            nv1 = __ldg(wr1 + i + 16);
        }
        const uint4* xh = (const uint4*)(s_xh + i * 8);
        uint4 x0 = xh[0], x1 = xh[1];
        s0 += dot16_h2(v0, x0, x1);
        s1 += dot16_h2(v1, x0, x1);
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    PDL_LAUNCH();
    if (l16 == 0) {
        if constexpr (OUT_MODE == 1) {
            if (ok0) y[r0] = base[r0] + base2[r0] + s0 * (sc[r0] * x_scale);
            if (ok1) y[r1] = base[r1] + base2[r1] + s1 * (sc[r1] * x_scale);
        } else {
            if (ok0) y[r0] = (base ? base[r0] : 0.f) + s0 * (sc[r0] * x_scale);
            if (ok1) y[r1] = (base ? base[r1] : 0.f) + s1 * (sc[r1] * x_scale);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 5) mv_fp8_n1(const u8* w, const float* sc,
                                                               const float* x, const float* base,
                                                               float* __restrict__ y, int rows, int cols) {
    mv_fp8_n1_impl<0, 0>(w, sc, x, nullptr, base, nullptr, y, rows, cols);
}
extern "C" __global__ void __launch_bounds__(128, 5) mv_fp8_n1_in_swiglu(const u8* w, const float* sc,
                                                                         const float* g, const float* u,
                                                                         const float* base, float* __restrict__ y,
                                                                         int rows, int cols) {
    mv_fp8_n1_impl<1, 0>(w, sc, g, u, base, nullptr, y, rows, cols);
}
extern "C" __global__ void __launch_bounds__(128, 5) mv_fp8_n1_add2(const u8* w, const float* sc,
                                                                    const float* x, const float* base1,
                                                                    const float* base2, float* __restrict__ y,
                                                                    int rows, int cols) {
    mv_fp8_n1_impl<0, 1>(w, sc, x, nullptr, base1, base2, y, rows, cols);
}

template <int MODE>
__device__ __forceinline__ void mv_fp8_tc_impl(const u8* w, const float* sc,
                                               const float* x, float* __restrict__ y, int rows, int cols, int T) {
    __shared__ float red[7][32][8];
    PDL();
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3, r0 = blockIdx.x * 32;
    const u8* wr[4];
#pragma unroll
    for (int i = 0; i < 4; i++) wr[i] = w + (size_t)min(r0 + g + 8 * i, rows - 1) * cols + 16 * q;
    bool tok = g < T;
    const float* xr = x + (size_t)(tok ? g : 0) * cols + 16 * q;
    uint4 na[4];
    if (wp * 64 < cols) {
#pragma unroll
        for (int i = 0; i < 4; i++) na[i] = ld_cs_u4((const uint4*)(wr[i] + wp * 64));
    }
    float c[8] = {};
    for (int k = wp * 64; k < cols; k += 512) {
        uint4 a[4] = {na[0], na[1], na[2], na[3]};
        if (k + 512 < cols) {
#pragma unroll
            for (int i = 0; i < 4; i++) na[i] = ld_cs_u4((const uint4*)(wr[i] + k + 512));
        }
#pragma unroll
        for (int s = 0; s < 4; s++) {
            float4 v = tok ? *((const float4*)(xr + k) + s) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
            unsigned u[4] = {(&a[0].x)[s], (&a[1].x)[s], (&a[2].x)[s], (&a[3].x)[s]};
            unsigned A0[4] = {cvt8x2<false>(u[0], 0), cvt8x2<false>(u[1], 0), cvt8x2<false>(u[0], 1), cvt8x2<false>(u[1], 1)};
            unsigned A1[4] = {cvt8x2<false>(u[2], 0), cvt8x2<false>(u[3], 0), cvt8x2<false>(u[2], 1), cvt8x2<false>(u[3], 1)};
            mma_f16(c, A0, b0, b1);
            mma_f16(c + 4, A1, b0, b1);
        }
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 8; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (wp) return;

    if constexpr (MODE == 2) {
        int out_rows = rows >> 1;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + g + 8 * i;
            float s = r < rows ? sc[r] : 0.f;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                float v = c[2 * i + j];
#pragma unroll
                for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
                v *= s;
                float other = __shfl_xor_sync(0xffffffffu, v, 4);
                if (tt < T && r < rows && (g & 1) == 0) y[(size_t)tt * out_rows + (r >> 1)] = silu(v) * other;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + g + 8 * i;
            if (r >= rows) continue;
            float s = sc[r];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < T) {
                    float v = c[2 * i + j];
#pragma unroll
                    for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
                    if constexpr (MODE == 1) y[(size_t)tt * rows + r] += v * s;
                    else y[(size_t)tt * rows + r] = v * s;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) mv_fp8_tc(const u8* w, const float* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_fp8_tc_impl<0>(w, sc, x, y, rows, cols, T);
}
extern "C" __global__ void __launch_bounds__(256) mv_fp8_tc_add(const u8* w, const float* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_fp8_tc_impl<1>(w, sc, x, y, rows, cols, T);
}
extern "C" __global__ void __launch_bounds__(256) mv_fp8_tc_swiglu(const u8* w, const float* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_fp8_tc_impl<2>(w, sc, x, y, rows, cols, T);
}

// 16 行/ブロック 4-warp FP8 Tensor Core (36 SM wave 最適化: 2048行->128 blk=1 wave, 1.5 KB smem, Pre-PDL 先読み!)
template <int MODE>
__device__ __forceinline__ void mv_fp8_tc16_impl(const u8* w, const float* sc,
                                                 const float* x, float* __restrict__ y, int rows, int cols, int T) {
    __shared__ float red[3][32][4];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3, r0 = blockIdx.x * 16;
    const u8* wr0 = w + (size_t)min(r0 + g, rows - 1) * cols + 16 * q;
    const u8* wr1 = w + (size_t)min(r0 + g + 8, rows - 1) * cols + 16 * q;
    uint4 na0 = wp * 64 < cols ? ld_cs_u4((const uint4*)(wr0 + wp * 64)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 na1 = wp * 64 < cols ? ld_cs_u4((const uint4*)(wr1 + wp * 64)) : make_uint4(0u, 0u, 0u, 0u);
    PDL_WAIT();
    bool tok = g < T;
    const float* xr = x + (size_t)(tok ? g : 0) * cols + 16 * q;
    float c[4] = {};
    for (int k = wp * 64; k < cols; k += 256) {
        uint4 a0 = na0, a1 = na1;
        if (k + 256 < cols) {
            na0 = ld_cs_u4((const uint4*)(wr0 + k + 256));
            na1 = ld_cs_u4((const uint4*)(wr1 + k + 256));
        }
        auto step_mma = [&](unsigned u0, unsigned u1, int s) {
            float4 v = tok ? *((const float4*)(xr + k) + s) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
            unsigned A0[4] = {cvt8x2<false>(u0, 0), cvt8x2<false>(u1, 0), cvt8x2<false>(u0, 1), cvt8x2<false>(u1, 1)};
            mma_f16(c, A0, b0, b1);
        };
        step_mma(a0.x, a1.x, 0);
        step_mma(a0.y, a1.y, 1);
        step_mma(a0.z, a1.z, 2);
        step_mma(a0.w, a1.w, 3);
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    PDL_LAUNCH();
    if (wp) return;

    if constexpr (MODE == 2) {
        int out_rows = rows >> 1;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int r = r0 + g + 8 * i;
            float s = r < rows ? sc[r] : 0.f;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                float v = (c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j]) * s;
                float other = __shfl_xor_sync(0xffffffffu, v, 4);
                if (tt < T && r < rows && (g & 1) == 0) y[(size_t)tt * out_rows + (r >> 1)] = silu(v) * other;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int r = r0 + g + 8 * i;
            if (r >= rows) continue;
            float s = sc[r];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < T) {
                    float v = (c[2 * i + j] + red[0][lane][2 * i + j] + red[1][lane][2 * i + j] + red[2][lane][2 * i + j]) * s;
                    if constexpr (MODE == 1) y[(size_t)tt * rows + r] += v;
                    else y[(size_t)tt * rows + r] = v;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 5) mv_fp8_tc16(const u8* w, const float* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_fp8_tc16_impl<0>(w, sc, x, y, rows, cols, T);
}
extern "C" __global__ void __launch_bounds__(128, 5) mv_fp8_tc16_add(const u8* w, const float* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_fp8_tc16_impl<1>(w, sc, x, y, rows, cols, T);
}
extern "C" __global__ void __launch_bounds__(128, 5) mv_fp8_tc16_swiglu(const u8* w, const float* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_fp8_tc16_impl<2>(w, sc, x, y, rows, cols, T);
}

// ---- DFly2 Group-32 Symmetric INT4 (Q4_32: 0.5625 B/w -> 179 MB 総VRAM & L2常駐 17.7 MB 補正ループ!) ----
// パッキング: 1 グループ (32 要素) = 4 u32 (16 B) + 1 f16 scale.
// u32[q] (q=0..3) の byte b (0..3) = (u_{4q+b} & 0xf) | ((u_{16+4q+b} & 0xf) << 4), u = clamp(round(w/s), -7, 7) + 8.
extern "C" __global__ void __launch_bounds__(256) quant_rows_bf16_q4(const bf16* src, int cols,
                                                                     unsigned* __restrict__ dst_w, half_t* __restrict__ dst_sc) {
    int r = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int ng = cols >> 5;
    const bf16* row = src + (size_t)r * cols;
    unsigned* wrow = dst_w + (size_t)r * (cols >> 3);
    half_t* srow = dst_sc + (size_t)r * ng;
    for (int g = wp; g < ng; g += 8) {
        float w = bf(row[g * 32 + lane]);
        float mx = warp_max(fabsf(w));
        float s = mx > 0.f ? mx * (1.f / 7.f) : 0.f;
        float inv = mx > 0.f ? 7.f / mx : 0.f;
        int q = max(-7, min(7, __float2int_rn(w * inv))) + 8;
        unsigned q_hi = __shfl_down_sync(0xffffffffu, (unsigned)q, 16);
        unsigned bv = ((unsigned)q & 0xfu) | ((q_hi & 0xfu) << 4);
        unsigned b1 = __shfl_down_sync(0xffffffffu, bv, 1);
        unsigned b2 = __shfl_down_sync(0xffffffffu, bv, 2);
        unsigned b3 = __shfl_down_sync(0xffffffffu, bv, 3);
        if (lane < 16 && (lane & 3) == 0) {
            wrow[g * 4 + (lane >> 2)] = bv | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) srow[g] = f2h(s);
    }
}

// n=1 Q4_32 MatVec (L2常駐向け __ldg ロード + ブロック内 x の Group-32 INT8 量子化 + dp4a + 2段パイプライン, cols <= 4096)
extern "C" __global__ void __launch_bounds__(128, 6) mv_q4_n1(const unsigned* w, const half_t* sc,
                                                              const float* x, const float* base,
                                                              float* __restrict__ y, int rows, int cols) {
    PDL();
    __shared__ __align__(16) unsigned s_xq[4096 / 4]; // 4096 B
    __shared__ float2 s_xs[4096 / 32];                // 1024 B
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int ng = cols >> 5;
    // 4 warp で入力 x を Group-32 INT8 量子化して smem に展開 (追加カーネル不要!)
    for (int g = wp; g < ng; g += 4) {
        float xv = x[g * 32 + lane];
        float mx = warp_max(fabsf(xv));
        float xs = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
        float inv = mx > 1e-30f ? 127.f / mx : 0.f;
        int q = max(-127, min(127, __float2int_rn(xv * inv)));
        int qsum = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        unsigned qb = (unsigned)q & 0xffu;
        unsigned q1 = __shfl_down_sync(0xffffffffu, qb, 1);
        unsigned q2 = __shfl_down_sync(0xffffffffu, qb, 2);
        unsigned q3 = __shfl_down_sync(0xffffffffu, qb, 3);
        if ((lane & 3) == 0) s_xq[g * 8 + (lane >> 2)] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (lane == 0) s_xs[g] = make_float2(xs, 8.f * (float)qsum);
    }
    __syncthreads();

    int hw = (blockIdx.x * 128 + tid) >> 4, l16 = tid & 15;
    int r0 = hw * 2, r1 = r0 + 1;
    bool ok0 = r0 < rows, ok1 = r1 < rows;
    const uint4* wr0 = (const uint4*)(w + (size_t)(ok0 ? r0 : 0) * (cols >> 3));
    const uint4* wr1 = (const uint4*)(w + (size_t)(ok1 ? r1 : 0) * (cols >> 3));
    const half_t* sr0 = sc + (size_t)(ok0 ? r0 : 0) * ng;
    const half_t* sr1 = sc + (size_t)(ok1 ? r1 : 0) * ng;

    float s0 = 0.f, s1 = 0.f;
    uint4 nv0 = l16 < ng ? __ldg(wr0 + l16) : make_uint4(0, 0, 0, 0);
    uint4 nv1 = l16 < ng ? __ldg(wr1 + l16) : make_uint4(0, 0, 0, 0);
    half_t ns0 = l16 < ng ? __ldg(sr0 + l16) : 0;
    half_t ns1 = l16 < ng ? __ldg(sr1 + l16) : 0;
    for (int g = l16; g < ng; g += 16) {
        uint4 v0 = nv0, v1 = nv1;
        half_t hs0 = ns0, hs1 = ns1;
        if (g + 16 < ng) {
            nv0 = __ldg(wr0 + g + 16);
            nv1 = __ldg(wr1 + g + 16);
            ns0 = __ldg(sr0 + g + 16);
            ns1 = __ldg(sr1 + g + 16);
        }
        uint4 x0 = ((const uint4*)s_xq)[g * 2 + 0];
        uint4 x1 = ((const uint4*)s_xq)[g * 2 + 1];
        float2 xs = s_xs[g];
        int ig0 = 0, ig1 = 0;
        ig0 = __dp4a((int)(v0.x & 0x0f0f0f0fu),        (int)x0.x, ig0);
        ig0 = __dp4a((int)((v0.x >> 4) & 0x0f0f0f0fu), (int)x1.x, ig0);
        ig0 = __dp4a((int)(v0.y & 0x0f0f0f0fu),        (int)x0.y, ig0);
        ig0 = __dp4a((int)((v0.y >> 4) & 0x0f0f0f0fu), (int)x1.y, ig0);
        ig0 = __dp4a((int)(v0.z & 0x0f0f0f0fu),        (int)x0.z, ig0);
        ig0 = __dp4a((int)((v0.z >> 4) & 0x0f0f0f0fu), (int)x1.z, ig0);
        ig0 = __dp4a((int)(v0.w & 0x0f0f0f0fu),        (int)x0.w, ig0);
        ig0 = __dp4a((int)((v0.w >> 4) & 0x0f0f0f0fu), (int)x1.w, ig0);
        s0 += ((float)ig0 - xs.y) * (h2f(hs0) * xs.x);

        ig1 = __dp4a((int)(v1.x & 0x0f0f0f0fu),        (int)x0.x, ig1);
        ig1 = __dp4a((int)((v1.x >> 4) & 0x0f0f0f0fu), (int)x1.x, ig1);
        ig1 = __dp4a((int)(v1.y & 0x0f0f0f0fu),        (int)x0.y, ig1);
        ig1 = __dp4a((int)((v1.y >> 4) & 0x0f0f0f0fu), (int)x1.y, ig1);
        ig1 = __dp4a((int)(v1.z & 0x0f0f0f0fu),        (int)x0.z, ig1);
        ig1 = __dp4a((int)((v1.z >> 4) & 0x0f0f0f0fu), (int)x1.z, ig1);
        ig1 = __dp4a((int)(v1.w & 0x0f0f0f0fu),        (int)x0.w, ig1);
        ig1 = __dp4a((int)((v1.w >> 4) & 0x0f0f0f0fu), (int)x1.w, ig1);
        s1 += ((float)ig1 - xs.y) * (h2f(hs1) * xs.x);
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    if (l16 == 0) {
        if (ok0) y[r0] = (base ? base[r0] : 0.f) + s0;
        if (ok1) y[r1] = (base ? base[r1] : 0.f) + s1;
    }
}

// バッチ Q4_32 Tensor Core (mma_s8 m16n8k32 = Group-32 と 1対1一致! レジスタ内量子化 + ld.global.cs 非汚染ロード!)
template <int MODE>
__device__ __forceinline__ void mv_q4_tc_impl(const unsigned* w, const half_t* sc,
                                              const float* x, float* __restrict__ y, int rows, int cols, int T) {
    __shared__ float red[7][32][8];
    PDL();
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, tg = lane >> 2, q = lane & 3, r0 = blockIdx.x * 32;
    int ng = cols >> 5, w_stride = cols >> 3;
    const unsigned* wr[4];
    const half_t* sr[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int rr = min(r0 + tg + 8 * i, rows - 1);
        wr[i] = w + (size_t)rr * w_stride + q;
        sr[i] = sc + (size_t)rr * ng;
    }
    bool tok = tg < T;
    const float* xr = x + (size_t)(tok ? tg : 0) * cols + 4 * q;
    float c[8] = {};
    for (int g = wp; g < ng; g += 8) {
        // 先に重みロード (ld.global.cs) を発行し、x 量子化・シャッフルの裏で GDDR7 レイテンシを隠蔽!
        unsigned u0 = ld_cs_u1(wr[0] + g * 4), u1 = ld_cs_u1(wr[1] + g * 4);
        unsigned u2 = ld_cs_u1(wr[2] + g * 4), u3 = ld_cs_u1(wr[3] + g * 4);
        half_t hs0 = ld_cs_u16(sr[0] + g), hs1 = ld_cs_u16(sr[1] + g);
        half_t hs2 = ld_cs_u16(sr[2] + g), hs3 = ld_cs_u16(sr[3] + g);
        // 4 レーン (q=0..3) がトークン tg のグループ g (32 要素) を保持 -> 2 回の shuffle でレジスタ内量子化!
        float4 xa = tok ? *(const float4*)(xr + g * 32) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 xb = tok ? *(const float4*)(xr + g * 32 + 16) : make_float4(0.f, 0.f, 0.f, 0.f);
        float mx = fmaxf(fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w))),
                         fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float xs = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
        float inv = mx > 1e-30f ? 127.f / mx : 0.f;
        int qa0 = max(-127, min(127, __float2int_rn(xa.x * inv)));
        int qa1 = max(-127, min(127, __float2int_rn(xa.y * inv)));
        int qa2 = max(-127, min(127, __float2int_rn(xa.z * inv)));
        int qa3 = max(-127, min(127, __float2int_rn(xa.w * inv)));
        int qb0 = max(-127, min(127, __float2int_rn(xb.x * inv)));
        int qb1 = max(-127, min(127, __float2int_rn(xb.y * inv)));
        int qb2 = max(-127, min(127, __float2int_rn(xb.z * inv)));
        int qb3 = max(-127, min(127, __float2int_rn(xb.w * inv)));
        unsigned b0 = ((unsigned)qa0 & 0xffu) | (((unsigned)qa1 & 0xffu) << 8) | (((unsigned)qa2 & 0xffu) << 16) | (((unsigned)qa3 & 0xffu) << 24);
        unsigned b1 = ((unsigned)qb0 & 0xffu) | (((unsigned)qb1 & 0xffu) << 8) | (((unsigned)qb2 & 0xffu) << 16) | (((unsigned)qb3 & 0xffu) << 24);
        int qsum = qa0 + qa1 + qa2 + qa3 + qb0 + qb1 + qb2 + qb3;
        qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
        qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
        float xs_t0 = __shfl_sync(0xffffffffu, xs, (2 * q) * 4);
        float xs_t1 = __shfl_sync(0xffffffffu, xs, (2 * q + 1) * 4);
        float q8_t0 = 8.f * (float)__shfl_sync(0xffffffffu, qsum, (2 * q) * 4);
        float q8_t1 = 8.f * (float)__shfl_sync(0xffffffffu, qsum, (2 * q + 1) * 4);

        float ws0 = h2f(hs0), ws1 = h2f(hs1), ws2 = h2f(hs2), ws3 = h2f(hs3);
        unsigned A0[4] = {u0 & 0x0f0f0f0fu, u1 & 0x0f0f0f0fu, (u0 >> 4) & 0x0f0f0f0fu, (u1 >> 4) & 0x0f0f0f0fu};
        unsigned A1[4] = {u2 & 0x0f0f0f0fu, u3 & 0x0f0f0f0fu, (u2 >> 4) & 0x0f0f0f0fu, (u3 >> 4) & 0x0f0f0f0fu};
        int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
        mma_s8(d0, A0, b0, b1);
        mma_s8(d1, A1, b0, b1);
        c[0] += ((float)d0[0] - q8_t0) * (ws0 * xs_t0);
        c[1] += ((float)d0[1] - q8_t1) * (ws0 * xs_t1);
        c[2] += ((float)d0[2] - q8_t0) * (ws1 * xs_t0);
        c[3] += ((float)d0[3] - q8_t1) * (ws1 * xs_t1);
        c[4] += ((float)d1[0] - q8_t0) * (ws2 * xs_t0);
        c[5] += ((float)d1[1] - q8_t1) * (ws2 * xs_t1);
        c[6] += ((float)d1[2] - q8_t0) * (ws3 * xs_t0);
        c[7] += ((float)d1[3] - q8_t1) * (ws3 * xs_t1);
    }
    if (wp) {
#pragma unroll
        for (int i = 0; i < 8; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (wp) return;

    if constexpr (MODE == 2) {
        int out_rows = rows >> 1;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + tg + 8 * i;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                float v = c[2 * i + j];
#pragma unroll
                for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
                float other = __shfl_xor_sync(0xffffffffu, v, 4);
                if (tt < T && r < rows && (tg & 1) == 0) y[(size_t)tt * out_rows + (r >> 1)] = silu(v) * other;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + tg + 8 * i;
            if (r >= rows) continue;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < T) {
                    float v = c[2 * i + j];
#pragma unroll
                    for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
                    if constexpr (MODE == 1) y[(size_t)tt * rows + r] += v;
                    else y[(size_t)tt * rows + r] = v;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) mv_q4_tc(const unsigned* w, const half_t* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_q4_tc_impl<0>(w, sc, x, y, rows, cols, T);
}
extern "C" __global__ void __launch_bounds__(256, 3) mv_q4_tc_add(const unsigned* w, const half_t* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_q4_tc_impl<1>(w, sc, x, y, rows, cols, T);
}
extern "C" __global__ void __launch_bounds__(256, 3) mv_q4_tc_swiglu(const unsigned* w, const half_t* sc, const float* x, float* y, int rows, int cols, int T) {
    mv_q4_tc_impl<2>(w, sc, x, y, rows, cols, T);
}

extern "C" __global__ void swiglu(const float* g, const float* u, float* __restrict__ out, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu(g[i]) * u[i];
}
extern "C" __global__ void add2(float* __restrict__ y, const float* a, const float* b, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
extern "C" __global__ void add3(float* __restrict__ y, const float* a, const float* b, const float* c, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i] + c[i];
}
extern "C" __global__ void select_row(const float* src, const int* keep, float* __restrict__ x, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = src[(size_t)(*keep - 1) * n + i];
}
extern "C" __global__ void dr_init(float* __restrict__ x, const float* e0, const float* fus,
                                   const float* gate, const float* mask) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NB * D) return;
    int c = i % D;
    x[i] = i < D ? e0[c] + fus[c] * gate[c] : mask[c];
}

extern "C" __global__ void __launch_bounds__(256) dr_qk(const float* c_all, float* __restrict__ cq,
                                                        float* __restrict__ kbc, float* __restrict__ vbc,
                                                        const float* qw, const float* kw,
                                                        int slot, const int* pp) {
    PDL();
    __shared__ float t[HD];
    int hb = blockIdx.x, i = threadIdx.x, pos = *pp + slot;
    bool isq = hb < NH;
    int h = isq ? hb : hb - NH;
    float x = isq ? c_all[1024 + h * HD + i] : c_all[h * HD + i];
    float r = rsqrtf(block_sum(x * x) * (1.f / (float)HD) + EPS);
    t[i] = x * r * (1.f + (isq ? qw[i] : kw[i]));
    __syncthreads();
    float y = t[i];
    if (i < ROPE) {
        float sn, cs;
        rope_sincos(pos, i & 31, &sn, &cs);
        y = i < 32 ? t[i] * cs - t[i + 32] * sn : t[i] * cs + t[i - 32] * sn;
    }
    if (isq) cq[h * HD + i] = y;
    else { kbc[(slot * NKV + h) * HD + i] = y; vbc[(slot * NKV + h) * HD + i] = c_all[512 + h * HD + i]; }
}

template <bool KV_Q8>
__device__ __forceinline__ void dr_cattn_impl(const float* q, const void* kc_raw, const void* vc_raw,
                                              const half_t* ks, const half_t* vs,
                                              const int* sel_blk, const int* keep_ptr,
                                              const int* pp, const float* kbc, const float* vbc,
                                              int slot, const float* sink, const float* relb,
                                              const float* glin, const float* gbias, float* __restrict__ out) {
    PDL();
    __shared__ float qs[HD];
    __shared__ float sh_m[8], sh_l[8];
    __shared__ float sh_o[8][HD];
    __shared__ float bs[NB];
    __shared__ int s_sel[IX_TOPK];
    int h = blockIdx.x, kh = h / (NH / NKV), t = threadIdx.x, w = t >> 5, l = t & 31;
    int pos0 = *pp;
    int n_blk = pos0 >> 2;
    bool sparse = (n_blk > IX_TOPK);
    int n_tail = pos0 & 3;
    int tail_base = n_blk << 2;
    int total = sparse ? (IX_BUDGET + n_tail) : pos0;

    if (sparse) {
        const int* sr = sel_blk + (size_t)(*keep_ptr - 1) * IX_TOPK;
        s_sel[t] = sr[t];
        s_sel[t + 256] = sr[t + 256];
    }
    qs[t] = q[h * HD + t];
    __syncthreads();

    auto map_pos = [&](int idx) -> int {
        if (!sparse) return idx;
        if (idx < IX_BUDGET) return (s_sel[idx >> 2] << 2) + (idx & 3);
        return tail_base + (idx - IX_BUDGET);
    };

    float mw = -INFINITY_F, lw = 0.f;
    float ov[8] = {};
    float4 qa = *(const float4*)(qs + l * 8), qb = *(const float4*)(qs + l * 8 + 4);
    if constexpr (!KV_Q8) {
        const bf16* kc = (const bf16*)kc_raw;
        const bf16* vc = (const bf16*)vc_raw;
        uint4 nku = {}, nvu = {};
        if (w < total) {
            int p0 = map_pos(w);
            size_t kv0 = (size_t)p0 * NKV * HD + kh * HD + l * 8;
            nku = *((const uint4*)(kc + kv0));
            nvu = *((const uint4*)(vc + kv0));
        }
        for (int idx = w; idx < total; idx += 8) {
            uint4 ku = nku, vu = nvu;
            if (idx + 8 < total) {
                int pn = map_pos(idx + 8);
                size_t kv_next = (size_t)pn * NKV * HD + kh * HD + l * 8;
                nku = *((const uint4*)(kc + kv_next));
                nvu = *((const uint4*)(vc + kv_next));
            }
            float s = bf(ku.x & 0xffffu) * qa.x + bf(ku.x >> 16) * qa.y + bf(ku.y & 0xffffu) * qa.z + bf(ku.y >> 16) * qa.w
                    + bf(ku.z & 0xffffu) * qb.x + bf(ku.z >> 16) * qb.y + bf(ku.w & 0xffffu) * qb.z + bf(ku.w >> 16) * qb.w;
            s = warp_sum(s) * 0.0625f;
            float mn = fmaxf(mw, s);
            float alpha = mw > -1e29f ? __expf(mw - mn) : 0.f;
            float ex = __expf(s - mn);
            lw = fmaf(lw, alpha, ex);
            mw = mn;
            ov[0] = fmaf(ov[0], alpha, ex * bf(vu.x & 0xffffu)); ov[1] = fmaf(ov[1], alpha, ex * bf(vu.x >> 16));
            ov[2] = fmaf(ov[2], alpha, ex * bf(vu.y & 0xffffu)); ov[3] = fmaf(ov[3], alpha, ex * bf(vu.y >> 16));
            ov[4] = fmaf(ov[4], alpha, ex * bf(vu.z & 0xffffu)); ov[5] = fmaf(ov[5], alpha, ex * bf(vu.z >> 16));
            ov[6] = fmaf(ov[6], alpha, ex * bf(vu.w & 0xffffu)); ov[7] = fmaf(ov[7], alpha, ex * bf(vu.w >> 16));
        }
    } else {
        const signed char* kc = (const signed char*)kc_raw;
        const signed char* vc = (const signed char*)vc_raw;
        int grp = l >> 3;
        uint2 nku = {}, nvu = {};
        float nksc = 0.f, nvsc = 0.f;
        if (w < total) {
            int p0 = map_pos(w);
            size_t kv0 = (size_t)p0 * NKV * HD + kh * HD + l * 8;
            nku = *((const uint2*)(kc + kv0));
            nvu = *((const uint2*)(vc + kv0));
            nksc = h2f(ks[((size_t)p0 * NKV + kh) * 4 + grp]);
            nvsc = h2f(vs[((size_t)p0 * NKV + kh) * 4 + grp]);
        }
        for (int idx = w; idx < total; idx += 8) {
            uint2 ku = nku, vu = nvu;
            float ksc = nksc, vsc = nvsc;
            if (idx + 8 < total) {
                int pn = map_pos(idx + 8);
                size_t kv_next = (size_t)pn * NKV * HD + kh * HD + l * 8;
                nku = *((const uint2*)(kc + kv_next));
                nvu = *((const uint2*)(vc + kv_next));
                nksc = h2f(ks[((size_t)pn * NKV + kh) * 4 + grp]);
                nvsc = h2f(vs[((size_t)pn * NKV + kh) * 4 + grp]);
            }
            float s = warp_sum(q8_dot8(ku, qa, qb) * ksc) * 0.0625f;
            float mn = fmaxf(mw, s);
            float alpha = mw > -1e29f ? __expf(mw - mn) : 0.f;
            float ex = __expf(s - mn);
            lw = fmaf(lw, alpha, ex);
            mw = mn;
            float ev = ex * vsc;
            int va = (int)vu.x, vb = (int)vu.y;
            ov[0] = fmaf(ov[0], alpha, ev * (float)(signed char)(va & 0xff));
            ov[1] = fmaf(ov[1], alpha, ev * (float)(signed char)((va >> 8) & 0xff));
            ov[2] = fmaf(ov[2], alpha, ev * (float)(signed char)((va >> 16) & 0xff));
            ov[3] = fmaf(ov[3], alpha, ev * (float)(signed char)(va >> 24));
            ov[4] = fmaf(ov[4], alpha, ev * (float)(signed char)(vb & 0xff));
            ov[5] = fmaf(ov[5], alpha, ev * (float)(signed char)((vb >> 8) & 0xff));
            ov[6] = fmaf(ov[6], alpha, ev * (float)(signed char)((vb >> 16) & 0xff));
            ov[7] = fmaf(ov[7], alpha, ev * (float)(signed char)(vb >> 24));
        }
    }
    if (l == 0) { sh_m[w] = mw; sh_l[w] = lw; }
    *(float4*)(&sh_o[w][l * 8]) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(ov[4], ov[5], ov[6], ov[7]);
    if (w <= slot) {
        const float* kk = kbc + (w * NKV + kh) * HD + l * 8;
        float4 ka = *(const float4*)(kk), kb = *(const float4*)(kk + 4);
        float s = warp_sum(ka.x * qa.x + ka.y * qa.y + ka.z * qa.z + ka.w * qa.w + kb.x * qb.x + kb.y * qb.y + kb.z * qb.z + kb.w * qb.w);
        if (l == 0) bs[w] = s * 0.0625f + relb[h * 16 + (slot - w)];
    }
    __syncthreads();

    float mg = -INFINITY_F;
#pragma unroll
    for (int i = 0; i < 8; i++) mg = fmaxf(mg, sh_m[i]);
    float lg = 0.f, o = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float sc = sh_m[i] > -1e29f ? __expf(sh_m[i] - mg) : 0.f;
        lg += sh_l[i] * sc;
        o += sh_o[i][t] * sc;
    }
    o = lg > 0.f ? o / lg : 0.f;
    float bm = sink[h];
    for (int j = 0; j <= slot; j++) bm = fmaxf(bm, bs[j]);
    float tot = __expf(sink[h] - bm);
    for (int j = 0; j <= slot; j++) tot += __expf(bs[j] - bm);
    float rd = 0.f;
    for (int j = 0; j <= slot; j++) rd += (__expf(bs[j] - bm) / tot) * vbc[(j * NKV + kh) * HD + t];
    out[h * HD + t] = o + rd * tanhf(glin[h] + gbias[h * 16 + slot]);
}

extern "C" __global__ void __launch_bounds__(256) dr_cattn_bf16(const float* q, const bf16* kc, const bf16* vc,
                                                                const half_t* ks, const half_t* vs,
                                                                const int* sel_blk, const int* keep_ptr,
                                                                const int* pp, const float* kbc, const float* vbc,
                                                                int slot, const float* sink, const float* relb,
                                                                const float* glin, const float* gbias, float* __restrict__ out) {
    dr_cattn_impl<false>(q, kc, vc, ks, vs, sel_blk, keep_ptr, pp, kbc, vbc, slot, sink, relb, glin, gbias, out);
}

extern "C" __global__ void __launch_bounds__(256) dr_cattn_q8(const float* q, const signed char* kc, const signed char* vc,
                                                              const half_t* ks, const half_t* vs,
                                                              const int* sel_blk, const int* keep_ptr,
                                                              const int* pp, const float* kbc, const float* vbc,
                                                              int slot, const float* sink, const float* relb,
                                                              const float* glin, const float* gbias, float* __restrict__ out) {
    dr_cattn_impl<true>(q, kc, vc, ks, vs, sel_blk, keep_ptr, pp, kbc, vbc, slot, sink, relb, glin, gbias, out);
}

// ---- DFly2 1-bit / 2-bit Coarse-to-Fine lm_head ----
extern "C" __global__ void build_lm_q1(const signed char* wq, const u8* wsc,
                                       unsigned* __restrict__ q1, float* __restrict__ sc1, int rows, int padded_rows) {
    int r = blockIdx.x, t = threadIdx.x; // 64 threads, 各スレッドが連続 32 要素 -> u32 1 個!
    const signed char* row = wq + (size_t)r * D + t * 32;
    float e = s8_eff(wsc, t >> 1, r, padded_rows, D / 256);
    unsigned bits = 0;
    float abs_sum = 0.f;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        float w = (float)row[j] * e;
        if (w >= 0.f) bits |= (1u << j);
        abs_sum += fabsf(w);
    }
    q1[(size_t)r * (D / 32) + t] = bits;
    float sa = block_sum(abs_sum);
    if (t == 0) sc1[r] = sa * (1.f / (float)D);
}

// Dim-major 1-bit lm_head 構築: q1_t[D][ng32_pad] (1 bit/w, 32 語彙行を 1 u32 にパック) + sc1[VOCAB]
// grid = ng32_pad (7776), block = 256 (8 warp = 8 superblocks x 32 語彙行)
extern "C" __global__ void __launch_bounds__(256) build_lm_q1_t(const signed char* wq, const u8* wsc,
                                                                unsigned* __restrict__ q1_t, float* __restrict__ sc1,
                                                                int rows, int padded_rows, int ng32_pad) {
    __shared__ float sh_abs[8][32];
    int g = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int r = g * 32 + lane;
    bool ok = r < rows;
    constexpr int NSB = D / 256;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)NSB * padded_rows);
    float d_scale = ok ? h2f(__ldg(dp + (size_t)wp * padded_rows + r)) * (1.f / 255.f) : 0.f;
    unsigned u4 = ok ? __ldg(up + (size_t)wp * padded_rows + r) : 0u;
    const signed char* row = ok ? (wq + (size_t)r * D + wp * 256) : nullptr;
    float abs_sum = 0.f;
    for (int sub = 0; sub < 4; sub++) {
        float e = d_scale * (float)((u4 >> (sub * 8)) & 0xffu);
        for (int k = 0; k < 4; k++) {
            uint4 v = ok ? *(const uint4*)(row + sub * 64 + k * 16) : make_uint4(0, 0, 0, 0);
            unsigned ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int wj = 0; wj < 4; wj++) {
                unsigned u = ws[wj];
#pragma unroll
                for (int bj = 0; bj < 4; bj++) {
                    int qv = (int)(signed char)((u >> (bj * 8)) & 0xffu);
                    float w = ok ? (float)qv * e : 0.f;
                    unsigned bits = __ballot_sync(0xffffffffu, ok && (w >= 0.f));
                    int dim = wp * 256 + sub * 64 + k * 16 + wj * 4 + bj;
                    if (lane == 0) q1_t[(size_t)dim * ng32_pad + g] = bits;
                    abs_sum += fabsf(w);
                }
            }
        }
    }
    sh_abs[wp][lane] = abs_sum;
    __syncthreads();
    if (wp == 0 && ok) {
        float sa = sh_abs[0][lane] + sh_abs[1][lane] + sh_abs[2][lane] + sh_abs[3][lane]
                 + sh_abs[4][lane] + sh_abs[5][lane] + sh_abs[6][lane] + sh_abs[7][lane];
        sc1[r] = sa * (1.f / (float)D);
    }
}

extern "C" __global__ void build_lm_q2(const signed char* wq, const u8* wsc,
                                       unsigned* __restrict__ q2, float* __restrict__ sc2, int rows, int padded_rows) {
    int r = blockIdx.x, t = threadIdx.x;
    const signed char* row = wq + (size_t)r * D + t * 16;
    float e = s8_eff(wsc, t >> 2, r, padded_rows, D / 256);
    float w[16], s2 = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) { w[j] = (float)row[j] * e; s2 += w[j] * w[j]; }
    float sigma = sqrtf(block_sum(s2) * (1.f / (float)D) + 1e-12f);
    float th = 0.9816f * sigma;
    unsigned code[16];
    float num = 0.f, den = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        unsigned c = w[j] < -th ? 0u : (w[j] < 0.f ? 1u : (w[j] < th ? 2u : 3u));
        code[j] = c;
        float lvl = (float)(2 * (int)c - 3);
        num += w[j] * lvl; den += lvl * lvl;
    }
    unsigned packed = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) packed |= (code[k] | (code[k + 4] << 2) | (code[k + 8] << 4) | (code[k + 12] << 6)) << (8 * k);
    q2[(size_t)r * (D / 16) + t] = packed;
    float snum = block_sum(num), sden = block_sum(den);
    if (t == 0) sc2[r] = sden > 0.f ? snum / sden : 0.f;
}

extern "C" __global__ void __launch_bounds__(512) quant_x_lm(const float* h1, float* __restrict__ h1_rot,
                                                             unsigned* __restrict__ xq, float* __restrict__ x_qsum) {
    PDL();
    int b = blockIdx.x, tid = threadIdx.x;
    h1 += (size_t)b * D;
    h1_rot += (size_t)b * D;
    xq += (size_t)b * (D / 4);
    float4 v = fwht128_warp(*(const float4*)(h1 + tid * 4));
    *(float4*)(h1_rot + tid * 4) = v;
    float mx = block_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    float inv = mx > 1e-30f ? 127.f / mx : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    xq[tid] = ((unsigned)q0 & 0xffu) | (((unsigned)q1 & 0xffu) << 8) | (((unsigned)q2 & 0xffu) << 16) | (((unsigned)q3 & 0xffu) << 24);
    float qsum = block_sum((float)(q0 + q1 + q2 + q3));
    if (tid == 0) x_qsum[b] = qsum;
}

// 1-bit lm_head 用 6-bit 2 の補数 Bit-Plane 量子化 ([-31, 31], grid=n 対応!):
// h1 -> fwht128 -> h1_rot + xp[0..255] (uint4[64] = bp0..bp3) + xp[256..319] (bp4[64]) + xp[320..383] (bp5[64]) + qsum
extern "C" __global__ void __launch_bounds__(512) quant_x_lm_bp6(const float* h1, float* __restrict__ h1_rot,
                                                                 unsigned* __restrict__ xp, float* __restrict__ x_qsum) {
    PDL();
    int b = blockIdx.x, tid = threadIdx.x, t_grp = tid >> 3, sub = tid & 7;
    h1 += (size_t)b * D;
    h1_rot += (size_t)b * D;
    xp += (size_t)b * 384;
    float4 v = fwht128_warp(*(const float4*)(h1 + tid * 4));
    *(float4*)(h1_rot + tid * 4) = v;
    float mx = block_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    float inv = mx > 1e-30f ? 31.f / mx : 0.f;
    int q0 = max(-31, min(31, __float2int_rn(v.x * inv)));
    int q1 = max(-31, min(31, __float2int_rn(v.y * inv)));
    int q2 = max(-31, min(31, __float2int_rn(v.z * inv)));
    int q3 = max(-31, min(31, __float2int_rn(v.w * inv)));
    auto pack_bp = [&](int p) -> unsigned {
        unsigned bits = (((unsigned)q0 >> p) & 1u) | ((((unsigned)q1 >> p) & 1u) << 1)
                      | ((((unsigned)q2 >> p) & 1u) << 2) | ((((unsigned)q3 >> p) & 1u) << 3);
        bits <<= (4 * sub);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 1);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 2);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 4);
        return bits;
    };
    unsigned bp0 = pack_bp(0), bp1 = pack_bp(1), bp2 = pack_bp(2), bp3 = pack_bp(3), bp4 = pack_bp(4), bp5 = pack_bp(5);
    if (sub == 0) {
        ((uint4*)xp)[t_grp] = make_uint4(bp0, bp1, bp2, bp3);
        xp[256 + t_grp] = bp4;
        xp[320 + t_grp] = bp5;
    }
    float qsum = block_sum((float)(q0 + q1 + q2 + q3));
    if (tid == 0) x_qsum[b] = qsum;
}

// 動的 Top-K 最大 |x| 次元選択 + 6-bit Bit-Plane パック (32 バケットヒストグラムで O(1) 選択, grid=1, block=512)
extern "C" __global__ void __launch_bounds__(512) quant_x_lm_dyn(const float* h1, float* __restrict__ h1_rot,
                                                                 unsigned short* __restrict__ sel_dim, unsigned* __restrict__ xp,
                                                                 float* __restrict__ x_qsum, int k_dims) {
    PDL();
    __shared__ int hist[32], off[32], s_cut;
    __shared__ signed char s_sel_q[D];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    if (tid < 32) hist[tid] = 0;
    float4 v = fwht128_warp(*(const float4*)(h1 + tid * 4));
    *(float4*)(h1_rot + tid * 4) = v;
    float mx = block_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    float inv = mx > 1e-30f ? 31.f / mx : 0.f;
    int q[4] = {
        max(-31, min(31, __float2int_rn(v.x * inv))),
        max(-31, min(31, __float2int_rn(v.y * inv))),
        max(-31, min(31, __float2int_rn(v.z * inv))),
        max(-31, min(31, __float2int_rn(v.w * inv))),
    };
#pragma unroll
    for (int i = 0; i < 4; i++) atomicAdd(&hist[abs(q[i])], 1);
    __syncthreads();
    if (wp == 0) {
        int m = 31 - lane;
        int cnt = hist[m];
        int pref = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int p = __shfl_up_sync(0xffffffffu, pref, o);
            if (lane >= o) pref += p;
        }
        int start = pref - cnt;
        off[m] = start;
        if (start < k_dims && pref >= k_dims) s_cut = m;
    }
    __syncthreads();
    int cut = s_cut;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int a = abs(q[i]);
        if (a > cut) {
            int pos = atomicAdd(&off[a], 1);
            sel_dim[pos] = (unsigned short)(tid * 4 + i);
            s_sel_q[pos] = (signed char)q[i];
        } else if (a == cut) {
            int pos = atomicAdd(&off[cut], 1);
            if (pos < k_dims) {
                sel_dim[pos] = (unsigned short)(tid * 4 + i);
                s_sel_q[pos] = (signed char)q[i];
            }
        }
    }
    __syncthreads();
    int nchunks = k_dims >> 5;
    for (int c = wp; c < nchunks; c += 16) {
        int qv = (int)s_sel_q[c * 32 + lane];
#pragma unroll
        for (int p = 0; p < 6; p++) {
            unsigned bp = __ballot_sync(0xffffffffu, ((unsigned)qv >> p) & 1u);
            if (lane == 0) xp[c * 6 + p] = bp;
        }
    }
    int qsum_p = 0;
    for (int i = tid; i < k_dims; i += 512) qsum_p += (int)s_sel_q[i];
    float qsum = block_sum((float)qsum_p);
    if (tid == 0) *x_qsum = qsum;
}

// 動的 Top-K 次元 1-bit 全語彙スキャン (grid=243, block=128 = 1 Wave 完全並列, K=640 で 19.9 MB ld.global.cs のみ -> ~50 us!)
extern "C" __global__ void __launch_bounds__(128, 8) lm_q1_dyn_topk(const unsigned* q1_t, const float* sc1,
                                                                    const unsigned short* sel_dim, const unsigned* xp,
                                                                    const float* x_qsum, float* __restrict__ cand_v,
                                                                    int* __restrict__ cand_i, int rows, int ng32_pad, int k_dims) {
    PDL();
    __shared__ unsigned s_tile[2][32][33]; // 8448 B (バンクコンフリクト 0, 8 blocks/SM 対応!)
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int tile = blockIdx.x, col_idx = tile * 32 + lane;
    int nchunks = k_dims >> 5;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        int dim = (int)sel_dim[wp * 8 + i];
        s_tile[0][wp * 8 + i][lane] = ld_cs_u1(q1_t + (size_t)dim * ng32_pad + col_idx);
    }
    __syncthreads();

    int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < nchunks; c++) {
        int cur = c & 1, nxt = cur ^ 1;
        unsigned nw[8];
        if (c + 1 < nchunks) {
            int dbase = (c + 1) * 32 + wp * 8;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int dim = (int)sel_dim[dbase + i];
                nw[i] = ld_cs_u1(q1_t + (size_t)dim * ng32_pad + col_idx);
            }
        }
        unsigned xp0 = xp[c * 6 + 0], xp1 = xp[c * 6 + 1], xp2 = xp[c * 6 + 2];
        unsigned xp3 = xp[c * 6 + 3], xp4 = xp[c * 6 + 4], xp5 = xp[c * 6 + 5];
#pragma unroll
        for (int gi = 0; gi < 8; gi++) {
            unsigned x = s_tile[cur][lane][wp * 8 + gi];
            // 5段 Warp Butterfly 32x32 ビット行列転置 (32回 __ballot_sync -> 5回 __shfl_xor_sync!)
            {
                unsigned t = __shfl_xor_sync(0xffffffffu, x, 1);
                x = (lane & 1) ? (((t >> 1) & 0x55555555u) | (x & 0xaaaaaaaau)) : ((x & 0x55555555u) | ((t & 0x55555555u) << 1));
            }
            {
                unsigned t = __shfl_xor_sync(0xffffffffu, x, 2);
                x = (lane & 2) ? (((t >> 2) & 0x33333333u) | (x & 0xccccccccu)) : ((x & 0x33333333u) | ((t & 0x33333333u) << 2));
            }
            {
                unsigned t = __shfl_xor_sync(0xffffffffu, x, 4);
                x = (lane & 4) ? (((t >> 4) & 0x0f0f0f0fu) | (x & 0xf0f0f0f0u)) : ((x & 0x0f0f0f0fu) | ((t & 0x0f0f0f0fu) << 4));
            }
            {
                unsigned t = __shfl_xor_sync(0xffffffffu, x, 8);
                x = (lane & 8) ? (((t >> 8) & 0x00ff00ffu) | (x & 0xff00ff00u)) : ((x & 0x00ff00ffu) | ((t & 0x00ff00ffu) << 8));
            }
            {
                unsigned t = __shfl_xor_sync(0xffffffffu, x, 16);
                x = (lane & 16) ? (((t >> 16) & 0x0000ffffu) | (x & 0xffff0000u)) : ((x & 0x0000ffffu) | ((t & 0x0000ffffu) << 16));
            }
            acc[gi] += __popc(x & xp0) + (__popc(x & xp1) << 1) + (__popc(x & xp2) << 2)
                     + (__popc(x & xp3) << 3) + (__popc(x & xp4) << 4) - (__popc(x & xp5) << 5);
        }
        if (c + 1 < nchunks) {
#pragma unroll
            for (int i = 0; i < 8; i++) s_tile[nxt][wp * 8 + i][lane] = nw[i];
            __syncthreads();
        }
    }

    float qsum = *x_qsum;
    float b0v = -INFINITY_F, b1v = -INFINITY_F;
    int b0i = 0, b1i = 0;
#pragma unroll
    for (int gi = 0; gi < 8; gi++) {
        int r = ((tile * 32 + wp * 8 + gi) << 5) + lane;
        if (r < rows) {
            float sc = (2.f * (float)acc[gi] - qsum) * __ldg(sc1 + r);
            if (sc > b0v) { b1v = b0v; b1i = b0i; b0v = sc; b0i = r; }
            else if (sc > b1v) { b1v = sc; b1i = r; }
        }
    }
    // 厳密 Warp Top-2 リダクション
    float m0 = b0v; int i0 = b0i; int l0 = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float vm = __shfl_xor_sync(0xffffffffu, m0, o);
        int vi = __shfl_xor_sync(0xffffffffu, i0, o);
        int vl = __shfl_xor_sync(0xffffffffu, l0, o);
        if (vm > m0 || (vm == m0 && vi < i0)) { m0 = vm; i0 = vi; l0 = vl; }
    }
    float v2 = (lane == l0) ? b1v : b0v;
    int id2 = (lane == l0) ? b1i : b0i;
    float m1 = v2; int i1 = id2;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float vm = __shfl_xor_sync(0xffffffffu, m1, o);
        int vi = __shfl_xor_sync(0xffffffffu, i1, o);
        if (vm > m1 || (vm == m1 && vi < i1)) { m1 = vm; i1 = vi; }
    }
    if (lane == 0) {
        s_wv[wp * 2 + 0] = m0; s_wi[wp * 2 + 0] = i0;
        s_wv[wp * 2 + 1] = m1; s_wi[wp * 2 + 1] = i1;
    }
    __syncthreads();
    if (tid == 0) {
        float g0 = -INFINITY_F, g1 = -INFINITY_F; int gi0 = 0, gi1 = 0;
        for (int k = 0; k < 8; k++) {
            float v = s_wv[k]; int id = s_wi[k];
            if (v > g0) { g1 = g0; gi1 = gi0; g0 = v; gi0 = id; }
            else if (v > g1) { g1 = v; gi1 = id; }
        }
        cand_v[blockIdx.x * 2 + 0] = g0; cand_i[blockIdx.x * 2 + 0] = gi0;
        cand_v[blockIdx.x * 2 + 1] = g1; cand_i[blockIdx.x * 2 + 1] = gi1;
    }
}

// 1-bit 全語彙スキャン (__popc 6-bit Bit-Plane + Pre-PDL 重み先読み + 2行同時 MLP + Warp Top-2, n=1 専用)
extern "C" __global__ void __launch_bounds__(256, 4) lm_q1_topk(const unsigned* q1, const float* sc1,
                                                                const unsigned* xp, const float* x_qsum,
                                                                float* __restrict__ cand_v, int* __restrict__ cand_i, int rows) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    int tid = threadIdx.x, hw = tid >> 4, l16 = tid & 15;
    int step = gridDim.x * 16;
    int r0 = blockIdx.x * 16 + hw;
    uint4 nw0 = r0 < rows ? ld_cs_u4((const uint4*)(q1 + (size_t)r0 * 64) + l16) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nw1 = (r0 + step) < rows ? ld_cs_u4((const uint4*)(q1 + (size_t)(r0 + step) * 64) + l16) : make_uint4(0u, 0u, 0u, 0u);
    PDL_WAIT();

    const uint4* xp4 = (const uint4*)xp;
    uint4 x0 = xp4[l16 * 4 + 0], x1 = xp4[l16 * 4 + 1];
    uint4 x2 = xp4[l16 * 4 + 2], x3 = xp4[l16 * 4 + 3];
    uint4 x4 = ((const uint4*)(xp + 256))[l16];
    uint4 x5 = ((const uint4*)(xp + 320))[l16];
    float qsum = *x_qsum;

    float b0v = -INFINITY_F, b1v = -INFINITY_F;
    int b0i = 0, b1i = 0;
    for (int r = r0; r < rows; r += 2 * step) {
        uint4 w0 = nw0, w1 = nw1;
        int r1 = r + step;
        bool has1 = r1 < rows;
        int nr0 = r + 2 * step, nr1 = nr0 + step;
        if (nr0 < rows) nw0 = ld_cs_u4((const uint4*)(q1 + (size_t)nr0 * 64) + l16);
        if (nr1 < rows) nw1 = ld_cs_u4((const uint4*)(q1 + (size_t)nr1 * 64) + l16);

        int c0 = __popc(w0.x & x0.x) + __popc(w0.y & x1.x) + __popc(w0.z & x2.x) + __popc(w0.w & x3.x);
        int c1 = __popc(w0.x & x0.y) + __popc(w0.y & x1.y) + __popc(w0.z & x2.y) + __popc(w0.w & x3.y);
        int c2 = __popc(w0.x & x0.z) + __popc(w0.y & x1.z) + __popc(w0.z & x2.z) + __popc(w0.w & x3.z);
        int c3 = __popc(w0.x & x0.w) + __popc(w0.y & x1.w) + __popc(w0.z & x2.w) + __popc(w0.w & x3.w);
        int c4 = __popc(w0.x & x4.x) + __popc(w0.y & x4.y) + __popc(w0.z & x4.z) + __popc(w0.w & x4.w);
        int c5 = __popc(w0.x & x5.x) + __popc(w0.y & x5.y) + __popc(w0.z & x5.z) + __popc(w0.w & x5.w);
        int a0 = c0 + (c1 << 1) + (c2 << 2) + (c3 << 3) + (c4 << 4) - (c5 << 5);

        int d0 = __popc(w1.x & x0.x) + __popc(w1.y & x1.x) + __popc(w1.z & x2.x) + __popc(w1.w & x3.x);
        int d1 = __popc(w1.x & x0.y) + __popc(w1.y & x1.y) + __popc(w1.z & x2.y) + __popc(w1.w & x3.y);
        int d2 = __popc(w1.x & x0.z) + __popc(w1.y & x1.z) + __popc(w1.z & x2.z) + __popc(w1.w & x3.z);
        int d3 = __popc(w1.x & x0.w) + __popc(w1.y & x1.w) + __popc(w1.z & x2.w) + __popc(w1.w & x3.w);
        int d4 = __popc(w1.x & x4.x) + __popc(w1.y & x4.y) + __popc(w1.z & x4.z) + __popc(w1.w & x4.w);
        int d5 = __popc(w1.x & x5.x) + __popc(w1.y & x5.y) + __popc(w1.z & x5.z) + __popc(w1.w & x5.w);
        int a1 = d0 + (d1 << 1) + (d2 << 2) + (d3 << 3) + (d4 << 4) - (d5 << 5);
        unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(hmask, a0, o);
            a1 += __shfl_xor_sync(hmask, a1, o);
        }
        if (l16 == 0) {
            float sc0 = (2.f * (float)a0 - qsum) * __ldg(sc1 + r);
            if (sc0 > b0v) { b1v = b0v; b1i = b0i; b0v = sc0; b0i = r; }
            else if (sc0 > b1v) { b1v = sc0; b1i = r; }
            if (has1) {
                float sc1v = (2.f * (float)a1 - qsum) * __ldg(sc1 + r1);
                if (sc1v > b0v) { b1v = b0v; b1i = b0i; b0v = sc1v; b0i = r1; }
                else if (sc1v > b1v) { b1v = sc1v; b1i = r1; }
            }
        }
    }
    if (l16 == 0) { bv[hw * 2] = b0v; bi[hw * 2] = b0i; bv[hw * 2 + 1] = b1v; bi[hw * 2 + 1] = b1i; }
    __syncthreads();
    PDL_LAUNCH();
    if (tid < 32) {
        float v = bv[tid]; int id = bi[tid];
        float m0 = v; int i0 = id, p0 = tid;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0xffffffffu, m0, o);
            int vi = __shfl_xor_sync(0xffffffffu, i0, o);
            int vp = __shfl_xor_sync(0xffffffffu, p0, o);
            if (vm > m0 || (vm == m0 && vp < p0)) { m0 = vm; i0 = vi; p0 = vp; }
        }
        float m1 = (tid == p0) ? -INFINITY_F : v;
        int i1 = id;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0xffffffffu, m1, o);
            int vi = __shfl_xor_sync(0xffffffffu, i1, o);
            if (vm > m1 || (vm == m1 && vi < i1)) { m1 = vm; i1 = vi; }
        }
        if (tid == 0) {
            cand_v[blockIdx.x * 2] = m0; cand_i[blockIdx.x * 2] = i0;
            cand_v[blockIdx.x * 2 + 1] = m1; cand_i[blockIdx.x * 2 + 1] = i1;
        }
    }
}

// 1-bit 全語彙バッチスキャン (INT8 Tensor Core mma_s8 m16n8k32 で 8 トークン同時処理: 64 MB 帯域律速 ~170 us!)
extern "C" __global__ void __launch_bounds__(256, 4) lm_q1_topk_batch(const unsigned* q1, const float* sc1,
                                                                      const unsigned* xq, const float* x_qsum,
                                                                      float* __restrict__ cand_v, int* __restrict__ cand_i, int rows, int n) {
    PDL();
    __shared__ __align__(16) unsigned s_xq[NB][512];
    __shared__ float s_wv[8][NB][2];
    __shared__ int s_wi[8][NB][2];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    for (int b = 0; b < n; b++) {
        s_xq[b][tid] = xq[(size_t)b * 512 + tid];
        s_xq[b][tid + 256] = xq[(size_t)b * 512 + tid + 256];
    }
    __syncthreads();

    bool tok = g < n;
    int t0 = 2 * q, t1 = t0 + 1;
    float qsum0 = t0 < n ? x_qsum[t0] : 0.f;
    float qsum1 = t1 < n ? x_qsum[t1] : 0.f;
    float b0v0 = -INFINITY_F, b1v0 = -INFINITY_F, b0v1 = -INFINITY_F, b1v1 = -INFINITY_F;
    int b0i0 = 0, b1i0 = 0, b0i1 = 0, b1i1 = 0;
    int step = gridDim.x * 128;
    int sh = q << 2;
    for (int r0 = blockIdx.x * 128 + wp * 16; r0 < rows; r0 += step) {
        int rr0 = min(r0 + g, rows - 1), rr1 = min(r0 + g + 8, rows - 1);
        const uint4* w0_p = (const uint4*)(q1 + (size_t)rr0 * 64);
        const uint4* w1_p = (const uint4*)(q1 + (size_t)rr1 * 64);
        uint4 nv0 = ld_cs_u4(w0_p + q), nv1 = ld_cs_u4(w1_p + q);
        int d[4] = {0, 0, 0, 0};
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
            uint4 v0 = nv0, v1 = nv1;
            if (kb + 1 < 4) {
                nv0 = ld_cs_u4(w0_p + (kb + 1) * 4 + q);
                nv1 = ld_cs_u4(w1_p + (kb + 1) * 4 + q);
            }
            unsigned u0[4] = {v0.x, v0.y, v0.z, v0.w};
            unsigned u1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                int src_lane = (g << 2) | s;
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    unsigned w0 = __shfl_sync(0xffffffffu, u0[t], src_lane);
                    unsigned w1 = __shfl_sync(0xffffffffu, u1[t], src_lane);
                    unsigned A[4] = {
                        (((w0 >> sh) & 0xfu) * 0x00204081u) & 0x01010101u,
                        (((w1 >> sh) & 0xfu) * 0x00204081u) & 0x01010101u,
                        (((w0 >> (16 + sh)) & 0xfu) * 0x00204081u) & 0x01010101u,
                        (((w1 >> (16 + sh)) & 0xfu) * 0x00204081u) & 0x01010101u,
                    };
                    int kg = kb * 16 + s * 4 + t;
                    unsigned bx0 = tok ? s_xq[g][kg * 8 + q] : 0u;
                    unsigned bx1 = tok ? s_xq[g][kg * 8 + 4 + q] : 0u;
                    mma_s8(d, A, bx0, bx1);
                }
            }
        }
        if (r0 + g < rows) {
            float sc = __ldg(sc1 + r0 + g);
            if (t0 < n) {
                float v = (2.f * (float)d[0] - qsum0) * sc;
                if (v > b0v0) { b1v0 = b0v0; b1i0 = b0i0; b0v0 = v; b0i0 = r0 + g; }
                else if (v > b1v0) { b1v0 = v; b1i0 = r0 + g; }
            }
            if (t1 < n) {
                float v = (2.f * (float)d[1] - qsum1) * sc;
                if (v > b0v1) { b1v1 = b0v1; b1i1 = b0i1; b0v1 = v; b0i1 = r0 + g; }
                else if (v > b1v1) { b1v1 = v; b1i1 = r0 + g; }
            }
        }
        if (r0 + g + 8 < rows) {
            float sc = __ldg(sc1 + r0 + g + 8);
            if (t0 < n) {
                float v = (2.f * (float)d[2] - qsum0) * sc;
                if (v > b0v0) { b1v0 = b0v0; b1i0 = b0i0; b0v0 = v; b0i0 = r0 + g + 8; }
                else if (v > b1v0) { b1v0 = v; b1i0 = r0 + g + 8; }
            }
            if (t1 < n) {
                float v = (2.f * (float)d[3] - qsum1) * sc;
                if (v > b0v1) { b1v1 = b0v1; b1i1 = b0i1; b0v1 = v; b0i1 = r0 + g + 8; }
                else if (v > b1v1) { b1v1 = v; b1i1 = r0 + g + 8; }
            }
        }
    }
    auto reduce_g_top2 = [&](float v0, int i0, float v1, int i1, int tok_id) {
        float m0 = v0; int id0 = i0; int g0 = g;
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) {
            float vm = __shfl_xor_sync(0xffffffffu, m0, o);
            int vi = __shfl_xor_sync(0xffffffffu, id0, o);
            int vg = __shfl_xor_sync(0xffffffffu, g0, o);
            if (vm > m0 || (vm == m0 && vg < g0)) { m0 = vm; id0 = vi; g0 = vg; }
        }
        float m1 = (g == g0) ? v1 : v0;
        int id1 = (g == g0) ? i1 : i0;
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) {
            float vm = __shfl_xor_sync(0xffffffffu, m1, o);
            int vi = __shfl_xor_sync(0xffffffffu, id1, o);
            if (vm > m1 || (vm == m1 && vi < id1)) { m1 = vm; id1 = vi; }
        }
        if (g == 0 && tok_id < n) {
            s_wv[wp][tok_id][0] = m0; s_wi[wp][tok_id][0] = id0;
            s_wv[wp][tok_id][1] = m1; s_wi[wp][tok_id][1] = id1;
        }
    };
    reduce_g_top2(b0v0, b0i0, b1v0, b1i0, t0);
    reduce_g_top2(b0v1, b0i1, b1v1, b1i1, t1);
    __syncthreads();
    int ncands = gridDim.x * 2;
    if (wp < n && lane < 16) {
        float v = s_wv[lane & 7][wp][lane >> 3];
        int id = s_wi[lane & 7][wp][lane >> 3];
        float m0 = v; int i0 = id; int p0 = lane;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0x0000ffffu, m0, o);
            int vi = __shfl_xor_sync(0x0000ffffu, i0, o);
            int vp = __shfl_xor_sync(0x0000ffffu, p0, o);
            if (vm > m0 || (vm == m0 && vp < p0)) { m0 = vm; i0 = vi; p0 = vp; }
        }
        float m1 = (lane == p0) ? -INFINITY_F : v;
        int i1 = id;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0x0000ffffu, m1, o);
            int vi = __shfl_xor_sync(0x0000ffffu, i1, o);
            if (vm > m1 || (vm == m1 && vi < i1)) { m1 = vm; i1 = vi; }
        }
        if (lane == 0) {
            cand_v[(size_t)wp * ncands + blockIdx.x * 2 + 0] = m0;
            cand_i[(size_t)wp * ncands + blockIdx.x * 2 + 0] = i0;
            cand_v[(size_t)wp * ncands + blockIdx.x * 2 + 1] = m1;
            cand_i[(size_t)wp * ncands + blockIdx.x * 2 + 1] = i1;
        }
    }
}

// 2-bit 全語彙スキャン (Pre-PDL 重み先読み + 2行同時 MLP + Warp Top-2, n=1 専用)
extern "C" __global__ void __launch_bounds__(256, 4) lm_q2_topk(const unsigned* q2, const float* sc2,
                                                                const unsigned* xq, const float* x_qsum,
                                                                float* __restrict__ cand_v, int* __restrict__ cand_i, int rows) {
    __shared__ __align__(16) unsigned s_xq[512];
    __shared__ float bv[16];
    __shared__ int bi[16];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int step = gridDim.x * 8;
    int r0 = blockIdx.x * 8 + wp;
    uint4 nv0 = r0 < rows ? ld_cs_u4((const uint4*)(q2 + (size_t)r0 * 128) + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nv1 = (r0 + step) < rows ? ld_cs_u4((const uint4*)(q2 + (size_t)(r0 + step) * 128) + lane) : make_uint4(0u, 0u, 0u, 0u);
    PDL_WAIT();

    s_xq[tid] = xq[tid]; s_xq[tid + 256] = xq[tid + 256];
    __syncthreads();
    float qsum3 = 3.f * (*x_qsum);
    const uint4* sx4 = (const uint4*)(s_xq + lane * 16);
    uint4 x0 = sx4[0], x1 = sx4[1], x2 = sx4[2], x3 = sx4[3];

    float b0v = -INFINITY_F, b1v = -INFINITY_F;
    int b0i = 0, b1i = 0;
    for (int r = r0; r < rows; r += 2 * step) {
        uint4 v0 = nv0, v1 = nv1;
        int r1 = r + step;
        bool has1 = r1 < rows;
        int nr0 = r + 2 * step, nr1 = nr0 + step;
        if (nr0 < rows) nv0 = ld_cs_u4((const uint4*)(q2 + (size_t)nr0 * 128) + lane);
        if (nr1 < rows) nv1 = ld_cs_u4((const uint4*)(q2 + (size_t)nr1 * 128) + lane);

        int a0 = 0, a1 = 0;
        a0 = __dp4a((int)(v0.x & 0x03030303u),        (int)x0.x, a0);
        a1 = __dp4a((int)(v1.x & 0x03030303u),        (int)x0.x, a1);
        a0 = __dp4a((int)((v0.x >> 2) & 0x03030303u), (int)x0.y, a0);
        a1 = __dp4a((int)((v1.x >> 2) & 0x03030303u), (int)x0.y, a1);
        a0 = __dp4a((int)((v0.x >> 4) & 0x03030303u), (int)x0.z, a0);
        a1 = __dp4a((int)((v1.x >> 4) & 0x03030303u), (int)x0.z, a1);
        a0 = __dp4a((int)((v0.x >> 6) & 0x03030303u), (int)x0.w, a0);
        a1 = __dp4a((int)((v1.x >> 6) & 0x03030303u), (int)x0.w, a1);

        a0 = __dp4a((int)(v0.y & 0x03030303u),        (int)x1.x, a0);
        a1 = __dp4a((int)(v1.y & 0x03030303u),        (int)x1.x, a1);
        a0 = __dp4a((int)((v0.y >> 2) & 0x03030303u), (int)x1.y, a0);
        a1 = __dp4a((int)((v1.y >> 2) & 0x03030303u), (int)x1.y, a1);
        a0 = __dp4a((int)((v0.y >> 4) & 0x03030303u), (int)x1.z, a0);
        a1 = __dp4a((int)((v1.y >> 4) & 0x03030303u), (int)x1.z, a1);
        a0 = __dp4a((int)((v0.y >> 6) & 0x03030303u), (int)x1.w, a0);
        a1 = __dp4a((int)((v1.y >> 6) & 0x03030303u), (int)x1.w, a1);

        a0 = __dp4a((int)(v0.z & 0x03030303u),        (int)x2.x, a0);
        a1 = __dp4a((int)(v1.z & 0x03030303u),        (int)x2.x, a1);
        a0 = __dp4a((int)((v0.z >> 2) & 0x03030303u), (int)x2.y, a0);
        a1 = __dp4a((int)((v1.z >> 2) & 0x03030303u), (int)x2.y, a1);
        a0 = __dp4a((int)((v0.z >> 4) & 0x03030303u), (int)x2.z, a0);
        a1 = __dp4a((int)((v1.z >> 4) & 0x03030303u), (int)x2.z, a1);
        a0 = __dp4a((int)((v0.z >> 6) & 0x03030303u), (int)x2.w, a0);
        a1 = __dp4a((int)((v1.z >> 6) & 0x03030303u), (int)x2.w, a1);

        a0 = __dp4a((int)(v0.w & 0x03030303u),        (int)x3.x, a0);
        a1 = __dp4a((int)(v1.w & 0x03030303u),        (int)x3.x, a1);
        a0 = __dp4a((int)((v0.w >> 2) & 0x03030303u), (int)x3.y, a0);
        a1 = __dp4a((int)((v1.w >> 2) & 0x03030303u), (int)x3.y, a1);
        a0 = __dp4a((int)((v0.w >> 4) & 0x03030303u), (int)x3.z, a0);
        a1 = __dp4a((int)((v1.w >> 4) & 0x03030303u), (int)x3.z, a1);
        a0 = __dp4a((int)((v0.w >> 6) & 0x03030303u), (int)x3.w, a0);
        a1 = __dp4a((int)((v1.w >> 6) & 0x03030303u), (int)x3.w, a1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        }
        if (lane == 0) {
            float sc0 = (2.f * (float)a0 - qsum3) * __ldg(sc2 + r);
            if (sc0 > b0v) { b1v = b0v; b1i = b0i; b0v = sc0; b0i = r; }
            else if (sc0 > b1v) { b1v = sc0; b1i = r; }
            if (has1) {
                float sc1v = (2.f * (float)a1 - qsum3) * __ldg(sc2 + r1);
                if (sc1v > b0v) { b1v = b0v; b1i = b0i; b0v = sc1v; b0i = r1; }
                else if (sc1v > b1v) { b1v = sc1v; b1i = r1; }
            }
        }
    }
    if (lane == 0) { bv[wp * 2] = b0v; bi[wp * 2] = b0i; bv[wp * 2 + 1] = b1v; bi[wp * 2 + 1] = b1i; }
    __syncthreads();
    PDL_LAUNCH();
    if (tid < 16) {
        float v = bv[tid]; int id = bi[tid];
        float m0 = v; int i0 = id, p0 = tid;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0x0000ffffu, m0, o);
            int vi = __shfl_xor_sync(0x0000ffffu, i0, o);
            int vp = __shfl_xor_sync(0x0000ffffu, p0, o);
            if (vm > m0 || (vm == m0 && vp < p0)) { m0 = vm; i0 = vi; p0 = vp; }
        }
        float m1 = (tid == p0) ? -INFINITY_F : v;
        int i1 = id;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0x0000ffffu, m1, o);
            int vi = __shfl_xor_sync(0x0000ffffu, i1, o);
            if (vm > m1 || (vm == m1 && vi < i1)) { m1 = vm; i1 = vi; }
        }
        if (tid == 0) {
            cand_v[blockIdx.x * 2] = m0; cand_i[blockIdx.x * 2] = i0;
            cand_v[blockIdx.x * 2 + 1] = m1; cand_i[blockIdx.x * 2 + 1] = i1;
        }
    }
}

// 2-bit Lloyd-Max 全語彙バッチスキャン (INT8 Tensor Core mma_s8 m16n8k32 で 8 トークン同時処理: 128 MB 帯域律速 ~320 us!)
extern "C" __global__ void __launch_bounds__(256, 4) lm_q2_topk_batch(const unsigned* q2, const float* sc2,
                                                                      const unsigned* xq, const float* x_qsum,
                                                                      float* __restrict__ cand_v, int* __restrict__ cand_i, int rows, int n) {
    PDL();
    __shared__ __align__(16) unsigned s_xq[NB][512];
    __shared__ float s_wv[8][NB][2];
    __shared__ int s_wi[8][NB][2];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    for (int b = 0; b < n; b++) {
        s_xq[b][tid] = xq[(size_t)b * 512 + tid];
        s_xq[b][tid + 256] = xq[(size_t)b * 512 + tid + 256];
    }
    __syncthreads();

    bool tok = g < n;
    int t0 = 2 * q, t1 = t0 + 1;
    float qsum3_0 = t0 < n ? 3.f * x_qsum[t0] : 0.f;
    float qsum3_1 = t1 < n ? 3.f * x_qsum[t1] : 0.f;
    float b0v0 = -INFINITY_F, b1v0 = -INFINITY_F, b0v1 = -INFINITY_F, b1v1 = -INFINITY_F;
    int b0i0 = 0, b1i0 = 0, b0i1 = 0, b1i1 = 0;
    int step = gridDim.x * 128;
    int sh = q << 1;
    for (int r0 = blockIdx.x * 128 + wp * 16; r0 < rows; r0 += step) {
        int rr0 = min(r0 + g, rows - 1), rr1 = min(r0 + g + 8, rows - 1);
        const uint4* w0_p = (const uint4*)(q2 + (size_t)rr0 * 128);
        const uint4* w1_p = (const uint4*)(q2 + (size_t)rr1 * 128);
        uint4 nv0 = ld_cs_u4(w0_p + q), nv1 = ld_cs_u4(w1_p + q);
        int d[4] = {0, 0, 0, 0};
#pragma unroll
        for (int kb = 0; kb < 8; kb++) {
            uint4 v0 = nv0, v1 = nv1;
            if (kb + 1 < 8) {
                nv0 = ld_cs_u4(w0_p + (kb + 1) * 4 + q);
                nv1 = ld_cs_u4(w1_p + (kb + 1) * 4 + q);
            }
#pragma unroll
            for (int s = 0; s < 4; s++) {
                int src_lane = (g << 2) | s;
                unsigned p00 = __shfl_sync(0xffffffffu, v0.x, src_lane);
                unsigned p01 = __shfl_sync(0xffffffffu, v0.y, src_lane);
                unsigned p10 = __shfl_sync(0xffffffffu, v1.x, src_lane);
                unsigned p11 = __shfl_sync(0xffffffffu, v1.y, src_lane);
                int kg0 = kb * 8 + s * 2;
                unsigned A0[4] = {
                    (p00 >> sh) & 0x03030303u, (p10 >> sh) & 0x03030303u,
                    (p01 >> sh) & 0x03030303u, (p11 >> sh) & 0x03030303u,
                };
                unsigned bx0 = tok ? s_xq[g][kg0 * 8 + q] : 0u;
                unsigned bx1 = tok ? s_xq[g][kg0 * 8 + 4 + q] : 0u;
                mma_s8(d, A0, bx0, bx1);

                unsigned q00 = __shfl_sync(0xffffffffu, v0.z, src_lane);
                unsigned q01 = __shfl_sync(0xffffffffu, v0.w, src_lane);
                unsigned q10 = __shfl_sync(0xffffffffu, v1.z, src_lane);
                unsigned q11 = __shfl_sync(0xffffffffu, v1.w, src_lane);
                int kg1 = kg0 + 1;
                unsigned A1[4] = {
                    (q00 >> sh) & 0x03030303u, (q10 >> sh) & 0x03030303u,
                    (q01 >> sh) & 0x03030303u, (q11 >> sh) & 0x03030303u,
                };
                unsigned cx0 = tok ? s_xq[g][kg1 * 8 + q] : 0u;
                unsigned cx1 = tok ? s_xq[g][kg1 * 8 + 4 + q] : 0u;
                mma_s8(d, A1, cx0, cx1);
            }
        }
        if (r0 + g < rows) {
            float sc = __ldg(sc2 + r0 + g);
            if (t0 < n) {
                float v = (2.f * (float)d[0] - qsum3_0) * sc;
                if (v > b0v0) { b1v0 = b0v0; b1i0 = b0i0; b0v0 = v; b0i0 = r0 + g; }
                else if (v > b1v0) { b1v0 = v; b1i0 = r0 + g; }
            }
            if (t1 < n) {
                float v = (2.f * (float)d[1] - qsum3_1) * sc;
                if (v > b0v1) { b1v1 = b0v1; b1i1 = b0i1; b0v1 = v; b0i1 = r0 + g; }
                else if (v > b1v1) { b1v1 = v; b1i1 = r0 + g; }
            }
        }
        if (r0 + g + 8 < rows) {
            float sc = __ldg(sc2 + r0 + g + 8);
            if (t0 < n) {
                float v = (2.f * (float)d[2] - qsum3_0) * sc;
                if (v > b0v0) { b1v0 = b0v0; b1i0 = b0i0; b0v0 = v; b0i0 = r0 + g + 8; }
                else if (v > b1v0) { b1v0 = v; b1i0 = r0 + g + 8; }
            }
            if (t1 < n) {
                float v = (2.f * (float)d[3] - qsum3_1) * sc;
                if (v > b0v1) { b1v1 = b0v1; b1i1 = b0i1; b0v1 = v; b0i1 = r0 + g + 8; }
                else if (v > b1v1) { b1v1 = v; b1i1 = r0 + g + 8; }
            }
        }
    }
    auto reduce_g_top2 = [&](float v0, int i0, float v1, int i1, int tok_id) {
        float m0 = v0; int id0 = i0; int g0 = g;
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) {
            float vm = __shfl_xor_sync(0xffffffffu, m0, o);
            int vi = __shfl_xor_sync(0xffffffffu, id0, o);
            int vg = __shfl_xor_sync(0xffffffffu, g0, o);
            if (vm > m0 || (vm == m0 && vg < g0)) { m0 = vm; id0 = vi; g0 = vg; }
        }
        float m1 = (g == g0) ? v1 : v0;
        int id1 = (g == g0) ? i1 : i0;
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) {
            float vm = __shfl_xor_sync(0xffffffffu, m1, o);
            int vi = __shfl_xor_sync(0xffffffffu, id1, o);
            if (vm > m1 || (vm == m1 && vi < id1)) { m1 = vm; id1 = vi; }
        }
        if (g == 0 && tok_id < n) {
            s_wv[wp][tok_id][0] = m0; s_wi[wp][tok_id][0] = id0;
            s_wv[wp][tok_id][1] = m1; s_wi[wp][tok_id][1] = id1;
        }
    };
    reduce_g_top2(b0v0, b0i0, b1v0, b1i0, t0);
    reduce_g_top2(b0v1, b0i1, b1v1, b1i1, t1);
    __syncthreads();
    int ncands = gridDim.x * 2;
    if (wp < n && lane < 16) {
        float v = s_wv[lane & 7][wp][lane >> 3];
        int id = s_wi[lane & 7][wp][lane >> 3];
        float m0 = v; int i0 = id; int p0 = lane;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0x0000ffffu, m0, o);
            int vi = __shfl_xor_sync(0x0000ffffu, i0, o);
            int vp = __shfl_xor_sync(0x0000ffffu, p0, o);
            if (vm > m0 || (vm == m0 && vp < p0)) { m0 = vm; i0 = vi; p0 = vp; }
        }
        float m1 = (lane == p0) ? -INFINITY_F : v;
        int i1 = id;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            float vm = __shfl_xor_sync(0x0000ffffu, m1, o);
            int vi = __shfl_xor_sync(0x0000ffffu, i1, o);
            if (vm > m1 || (vm == m1 && vi < i1)) { m1 = vm; i1 = vi; }
        }
        if (lane == 0) {
            cand_v[(size_t)wp * ncands + blockIdx.x * 2 + 0] = m0;
            cand_i[(size_t)wp * ncands + blockIdx.x * 2 + 0] = i0;
            cand_v[(size_t)wp * ncands + blockIdx.x * 2 + 1] = m1;
            cand_i[(size_t)wp * ncands + blockIdx.x * 2 + 1] = i1;
        }
    }
}

// Stage 2 (マルチブロック全候補並列再採点): シリアル Top-K 撤廃、全 ncands 候補を 16 half-warp/block x ceil(ncands/16) SM 並列で厳密 S8_K 再採点 (~6 us!)
extern "C" __global__ void __launch_bounds__(256, 4) lm_s8k_rescore_mt(
    const signed char* wq, const u8* wsc, int padded_rows,
    const float* h1_rot, const float* cand_v, const int* cand_i,
    int ncands, u64* __restrict__ best) {
    PDL();
    __shared__ u64 sh_kb[8];
    int tid = threadIdx.x, hw = tid >> 4, l16 = tid & 15, sub = l16 >> 2, wp = tid >> 5, lane = tid & 31;
    int b = blockIdx.y, cidx = blockIdx.x * 16 + hw;
    bool valid = (cidx < ncands) && (cand_v[(size_t)b * ncands + cidx] > -1e29f);
    int r = valid ? cand_i[(size_t)b * ncands + cidx] : 0;
    float s = 0.f;
    if (valid) {
        constexpr int NSB = D / 256;
        const uint4* wr = (const uint4*)(wq + (size_t)r * D) + l16;
        const half_t* dp = (const half_t*)wsc + r;
        const unsigned* up = (const unsigned*)((const half_t*)wsc + (size_t)NSB * padded_rows) + r;
        uint4 nv = ld_cs_u4(wr);
        float nd = h2f(__ldg(dp)) * (1.f / 255.f);
        unsigned nu = __ldg(up);
        const float* xb = h1_rot + (size_t)b * D;
        for (int sb = 0; sb < NSB; sb++) {
            uint4 v = nv; float d = nd; unsigned u = nu;
            if (sb + 1 < NSB) {
                nv = ld_cs_u4(wr + (sb + 1) * 16);
                nd = h2f(__ldg(dp + (size_t)(sb + 1) * padded_rows)) * (1.f / 255.f);
                nu = __ldg(up + (size_t)(sb + 1) * padded_rows);
            }
            float e = d * (float)((u >> (sub * 8)) & 0xffu);
            s += q8dot16(v, (const float4*)(xb + sb * 256 + l16 * 16)) * e;
        }
    }
    unsigned hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(hmask, s, o);
    u64 kb = 0ull;
    if (l16 == 0 && valid && isfinite(s)) {
        unsigned u = __float_as_uint(s);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        kb = ((u64)u << 32) | (0xffffffffu - (unsigned)r);
    }
    kb = max(kb, __shfl_xor_sync(0xffffffffu, kb, 16));
    if (lane == 0) sh_kb[wp] = kb;
    __syncthreads();
    if (wp == 0) {
        u64 v = lane < 8 ? sh_kb[lane] : 0ull;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0 && v) atomicMax(best + b, v);
    }
}

// Stage 2: 最大 512 候補から上位 ntop (最大 128) 候補を S8_K で 16-warp (512 スレッド) 並列厳密再採点して argmax! (grid=n 対応!)
extern "C" __global__ void __launch_bounds__(512) lm_s8k_rescore(const signed char* wq, const u8* wsc,
                                                                 int padded_rows, const float* h1_rot,
                                                                 const float* cand_v, const int* cand_i,
                                                                 int ncands, int ntop, int* __restrict__ out_id) {
    PDL();
    __shared__ __align__(16) float s_x[D];
    __shared__ float cv[512];
    __shared__ int ci[512];
    __shared__ int top[128];
    __shared__ float exact_v[128];
    int b = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    h1_rot += (size_t)b * D;
    cand_v += (size_t)b * ncands;
    cand_i += (size_t)b * ncands;
    out_id += b;
    int nc = min(ncands, 512);
    int nt = min(min(ntop, 128), nc);
    if (nt <= 0) {
        if (tid == 0) *out_id = 0;
        return;
    }
    ((float4*)s_x)[tid] = ((const float4*)h1_rot)[tid];
    if (tid < nc) { cv[tid] = cand_v[tid]; ci[tid] = cand_i[tid]; }
    __syncthreads();
    if (wp == 0) {
        for (int k = 0; k < nt; k++) {
            float lm = -INFINITY_F; int lp = 0;
            for (int i = lane; i < nc; i += 32) if (cv[i] > lm) { lm = cv[i]; lp = i; }
            float gm = lm; int gp = lp;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float vm = __shfl_xor_sync(0xffffffffu, gm, o);
                int vp = __shfl_xor_sync(0xffffffffu, gp, o);
                if (vm > gm || (vm == gm && vp < gp)) { gm = vm; gp = vp; }
            }
            if (lane == 0) { top[k] = ci[gp]; cv[gp] = -INFINITY_F; }
            __syncwarp();
        }
    }
    __syncthreads();
    constexpr int NSB = D / 256;
    const half_t* dp = (const half_t*)wsc;
    const unsigned* up = (const unsigned*)(dp + (size_t)NSB * padded_rows);
    int sb_lane = lane >> 4, l16 = lane & 15, sub = l16 >> 2;
    for (int k = wp; k < nt; k += 16) {
        int r = top[k];
        const uint4* wr = (const uint4*)(wq + (size_t)r * D);
        float s = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < NSB / 2; s2++) {
            int sb = s2 * 2 + sb_lane;
            float d = h2f(__ldg(dp + (size_t)sb * padded_rows + r)) * (1.f / 255.f);
            unsigned u4 = __ldg(up + (size_t)sb * padded_rows + r);
            float e = d * (float)((u4 >> (sub * 8)) & 0xffu);
            s += q8dot16(ld_cs_u4(wr + s2 * 32 + lane), (const float4*)(s_x + (s2 * 32 + lane) * 16)) * e;
        }
        s = warp_sum(s);
        if (lane == 0) exact_v[k] = s;
    }
    __syncthreads();
    if (wp == 0) {
        float v = -INFINITY_F; int id = 0;
        for (int k = lane; k < nt; k += 32) {
            if (exact_v[k] > v || (exact_v[k] == v && top[k] < id)) { v = exact_v[k]; id = top[k]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, id, o);
            if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
        }
        if (lane == 0) *out_id = id;
    }
}

// Stage 2 (サンプリング用): 全 ncands 候補を 16 half-warp/block x ceil(ncands/16) SM 並列で厳密 S8_K 再採点し、
// out_v/out_i (デバイスまたは Mapped Host Memory) に書き出す。
extern "C" __global__ void __launch_bounds__(256, 4) lm_s8k_rescore_write(
    const signed char* wq, const u8* wsc, int padded_rows,
    const float* h1_rot, const float* cand_v, const int* cand_i,
    int ncands, float* __restrict__ out_v, int* __restrict__ out_i, int fence_sys) {
    PDL_WAIT();
    PDL_LAUNCH();
    int tid = threadIdx.x, hw = tid >> 4, l16 = tid & 15, sub = l16 >> 2;
    int b = blockIdx.y, cidx = blockIdx.x * 16 + hw;
    bool valid = (cidx < ncands) && (cand_v[(size_t)b * ncands + cidx] > -1e29f);
    int r = valid ? cand_i[(size_t)b * ncands + cidx] : 0;
    float s = 0.f;
    if (valid) {
        constexpr int NSB = D / 256;
        const uint4* wr = (const uint4*)(wq + (size_t)r * D) + l16;
        const half_t* dp = (const half_t*)wsc + r;
        const unsigned* up = (const unsigned*)((const half_t*)wsc + (size_t)NSB * padded_rows) + r;
        uint4 nv = ld_cs_u4(wr);
        float nd = h2f(__ldg(dp)) * (1.f / 255.f);
        unsigned nu = __ldg(up);
        const float* xb = h1_rot + (size_t)b * D;
        for (int sb = 0; sb < NSB; sb++) {
            uint4 v = nv; float d = nd; unsigned u = nu;
            if (sb + 1 < NSB) {
                nv = ld_cs_u4(wr + (sb + 1) * 16);
                nd = h2f(__ldg(dp + (size_t)(sb + 1) * padded_rows)) * (1.f / 255.f);
                nu = __ldg(up + (size_t)(sb + 1) * padded_rows);
            }
            float e = d * (float)((u >> (sub * 8)) & 0xffu);
            s += q8dot16(v, (const float4*)(xb + sb * 256 + l16 * 16)) * e;
        }
    }
    unsigned hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(hmask, s, o);
    if (l16 == 0 && cidx < ncands) {
        out_v[(size_t)b * ncands + cidx] = valid ? s : -INFINITY_F;
        out_i[(size_t)b * ncands + cidx] = r;
        if (fence_sys) __threadfence_system();
    }
}

struct SampleParams {
    float temp;
    float top_p;
    float min_p;
    int top_k;
    u64 seed;
    u64 pad;
};

__device__ __forceinline__ u64 splitmix64_dev(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// DFly2 グラフ内高速サンプリング: Warp-shfl Bitonic Sort (バリア 55->20 回!) + Warp-0 レジスタ常駐 FP32 softmax/min_p/top_p/sample!
extern "C" __global__ void __launch_bounds__(256) gpu_sample_cands(
    const float* cand_v, const int* cand_i, int ncands,
    const SampleParams* params, int slot,
    int* __restrict__ out_tok, int* __restrict__ out_q_len, int* __restrict__ out_q_ids, float* __restrict__ out_q_probs,
    int q_stride) {
    PDL_WAIT();
    PDL_LAUNCH();
    __shared__ float s_v[1024];
    __shared__ int s_i[1024];
    __shared__ u8 s_keep[1024];
    __shared__ int s_final_len;
    __shared__ int s_chosen;
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    int sort_n = (ncands <= 512) ? 512 : 1024;
    int nchunks = sort_n >> 8; // 2 or 4
    int npasses = sort_n >> 9; // 1 or 2

    for (int idx = tid; idx < sort_n; idx += 256) {
        if (idx < ncands) {
            float v = cand_v[idx];
            s_v[idx] = isfinite(v) ? v : -INFINITY_F;
            s_i[idx] = cand_i[idx];
        } else {
            s_v[idx] = -INFINITY_F;
            s_i[idx] = 0x7fffffff;
        }
    }
    __syncthreads();

    // Phase 1: k = 2..32 を Warp 内レジスタ __shfl_xor_sync で完全ソート (バリア 0 回!)
    for (int c = 0; c < nchunks; c++) {
        int base = (wp * nchunks + c) * 32;
        float v = s_v[base + lane];
        int id = s_i[base + lane];
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            bool want_desc = (((base + lane) & k) == 0);
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, j);
                int oi = __shfl_xor_sync(0xffffffffu, id, j);
                bool is_hi = (lane & j) != 0;
                bool want_better = (want_desc != is_hi);
                bool other_better = (ov > v) || (ov == v && oi < id);
                if (want_better == other_better) { v = ov; id = oi; }
            }
        }
        s_v[base + lane] = v;
        s_i[base + lane] = id;
    }
    __syncthreads();

    // Phase 2: k = 64..sort_n (j >= 32 は SMEM、j = 16..1 は Warp 内レジスタ __shfl_xor_sync!)
    for (int k = 64; k <= sort_n; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int pass = 0; pass < npasses; pass++) {
                int p = tid + pass * 256;
                int low_mask = j - 1;
                int a = ((p & ~low_mask) << 1) | (p & low_mask);
                int b = a | j;
                bool want_desc = (a & k) == 0;
                float va = s_v[a], vb = s_v[b];
                int ia = s_i[a], ib = s_i[b];
                bool a_better = (va > vb) || (va == vb && ia < ib);
                if (want_desc ? !a_better : a_better) {
                    s_v[a] = vb; s_v[b] = va;
                    s_i[a] = ib; s_i[b] = ia;
                }
            }
            __syncthreads();
        }
        for (int c = 0; c < nchunks; c++) {
            int base = (wp * nchunks + c) * 32;
            bool want_desc = (base & k) == 0;
            float v = s_v[base + lane];
            int id = s_i[base + lane];
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, j);
                int oi = __shfl_xor_sync(0xffffffffu, id, j);
                bool is_hi = (lane & j) != 0;
                bool want_better = (want_desc != is_hi);
                bool other_better = (ov > v) || (ov == v && oi < id);
                if (want_better == other_better) { v = ov; id = oi; }
            }
            s_v[base + lane] = v;
            s_i[base + lane] = id;
        }
        __syncthreads();
    }

    float temp = params->temp;
    float top_p = params->top_p;
    float min_p = params->min_p;
    int top_k = params->top_k;
    int max_cap = ncands < q_stride ? ncands : q_stride;
    int limit = (!(temp > 0.f) || !isfinite(1.0f / temp)) ? 1 : ((top_k > 0 && top_k < max_cap) ? top_k : max_cap);
    size_t base_out = (size_t)(slot - 1) * q_stride;

    // 高速パス 1: Greedy (limit == 1)
    if (limit == 1) {
        if (tid == 0) {
            int tok = isfinite(s_v[0]) ? s_i[0] : cand_i[0];
            if (out_q_ids && out_q_probs) {
                out_q_ids[base_out] = tok;
                out_q_probs[base_out] = 1.0f;
            }
            *out_tok = tok;
            if (out_q_len) out_q_len[slot - 1] = 1;
            __threadfence_system();
        }
        return;
    }

    // 高速パス 2: limit <= 64 (既定 top_k=20 含む! Warp-0 レジスタ常駐 O(1) dedup + 並列 FP32 softmax/prefix-sum/sample!)
    if (limit <= 64) {
        if (wp == 0) {
            int k_id0 = -1, k_id1 = -1;
            float k_v0 = -INFINITY_F, k_v1 = -INFINITY_F;
            int m = 0;
            for (int idx = 0; idx < ncands && m < limit; idx++) {
                float v = s_v[idx];
                if (!isfinite(v)) break;
                int id = s_i[idx];
                bool dup = __any_sync(0xffffffffu, (lane < m && k_id0 == id) || (lane + 32 < m && k_id1 == id));
                if (!dup) {
                    if (lane == m) { k_id0 = id; k_v0 = v; }
                    if (lane + 32 == m) { k_id1 = id; k_v1 = v; }
                    m++;
                }
            }
            if (m <= 1) {
                if (lane == 0) {
                    int tok = (m == 0) ? cand_i[0] : k_id0;
                    if (out_q_ids && out_q_probs) {
                        out_q_ids[base_out] = tok;
                        out_q_probs[base_out] = 1.0f;
                    }
                    *out_tok = tok;
                    if (out_q_len) out_q_len[slot - 1] = 1;
                    __threadfence_system();
                }
                return;
            }
            float max_l = __shfl_sync(0xffffffffu, k_v0, 0);
            float inv_t = 1.0f / temp;
            float p0 = (lane < m) ? expf((k_v0 - max_l) * inv_t) : 0.f;
            float p1 = (lane + 32 < m) ? expf((k_v1 - max_l) * inv_t) : 0.f;
            float sum = warp_sum(p0 + p1);
            float inv_sum = (sum > 0.f) ? (1.0f / sum) : 0.f;
            p0 *= inv_sum;
            p1 *= inv_sum;

            int keep = m;
            if (min_p > 0.f) {
                float thresh = __shfl_sync(0xffffffffu, p0, 0) * min_p;
                unsigned b0 = __ballot_sync(0xffffffffu, lane >= 1 && lane < keep && p0 < thresh);
                unsigned b1 = __ballot_sync(0xffffffffu, lane + 32 < keep && p1 < thresh);
                if (b0) keep = __ffs(b0) - 1;
                else if (b1) keep = 32 + __ffs(b1) - 1;
            }
            if (top_p > 0.f && top_p < 1.f) {
                float c0 = (lane < keep) ? p0 : 0.f;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { float u = __shfl_up_sync(0xffffffffu, c0, o); if (lane >= o) c0 += u; }
                float s0 = __shfl_sync(0xffffffffu, c0, 31);
                float c1 = (lane + 32 < keep) ? p1 : 0.f;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { float u = __shfl_up_sync(0xffffffffu, c1, o); if (lane >= o) c1 += u; }
                c1 += s0;
                unsigned h0 = __ballot_sync(0xffffffffu, lane < keep && c0 >= top_p);
                unsigned h1 = __ballot_sync(0xffffffffu, lane + 32 < keep && c1 >= top_p);
                if (h0) keep = __ffs(h0);
                else if (h1) keep = 32 + __ffs(h1);
            }
            if (keep < 1) keep = 1;
            if (lane >= keep) p0 = 0.f;
            if (lane + 32 >= keep) p1 = 0.f;
            float fsum = warp_sum(p0 + p1);
            if (fsum > 0.f) {
                float finv = 1.0f / fsum;
                p0 *= finv;
                p1 *= finv;
            } else {
                keep = 1;
                p0 = (lane == 0) ? 1.0f : 0.f;
                p1 = 0.f;
            }

            int chosen;
            if (keep == 1) {
                chosen = __shfl_sync(0xffffffffu, k_id0, 0);
            } else {
                u64 r = splitmix64_dev(params->seed + (u64)slot * 0x9e3779b97f4a7c15ull);
                float u = (float)(r >> 40) * (1.0f / 16777216.0f);
                float fc0 = p0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { float up = __shfl_up_sync(0xffffffffu, fc0, o); if (lane >= o) fc0 += up; }
                float fs0 = __shfl_sync(0xffffffffu, fc0, 31);
                float fc1 = p1;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { float up = __shfl_up_sync(0xffffffffu, fc1, o); if (lane >= o) fc1 += up; }
                fc1 += fs0;
                unsigned sh0 = __ballot_sync(0xffffffffu, lane < keep && u < fc0);
                unsigned sh1 = __ballot_sync(0xffffffffu, lane + 32 < keep && u < fc1);
                int pick = sh0 ? (__ffs(sh0) - 1) : (sh1 ? (32 + __ffs(sh1) - 1) : (keep - 1));
                int id0_p = __shfl_sync(0xffffffffu, k_id0, pick & 31);
                int id1_p = __shfl_sync(0xffffffffu, k_id1, pick & 31);
                chosen = (pick < 32) ? id0_p : id1_p;
            }

            if (out_q_ids && out_q_probs) {
                if (lane < keep) { out_q_ids[base_out + lane] = k_id0; out_q_probs[base_out + lane] = p0; }
                if (lane + 32 < keep) { out_q_ids[base_out + lane + 32] = k_id1; out_q_probs[base_out + lane + 32] = p1; }
            }
            __threadfence_system();
            __syncwarp();
            if (lane == 0) {
                *out_tok = chosen;
                if (out_q_len) out_q_len[slot - 1] = keep;
                __threadfence_system();
            }
        }
        return;
    }

    // 汎用パス: limit > 64 (top_k=0 等) — 256 スレッド並列 dedup + FP32 softmax
    for (int idx = tid; idx < ncands; idx += 256) {
        bool ok = isfinite(s_v[idx]);
        int my_id = s_i[idx];
        if (ok) {
            for (int j = 0; j < idx; j++) {
                if (s_i[j] == my_id && isfinite(s_v[j])) {
                    ok = false;
                    break;
                }
            }
        }
        s_keep[idx] = ok ? 1 : 0;
    }
    __syncthreads();

    if (tid == 0) {
        int m = 0;
        for (int idx = 0; idx < ncands && m < limit; idx++) {
            if (!isfinite(s_v[idx])) break;
            if (s_keep[idx]) {
                s_v[m] = s_v[idx];
                s_i[m] = s_i[idx];
                m++;
            }
        }
        s_final_len = m;
    }
    __syncthreads();
    int m = s_final_len;
    if (m <= 1) {
        if (tid == 0) {
            int tok = (m == 0) ? cand_i[0] : s_i[0];
            if (out_q_ids && out_q_probs) {
                out_q_ids[base_out] = tok;
                out_q_probs[base_out] = 1.0f;
            }
            *out_tok = tok;
            if (out_q_len) out_q_len[slot - 1] = 1;
            __threadfence_system();
        }
        return;
    }

    float max_l = s_v[0], inv_t = 1.0f / temp;
    float psum = 0.f;
    for (int i = tid; i < m; i += 256) {
        float w = expf((s_v[i] - max_l) * inv_t);
        s_v[i] = w;
        psum += w;
    }
    float total = block_sum(psum);
    float inv_sum = (total > 0.f) ? (1.0f / total) : 0.f;
    for (int i = tid; i < m; i += 256) s_v[i] *= inv_sum;
    __syncthreads();

    if (tid == 0) {
        int keep = m;
        if (min_p > 0.f) {
            float thresh = s_v[0] * min_p;
            for (int i = 1; i < keep; i++) {
                if (s_v[i] < thresh) { keep = i; break; }
            }
        }
        if (top_p > 0.f && top_p < 1.f) {
            float cum = 0.f;
            for (int i = 0; i < keep; i++) {
                cum += s_v[i];
                if (cum >= top_p) { keep = i + 1; break; }
            }
        }
        if (keep < 1) keep = 1;
        s_final_len = keep;
    }
    __syncthreads();
    int keep = s_final_len;
    float fpart = 0.f;
    for (int i = tid; i < keep; i += 256) fpart += s_v[i];
    float fsum = block_sum(fpart);
    if (fsum > 0.f) {
        float finv = 1.0f / fsum;
        for (int i = tid; i < keep; i += 256) s_v[i] *= finv;
    } else {
        if (tid == 0) { s_final_len = 1; s_v[0] = 1.0f; }
    }
    __syncthreads();
    keep = s_final_len;

    if (tid == 0) {
        if (keep == 1) {
            s_chosen = s_i[0];
        } else {
            u64 r = splitmix64_dev(params->seed + (u64)slot * 0x9e3779b97f4a7c15ull);
            float u = (float)(r >> 40) * (1.0f / 16777216.0f);
            float cum = 0.f;
            int chosen = s_i[keep - 1];
            for (int i = 0; i < keep; i++) {
                cum += s_v[i];
                if (u < cum) { chosen = s_i[i]; break; }
            }
            s_chosen = chosen;
        }
    }
    __syncthreads();
    if (out_q_ids && out_q_probs) {
        for (int i = tid; i < keep; i += 256) {
            out_q_ids[base_out + i] = s_i[i];
            out_q_probs[base_out + i] = s_v[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *out_tok = s_chosen;
        if (out_q_len) out_q_len[slot - 1] = keep;
        __threadfence_system();
    }
}

// DFly2 Exact lm_head の argmax を out_tok と単一点分布 (prob=1.0) として Mapped Host Memory へ書き出す (grid=1, block=32)
extern "C" __global__ void dfly_write_greedy_q(
    u64* __restrict__ best, int slot, int* __restrict__ out_tok,
    int* __restrict__ out_q_len, int* __restrict__ out_q_ids, float* __restrict__ out_q_probs, int q_stride) {
    PDL();
    if (threadIdx.x == 0) {
        u64 v = best[0];
        int tok = v ? (int)(0xffffffffu - (unsigned)(v & 0xffffffffull)) : 0;
        best[0] = 0;
        *out_tok = tok;
        size_t base = (size_t)(slot - 1) * q_stride;
        out_q_len[slot - 1] = 1;
        out_q_ids[base] = tok;
        out_q_probs[base] = 1.0f;
        __threadfence_system();
    }
}

// ============================================================================
// Constant-Memory O(1) Disjoint-Partition MES-KV for Qwen4-35B-A3B (10 QSA Layers)
//   - Disjoint Partition: [0 .. bank_end - 1] in 1024-slot MES-KV Bank,
//     [bank_end .. pos] in 2560-slot Exact Local BF16 Ring + Stage (0 blind spot, 0 overlap!)
//   - Strictly O(1) memory at arbitrary context lengths (up to 16M+ tokens)
//   - 100% PDL-safe (no __ldg / const __restrict__ on dynamic buffers) & CUDA-Graph/DFly2 compatible
// ============================================================================

#define MES_W_LOC      2048
#define MES_CHUNK      256
#define MES_RING_CAP   2560
#define MES_STAGE_OFF  2560
#define MES_BANK_OFF   3584
#define MES_BANK_CAP   4096
#define MES_KC_ROWS    7680
#define MES_RANK       32
#define MES_TAU        0.96f

struct MesLayerDesc {
    u64 kc;          // bf16 [3584 + bank_cap, NKV, HD]
    u64 vc;          // bf16 [3584 + bank_cap, NKV, HD]
    u64 qs_save;     // f32  [PF, NH, HD]
    u64 gate_stage;  // f32  [PF, 20]  (0..2 beta, 2..4 ks, 4..20 gglb)
    u64 k_ev_ring;   // bf16 [MES_RING_CAP, NKV, HD]
    u64 v_ev_ring;   // bf16 [MES_RING_CAP, NKV, HD]
    u64 beta_ring;   // f32  [MES_RING_CAP, NKV]
    u64 bk_f32;      // f32  [NKV, bank_cap, HD]
    u64 bv_f32;      // f32  [NKV, bank_cap, HD]
    u64 bmass;       // f32  [NKV, bank_cap]
    u64 log_bmass;   // f32  [NKV, bank_cap]
    u64 butil;       // f32  [NKV, bank_cap]
    u64 udelta;      // f32  [NKV, bank_cap]
    u64 bpos;        // int  [NKV, bank_cap]
    u64 prev_q_grp;  // f32  [NKV, HD]
    u64 meta;        // int  [8]: {bank_end_0, act_0, act_1, bank_end_1, has_prev_0, has_prev_1, bank_cap, 0}
    u64 lora_k_a;    // f32  [NKV, MES_RANK, HD]
    u64 lora_k_b;    // f32  [NKV, HD, MES_RANK]
    u64 lora_v_a;    // f32  [NKV, MES_RANK, HD]
    u64 lora_v_b;    // f32  [NKV, HD, MES_RANK]
    u64 lora_q_a;    // f32  [NH, MES_RANK, HD]
    u64 lora_q_b;    // f32  [NH, HD, MES_RANK]
    u64 slot_epoch;  // optional int [NKV, bank_cap] (0 during inference)
    u64 tok_slot;    // optional int [max_train_toks, NKV] (0 during inference)
    u64 tok_epoch;   // optional int [max_train_toks, NKV] (0 during inference)
    u64 bnorm;       // f32  [NKV, bank_cap] slot inv-norm scratch
    u64 bank_cap;    // runtime elastic bank capacity per KV head (default 4096)
    float tau;       // runtime cosine merge threshold (default 0.96f)
    int _pad_mes;
};

// Exact IEEE sigmoid for MES-KV gates & training backward parity
__device__ __forceinline__ float sigm_exact(float x) {
    float c = fminf(fmaxf(x, -80.0f), 80.0f);
    return 1.0f / (1.0f + expf(-c));
}

// 1) mes_qk_prep: Q/K (1+w) RMSNorm + Partial RoPE-64 -> qs [n, 16, 256] (+ optional qs_save)
//    and stages K/V into kc/vc[MES_STAGE_OFF + b] (read-only wrt committed ring & bank!).
//    Grid: (18, n), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_qk_prep(
    const float* qkv, const float* qw, const float* kw,
    float* qs, float* qs_save, bf16* kc, bf16* vc,
    const int* pp, int pos_off, int qkv_stride) {
    PDL();
    __shared__ float t[HD];
    int hb = blockIdx.x, b = blockIdx.y, i = threadIdx.x;
    int pos = *pp + pos_off + b;
    const float* row = qkv + (size_t)b * qkv_stride;
    bool isq = hb < NH;
    int h = isq ? hb : hb - NH;
    float x = isq ? row[h * 2 * HD + i] : row[NH * 2 * HD + h * HD + i];
    float r = rsqrtf(block_sum(x * x) * (1.f / (float)HD) + EPS);
    t[i] = x * r * (1.f + (isq ? qw[i] : kw[i]));
    __syncthreads();
    float y = t[i];
    if (i < ROPE) {
        float sn, cs;
        rope_sincos(pos, i & 31, &sn, &cs);
        y = i < 32 ? t[i] * cs - t[i + 32] * sn : t[i] * cs + t[i - 32] * sn;
    }
    if (isq) {
        size_t qoff = (size_t)b * NH * HD + h * HD + i;
        qs[qoff] = y;
        if (qs_save) qs_save[qoff] = y;
    } else {
        size_t koff = ((size_t)(MES_STAGE_OFF + b) * NKV + h) * HD + i;
        kc[koff] = f2bf(y);
        vc[koff] = f2bf(row[NH * 2 * HD + NKV * HD + h * HD + i]);
    }
}

// 2) mes_gate_proj: Computes 20 MES-KV gate logits [beta(2), ks(2), gglb(16)] from xin [n, 2048].
//    Grid: (20, n), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_gate_proj(
    const float* xin, const float* w_gates, const float* b_gates,
    float* gate_stage) {
    PDL();
    int r = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const float* x = xin + (size_t)b * D;
    const float* w = w_gates + (size_t)r * D;
    float acc = 0.0f;
    #pragma unroll
    for (int j = tid; j < D; j += 256) {
        acc += x[j] * __ldg(&w[j]);
    }
    float sum = block_sum(acc);
    if (tid == 0) {
        gate_stage[(size_t)b * 20 + r] = sum + __ldg(&b_gates[r]);
    }
}

// 3) mes_attn_impl: Disjoint Partition Single-Softmax Union LSE Attention (HD = 256, 8 warps/block).
//    Grid: (16, n), Block: 256
template <bool DO_FWHT, bool OUT_F16, bool IS_DFLY>
__device__ __forceinline__ void mes_attn_impl(
    const float* qs, const bf16* kc, const bf16* vc,
    const float* qg, int qg_stride,
    const float* gate_stage, const float* log_bmass,
    const float* lora_q_a, const float* lora_q_b,
    const int* meta, const int* pp, int pos_off, int fixed,
    void* out, float* bnk_out) {
    PDL_WAIT();
    PDL_LAUNCH();
    __shared__ float q[HD];
    __shared__ float qb_sh[HD];
    __shared__ float r_sh[MES_RANK];
    __shared__ float sh_m[8], sh_l[8];
    __shared__ float sh_o[8][HD];

    int h = blockIdx.x, b = blockIdx.y, kh = h / (NH / NKV);
    int t = threadIdx.x, w = t >> 5, l = t & 31;
    int pos0 = *pp + pos_off;
    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int act = (kh == 0) ? meta[1] : meta[2];

    int n_ring = pos0 - bank_end;
    if (n_ring < 0) n_ring = 0;
    int total_loc = IS_DFLY ? (n_ring + fixed) : (n_ring + b + 1);

    q[t] = qs[(size_t)b * NH * HD + h * HD + t];
    __syncthreads();

    auto map_loc_slot = [&](int idx) -> int {
        if (idx < n_ring) {
            int abs_p = bank_end + idx;
            return abs_p % MES_RING_CAP;
        }
        return MES_STAGE_OFF + (idx - n_ring);
    };

    // Pass A: Exact local ring + causal staging [bank_end .. pos]
    float mw = -INFINITY_F, lw = 0.f;
    float ov[8] = {};
    float4 qa = *(const float4*)(q + l * 8);
    float4 qb = *(const float4*)(q + l * 8 + 4);

    uint4 nku = {}, nvu = {};
    if (w < total_loc) {
        int s0 = map_loc_slot(w);
        size_t kv0 = ((size_t)s0 * NKV + kh) * HD + l * 8;
        nku = *((const uint4*)(kc + kv0));
        nvu = *((const uint4*)(vc + kv0));
    }
    for (int idx = w; idx < total_loc; idx += 8) {
        uint4 ku = nku, vu = nvu;
        if (idx + 8 < total_loc) {
            int sn = map_loc_slot(idx + 8);
            size_t kvn = ((size_t)sn * NKV + kh) * HD + l * 8;
            nku = *((const uint4*)(kc + kvn));
            nvu = *((const uint4*)(vc + kvn));
        }
        float s = bf(ku.x & 0xffffu) * qa.x + bf(ku.x >> 16) * qa.y + bf(ku.y & 0xffffu) * qa.z + bf(ku.y >> 16) * qa.w
                + bf(ku.z & 0xffffu) * qb.x + bf(ku.z >> 16) * qb.y + bf(ku.w & 0xffffu) * qb.z + bf(ku.w >> 16) * qb.w;
        s = warp_sum(s) * 0.0625f;
        float mn = fmaxf(mw, s);
        float alpha = mw > -1e29f ? __expf(mw - mn) : 0.f;
        float ex = __expf(s - mn);
        lw = fmaf(lw, alpha, ex);
        mw = mn;
        ov[0] = fmaf(ov[0], alpha, ex * bf(vu.x & 0xffffu)); ov[1] = fmaf(ov[1], alpha, ex * bf(vu.x >> 16));
        ov[2] = fmaf(ov[2], alpha, ex * bf(vu.y & 0xffffu)); ov[3] = fmaf(ov[3], alpha, ex * bf(vu.y >> 16));
        ov[4] = fmaf(ov[4], alpha, ex * bf(vu.z & 0xffffu)); ov[5] = fmaf(ov[5], alpha, ex * bf(vu.z >> 16));
        ov[6] = fmaf(ov[6], alpha, ex * bf(vu.w & 0xffffu)); ov[7] = fmaf(ov[7], alpha, ex * bf(vu.w >> 16));
    }

    if (l == 0) { sh_m[w] = mw; sh_l[w] = lw; }
    *(float4*)(&sh_o[w][l * 8]) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(ov[4], ov[5], ov[6], ov[7]);
    __syncthreads();

    float mg_loc = -INFINITY_F;
    #pragma unroll
    for (int i = 0; i < 8; i++) mg_loc = fmaxf(mg_loc, sh_m[i]);
    float lg_loc = 0.f, val_loc = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float sc = sh_m[i] > -1e29f ? __expf(sh_m[i] - mg_loc) : 0.f;
        lg_loc += sh_l[i] * sc;
        val_loc += sh_o[i][t] * sc;
    }
    float o_loc = (lg_loc > 0.f) ? (val_loc / lg_loc) : 0.f;
    float lse_loc = (lg_loc > 0.f) ? (mg_loc + __logf(lg_loc)) : -1e30f;

    // Pass B: Read-only MES-KV Bank [0 .. act - 1]
    float o_bnk = 0.f;
    float w_bank = 0.f;
    if (act > 0) {
        if constexpr (!IS_DFLY) {
            if (lora_q_a && lora_q_b) {
                const float* aq_h = lora_q_a + (size_t)h * MES_RANK * HD;
                const float* bq_h = lora_q_b + (size_t)h * HD * MES_RANK;
                // 8 warps compute 4 rank components each (8 * 4 = 32 = MES_RANK)
                #pragma unroll
                for (int rc = 0; rc < 4; ++rc) {
                    int r_idx = w * 4 + rc;
                    const float* a_row = aq_h + (size_t)r_idx * HD;
                    float dot = 0.f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int d = l * 8 + k;
                        dot += q[d] * __ldg(&a_row[d]);
                    }
                    dot = warp_sum(dot);
                    if (l == 0) r_sh[r_idx] = dot;
                }
                __syncthreads();
                float dq = 0.f;
                const float* b_row = bq_h + (size_t)t * MES_RANK;
                #pragma unroll
                for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
                    dq += __ldg(&b_row[r_idx]) * r_sh[r_idx];
                }
                qb_sh[t] = q[t] + dq;
            } else {
                qb_sh[t] = q[t];
            }
        } else {
            qb_sh[t] = q[t];
        }
        __syncthreads();

        float4 qba = *(const float4*)(qb_sh + l * 8);
        float4 qbb = *(const float4*)(qb_sh + l * 8 + 4);
        int bcap = (meta[6] > 0) ? meta[6] : MES_BANK_CAP;
        const float* my_lbm = log_bmass + (size_t)kh * bcap;

        float mb = -INFINITY_F, lb = 0.f;
        float ob[8] = {};
        for (int idx = w; idx < act; idx += 8) {
            size_t kvb = ((size_t)(MES_BANK_OFF + idx) * NKV + kh) * HD + l * 8;
            uint4 ku = *((const uint4*)(kc + kvb));
            uint4 vu = *((const uint4*)(vc + kvb));
            float s = bf(ku.x & 0xffffu) * qba.x + bf(ku.x >> 16) * qba.y + bf(ku.y & 0xffffu) * qba.z + bf(ku.y >> 16) * qba.w
                    + bf(ku.z & 0xffffu) * qbb.x + bf(ku.z >> 16) * qbb.y + bf(ku.w & 0xffffu) * qbb.z + bf(ku.w >> 16) * qbb.w;
            s = warp_sum(s) * 0.0625f + fminf(my_lbm[idx], 0.0f);
            float mn = fmaxf(mb, s);
            float alpha = mb > -1e29f ? __expf(mb - mn) : 0.f;
            float ex = __expf(s - mn);
            lb = fmaf(lb, alpha, ex);
            mb = mn;
            ob[0] = fmaf(ob[0], alpha, ex * bf(vu.x & 0xffffu)); ob[1] = fmaf(ob[1], alpha, ex * bf(vu.x >> 16));
            ob[2] = fmaf(ob[2], alpha, ex * bf(vu.y & 0xffffu)); ob[3] = fmaf(ob[3], alpha, ex * bf(vu.y >> 16));
            ob[4] = fmaf(ob[4], alpha, ex * bf(vu.z & 0xffffu)); ob[5] = fmaf(ob[5], alpha, ex * bf(vu.z >> 16));
            ob[6] = fmaf(ob[6], alpha, ex * bf(vu.w & 0xffffu)); ob[7] = fmaf(ob[7], alpha, ex * bf(vu.w >> 16));
        }
        __syncthreads();
        if (l == 0) { sh_m[w] = mb; sh_l[w] = lb; }
        *(float4*)(&sh_o[w][l * 8]) = make_float4(ob[0], ob[1], ob[2], ob[3]);
        *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(ob[4], ob[5], ob[6], ob[7]);
        __syncthreads();

        float mg_bnk = -INFINITY_F;
        #pragma unroll
        for (int i = 0; i < 8; i++) mg_bnk = fmaxf(mg_bnk, sh_m[i]);
        float lg_bnk = 0.f, val_bnk = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float sc = sh_m[i] > -1e29f ? __expf(sh_m[i] - mg_bnk) : 0.f;
            lg_bnk += sh_l[i] * sc;
            val_bnk += sh_o[i][t] * sc;
        }
        if (lg_bnk > 0.f && mg_bnk > -1e25f) {
            o_bnk = val_bnk / lg_bnk;
            float lse_bnk = mg_bnk + __logf(lg_bnk);
            float gglb = (!IS_DFLY && gate_stage) ? gate_stage[(size_t)b * 20 + 4 + h] : 0.0f;
            w_bank = sigm_exact(lse_bnk - lse_loc + gglb);
        }
    }

    float g_sig = sigm(qg[(size_t)b * qg_stride + h * 2 * HD + HD + t]);
    float y_bnk_g = (w_bank * o_bnk) * g_sig;
    float res = ((1.0f - w_bank) * o_loc) * g_sig + y_bnk_g;
    if constexpr (!IS_DFLY) {
        if (bnk_out) {
            bnk_out[((size_t)b * NH + h) * HD + t] = y_bnk_g;
        }
    }
    if constexpr (DO_FWHT) {
        __syncthreads();
        q[t] = res;
        __syncthreads();
        if (w < 2) {
            float4 fv = fwht128_warp(*(const float4*)(q + w * 128 + l * 4));
            if constexpr (OUT_F16) {
                *(uint2*)((unsigned*)out + (((size_t)b * NH * HD + h * HD + w * 128) >> 1) + l * 2) =
                    make_uint2(h2pack(fv.x, fv.y), h2pack(fv.z, fv.w));
            } else {
                *(float4*)((float*)out + (size_t)b * NH * HD + h * HD + w * 128 + l * 4) = fv;
            }
        }
    } else {
        ((float*)out)[(size_t)b * NH * HD + h * HD + t] = res;
    }
}

extern "C" __global__ void __launch_bounds__(256) mes_attn_fwht(
    const float* qs, const bf16* kc, const bf16* vc, const float* qg, int qg_stride,
    const float* gate_stage, const float* log_bmass,
    const float* lora_q_a, const float* lora_q_b,
    const int* meta, const int* pp, int pos_off, float* out, float* bnk_out) {
    mes_attn_impl<true, false, false>(qs, kc, vc, qg, qg_stride, gate_stage, log_bmass, lora_q_a, lora_q_b, meta, pp, pos_off, 0, out, bnk_out);
}

extern "C" __global__ void __launch_bounds__(256) mes_attn_fwht_f16(
    const float* qs, const bf16* kc, const bf16* vc, const float* qg, int qg_stride,
    const float* gate_stage, const float* log_bmass,
    const float* lora_q_a, const float* lora_q_b,
    const int* meta, const int* pp, int pos_off, unsigned* out, float* bnk_out) {
    mes_attn_impl<true, true, false>(qs, kc, vc, qg, qg_stride, gate_stage, log_bmass, lora_q_a, lora_q_b, meta, pp, pos_off, 0, out, bnk_out);
}

extern "C" __global__ void __launch_bounds__(256) dr_attn_mes(
    const float* qs, const bf16* kc, const bf16* vc, const float* qg,
    const float* log_bmass, const int* meta, const int* pp, int fixed, float* out) {
    mes_attn_impl<false, false, true>(qs, kc, vc, qg, 9216, nullptr, log_bmass, nullptr, nullptr, meta, pp, 0, fixed, out, nullptr);
}

// 4) dr_cattn_mes: DFly2 HiddenStatesCorrection cross-attention over constant-memory MES-KV ring + bank.
//    Grid: 16, Block: 256
extern "C" __global__ void __launch_bounds__(256) dr_cattn_mes(
    const float* q, const bf16* kc, const bf16* vc,
    const float* log_bmass, const int* meta, const int* pp,
    const float* kbc, const float* vbc, int slot,
    const float* sink, const float* relb, const float* glin, const float* gbias, float* out) {
    PDL();
    __shared__ float qs[HD];
    __shared__ float sh_m[8], sh_l[8];
    __shared__ float sh_o[8][HD];
    __shared__ float bs[NB];

    int h = blockIdx.x, kh = h / (NH / NKV), t = threadIdx.x, w = t >> 5, l = t & 31;
    int pos0 = *pp;
    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int act = (kh == 0) ? meta[1] : meta[2];
    int n_ring = pos0 - bank_end;
    if (n_ring < 0) n_ring = 0;
    int total = n_ring + act;

    qs[t] = q[h * HD + t];
    __syncthreads();

    float mw = -INFINITY_F, lw = 0.f;
    float ov[8] = {};
    float4 qa = *(const float4*)(qs + l * 8), qb = *(const float4*)(qs + l * 8 + 4);
    int bcap = (meta[6] > 0) ? meta[6] : MES_BANK_CAP;
    const float* my_lbm = log_bmass + (size_t)kh * bcap;

    for (int idx = w; idx < total; idx += 8) {
        int s_row = (idx < n_ring) ? ((bank_end + idx) % MES_RING_CAP) : (MES_BANK_OFF + (idx - n_ring));
        float extra_lbm = (idx < n_ring) ? 0.0f : fminf(my_lbm[idx - n_ring], 0.0f);
        size_t kv0 = ((size_t)s_row * NKV + kh) * HD + l * 8;
        uint4 ku = *((const uint4*)(kc + kv0));
        uint4 vu = *((const uint4*)(vc + kv0));
        float s = bf(ku.x & 0xffffu) * qa.x + bf(ku.x >> 16) * qa.y + bf(ku.y & 0xffffu) * qa.z + bf(ku.y >> 16) * qa.w
                + bf(ku.z & 0xffffu) * qb.x + bf(ku.z >> 16) * qb.y + bf(ku.w & 0xffffu) * qb.z + bf(ku.w >> 16) * qb.w;
        s = warp_sum(s) * 0.0625f + extra_lbm;
        float mn = fmaxf(mw, s);
        float alpha = mw > -1e29f ? __expf(mw - mn) : 0.f;
        float ex = __expf(s - mn);
        lw = fmaf(lw, alpha, ex);
        mw = mn;
        ov[0] = fmaf(ov[0], alpha, ex * bf(vu.x & 0xffffu)); ov[1] = fmaf(ov[1], alpha, ex * bf(vu.x >> 16));
        ov[2] = fmaf(ov[2], alpha, ex * bf(vu.y & 0xffffu)); ov[3] = fmaf(ov[3], alpha, ex * bf(vu.y >> 16));
        ov[4] = fmaf(ov[4], alpha, ex * bf(vu.z & 0xffffu)); ov[5] = fmaf(ov[5], alpha, ex * bf(vu.z >> 16));
        ov[6] = fmaf(ov[6], alpha, ex * bf(vu.w & 0xffffu)); ov[7] = fmaf(ov[7], alpha, ex * bf(vu.w >> 16));
    }

    if (l == 0) { sh_m[w] = mw; sh_l[w] = lw; }
    *(float4*)(&sh_o[w][l * 8]) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(ov[4], ov[5], ov[6], ov[7]);
    if (w <= slot) {
        const float* kk = kbc + (w * NKV + kh) * HD + l * 8;
        float4 ka = *(const float4*)(kk), kb = *(const float4*)(kk + 4);
        float s = warp_sum(ka.x * qa.x + ka.y * qa.y + ka.z * qa.z + ka.w * qa.w + kb.x * qb.x + kb.y * qb.y + kb.z * qb.z + kb.w * qb.w);
        if (l == 0) bs[w] = s * 0.0625f + relb[h * 16 + (slot - w)];
    }
    __syncthreads();

    float mg = -INFINITY_F;
    #pragma unroll
    for (int i = 0; i < 8; i++) mg = fmaxf(mg, sh_m[i]);
    float lg = 0.f, o = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float sc = sh_m[i] > -1e29f ? __expf(sh_m[i] - mg) : 0.f;
        lg += sh_l[i] * sc;
        o += sh_o[i][t] * sc;
    }
    o = lg > 0.f ? o / lg : 0.f;
    float bm = sink[h];
    for (int j = 0; j <= slot; j++) bm = fmaxf(bm, bs[j]);
    float tot = __expf(sink[h] - bm);
    for (int j = 0; j <= slot; j++) tot += __expf(bs[j] - bm);
    float rd = 0.f;
    for (int j = 0; j <= slot; j++) rd += (__expf(bs[j] - bm) / tot) * vbc[(j * NKV + kh) * HD + t];
    out[h * HD + t] = o + rd * tanhf(glin[h] + gbias[h * 16 + slot]);
}

// 5) mes_lora_o_inj: Adds w_bank-gated cross-head output adapter B_o(A_o(bnk_out)) into 4-stream h via inj.
//    Short-circuits immediately when act == 0 (T < 2304 -> 0.00000 exact identity!).
//    Grid: n, Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_lora_o_inj(
    const float* bnk_out, const float* lora_o_a, const float* lora_o_b,
    const float* inj, const int* meta, float* h_streams) {
    PDL();
    if (meta[1] == 0 && meta[2] == 0) return;
    __shared__ float r_sh[MES_RANK];
    __shared__ float wsum[8];
    int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const float* x = bnk_out + (size_t)b * 4096;

    for (int r = 0; r < MES_RANK; ++r) {
        const float* a_row = lora_o_a + (size_t)r * 4096;
        float acc = 0.f;
        #pragma unroll
        for (int j = tid; j < 4096; j += 256) {
            acc += x[j] * __ldg(&a_row[j]);
        }
        acc = warp_sum(acc);
        if (l == 0) wsum[w] = acc;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s += wsum[i];
            r_sh[r] = s;
        }
        __syncthreads();
    }
    __shared__ int s_any_nz;
    if (tid == 0) s_any_nz = 0;
    __syncthreads();
    if (tid < MES_RANK && r_sh[tid] != 0.0f) atomicExch(&s_any_nz, 1);
    __syncthreads();
    if (!s_any_nz) return;

    if (inj) {
        float inj0 = inj[b * HC + 0], inj1 = inj[b * HC + 1];
        float inj2 = inj[b * HC + 2], inj3 = inj[b * HC + 3];
        float* hb = h_streams + (size_t)b * HCD;
        for (int d = tid; d < D; d += 256) {
            const float* b_row = lora_o_b + (size_t)d * MES_RANK;
            float dy = 0.f;
            #pragma unroll
            for (int r = 0; r < MES_RANK; ++r) {
                dy += __ldg(&b_row[r]) * r_sh[r];
            }
            hb[0 * D + d] += inj0 * dy;
            hb[1 * D + d] += inj1 * dy;
            hb[2 * D + d] += inj2 * dy;
            hb[3 * D + d] += inj3 * dy;
        }
    } else {
        float* yd = h_streams + (size_t)b * D;
        for (int d = tid; d < D; d += 256) {
            const float* b_row = lora_o_b + (size_t)d * MES_RANK;
            float dy = 0.f;
            #pragma unroll
            for (int r = 0; r < MES_RANK; ++r) {
                dy += __ldg(&b_row[r]) * r_sh[r];
            }
            yd[d] += dy;
        }
    }
}

// 6) mes_commit_impl: Commits `keep` accepted tokens into circular loc_ring, tracks bank utility,
//    computes QAKS-shifted + LoRA'd eviction-ready K/V, and drains 256-token chunks into the 1024-slot
//    MES-KV bank whenever `(pos0 + keep) - bank_end >= MES_W_LOC + MES_CHUNK` (2304).
//    1 threadblock of 256 threads (8 warps) owns 1 `(layer, kh)` pair exclusively -> zero race, CUDA-Graph safe!
__device__ __forceinline__ void mes_commit_impl(const MesLayerDesc* d, int kh, int pos0, int keep) {
    if (keep <= 0) return;
    int tid = threadIdx.x, w = tid >> 5, l = tid & 31;

    bf16* kc = (bf16*)d->kc;
    bf16* vc = (bf16*)d->vc;
    const float* qs_save = (const float*)d->qs_save;
    const float* gate_stage = (const float*)d->gate_stage;
    bf16* k_ev_ring = (bf16*)d->k_ev_ring;
    bf16* v_ev_ring = (bf16*)d->v_ev_ring;
    float* beta_ring = (float*)d->beta_ring;
    int bank_cap = (d->bank_cap > 0) ? (int)d->bank_cap : MES_BANK_CAP;
    float tau = (d->tau > 0.0f) ? d->tau : MES_TAU;
    float* bk_f32 = (float*)d->bk_f32 + (size_t)kh * bank_cap * HD;
    float* bv_f32 = (float*)d->bv_f32 + (size_t)kh * bank_cap * HD;
    float* bmass = (float*)d->bmass + (size_t)kh * bank_cap;
    float* log_bmass = (float*)d->log_bmass + (size_t)kh * bank_cap;
    float* butil = (float*)d->butil + (size_t)kh * bank_cap;
    float* udelta = (float*)d->udelta + (size_t)kh * bank_cap;
    int* bpos = (int*)d->bpos + (size_t)kh * bank_cap;
    float* my_bn = (float*)d->bnorm + (size_t)kh * bank_cap;
    float* prev_q = (float*)d->prev_q_grp + (size_t)kh * HD;
    int* meta = (int*)d->meta;

    const float* lka = d->lora_k_a ? ((const float*)d->lora_k_a + (size_t)kh * MES_RANK * HD) : nullptr;
    const float* lkb = d->lora_k_b ? ((const float*)d->lora_k_b + (size_t)kh * HD * MES_RANK) : nullptr;
    const float* lva = d->lora_v_a ? ((const float*)d->lora_v_a + (size_t)kh * MES_RANK * HD) : nullptr;
    const float* lvb = d->lora_v_b ? ((const float*)d->lora_v_b + (size_t)kh * HD * MES_RANK) : nullptr;

    __shared__ __align__(16) float s_kt[HD];
    __shared__ __align__(16) float s_vt[HD];
    __shared__ __align__(16) float s_qg[HD];
    __shared__ __align__(16) float s_rk[MES_RANK];
    __shared__ __align__(16) float s_rv[MES_RANK];
    __shared__ float s_w_sim[8];
    __shared__ int   s_w_m[8];
    __shared__ float s_w_min_u[8];
    __shared__ int   s_w_min_m[8];
    __shared__ int   s_w_min_p[8];
    __shared__ float s_inv_nk;
    __shared__ float s_v_rms;
    __shared__ float s_sal;
    __shared__ float s_prev_sal;
    __shared__ int   s_burst_rem;
    __shared__ int   s_chosen_m;
    __shared__ int   s_is_new;
    __shared__ int   s_act;

    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int act      = (kh == 0) ? meta[1] : meta[2];
    int has_prev = (kh == 0) ? meta[4] : meta[5];

    // Step A: Stage -> Ring copy + QAKS key-shift + K/V bank LoRA + udelta utility tracking
    for (int b = 0; b < keep; ++b) {
        int abs_p = pos0 + b;
        int r_slot = abs_p % MES_RING_CAP;
        size_t stg_off = ((size_t)(MES_STAGE_OFF + b) * NKV + kh) * HD + tid;
        size_t rng_off = ((size_t)r_slot * NKV + kh) * HD + tid;
        bf16 kb_raw = kc[stg_off];
        bf16 vb_raw = vc[stg_off];
        kc[rng_off] = kb_raw;
        vc[rng_off] = vb_raw;

        float kf = bf(kb_raw);
        float vf = bf(vb_raw);

        // Group-mean Q across 8 Q heads sharing KV head kh
        float qm = 0.f;
        if (qs_save) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                qm += qs_save[((size_t)b * NH + (kh * 8 + g)) * HD + tid];
            }
            qm *= 0.125f;
        }
        s_qg[tid] = qm;

        // QAKS 1-step Query-Aligned Key-Shift
        float ks_logit = gate_stage ? gate_stage[(size_t)b * 20 + 2 + kh] : -4.0f;
        float k_sh = kf;
        if (has_prev) {
            float theta = 1.5707963268f * sigm_exact(ks_logit);
            float sn, cs;
            sincosf(theta, &sn, &cs);
            k_sh = cs * kf + sn * prev_q[tid];
        }
        s_kt[tid] = k_sh;
        s_vt[tid] = vf;
        __syncthreads();

        // Update udelta on active bank slots every 32nd token during prefill (and every token during decode/verify)
        // for fast O(1) runtime while still reinforcing cross-chunk referenced landmarks!
        if (act > 0 && qs_save && (keep <= 16 || ((b & 31) == 0) || (b == keep - 1))) {
            float u_scale = (keep > 16) ? 32.0f : 1.0f;
            float4 qa = *(const float4*)(s_qg + l * 8);
            float4 qb = *(const float4*)(s_qg + l * 8 + 4);
            float mw = -1e30f;
            for (int m = w; m < act; m += 8) {
                const float* bkm = bk_f32 + (size_t)m * HD + l * 8;
                float4 ka = *(const float4*)(bkm), kb = *(const float4*)(bkm + 4);
                float sc = warp_sum(ka.x * qa.x + ka.y * qa.y + ka.z * qa.z + ka.w * qa.w
                                  + kb.x * qb.x + kb.y * qb.y + kb.z * qb.z + kb.w * qb.w) * 0.0625f + fminf(log_bmass[m], 0.0f);
                if (sc > mw) mw = sc;
            }
            if (l == 0) s_w_sim[w] = mw;
            __syncthreads();
            float gmax = s_w_sim[0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_w_sim[i]);
            float lsum = 0.f;
            for (int m = w; m < act; m += 8) {
                const float* bkm = bk_f32 + (size_t)m * HD + l * 8;
                float4 ka = *(const float4*)(bkm), kb = *(const float4*)(bkm + 4);
                float sc = warp_sum(ka.x * qa.x + ka.y * qa.y + ka.z * qa.z + ka.w * qa.w
                                  + kb.x * qb.x + kb.y * qb.y + kb.z * qb.z + kb.w * qb.w) * 0.0625f + fminf(log_bmass[m], 0.0f);
                if (l == 0) lsum += __expf(sc - gmax);
            }
            if (l == 0) s_w_sim[w] = lsum;
            __syncthreads();
            float gsum = 1e-12f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) gsum += s_w_sim[i];
            float inv_gsum = 1.0f / gsum;
            for (int m = w; m < act; m += 8) {
                const float* bkm = bk_f32 + (size_t)m * HD + l * 8;
                float4 ka = *(const float4*)(bkm), kb = *(const float4*)(bkm + 4);
                float sc = warp_sum(ka.x * qa.x + ka.y * qa.y + ka.z * qa.z + ka.w * qa.w
                                  + kb.x * qb.x + kb.y * qb.y + kb.z * qb.z + kb.w * qb.w) * 0.0625f + fminf(log_bmass[m], 0.0f);
                float p = __expf(sc - gmax) * inv_gsum;
                if (l == 0 && p > 1e-4f) udelta[m] += p * u_scale;
            }
            __syncthreads();
        }

        // Apply K/V bank LoRA adapters onto s_kt, s_vt -> k_ev_ring, v_ev_ring
        float k_ad = s_kt[tid], v_ad = s_vt[tid];
        if (lka && lkb && lva && lvb) {
            #pragma unroll
            for (int rc = 0; rc < 4; ++rc) {
                int r_idx = w * 4 + rc;
                const float* ak_row = lka + (size_t)r_idx * HD;
                const float* av_row = lva + (size_t)r_idx * HD;
                float dk = 0.f, dv = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int dd = l * 8 + k;
                    dk += s_kt[dd] * __ldg(&ak_row[dd]);
                    dv += s_vt[dd] * __ldg(&av_row[dd]);
                }
                dk = warp_sum(dk);
                dv = warp_sum(dv);
                if (l == 0) { s_rk[r_idx] = dk; s_rv[r_idx] = dv; }
            }
            __syncthreads();
            const float* bk_row = lkb + (size_t)tid * MES_RANK;
            const float* bv_row = lvb + (size_t)tid * MES_RANK;
            float add_k = 0.f, add_v = 0.f;
            #pragma unroll
            for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
                add_k += __ldg(&bk_row[r_idx]) * s_rk[r_idx];
                add_v += __ldg(&bv_row[r_idx]) * s_rv[r_idx];
            }
            k_ad += add_k;
            v_ad += add_v;
        }
        k_ev_ring[rng_off] = f2bf(k_ad);
        v_ev_ring[rng_off] = f2bf(v_ad);
        if (tid == 0) {
            beta_ring[(size_t)r_slot * NKV + kh] = gate_stage ? gate_stage[(size_t)b * 20 + kh] : 0.0f;
        }
        __syncthreads();
        // Immediate local query-alignment boost: when current token's group-mean query s_qg strongly attends
        // to recent ring tokens (e.g., "Remember {code_str}" attending back to the 6 digits of {code_str}),
        // boost those predecessor tokens' beta_ring salience before they ever leave the 2048-token window!
        if (qs_save && abs_p > 0) {
            float4 qa = *(const float4*)(s_qg + l * 8);
            float4 qb = *(const float4*)(s_qg + l * 8 + 4);
            float qn2 = warp_sum(qa.x * qa.x + qa.y * qa.y + qa.z * qa.z + qa.w * qa.w
                               + qb.x * qb.x + qb.y * qb.y + qb.z * qb.z + qb.w * qb.w);
            float inv_qn = rsqrtf(qn2 + 1e-12f);
            for (int lag = 1 + w; lag <= 24 && lag <= abs_p; lag += 8) {
                int p_prev = abs_p - lag;
                int rs_prev = p_prev % MES_RING_CAP;
                const bf16* kp = k_ev_ring + ((size_t)rs_prev * NKV + kh) * HD + l * 8;
                uint4 ku = *((const uint4*)kp);
                float k0 = bf(ku.x & 0xffffu), k1 = bf(ku.x >> 16), k2 = bf(ku.y & 0xffffu), k3 = bf(ku.y >> 16);
                float k4 = bf(ku.z & 0xffffu), k5 = bf(ku.z >> 16), k6 = bf(ku.w & 0xffffu), k7 = bf(ku.w >> 16);
                float dot = warp_sum(k0 * qa.x + k1 * qa.y + k2 * qa.z + k3 * qa.w
                                   + k4 * qb.x + k5 * qb.y + k6 * qb.z + k7 * qb.w);
                float kn_p = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3 + k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7);
                if (l == 0) {
                    float align = dot * inv_qn * rsqrtf(kn_p + 1e-12f);
                    if (align > 0.08f) {
                        atomicAdd(&beta_ring[(size_t)rs_prev * NKV + kh], 2.5f * align);
                    }
                }
            }
        }
        prev_q[tid] = qm;
        has_prev = 1;
        __syncthreads();
    }

    // Step B: Drain full 256-token chunks exiting the 2048-token local window into the MES-KV bank.
    //         Time-invariant Landmark Salience (NO exponential age decay -> prevents FIFO amnesia!):
    //         - High-norm/high-novelty landmarks (passkeys, unique IDs, entities) retain permanent utility
    //           plus cumulative query hits (`udelta`), whereas low-salience haystack filler is dropped (`m < 0`)
    //           once the 4096-slot bank is full instead of corrupting sharp landmark slots!
    int new_pos = pos0 + keep;
    while ((new_pos - bank_end) >= (MES_W_LOC + MES_CHUNK)) {
        for (int m = w; m < act; m += 8) {
            if (l == 0) {
                butil[m] = fminf(butil[m] + 0.50f * udelta[m] * (1.0f / (float)MES_CHUNK), 8.0f);
                udelta[m] = 0.0f;
            }
            const float* bkm = bk_f32 + (size_t)m * HD;
            float n2 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float kv = bkm[l * 8 + k];
                n2 += kv * kv;
            }
            n2 = warp_sum(n2);
            if (l == 0) my_bn[m] = rsqrtf(n2 + 1e-12f);
        }
        __syncthreads();

        if (tid == 0) { s_prev_sal = 0.0f; s_burst_rem = 0; }
        __syncthreads();

        for (int i = 0; i < MES_CHUNK; ++i) {
            int ev_pos = bank_end + i;
            int r_slot = ev_pos % MES_RING_CAP;
            size_t rng_off = ((size_t)r_slot * NKV + kh) * HD + tid;
            float kt = bf(k_ev_ring[rng_off]);
            float vt = bf(v_ev_ring[rng_off]);
            s_kt[tid] = kt;
            s_vt[tid] = vt;
            __syncthreads();

            if (w == 0) {
                float kn2 = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = s_kt[l * 8 + k];
                    kn2 += v * v;
                }
                kn2 = warp_sum(kn2);
                if (l == 0) s_inv_nk = rsqrtf(kn2 + 1e-12f);
            } else if (w == 1) {
                float vn2 = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = s_vt[l * 8 + k];
                    vn2 += v * v;
                }
                vn2 = warp_sum(vn2);
                if (l == 0) s_v_rms = sqrtf(vn2 * (1.0f / (float)HD) + 1e-12f);
            }

            float w_best = -1e30f;
            int w_m = 0;
            float4 kta = *(const float4*)(s_kt + l * 8);
            float4 ktb = *(const float4*)(s_kt + l * 8 + 4);
            for (int m = w; m < act; m += 8) {
                const float* bkm = bk_f32 + (size_t)m * HD + l * 8;
                float4 bka = *(const float4*)(bkm), bkb = *(const float4*)(bkm + 4);
                float dot = warp_sum(kta.x * bka.x + kta.y * bka.y + kta.z * bka.z + kta.w * bka.w
                                   + ktb.x * bkb.x + ktb.y * bkb.y + ktb.z * bkb.z + ktb.w * bkb.w);
                if (l == 0) {
                    float sc = dot * my_bn[m];
                    if (sc > w_best) { w_best = sc; w_m = m; }
                }
            }
            if (l == 0) { s_w_sim[w] = w_best; s_w_m[w] = w_m; }

            // Parallel 256-thread min-utility reduction when bank is full
            if (act >= bank_cap) {
                float loc_u = 1e30f;
                int loc_m = 0;
                int loc_p = 0x7fffffff;
                for (int m = tid; m < bank_cap; m += 256) {
                    float u = butil[m];
                    int pm = bpos[m];
                    if (u < loc_u - 1e-6f || (fabsf(u - loc_u) <= 1e-6f && pm < loc_p)) {
                        loc_u = u;
                        loc_p = pm;
                        loc_m = m;
                    }
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    float ou = __shfl_xor_sync(0xffffffffu, loc_u, mask);
                    int om = __shfl_xor_sync(0xffffffffu, loc_m, mask);
                    int op = __shfl_xor_sync(0xffffffffu, loc_p, mask);
                    if (ou < loc_u - 1e-6f || (fabsf(ou - loc_u) <= 1e-6f && op < loc_p)) {
                        loc_u = ou;
                        loc_p = op;
                        loc_m = om;
                    }
                }
                if (l == 0) {
                    s_w_min_u[w] = loc_u;
                    s_w_min_m[w] = loc_m;
                    s_w_min_p[w] = loc_p;
                }
            }
            __syncthreads();

            float b_log = fminf(fmaxf(beta_ring[(size_t)r_slot * NKV + kh], -4.0f), 6.0f);
            float mass_t = expf(fminf(b_log, 4.0f));

            if (tid == 0) {
                float best_raw = -1e30f;
                int m_best = 0;
                for (int ww = 0; ww < 8; ++ww) {
                    if (s_w_sim[ww] > best_raw || (s_w_sim[ww] == best_raw && s_w_m[ww] < m_best)) {
                        best_raw = s_w_sim[ww];
                        m_best = s_w_m[ww];
                    }
                }
                float sim_best = (act > 0) ? (best_raw * s_inv_nk) : -2.0f;
                // Novelty penalizes repeated haystack n-grams while contiguous 12-token phrase-burst protection
                // ensures ALL 6+ single-digit BPE tokens of a passkey/identifier stay contiguous once an anchor fires!
                float raw_nov = (act > 0) ? fmaxf(0.10f, 1.05f - fmaxf(0.0f, sim_best)) : 1.05f;
                float q_boost = 1.0f + 1.2f * fmaxf(0.0f, b_log);
                float own_sal = s_v_rms * raw_nov * q_boost;
                float sal = own_sal;
                if (b_log > 0.35f) {
                    if (own_sal > s_prev_sal || s_burst_rem == 0) s_prev_sal = own_sal;
                    s_burst_rem = 12;
                }
                if (s_burst_rem > 0) {
                    sal = fmaxf(sal, 0.97f * s_prev_sal);
                    s_prev_sal *= 0.985f;
                    s_burst_rem--;
                }
                s_sal = sal;
                if (act > 0 && sim_best >= tau) {
                    s_chosen_m = m_best;
                    s_is_new = 0;
                } else if (act < bank_cap) {
                    s_chosen_m = act;
                    s_is_new = 1;
                    act++;
                } else {
                    int ev = s_w_min_m[0];
                    float min_u = s_w_min_u[0];
                    int min_p = s_w_min_p[0];
                    for (int ww = 1; ww < 8; ++ww) {
                        float u = s_w_min_u[ww];
                        int pm = s_w_min_p[ww];
                        if (u < min_u - 1e-6f || (fabsf(u - min_u) <= 1e-6f && pm < min_p)) {
                            min_u = u;
                            min_p = pm;
                            ev = s_w_min_m[ww];
                        }
                    }
                    if (sal > min_u) {
                        s_chosen_m = ev;
                        s_is_new = 1;
                    } else {
                        s_chosen_m = -1;
                        s_is_new = 0;
                    }
                }
                s_act = act;
            }
            __syncthreads();
            act = s_act;

            int m = s_chosen_m;
            if (m < 0) {
                if (tid == 0 && d->tok_slot && d->tok_epoch) {
                    ((int*)d->tok_slot)[(size_t)ev_pos * NKV + kh] = -1;
                    ((int*)d->tok_epoch)[(size_t)ev_pos * NKV + kh] = 0;
                }
                __syncthreads();
                continue;
            }
            int is_new = s_is_new;
            size_t slot_f32 = (size_t)m * HD + tid;
            size_t slot_bf16 = ((size_t)(MES_BANK_OFF + m) * NKV + kh) * HD + tid;
            float new_k, new_v;
            if (is_new) {
                new_k = kt;
                new_v = vt;
            } else {
                float m_old = bmass[m];
                float w_new = mass_t / fmaxf(m_old + mass_t, 1e-12f);
                new_k = (1.0f - w_new) * bk_f32[slot_f32] + w_new * kt;
                new_v = (1.0f - w_new) * bv_f32[slot_f32] + w_new * vt;
            }
            bk_f32[slot_f32] = new_k;
            bv_f32[slot_f32] = new_v;
            kc[slot_bf16] = f2bf(new_k);
            vc[slot_bf16] = f2bf(new_v);
            if (tid == 0) {
                bpos[m] = ev_pos;
                int ep = 0;
                if (d->slot_epoch) {
                    int* se = (int*)d->slot_epoch + (size_t)kh * bank_cap;
                    if (is_new) se[m] += 1;
                    ep = se[m];
                }
                if (d->tok_slot && d->tok_epoch) {
                    ((int*)d->tok_slot)[(size_t)ev_pos * NKV + kh] = m;
                    ((int*)d->tok_epoch)[(size_t)ev_pos * NKV + kh] = ep;
                }
                if (is_new) {
                    bmass[m] = mass_t;
                    log_bmass[m] = fminf(b_log, 0.0f);
                    butil[m] = s_sal;
                } else {
                    float m_tot = bmass[m] + mass_t;
                    bmass[m] = m_tot;
                    log_bmass[m] = fminf(__logf(fmaxf(m_tot, 1e-12f)), 0.0f);
                    if (s_sal > butil[m]) butil[m] = s_sal;
                }
            }
            __syncthreads();
            if (w == 0) {
                const float* bkm = bk_f32 + (size_t)m * HD;
                float nn2 = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = bkm[l * 8 + k];
                    nn2 += v * v;
                }
                nn2 = warp_sum(nn2);
                if (l == 0) my_bn[m] = rsqrtf(nn2 + 1e-12f);
            }
            __syncthreads();
        }
        bank_end += MES_CHUNK;
    }

    if (tid == 0) {
        if (kh == 0) {
            meta[0] = bank_end;
            meta[1] = act;
            meta[4] = has_prev;
            meta[6] = bank_cap;
        } else {
            meta[3] = bank_end;
            meta[2] = act;
            meta[5] = has_prev;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) mes_commit_one(
    const MesLayerDesc* descs, int attn_idx, const int* pp, int pos_off, int keep) {
    PDL_WAIT();
    PDL_LAUNCH();
    mes_commit_impl(descs + attn_idx, blockIdx.x, *pp + pos_off, keep);
}

extern "C" __global__ void __launch_bounds__(256) mes_commit_batch(
    const MesLayerDesc* descs, const int* pp, const int* keep_ptr) {
    PDL_WAIT();
    PDL_LAUNCH();
    mes_commit_impl(descs + blockIdx.y, blockIdx.x, *pp, *keep_ptr);
}

// ============================================================================
// 36-SM BF16 Tensor-Core MES-KV Prefill Attention & Elastic Bank Commit Pipeline
// ============================================================================

// GQA-shared (2 Q-heads x 16 tokens = 32 query rows per block) FlashAttention-2 BF16 Tensor-Core
// Disjoint-Partition Single-Softmax Union-LSE kernel for MES-KV prefill.
// Cuts bank DRAM reads by 32x vs per-head scalar FP32 while matching attn_prefill_tc mma_bf16 precision.
// Grid: (ceil(T / 16), 8), Block: 128 (4 warps), Static SMEM: 44.16 KB (2 blocks/SM across 36 SMs).
extern "C" __global__ void __launch_bounds__(128, 2) mes_attn_prefill_tc(
    const float* qs, const bf16* kc, const bf16* vc,
    const float* qg, int qg_stride,
    const float* gate_stage, const float* log_bmass,
    const float* lora_q_a, const float* lora_q_b,
    const int* meta, const int* pp, int pos_off, int T,
    float* out, float* bnk_out) {
    PDL();
    __shared__ __align__(16) bf16 s_Q[2][16][HD];
    __shared__ __align__(16) union {
        bf16 kv[32][HD];
        float o[16][HD];
    } s_u;
    __shared__ __align__(16) float s_s[2][16][2][32];
    __shared__ __align__(16) bf16 s_p[2][16][40];
    __shared__ float s_m[2][16], s_l[2][16], s_alpha[2][16], s_lse_loc[2][16];
    __shared__ float s_lbm[32];

    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int wh = wp >> 1, wk = wp & 1;
    int q_start = blockIdx.x * 16, q_len = min(16, T - q_start);
    if (q_len <= 0) return;
    int h0 = blockIdx.y * 2, kh = blockIdx.y >> 2;
    int pos0 = *pp + pos_off;
    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int act = (kh == 0) ? meta[1] : meta[2];
    int n_ring = pos0 - bank_end;
    if (n_ring < 0) n_ring = 0;
    int d0 = wk * 128;

    for (int i = tid; i < 2 * 16 * (HD / 4); i += 128) {
        int c4 = (i & 63) * 4, rem = i >> 6, r = rem & 15, hh = rem >> 4;
        int sc4 = swiz_hd(r, c4);
        if (r < q_len) {
            float4 qv = *(const float4*)(qs + ((size_t)(q_start + r) * NH + h0 + hh) * HD + c4);
            *(uint2*)(&s_Q[hh][r][sc4]) = make_uint2(pack2_bf(qv.x, qv.y), pack2_bf(qv.z, qv.w));
        } else {
            *(uint2*)(&s_Q[hh][r][sc4]) = make_uint2(0u, 0u);
        }
    }
    if (tid < 32) {
        s_m[tid >> 4][tid & 15] = -INFINITY_F;
        s_l[tid >> 4][tid & 15] = 0.f;
    }
    __syncthreads();

    // Pass A: Exact local ring + causal staging [0 .. loc_end)
    float o_acc[16][4] = {};
    int loc_end = n_ring + q_start + q_len;
    for (int kv0 = 0; kv0 < loc_end; kv0 += 32) {
        for (int i = tid; i < 32 * (HD / 8); i += 128) {
            int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
            int idx = kv0 + r;
            if (idx < loc_end) {
                int s_row = (idx < n_ring) ? ((bank_end + idx) % MES_RING_CAP) : (MES_STAGE_OFF + (idx - n_ring));
                *(uint4*)(&s_u.kv[r][sc8]) = *((const uint4*)(kc + ((size_t)s_row * NKV + kh) * HD + c8));
            } else {
                *(uint4*)(&s_u.kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sp[4][4] = {};
        for (int dk = 0; dk < 128; dk += 16) {
            int k = d0 + dk, k0 = k + 2 * q, k1 = k + 8 + 2 * q;
            int sg0 = swiz_hd(g, k0), sg1 = swiz_hd(g, k1);
            unsigned A[4] = {
                *(const unsigned*)(&s_Q[wh][g][sg0]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg0]),
                *(const unsigned*)(&s_Q[wh][g][sg1]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg1]),
            };
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int krow = ni * 8 + g;
                unsigned b0 = *(const unsigned*)(&s_u.kv[krow][sg0]);
                unsigned b1 = *(const unsigned*)(&s_u.kv[krow][sg1]);
                mma_bf16(sp[ni], A, b0, b1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int c0 = swiz_s32(g, ni * 8 + 2 * q + 0);
            int c1 = swiz_s32(g, ni * 8 + 2 * q + 1);
            s_s[wh][g][wk][c0]     = sp[ni][0];
            s_s[wh][g][wk][c1]     = sp[ni][1];
            s_s[wh][g + 8][wk][c0] = sp[ni][2];
            s_s[wh][g + 8][wk][c1] = sp[ni][3];
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < 8; ri++) {
            int r = wk * 8 + ri;
            int idx = kv0 + lane, max_idx = n_ring + q_start + r;
            int sl = swiz_s32(r, lane);
            float s = (r < q_len && idx <= max_idx) ? (s_s[wh][r][0][sl] + s_s[wh][r][1][sl]) * 0.0625f : -INFINITY_F;
            float m_tile = warp_max(s);
            float m_old = s_m[wh][r];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = m_old > -1e29f ? __expf(m_old - m_new) : 0.f;
            float p = s > -1e29f ? __expf(s - m_new) : 0.f;
            float l_tile = warp_sum(p);
            s_p[wh][r][lane] = f2bf(p);
            if (lane == 0) {
                s_m[wh][r] = m_new;
                s_l[wh][r] = fmaf(s_l[wh][r], alpha, l_tile);
                s_alpha[wh][r] = alpha;
            }
        }

        for (int i = tid; i < 32 * (HD / 8); i += 128) {
            int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
            int idx = kv0 + r;
            if (idx < loc_end) {
                int s_row = (idx < n_ring) ? ((bank_end + idx) % MES_RING_CAP) : (MES_STAGE_OFF + (idx - n_ring));
                *(uint4*)(&s_u.kv[r][sc8]) = *((const uint4*)(vc + ((size_t)s_row * NKV + kh) * HD + c8));
            } else {
                *(uint4*)(&s_u.kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float a0 = s_alpha[wh][g], a1 = s_alpha[wh][g + 8];
        #pragma unroll
        for (int ni = 0; ni < 16; ni++) {
            o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
        }
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned A[4] = {
                *(const unsigned*)(&s_p[wh][g][k + 2 * q]),
                *(const unsigned*)(&s_p[wh][g + 8][k + 2 * q]),
                *(const unsigned*)(&s_p[wh][g][k + 8 + 2 * q]),
                *(const unsigned*)(&s_p[wh][g + 8][k + 8 + 2 * q]),
            };
            int r0 = k + 2 * q, r1 = r0 + 1, r2 = k + 8 + 2 * q, r3 = r2 + 1;
            #pragma unroll
            for (int ni = 0; ni < 16; ni++) {
                int col = d0 + ni * 8 + g;
                unsigned b0 = (unsigned)s_u.kv[r0][swiz_hd(r0, col)] | ((unsigned)s_u.kv[r1][swiz_hd(r1, col)] << 16);
                unsigned b1 = (unsigned)s_u.kv[r2][swiz_hd(r2, col)] | ((unsigned)s_u.kv[r3][swiz_hd(r3, col)] << 16);
                mma_bf16(o_acc[ni], A, b0, b1);
            }
        }
        __syncthreads();
    }

    if (act <= 0) {
        float inv_l0 = (g < q_len && s_l[wh][g] > 0.f) ? (1.f / s_l[wh][g]) : 0.f;
        float inv_l1 = ((g + 8) < q_len && s_l[wh][g + 8] > 0.f) ? (1.f / s_l[wh][g + 8]) : 0.f;
        for (int hh = 0; hh < 2; hh++) {
            int h = h0 + hh;
            if (wh == hh) {
                #pragma unroll
                for (int ni = 0; ni < 16; ni++) {
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        int col = d0 + ni * 8 + 2 * q + j;
                        if (g < q_len) {
                            float gv = sigm(qg[(size_t)(q_start + g) * qg_stride + h * 2 * HD + HD + col]);
                            s_u.o[g][col] = o_acc[ni][j] * inv_l0 * gv;
                            if (bnk_out) bnk_out[((size_t)(q_start + g) * NH + h) * HD + col] = 0.0f;
                        }
                        if (g + 8 < q_len) {
                            float gv = sigm(qg[(size_t)(q_start + g + 8) * qg_stride + h * 2 * HD + HD + col]);
                            s_u.o[g + 8][col] = o_acc[ni][2 + j] * inv_l1 * gv;
                            if (bnk_out) bnk_out[((size_t)(q_start + g + 8) * NH + h) * HD + col] = 0.0f;
                        }
                    }
                }
            }
            __syncthreads();
            for (int i = wp; i < q_len * 2; i += 4) {
                int r = i >> 1, half = i & 1;
                float4 fv = *(const float4*)(&s_u.o[r][half * 128 + lane * 4]);
                *(float4*)(out + ((size_t)(q_start + r) * NH + h) * HD + half * 128 + lane * 4) = fwht128_warp(fv);
            }
            if (hh == 0) __syncthreads();
        }
        return;
    }

    // Save local LSE in SMEM and stage normalized o_loc in L2-resident `out` so registers & SMEM stay compact
    if (tid < 32) {
        int hh = tid >> 4, r = tid & 15;
        float lv = s_l[hh][r];
        s_lse_loc[hh][r] = (r < q_len && lv > 0.f) ? (s_m[hh][r] + __logf(lv)) : -1e30f;
    }
    {
        float inv_l0 = (g < q_len && s_l[wh][g] > 0.f) ? (1.f / s_l[wh][g]) : 0.f;
        float inv_l1 = ((g + 8) < q_len && s_l[wh][g + 8] > 0.f) ? (1.f / s_l[wh][g + 8]) : 0.f;
        int h_my = h0 + wh;
        #pragma unroll
        for (int ni = 0; ni < 16; ni++) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int col = d0 + ni * 8 + 2 * q + j;
                if (g < q_len) {
                    out[((size_t)(q_start + g) * NH + h_my) * HD + col] = o_acc[ni][j] * inv_l0;
                }
                if (g + 8 < q_len) {
                    out[((size_t)(q_start + g + 8) * NH + h_my) * HD + col] = o_acc[ni][2 + j] * inv_l1;
                }
            }
            o_acc[ni][0] = 0.f; o_acc[ni][1] = 0.f; o_acc[ni][2] = 0.f; o_acc[ni][3] = 0.f;
        }
    }
    __syncthreads();

    // Prepare bank-adapted queries qb = q + B_q @ (A_q @ q) into swizzled s_Q[2][16][HD]
    if (lora_q_a && lora_q_b) {
        for (int hh = 0; hh < 2; ++hh) {
            int h = h0 + hh;
            for (int i = tid; i < 16 * (HD / 4); i += 128) {
                int c4 = (i & 63) * 4, r = i >> 6;
                if (r < q_len) {
                    *(float4*)(&s_u.o[r][c4]) = *(const float4*)(qs + ((size_t)(q_start + r) * NH + h) * HD + c4);
                } else {
                    *(float4*)(&s_u.o[r][c4]) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            __syncthreads();

            const float* aq_h = lora_q_a + (size_t)h * MES_RANK * HD;
            for (int rc = 0; rc < 8; ++rc) {
                int r_idx = wp * 8 + rc;
                const float* a_row = aq_h + (size_t)r_idx * HD;
                float4 a0 = *(const float4*)(a_row + lane * 8);
                float4 a1 = *(const float4*)(a_row + lane * 8 + 4);
                for (int r = 0; r < q_len; ++r) {
                    float4 x0 = *(const float4*)(&s_u.o[r][lane * 8]);
                    float4 x1 = *(const float4*)(&s_u.o[r][lane * 8 + 4]);
                    float dot = warp_sum(x0.x * a0.x + x0.y * a0.y + x0.z * a0.z + x0.w * a0.w
                                       + x1.x * a1.x + x1.y * a1.y + x1.z * a1.z + x1.w * a1.w);
                    if (lane == 0) s_s[0][r][0][r_idx] = dot;
                }
            }
            __syncthreads();

            const float* bq_h = lora_q_b + (size_t)h * HD * MES_RANK;
            for (int i = tid; i < 16 * (HD / 4); i += 128) {
                int c4 = (i & 63) * 4, r = i >> 6, sc4 = swiz_hd(r, c4);
                if (r < q_len) {
                    float4 qv = *(const float4*)(&s_u.o[r][c4]);
                    #pragma unroll
                    for (int rk = 0; rk < MES_RANK; ++rk) {
                        float rv = s_s[0][r][0][rk];
                        qv.x += bq_h[(c4 + 0) * MES_RANK + rk] * rv;
                        qv.y += bq_h[(c4 + 1) * MES_RANK + rk] * rv;
                        qv.z += bq_h[(c4 + 2) * MES_RANK + rk] * rv;
                        qv.w += bq_h[(c4 + 3) * MES_RANK + rk] * rv;
                    }
                    *(uint2*)(&s_Q[hh][r][sc4]) = make_uint2(pack2_bf(qv.x, qv.y), pack2_bf(qv.z, qv.w));
                } else {
                    *(uint2*)(&s_Q[hh][r][sc4]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();
        }
    }
    if (tid < 32) {
        s_m[tid >> 4][tid & 15] = -INFINITY_F;
        s_l[tid >> 4][tid & 15] = 0.f;
    }
    __syncthreads();

    // Pass B: Read-only MES-KV Bank [0 .. act) via BF16 Tensor Core
    int bcap = (meta[6] > 0) ? meta[6] : MES_BANK_CAP;
    const float* my_lbm = log_bmass + (size_t)kh * bcap;
    for (int kv0 = 0; kv0 < act; kv0 += 32) {
        if (tid < 32) {
            int idx = kv0 + tid;
            s_lbm[tid] = (idx < act) ? fminf(my_lbm[idx], 0.0f) : 0.0f;
        }
        for (int i = tid; i < 32 * (HD / 8); i += 128) {
            int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
            int idx = kv0 + r;
            if (idx < act) {
                *(uint4*)(&s_u.kv[r][sc8]) = *((const uint4*)(kc + ((size_t)(MES_BANK_OFF + idx) * NKV + kh) * HD + c8));
            } else {
                *(uint4*)(&s_u.kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sp[4][4] = {};
        for (int dk = 0; dk < 128; dk += 16) {
            int k = d0 + dk, k0 = k + 2 * q, k1 = k + 8 + 2 * q;
            int sg0 = swiz_hd(g, k0), sg1 = swiz_hd(g, k1);
            unsigned A[4] = {
                *(const unsigned*)(&s_Q[wh][g][sg0]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg0]),
                *(const unsigned*)(&s_Q[wh][g][sg1]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg1]),
            };
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int krow = ni * 8 + g;
                unsigned b0 = *(const unsigned*)(&s_u.kv[krow][sg0]);
                unsigned b1 = *(const unsigned*)(&s_u.kv[krow][sg1]);
                mma_bf16(sp[ni], A, b0, b1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int c0 = swiz_s32(g, ni * 8 + 2 * q + 0);
            int c1 = swiz_s32(g, ni * 8 + 2 * q + 1);
            s_s[wh][g][wk][c0]     = sp[ni][0];
            s_s[wh][g][wk][c1]     = sp[ni][1];
            s_s[wh][g + 8][wk][c0] = sp[ni][2];
            s_s[wh][g + 8][wk][c1] = sp[ni][3];
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < 8; ri++) {
            int r = wk * 8 + ri;
            int idx = kv0 + lane;
            int sl = swiz_s32(r, lane);
            float s = (r < q_len && idx < act) ? ((s_s[wh][r][0][sl] + s_s[wh][r][1][sl]) * 0.0625f + s_lbm[lane]) : -INFINITY_F;
            float m_tile = warp_max(s);
            float m_old = s_m[wh][r];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = m_old > -1e29f ? __expf(m_old - m_new) : 0.f;
            float p = s > -1e29f ? __expf(s - m_new) : 0.f;
            float l_tile = warp_sum(p);
            s_p[wh][r][lane] = f2bf(p);
            if (lane == 0) {
                s_m[wh][r] = m_new;
                s_l[wh][r] = fmaf(s_l[wh][r], alpha, l_tile);
                s_alpha[wh][r] = alpha;
            }
        }

        for (int i = tid; i < 32 * (HD / 8); i += 128) {
            int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
            int idx = kv0 + r;
            if (idx < act) {
                *(uint4*)(&s_u.kv[r][sc8]) = *((const uint4*)(vc + ((size_t)(MES_BANK_OFF + idx) * NKV + kh) * HD + c8));
            } else {
                *(uint4*)(&s_u.kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float a0 = s_alpha[wh][g], a1 = s_alpha[wh][g + 8];
        #pragma unroll
        for (int ni = 0; ni < 16; ni++) {
            o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
        }
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned A[4] = {
                *(const unsigned*)(&s_p[wh][g][k + 2 * q]),
                *(const unsigned*)(&s_p[wh][g + 8][k + 2 * q]),
                *(const unsigned*)(&s_p[wh][g][k + 8 + 2 * q]),
                *(const unsigned*)(&s_p[wh][g + 8][k + 8 + 2 * q]),
            };
            int r0 = k + 2 * q, r1 = r0 + 1, r2 = k + 8 + 2 * q, r3 = r2 + 1;
            #pragma unroll
            for (int ni = 0; ni < 16; ni++) {
                int col = d0 + ni * 8 + g;
                unsigned b0 = (unsigned)s_u.kv[r0][swiz_hd(r0, col)] | ((unsigned)s_u.kv[r1][swiz_hd(r1, col)] << 16);
                unsigned b1 = (unsigned)s_u.kv[r2][swiz_hd(r2, col)] | ((unsigned)s_u.kv[r3][swiz_hd(r3, col)] << 16);
                mma_bf16(o_acc[ni], A, b0, b1);
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        int hh = tid >> 4, r = tid & 15;
        float wb = 0.f;
        if (r < q_len) {
            float lb = s_l[hh][r], mb = s_m[hh][r];
            if (lb > 0.f && mb > -1e25f) {
                float lse_bnk = mb + __logf(lb);
                float gglb = gate_stage ? gate_stage[(size_t)(q_start + r) * 20 + 4 + (h0 + hh)] : 0.0f;
                wb = sigm_exact(lse_bnk - s_lse_loc[hh][r] + gglb);
            }
        }
        s_alpha[hh][r] = wb;
    }
    __syncthreads();

    for (int hh = 0; hh < 2; hh++) {
        int h = h0 + hh;
        if (wh == hh) {
            float inv_lb0 = (g < q_len && s_l[wh][g] > 0.f && s_m[wh][g] > -1e25f) ? (1.f / s_l[wh][g]) : 0.f;
            float inv_lb1 = ((g + 8) < q_len && s_l[wh][g + 8] > 0.f && s_m[wh][g + 8] > -1e25f) ? (1.f / s_l[wh][g + 8]) : 0.f;
            float wb0 = s_alpha[wh][g], wb1 = s_alpha[wh][g + 8];
            #pragma unroll
            for (int ni = 0; ni < 16; ni++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    int col = d0 + ni * 8 + 2 * q + j;
                    if (g < q_len) {
                        size_t goff = ((size_t)(q_start + g) * NH + h) * HD + col;
                        float o_loc = out[goff];
                        float o_bnk = o_acc[ni][j] * inv_lb0;
                        float gv = sigm(qg[(size_t)(q_start + g) * qg_stride + h * 2 * HD + HD + col]);
                        float y_bnk_g = (wb0 * o_bnk) * gv;
                        if (bnk_out) bnk_out[goff] = y_bnk_g;
                        s_u.o[g][col] = ((1.0f - wb0) * o_loc) * gv + y_bnk_g;
                    }
                    if (g + 8 < q_len) {
                        size_t goff = ((size_t)(q_start + g + 8) * NH + h) * HD + col;
                        float o_loc = out[goff];
                        float o_bnk = o_acc[ni][2 + j] * inv_lb1;
                        float gv = sigm(qg[(size_t)(q_start + g + 8) * qg_stride + h * 2 * HD + HD + col]);
                        float y_bnk_g = (wb1 * o_bnk) * gv;
                        if (bnk_out) bnk_out[goff] = y_bnk_g;
                        s_u.o[g + 8][col] = ((1.0f - wb1) * o_loc) * gv + y_bnk_g;
                    }
                }
            }
        }
        __syncthreads();
        for (int i = wp; i < q_len * 2; i += 4) {
            int r = i >> 1, half = i & 1;
            float4 fv = *(const float4*)(&s_u.o[r][half * 128 + lane * 4]);
            *(float4*)(out + ((size_t)(q_start + r) * NH + h) * HD + half * 128 + lane * 4) = fwht128_warp(fv);
        }
        if (hh == 0) __syncthreads();
    }
}

// Fast O(keep) stage->ring copy + QAKS key-shift + K/V bank LoRA + 24-lag salience boost + sampled Q extraction.
// Decouples O(act) udelta scan from the serial token loop so 36-SM Tensor-Core kernels handle bank scans.
// Grid: 2, Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_pf_stage_ring(
    const MesLayerDesc* descs, int attn_idx, const int* pp, int pos_off, int keep,
    bf16* q_sample, int* d_num_s) {
    PDL();
    const MesLayerDesc* d = descs + attn_idx;
    int kh = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    if (keep <= 0) {
        if (tid == 0) d_num_s[kh] = 0;
        return;
    }

    bf16* kc = (bf16*)d->kc;
    bf16* vc = (bf16*)d->vc;
    const float* qs_save = (const float*)d->qs_save;
    const float* gate_stage = (const float*)d->gate_stage;
    bf16* k_ev_ring = (bf16*)d->k_ev_ring;
    bf16* v_ev_ring = (bf16*)d->v_ev_ring;
    float* beta_ring = (float*)d->beta_ring;
    int bank_cap = (d->bank_cap > 0) ? (int)d->bank_cap : MES_BANK_CAP;
    float* prev_q = (float*)d->prev_q_grp + (size_t)kh * HD;
    int* meta = (int*)d->meta;

    const float* lka = d->lora_k_a ? ((const float*)d->lora_k_a + (size_t)kh * MES_RANK * HD) : nullptr;
    const float* lkb = d->lora_k_b ? ((const float*)d->lora_k_b + (size_t)kh * HD * MES_RANK) : nullptr;
    const float* lva = d->lora_v_a ? ((const float*)d->lora_v_a + (size_t)kh * MES_RANK * HD) : nullptr;
    const float* lvb = d->lora_v_b ? ((const float*)d->lora_v_b + (size_t)kh * HD * MES_RANK) : nullptr;

    __shared__ __align__(16) float s_kt[HD];
    __shared__ __align__(16) float s_vt[HD];
    __shared__ __align__(16) float s_qg[HD];
    __shared__ __align__(16) float s_rk[MES_RANK];
    __shared__ __align__(16) float s_rv[MES_RANK];

    int pos0 = *pp + pos_off;
    int has_prev = (kh == 0) ? meta[4] : meta[5];
    int s_cnt = 0;

    for (int b = 0; b < keep; ++b) {
        int abs_p = pos0 + b;
        int r_slot = abs_p % MES_RING_CAP;
        size_t stg_off = ((size_t)(MES_STAGE_OFF + b) * NKV + kh) * HD + tid;
        size_t rng_off = ((size_t)r_slot * NKV + kh) * HD + tid;
        bf16 kb_raw = kc[stg_off];
        bf16 vb_raw = vc[stg_off];
        kc[rng_off] = kb_raw;
        vc[rng_off] = vb_raw;

        float kf = bf(kb_raw);
        float vf = bf(vb_raw);

        float qm = 0.f;
        if (qs_save) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                qm += qs_save[((size_t)b * NH + (kh * 8 + g)) * HD + tid];
            }
            qm *= 0.125f;
        }
        s_qg[tid] = qm;
        if (qs_save && (keep <= 16 || ((b & 31) == 0) || (b == keep - 1)) && s_cnt < 16) {
            q_sample[((size_t)kh * 16 + s_cnt) * HD + tid] = f2bf(qm);
            s_cnt++;
        }

        float ks_logit = gate_stage ? gate_stage[(size_t)b * 20 + 2 + kh] : -4.0f;
        float k_sh = kf;
        if (has_prev) {
            float theta = 1.5707963268f * sigm_exact(ks_logit);
            float sn, cs;
            sincosf(theta, &sn, &cs);
            k_sh = cs * kf + sn * prev_q[tid];
        }
        s_kt[tid] = k_sh;
        s_vt[tid] = vf;
        __syncthreads();

        float k_ad = s_kt[tid], v_ad = s_vt[tid];
        if (lka && lkb && lva && lvb) {
            #pragma unroll
            for (int rc = 0; rc < 4; ++rc) {
                int r_idx = w * 4 + rc;
                const float* ak_row = lka + (size_t)r_idx * HD;
                const float* av_row = lva + (size_t)r_idx * HD;
                float dk = 0.f, dv = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int dd = l * 8 + k;
                    dk += s_kt[dd] * __ldg(&ak_row[dd]);
                    dv += s_vt[dd] * __ldg(&av_row[dd]);
                }
                dk = warp_sum(dk);
                dv = warp_sum(dv);
                if (l == 0) { s_rk[r_idx] = dk; s_rv[r_idx] = dv; }
            }
            __syncthreads();
            const float* bk_row = lkb + (size_t)tid * MES_RANK;
            const float* bv_row = lvb + (size_t)tid * MES_RANK;
            float add_k = 0.f, add_v = 0.f;
            #pragma unroll
            for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
                add_k += __ldg(&bk_row[r_idx]) * s_rk[r_idx];
                add_v += __ldg(&bv_row[r_idx]) * s_rv[r_idx];
            }
            k_ad += add_k;
            v_ad += add_v;
        }
        k_ev_ring[rng_off] = f2bf(k_ad);
        v_ev_ring[rng_off] = f2bf(v_ad);
        if (tid == 0) {
            beta_ring[(size_t)r_slot * NKV + kh] = gate_stage ? gate_stage[(size_t)b * 20 + kh] : 0.0f;
        }
        __syncthreads();

        if (qs_save && abs_p > 0) {
            float4 qa = *(const float4*)(s_qg + l * 8);
            float4 qb = *(const float4*)(s_qg + l * 8 + 4);
            float qn2 = warp_sum(qa.x * qa.x + qa.y * qa.y + qa.z * qa.z + qa.w * qa.w
                               + qb.x * qb.x + qb.y * qb.y + qb.z * qb.z + qb.w * qb.w);
            float inv_qn = rsqrtf(qn2 + 1e-12f);
            for (int lag = 1 + w; lag <= 24 && lag <= abs_p; lag += 8) {
                int p_prev = abs_p - lag;
                int rs_prev = p_prev % MES_RING_CAP;
                const bf16* kp = k_ev_ring + ((size_t)rs_prev * NKV + kh) * HD + l * 8;
                uint4 ku = *((const uint4*)kp);
                float k0 = bf(ku.x & 0xffffu), k1 = bf(ku.x >> 16), k2 = bf(ku.y & 0xffffu), k3 = bf(ku.y >> 16);
                float k4 = bf(ku.z & 0xffffu), k5 = bf(ku.z >> 16), k6 = bf(ku.w & 0xffffu), k7 = bf(ku.w >> 16);
                float dot = warp_sum(k0 * qa.x + k1 * qa.y + k2 * qa.z + k3 * qa.w
                                   + k4 * qb.x + k5 * qb.y + k6 * qb.z + k7 * qb.w);
                float kn_p = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3 + k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7);
                if (l == 0) {
                    float align = dot * inv_qn * rsqrtf(kn_p + 1e-12f);
                    if (align > 0.08f) {
                        atomicAdd(&beta_ring[(size_t)rs_prev * NKV + kh], 2.5f * align);
                    }
                }
            }
        }
        prev_q[tid] = qm;
        has_prev = 1;
        __syncthreads();
    }

    for (int s = s_cnt; s < 16; ++s) {
        q_sample[((size_t)kh * 16 + s) * HD + tid] = 0u;
    }
    if (tid == 0) {
        d_num_s[kh] = s_cnt;
        if (kh == 0) {
            meta[4] = has_prev;
            meta[6] = bank_cap;
        } else {
            meta[5] = has_prev;
        }
    }
}

// 36-SM BF16 Tensor-Core udelta Pass 1: computes S[num_s, 32] = (q_sample @ K_bank^T) * 0.0625 + log_bmass
// and writes per-tile softmax (ud_m, ud_l) + raw scores ud_scores.
// Grid: (ceil(bank_cap / 32), 2), Block: 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 2) mes_pf_udelta_p1_tc(
    const MesLayerDesc* descs, int attn_idx,
    const bf16* q_sample, const int* d_num_s,
    float* ud_scores, float* ud_m, float* ud_l) {
    PDL();
    const MesLayerDesc* d = descs + attn_idx;
    int tile = blockIdx.x, kh = blockIdx.y;
    const int* meta = (const int*)d->meta;
    int act = (kh == 0) ? meta[1] : meta[2];
    int num_s = d_num_s[kh];
    int m0 = tile * 32;
    if (act <= 0 || num_s <= 0 || m0 >= act) return;

    __shared__ __align__(16) bf16 s_Q[16][HD];
    __shared__ __align__(16) bf16 s_kv[32][HD];
    __shared__ __align__(16) float s_s[16][4][32];
    __shared__ float s_lbm[32];

    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int bank_cap = (d->bank_cap > 0) ? (int)d->bank_cap : MES_BANK_CAP;
    const bf16* kc = (const bf16*)d->kc;
    const float* my_lbm = (const float*)d->log_bmass + (size_t)kh * bank_cap;

    for (int i = tid; i < 16 * (HD / 8); i += 128) {
        int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
        *(uint4*)(&s_Q[r][sc8]) = *((const uint4*)(q_sample + ((size_t)kh * 16 + r) * HD + c8));
    }
    if (tid < 32) {
        int idx = m0 + tid;
        s_lbm[tid] = (idx < act) ? fminf(my_lbm[idx], 0.0f) : 0.0f;
    }
    for (int i = tid; i < 32 * (HD / 8); i += 128) {
        int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
        int idx = m0 + r;
        if (idx < act) {
            *(uint4*)(&s_kv[r][sc8]) = *((const uint4*)(kc + ((size_t)(MES_BANK_OFF + idx) * NKV + kh) * HD + c8));
        } else {
            *(uint4*)(&s_kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    int d0 = wp * 64;
    float sp[4][4] = {};
    for (int dk = 0; dk < 64; dk += 16) {
        int k = d0 + dk, k0 = k + 2 * q, k1 = k + 8 + 2 * q;
        int sg0 = swiz_hd(g, k0), sg1 = swiz_hd(g, k1);
        unsigned A[4] = {
            *(const unsigned*)(&s_Q[g][sg0]),
            *(const unsigned*)(&s_Q[g + 8][sg0]),
            *(const unsigned*)(&s_Q[g][sg1]),
            *(const unsigned*)(&s_Q[g + 8][sg1]),
        };
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int krow = ni * 8 + g;
            unsigned b0 = *(const unsigned*)(&s_kv[krow][sg0]);
            unsigned b1 = *(const unsigned*)(&s_kv[krow][sg1]);
            mma_bf16(sp[ni], A, b0, b1);
        }
    }
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int c0 = swiz_s32(g, ni * 8 + 2 * q + 0);
        int c1 = swiz_s32(g, ni * 8 + 2 * q + 1);
        s_s[g][wp][c0]     = sp[ni][0];
        s_s[g][wp][c1]     = sp[ni][1];
        s_s[g + 8][wp][c0] = sp[ni][2];
        s_s[g + 8][wp][c1] = sp[ni][3];
    }
    __syncthreads();

    #pragma unroll
    for (int ri = 0; ri < 4; ri++) {
        int r = wp * 4 + ri;
        int idx = m0 + lane;
        int sl = swiz_s32(r, lane);
        float raw = s_s[r][0][sl] + s_s[r][1][sl] + s_s[r][2][sl] + s_s[r][3][sl];
        float s = (r < num_s && idx < act) ? (raw * 0.0625f + s_lbm[lane]) : -INFINITY_F;
        if (r < num_s && idx < act) {
            ud_scores[((size_t)kh * 16 + r) * bank_cap + idx] = s;
        }
        float mt = warp_max(s);
        float lt = warp_sum(s > -1e29f ? __expf(s - mt) : 0.f);
        if (lane == 0 && r < num_s) {
            ud_m[((size_t)kh * 16 + r) * 2048 + tile] = mt;
            ud_l[((size_t)kh * 16 + r) * 2048 + tile] = lt;
        }
    }
}

// 36-SM udelta Pass 2: normalizes across tiles and accumulates exact utility hits into udelta[m] with zero atomics.
// Grid: (ceil(bank_cap / 256), 2), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_pf_udelta_p2(
    const MesLayerDesc* descs, int attn_idx, int keep, const int* d_num_s,
    const float* ud_scores, const float* ud_m, const float* ud_l) {
    PDL();
    const MesLayerDesc* d = descs + attn_idx;
    int blk = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int* meta = (const int*)d->meta;
    int act = (kh == 0) ? meta[1] : meta[2];
    int num_s = d_num_s[kh];
    if (act <= 0 || num_s <= 0 || blk * 256 >= act) return;

    __shared__ float s_gmax[16];
    __shared__ float s_inv_gsum[16];
    int n_tiles = (act + 31) >> 5;

    for (int s = w; s < num_s; s += 8) {
        const float* m_row = ud_m + ((size_t)kh * 16 + s) * 2048;
        const float* l_row = ud_l + ((size_t)kh * 16 + s) * 2048;
        float mw = -INFINITY_F, lw = 0.f;
        for (int t = l; t < n_tiles; t += 32) {
            float mt = m_row[t], lt = l_row[t];
            float mn = fmaxf(mw, mt);
            float a0 = mw > -1e29f ? __expf(mw - mn) : 0.f;
            float a1 = mt > -1e29f ? __expf(mt - mn) : 0.f;
            lw = lw * a0 + lt * a1;
            mw = mn;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_xor_sync(0xffffffffu, mw, off);
            float lo = __shfl_xor_sync(0xffffffffu, lw, off);
            float mn = fmaxf(mw, mo);
            float a0 = mw > -1e29f ? __expf(mw - mn) : 0.f;
            float a1 = mo > -1e29f ? __expf(mo - mn) : 0.f;
            lw = lw * a0 + lo * a1;
            mw = mn;
        }
        if (l == 0) {
            s_gmax[s] = mw;
            s_inv_gsum[s] = 1.0f / (lw + 1e-12f);
        }
    }
    __syncthreads();

    int m = blk * 256 + tid;
    if (m < act) {
        int bank_cap = (d->bank_cap > 0) ? (int)d->bank_cap : MES_BANK_CAP;
        float* udelta = (float*)d->udelta + (size_t)kh * bank_cap;
        float u_scale = (keep > 16) ? 32.0f : 1.0f;
        float acc = 0.0f;
        for (int s = 0; s < num_s; ++s) {
            float sc = ud_scores[((size_t)kh * 16 + s) * bank_cap + m];
            float p = __expf(sc - s_gmax[s]) * s_inv_gsum[s];
            if (p > 1e-4f) acc += p * u_scale;
        }
        if (acc > 0.0f) udelta[m] += acc;
    }
}

// 36-SM pre-drain bank prep: updates butil from udelta, computes FP32 inverse norms my_bn[m],
// and materializes unit-normalized BF16 bank keys into scratch (bk_unit0 / bk_unit1).
// Grid: (72, 2), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_pf_bank_prep(
    const MesLayerDesc* descs, int attn_idx, const int* pp, int pos_off, int keep,
    bf16* bk_unit0, bf16* bk_unit1) {
    PDL();
    const MesLayerDesc* d = descs + attn_idx;
    int kh = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int* meta = (const int*)d->meta;
    int pos0 = *pp + pos_off;
    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int act = (kh == 0) ? meta[1] : meta[2];
    if ((pos0 + keep - bank_end) < (MES_W_LOC + MES_CHUNK) || act <= 0) return;

    int bank_cap = (d->bank_cap > 0) ? (int)d->bank_cap : MES_BANK_CAP;
    const float* bk_f32 = (const float*)d->bk_f32 + (size_t)kh * bank_cap * HD;
    float* butil = (float*)d->butil + (size_t)kh * bank_cap;
    float* udelta = (float*)d->udelta + (size_t)kh * bank_cap;
    float* my_bn = (float*)d->bnorm + (size_t)kh * bank_cap;
    bf16* my_unit = (kh == 0) ? bk_unit0 : bk_unit1;

    int stride = gridDim.x * 8;
    for (int m = blockIdx.x * 8 + w; m < act; m += stride) {
        if (l == 0) {
            butil[m] = fminf(butil[m] + 0.50f * udelta[m] * (1.0f / (float)MES_CHUNK), 8.0f);
            udelta[m] = 0.0f;
        }
        const float* bkm = bk_f32 + (size_t)m * HD + l * 8;
        float4 a = *(const float4*)(bkm);
        float4 b = *(const float4*)(bkm + 4);
        float n2 = warp_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
                          + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w);
        float inv = rsqrtf(n2 + 1e-12f);
        if (l == 0) my_bn[m] = inv;
        *(uint4*)(my_unit + (size_t)m * HD + l * 8) = make_uint4(
            pack2_bf(a.x * inv, a.y * inv),
            pack2_bf(a.z * inv, a.w * inv),
            pack2_bf(b.x * inv, b.y * inv),
            pack2_bf(b.z * inv, b.w * inv));
    }
}

// 36-SM BF16 Tensor-Core [256, 256] @ [256, act] pre-chunk cosine similarity & 64-slot tile argmax.
// Grid: (8, ceil(bank_cap / 64) * 2), Block: 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 2) mes_pf_chunk_sim_tc(
    const MesLayerDesc* descs, int attn_idx, const int* pp, int pos_off, int keep,
    const bf16* bk_unit0, const bf16* bk_unit1,
    float* tile_sim, int* tile_m) {
    PDL();
    const MesLayerDesc* d = descs + attn_idx;
    int q_blk = blockIdx.x, tile_id = blockIdx.y >> 1, kh = blockIdx.y & 1;
    const int* meta = (const int*)d->meta;
    int pos0 = *pp + pos_off;
    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int act = (kh == 0) ? meta[1] : meta[2];
    int m0 = tile_id * 64;
    if ((pos0 + keep - bank_end) < (MES_W_LOC + MES_CHUNK) || m0 >= act) return;

    __shared__ __align__(16) bf16 s_Q[2][16][HD];
    __shared__ __align__(16) bf16 s_kv[32][HD];
    __shared__ __align__(16) float s_s[2][16][2][32];

    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int wh = wp >> 1, wk = wp & 1;
    int d0 = wk * 128;
    int i0 = q_blk * 32;
    const bf16* k_ev_ring = (const bf16*)d->k_ev_ring;
    const bf16* my_unit = (kh == 0) ? bk_unit0 : bk_unit1;

    for (int row = wp; row < 32; row += 4) {
        int ev_pos = bank_end + i0 + row;
        int r_slot = ev_pos % MES_RING_CAP;
        const bf16* kr = k_ev_ring + ((size_t)r_slot * NKV + kh) * HD + lane * 8;
        uint4 ku = *((const uint4*)kr);
        float k0 = bf(ku.x & 0xffffu), k1 = bf(ku.x >> 16), k2 = bf(ku.y & 0xffffu), k3 = bf(ku.y >> 16);
        float k4 = bf(ku.z & 0xffffu), k5 = bf(ku.z >> 16), k6 = bf(ku.w & 0xffffu), k7 = bf(ku.w >> 16);
        float n2 = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3 + k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7);
        float inv = rsqrtf(n2 + 1e-12f);
        int hh = row >> 4, r = row & 15, c8 = lane * 8, sc8 = swiz_hd(r, c8);
        *(uint4*)(&s_Q[hh][r][sc8]) = make_uint4(
            pack2_bf(k0 * inv, k1 * inv),
            pack2_bf(k2 * inv, k3 * inv),
            pack2_bf(k4 * inv, k5 * inv),
            pack2_bf(k6 * inv, k7 * inv));
    }
    __syncthreads();

    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        best_v[ri] = -1e30f;
        best_i[ri] = m0;
    }

    for (int sub = 0; sub < 2; ++sub) {
        int sub_m0 = m0 + sub * 32;
        if (sub_m0 >= act) break;
        for (int i = tid; i < 32 * (HD / 8); i += 128) {
            int r = i >> 5, c8 = (i & 31) * 8, sc8 = swiz_hd(r, c8);
            int idx = sub_m0 + r;
            if (idx < act) {
                *(uint4*)(&s_kv[r][sc8]) = *((const uint4*)(my_unit + (size_t)idx * HD + c8));
            } else {
                *(uint4*)(&s_kv[r][sc8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sp[4][4] = {};
        for (int dk = 0; dk < 128; dk += 16) {
            int k = d0 + dk, k0 = k + 2 * q, k1 = k + 8 + 2 * q;
            int sg0 = swiz_hd(g, k0), sg1 = swiz_hd(g, k1);
            unsigned A[4] = {
                *(const unsigned*)(&s_Q[wh][g][sg0]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg0]),
                *(const unsigned*)(&s_Q[wh][g][sg1]),
                *(const unsigned*)(&s_Q[wh][g + 8][sg1]),
            };
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int krow = ni * 8 + g;
                unsigned b0 = *(const unsigned*)(&s_kv[krow][sg0]);
                unsigned b1 = *(const unsigned*)(&s_kv[krow][sg1]);
                mma_bf16(sp[ni], A, b0, b1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int c0 = swiz_s32(g, ni * 8 + 2 * q + 0);
            int c1 = swiz_s32(g, ni * 8 + 2 * q + 1);
            s_s[wh][g][wk][c0]     = sp[ni][0];
            s_s[wh][g][wk][c1]     = sp[ni][1];
            s_s[wh][g + 8][wk][c0] = sp[ni][2];
            s_s[wh][g + 8][wk][c1] = sp[ni][3];
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int r = wk * 8 + ri;
            int m_cand = sub_m0 + lane;
            int sl = swiz_s32(r, lane);
            float sv = (m_cand < act) ? (s_s[wh][r][0][sl] + s_s[wh][r][1][sl]) : -1e30f;
            int mi = m_cand;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float osv = __shfl_xor_sync(0xffffffffu, sv, mask);
                int omi = __shfl_xor_sync(0xffffffffu, mi, mask);
                if (osv > sv || (osv == sv && omi < mi)) {
                    sv = osv;
                    mi = omi;
                }
            }
            if (sv > best_v[ri] || (sv == best_v[ri] && mi < best_i[ri])) {
                best_v[ri] = sv;
                best_i[ri] = mi;
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int tok_i = i0 + wh * 16 + wk * 8 + ri;
            size_t out_idx = ((size_t)kh * MES_CHUNK + tok_i) * 1024 + tile_id;
            tile_sim[out_idx] = best_v[ri];
            tile_m[out_idx] = best_i[ri];
        }
    }
}

// Fast exact intra-chunk causal MES-KV drain using precomputed 64-slot TC tile argmax,
// SMEM dirty-bit / invalidated-tile exact FP32 rescan, and O(1) SMEM 64-slot tournament min-utility eviction.
// Grid: 2, Block: 256, Static SMEM: ~24.8 KB
extern "C" __global__ void __launch_bounds__(256) mes_pf_chunk_drain_fast(
    const MesLayerDesc* descs, int attn_idx, const int* pp, int pos_off, int keep,
    const float* tile_sim, const int* tile_m) {
    PDL();
    const MesLayerDesc* d = descs + attn_idx;
    int kh = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    int* meta = (int*)d->meta;
    int pos0 = *pp + pos_off;
    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int act = (kh == 0) ? meta[1] : meta[2];
    int new_pos = pos0 + keep;
    if ((new_pos - bank_end) < (MES_W_LOC + MES_CHUNK)) return;

    bf16* kc = (bf16*)d->kc;
    bf16* vc = (bf16*)d->vc;
    const bf16* k_ev_ring = (const bf16*)d->k_ev_ring;
    const bf16* v_ev_ring = (const bf16*)d->v_ev_ring;
    const float* beta_ring = (const float*)d->beta_ring;
    int bank_cap = (d->bank_cap > 0) ? (int)d->bank_cap : MES_BANK_CAP;
    float tau = (d->tau > 0.0f) ? d->tau : MES_TAU;
    float* bk_f32 = (float*)d->bk_f32 + (size_t)kh * bank_cap * HD;
    float* bv_f32 = (float*)d->bv_f32 + (size_t)kh * bank_cap * HD;
    float* bmass = (float*)d->bmass + (size_t)kh * bank_cap;
    float* log_bmass = (float*)d->log_bmass + (size_t)kh * bank_cap;
    float* butil = (float*)d->butil + (size_t)kh * bank_cap;
    int* bpos = (int*)d->bpos + (size_t)kh * bank_cap;
    float* my_bn = (float*)d->bnorm + (size_t)kh * bank_cap;

    __shared__ __align__(16) unsigned s_dirty_bits[2048];
    __shared__ __align__(16) int      s_dirty_list[256];
    __shared__ __align__(16) int      s_rescan_tiles[256];
    __shared__ __align__(16) float    s_tile_u[1024];
    __shared__ __align__(16) int      s_tile_m[1024];
    __shared__ __align__(16) int      s_tile_p[1024];
    __shared__ __align__(16) float    s_kt[HD];
    __shared__ __align__(16) float    s_vt[HD];
    __shared__ float    s_w_sim[8];
    __shared__ int      s_w_m[8];
    __shared__ float    s_w_min_u[8];
    __shared__ int      s_w_min_m[8];
    __shared__ int      s_w_min_p[8];
    __shared__ float    s_inv_nk;
    __shared__ float    s_v_rms;
    __shared__ float    s_sal;
    __shared__ float    s_prev_sal;
    __shared__ int      s_burst_rem;
    __shared__ int      s_chosen_m;
    __shared__ int      s_is_new;
    __shared__ int      s_act;
    __shared__ int      s_num_dirty;
    __shared__ int      s_num_rescan;

    for (int j = tid; j < 2048; j += 256) s_dirty_bits[j] = 0u;
    if (tid == 0) {
        s_num_dirty = 0;
        s_prev_sal = 0.0f;
        s_burst_rem = 0;
    }
    __syncthreads();

    int act_init = act;
    int num_pre_tiles = (act_init + 63) >> 6;
    int num_u_tiles = (bank_cap + 63) >> 6;
    bool u_tiles_ready = false;

    auto refresh_u_tile_warp = [&](int ut) {
        int base = ut * 64;
        int m0 = base + l;
        float u = (m0 < bank_cap) ? butil[m0] : 1e30f;
        int   p = (m0 < bank_cap) ? bpos[m0]  : 0x7fffffff;
        int   idx = m0;
        int m1 = base + 32 + l;
        if (m1 < bank_cap) {
            float u1 = butil[m1];
            int   p1 = bpos[m1];
            if (u1 < u - 1e-6f || (fabsf(u1 - u) <= 1e-6f && p1 < p)) {
                u = u1; p = p1; idx = m1;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ou = __shfl_xor_sync(0xffffffffu, u, mask);
            int   om = __shfl_xor_sync(0xffffffffu, idx, mask);
            int   op = __shfl_xor_sync(0xffffffffu, p, mask);
            if (ou < u - 1e-6f || (fabsf(ou - u) <= 1e-6f && op < p)) {
                u = ou; p = op; idx = om;
            }
        }
        if (l == 0) {
            s_tile_u[ut] = u;
            s_tile_m[ut] = idx;
            s_tile_p[ut] = p;
        }
    };

    for (int i = 0; i < MES_CHUNK; ++i) {
        int ev_pos = bank_end + i;
        int r_slot = ev_pos % MES_RING_CAP;
        size_t rng_off = ((size_t)r_slot * NKV + kh) * HD + tid;
        float kt = bf(k_ev_ring[rng_off]);
        float vt = bf(v_ev_ring[rng_off]);
        s_kt[tid] = kt;
        s_vt[tid] = vt;
        if (tid == 0) s_num_rescan = 0;
        if (act >= bank_cap && !u_tiles_ready) {
            for (int ut = w; ut < num_u_tiles; ut += 8) refresh_u_tile_warp(ut);
            u_tiles_ready = true;
        }
        __syncthreads();

        if (w == 0) {
            float kn2 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = s_kt[l * 8 + k];
                kn2 += v * v;
            }
            kn2 = warp_sum(kn2);
            if (l == 0) s_inv_nk = rsqrtf(kn2 + 1e-12f);
        } else if (w == 1) {
            float vn2 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = s_vt[l * 8 + k];
                vn2 += v * v;
            }
            vn2 = warp_sum(vn2);
            if (l == 0) s_v_rms = sqrtf(vn2 * (1.0f / (float)HD) + 1e-12f);
        }

        // 1) Reduce clean 64-slot TC tiles across 256 threads (each warp retains its top clean candidate c_m)
        float c_sim = -1e30f;
        int   c_m = -1;
        if (num_pre_tiles > 0) {
            const float* t_sim_row = tile_sim + ((size_t)kh * MES_CHUNK + i) * 1024;
            const int*   t_m_row   = tile_m   + ((size_t)kh * MES_CHUNK + i) * 1024;
            for (int t = tid; t < num_pre_tiles; t += 256) {
                int mc = t_m_row[t];
                if (mc >= 0 && mc < act_init) {
                    if ((s_dirty_bits[mc >> 5] & (1u << (mc & 31))) == 0u) {
                        float ts = t_sim_row[t];
                        if (ts > c_sim || (ts == c_sim && (c_m < 0 || mc < c_m))) {
                            c_sim = ts;
                            c_m = mc;
                        }
                    } else {
                        int r_idx = atomicAdd(&s_num_rescan, 1);
                        if (r_idx < 256) s_rescan_tiles[r_idx] = t;
                    }
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float os = __shfl_xor_sync(0xffffffffu, c_sim, mask);
                int   om = __shfl_xor_sync(0xffffffffu, c_m, mask);
                if (os > c_sim || (os == c_sim && om >= 0 && (c_m < 0 || om < c_m))) {
                    c_sim = os;
                    c_m = om;
                }
            }
        }
        __syncthreads();

        // 2) Exact FP32 evaluation of each warp's top clean candidate + all dirty slots + invalidated tiles
        float w_best = -1e30f;
        int   w_m = 0;
        float4 kta = *(const float4*)(s_kt + l * 8);
        float4 ktb = *(const float4*)(s_kt + l * 8 + 4);
        auto eval_slot_f32 = [&](int m) {
            const float* bkm = bk_f32 + (size_t)m * HD + l * 8;
            float4 bka = *(const float4*)(bkm), bkb = *(const float4*)(bkm + 4);
            float dot = warp_sum(kta.x * bka.x + kta.y * bka.y + kta.z * bka.z + kta.w * bka.w
                               + ktb.x * bkb.x + ktb.y * bkb.y + ktb.z * bkb.z + ktb.w * bkb.w);
            if (l == 0) {
                float sc = dot * my_bn[m];
                if (sc > w_best || (sc == w_best && m < w_m)) {
                    w_best = sc;
                    w_m = m;
                }
            }
        };

        if (c_m >= 0) eval_slot_f32(c_m);
        int nd = s_num_dirty;
        for (int di = w; di < nd; di += 8) {
            eval_slot_f32(s_dirty_list[di]);
        }
        int nr = min(s_num_rescan, 256);
        for (int ri = 0; ri < nr; ++ri) {
            int t_base = s_rescan_tiles[ri] * 64;
            int t_end = min(act_init, t_base + 64);
            for (int m = t_base + w; m < t_end; m += 8) {
                if ((s_dirty_bits[m >> 5] & (1u << (m & 31))) == 0u) {
                    eval_slot_f32(m);
                }
            }
        }
        if (l == 0) { s_w_sim[w] = w_best; s_w_m[w] = w_m; }

        // 3) O(1) SMEM tournament min-utility reduction across <= 1024 tiles (<= 4 SMEM reads/thread)
        if (act >= bank_cap) {
            float loc_u = 1e30f;
            int   loc_m = 0;
            int   loc_p = 0x7fffffff;
            for (int ut = tid; ut < num_u_tiles; ut += 256) {
                float u = s_tile_u[ut];
                int   pm = s_tile_p[ut];
                int   mm = s_tile_m[ut];
                if (u < loc_u - 1e-6f || (fabsf(u - loc_u) <= 1e-6f && pm < loc_p)) {
                    loc_u = u;
                    loc_p = pm;
                    loc_m = mm;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ou = __shfl_xor_sync(0xffffffffu, loc_u, mask);
                int   om = __shfl_xor_sync(0xffffffffu, loc_m, mask);
                int   op = __shfl_xor_sync(0xffffffffu, loc_p, mask);
                if (ou < loc_u - 1e-6f || (fabsf(ou - loc_u) <= 1e-6f && op < loc_p)) {
                    loc_u = ou;
                    loc_p = op;
                    loc_m = om;
                }
            }
            if (l == 0) {
                s_w_min_u[w] = loc_u;
                s_w_min_m[w] = loc_m;
                s_w_min_p[w] = loc_p;
            }
        }
        __syncthreads();

        float b_log = fminf(fmaxf(beta_ring[(size_t)r_slot * NKV + kh], -4.0f), 6.0f);
        float mass_t = expf(fminf(b_log, 4.0f));

        if (tid == 0) {
            float best_raw = -1e30f;
            int m_best = 0;
            for (int ww = 0; ww < 8; ++ww) {
                if (s_w_sim[ww] > best_raw || (s_w_sim[ww] == best_raw && s_w_m[ww] < m_best)) {
                    best_raw = s_w_sim[ww];
                    m_best = s_w_m[ww];
                }
            }
            float sim_best = (act > 0) ? (best_raw * s_inv_nk) : -2.0f;
            float raw_nov = (act > 0) ? fmaxf(0.10f, 1.05f - fmaxf(0.0f, sim_best)) : 1.05f;
            float q_boost = 1.0f + 1.2f * fmaxf(0.0f, b_log);
            float own_sal = s_v_rms * raw_nov * q_boost;
            float sal = own_sal;
            if (b_log > 0.35f) {
                if (own_sal > s_prev_sal || s_burst_rem == 0) s_prev_sal = own_sal;
                s_burst_rem = 12;
            }
            if (s_burst_rem > 0) {
                sal = fmaxf(sal, 0.97f * s_prev_sal);
                s_prev_sal *= 0.985f;
                s_burst_rem--;
            }
            s_sal = sal;
            if (act > 0 && sim_best >= tau) {
                s_chosen_m = m_best;
                s_is_new = 0;
            } else if (act < bank_cap) {
                s_chosen_m = act;
                s_is_new = 1;
                act++;
            } else {
                int ev = s_w_min_m[0];
                float min_u = s_w_min_u[0];
                int min_p = s_w_min_p[0];
                for (int ww = 1; ww < 8; ++ww) {
                    float u = s_w_min_u[ww];
                    int pm = s_w_min_p[ww];
                    if (u < min_u - 1e-6f || (fabsf(u - min_u) <= 1e-6f && pm < min_p)) {
                        min_u = u;
                        min_p = pm;
                        ev = s_w_min_m[ww];
                    }
                }
                if (sal > min_u) {
                    s_chosen_m = ev;
                    s_is_new = 1;
                } else {
                    s_chosen_m = -1;
                    s_is_new = 0;
                }
            }
            s_act = act;
        }
        __syncthreads();
        act = s_act;

        int m = s_chosen_m;
        if (m < 0) {
            if (tid == 0 && d->tok_slot && d->tok_epoch) {
                ((int*)d->tok_slot)[(size_t)ev_pos * NKV + kh] = -1;
                ((int*)d->tok_epoch)[(size_t)ev_pos * NKV + kh] = 0;
            }
            __syncthreads();
            continue;
        }
        int is_new = s_is_new;
        size_t slot_f32 = (size_t)m * HD + tid;
        size_t slot_bf16 = ((size_t)(MES_BANK_OFF + m) * NKV + kh) * HD + tid;
        float new_k, new_v;
        if (is_new) {
            new_k = kt;
            new_v = vt;
        } else {
            float m_old = bmass[m];
            float w_new = mass_t / fmaxf(m_old + mass_t, 1e-12f);
            new_k = (1.0f - w_new) * bk_f32[slot_f32] + w_new * kt;
            new_v = (1.0f - w_new) * bv_f32[slot_f32] + w_new * vt;
        }
        bk_f32[slot_f32] = new_k;
        bv_f32[slot_f32] = new_v;
        kc[slot_bf16] = f2bf(new_k);
        vc[slot_bf16] = f2bf(new_v);
        if (tid == 0) {
            unsigned bit = 1u << (m & 31);
            if ((s_dirty_bits[m >> 5] & bit) == 0u) {
                s_dirty_bits[m >> 5] |= bit;
                if (s_num_dirty < 256) s_dirty_list[s_num_dirty++] = m;
            }
            bpos[m] = ev_pos;
            int ep = 0;
            if (d->slot_epoch) {
                int* se = (int*)d->slot_epoch + (size_t)kh * bank_cap;
                if (is_new) se[m] += 1;
                ep = se[m];
            }
            if (d->tok_slot && d->tok_epoch) {
                ((int*)d->tok_slot)[(size_t)ev_pos * NKV + kh] = m;
                ((int*)d->tok_epoch)[(size_t)ev_pos * NKV + kh] = ep;
            }
            if (is_new) {
                bmass[m] = mass_t;
                log_bmass[m] = fminf(b_log, 0.0f);
                butil[m] = s_sal;
            } else {
                float m_tot = bmass[m] + mass_t;
                bmass[m] = m_tot;
                log_bmass[m] = fminf(__logf(fmaxf(m_tot, 1e-12f)), 0.0f);
                if (s_sal > butil[m]) butil[m] = s_sal;
            }
        }
        __syncthreads();
        if (w == 0) {
            const float* bkm = bk_f32 + (size_t)m * HD;
            float nn2 = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = bkm[l * 8 + k];
                nn2 += v * v;
            }
            nn2 = warp_sum(nn2);
            if (l == 0) my_bn[m] = rsqrtf(nn2 + 1e-12f);
        } else if (u_tiles_ready && w == 1) {
            refresh_u_tile_warp(m >> 6);
        }
        __syncthreads();
    }

    bank_end += MES_CHUNK;
    if (tid == 0) {
        if (kh == 0) {
            meta[0] = bank_end;
            meta[1] = act;
            meta[6] = bank_cap;
        } else {
            meta[3] = bank_end;
            meta[2] = act;
        }
    }
}

// ============================================================================
// Differentiable GPU Cascade Distillation Kernels (10 QSA Layers -> MES-KV)
// ============================================================================

// Extracts post-attention projected output `y_attn[t, d] = (h_after[t, 0, d] - h_before[t, 0, d]) / max(inj[t, 0], 1e-4)`
// OR computes exact closed-form 4-branch Hyper-Connection drift-cancelling target & MSE gradient!
// Grid: n, Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_train_hc_target_grad(
    const float* h_tea_after,   // [n, HC, D]
    const float* h_stu_before,  // unused (0)
    const float* h_stu_after,   // [n, HC, D]
    const float* inj_stu,       // [n, HC]
    const int* meta,            // skip gradient when act == 0
    float* d_out,               // [n, D] gradient wrt Student attention o_proj + lora_o output
    float* loss_per_tok) {      // [n] deterministic per-token loss (summed in f64 on host)
    int b = blockIdx.x, tid = threadIdx.x;
    (void)h_stu_before;
    if (meta[1] == 0 && meta[2] == 0) {
        for (int d = tid; d < D; d += 256) d_out[(size_t)b * D + d] = 0.0f;
        if (tid == 0) loss_per_tok[b] = 0.0f;
        return;
    }
    float i0 = inj_stu[b * HC + 0], i1 = inj_stu[b * HC + 1];
    float i2 = inj_stu[b * HC + 2], i3 = inj_stu[b * HC + 3];
    float inv_n = 1.0f / (float)D;

    const float* hta = h_tea_after + (size_t)b * HCD;
    const float* hsa = h_stu_after + (size_t)b * HCD;
    float l_loc = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float e0 = hsa[0 * D + d] - hta[0 * D + d];
        float e1 = hsa[1 * D + d] - hta[1 * D + d];
        float e2 = hsa[2 * D + d] - hta[2 * D + d];
        float e3 = hsa[3 * D + d] - hta[3 * D + d];
        l_loc += 0.5f * inv_n * (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3);
        d_out[(size_t)b * D + d] = inv_n * (i0 * e0 + i1 * e1 + i2 * e2 + i3 * e3);
    }
    float bsum = block_sum(l_loc);
    if (tid == 0) loss_per_tok[b] = bsum;
}

// Accumulates gradients for lora_o_a [32, 4096], and computes BOTH:
//   - d_y_wo   [n, 4096] = d_out @ W_o       (applies to full res = (1-w)*o_loc*g + w*o_bnk*g)
//   - d_y_lora [n, 4096] = (d_out @ B_o) @ A_o (applies ONLY to y_bnk_g = w*o_bnk*g!)
// Grid: (16, n), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_train_bwd_o_proj(
    const float* d_out,      // [n, D]
    const bf16* w_o_bf16,    // [D, 4096] unrotated BF16 W_o
    const float* bnk_out,    // [n, 4096]
    const float* lora_o_a,   // [32, 4096]
    const float* lora_o_b,   // [D, 32]
    const int* meta,
    float* d_y_wo,           // [n, 4096]
    float* d_y_lora,         // [n, 4096]
    float* d_lora_o_a) {     // [32, 4096]
    int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    int col = h * HD + t;
    if (meta[1] == 0 && meta[2] == 0) {
        d_y_wo[(size_t)b * 4096 + col] = 0.0f;
        d_y_lora[(size_t)b * 4096 + col] = 0.0f;
        return;
    }
    __shared__ float dh_sh[MES_RANK];
    const float* dy = d_out + (size_t)b * D;

    if (t < MES_RANK) {
        float acc = 0.f;
        for (int r = 0; r < D; ++r) {
            acc += dy[r] * lora_o_b[(size_t)r * MES_RANK + t];
        }
        dh_sh[t] = acc;
    }
    __syncthreads();

    float bx = bnk_out[(size_t)b * 4096 + col];
    for (int r = 0; r < MES_RANK; ++r) {
        atomicAdd(&d_lora_o_a[(size_t)r * 4096 + col], dh_sh[r] * bx);
    }

    float dx_wo = 0.f;
    for (int r = 0; r < D; ++r) {
        dx_wo += dy[r] * bf(w_o_bf16[(size_t)r * 4096 + col]);
    }
    float dx_lo = 0.f;
    #pragma unroll
    for (int r = 0; r < MES_RANK; ++r) {
        dx_lo += dh_sh[r] * lora_o_a[(size_t)r * 4096 + col];
    }
    d_y_wo[(size_t)b * 4096 + col] = dx_wo;
    d_y_lora[(size_t)b * 4096 + col] = dx_lo;
}

// Accumulates d_lora_o_b[d, r] += sum_b d_out[b, d] * (bnk_out[b] @ lora_o_a[r]^T)
// Grid: D.div_ceil(256), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_train_bwd_lora_ob(
    const float* d_out, const float* bnk_out, const float* lora_o_a,
    const int* meta, int n, float* d_lora_o_b) {
    if (meta[1] == 0 && meta[2] == 0) return;
    int d = blockIdx.x * 256 + threadIdx.x;
    for (int b = 0; b < n; ++b) {
        __shared__ float h_o[MES_RANK];
        __shared__ float wsum[8];
        int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
        const float* bx = bnk_out + (size_t)b * 4096;
        for (int r = 0; r < MES_RANK; ++r) {
            const float* ar = lora_o_a + (size_t)r * 4096;
            float acc = 0.f;
            for (int j = tid; j < 4096; j += 256) acc += bx[j] * ar[j];
            acc = warp_sum(acc);
            if (l == 0) wsum[w] = acc;
            __syncthreads();
            if (tid == 0) {
                float s = 0.f;
                for (int i = 0; i < 8; ++i) s += wsum[i];
                h_o[r] = s;
            }
            __syncthreads();
        }
        if (d < D) {
            float dy = d_out[(size_t)b * D + d];
            for (int r = 0; r < MES_RANK; ++r) {
                d_lora_o_b[(size_t)d * MES_RANK + r] += dy * h_o[r];
            }
        }
        __syncthreads();
    }
}

// Backpropagates d_y_gated [n, 16, 256] through Union LSE merge & MES-KV bank softmax into:
//   - d_w_gates / d_b_gates (gglb rows 4..20, plus bank mass/key signals for beta rows 0..2 & ks rows 2..4)
//   - d_lora_q_a / d_lora_q_b [16, 32, 256] & [16, 256, 32]
//   - d_bk_slot [2, MES_BANK_CAP, 256] & d_bv_slot [2, MES_BANK_CAP, 256] & d_lbm_slot [2, MES_BANK_CAP]
// Grid: (16, n), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_train_bwd_union_and_bank(
    const float* d_y_wo, const float* d_y_lora,
    const float* qs, const bf16* kc, const bf16* vc,
    const float* qg, int qg_stride, const float* xin,
    const float* gate_stage, const float* log_bmass,
    const float* lora_q_a, const float* lora_q_b,
    const int* meta, const int* pp,
    float* d_w_gates, float* d_b_gates,
    float* d_lora_q_a, float* d_lora_q_b,
    float* d_bk_slot, float* d_bv_slot, float* d_lbm_slot) {
    __shared__ float q[HD];
    __shared__ float qb_sh[HD];
    __shared__ float r_sh[MES_RANK];
    __shared__ float do_bnk_sh[HD];
    __shared__ float dq_bnk_sh[HD];
    __shared__ float sh_m[8], sh_l[8];
    __shared__ float sh_o[8][HD];

    int h = blockIdx.x, b = blockIdx.y, kh = h / (NH / NKV);
    int t = threadIdx.x, w = t >> 5, l = t & 31;
    int act = (kh == 0) ? meta[1] : meta[2];
    if (act <= 0) return;

    int pos0 = *pp;
    int bank_end = (kh == 0) ? meta[0] : meta[3];
    int n_ring = pos0 - bank_end;
    if (n_ring < 0) n_ring = 0;
    int total_loc = n_ring + b + 1;

    q[t] = qs[(size_t)b * NH * HD + h * HD + t];
    __syncthreads();

    auto map_loc_slot = [&](int idx) -> int {
        return (idx < n_ring) ? ((bank_end + idx) % MES_RING_CAP) : (MES_STAGE_OFF + (idx - n_ring));
    };

    // Recompute exact (o_loc, lse_loc)
    float mw = -INFINITY_F, lw = 0.f;
    float ov[8] = {};
    float4 qa = *(const float4*)(q + l * 8), qb = *(const float4*)(q + l * 8 + 4);
    for (int idx = w; idx < total_loc; idx += 8) {
        int sn = map_loc_slot(idx);
        size_t kv0 = ((size_t)sn * NKV + kh) * HD + l * 8;
        uint4 ku = *((const uint4*)(kc + kv0)), vu = *((const uint4*)(vc + kv0));
        float s = bf(ku.x & 0xffffu) * qa.x + bf(ku.x >> 16) * qa.y + bf(ku.y & 0xffffu) * qa.z + bf(ku.y >> 16) * qa.w
                + bf(ku.z & 0xffffu) * qb.x + bf(ku.z >> 16) * qb.y + bf(ku.w & 0xffffu) * qb.z + bf(ku.w >> 16) * qb.w;
        s = warp_sum(s) * 0.0625f;
        float mn = fmaxf(mw, s);
        float alpha = mw > -1e29f ? __expf(mw - mn) : 0.f;
        float ex = __expf(s - mn);
        lw = fmaf(lw, alpha, ex); mw = mn;
        ov[0] = fmaf(ov[0], alpha, ex * bf(vu.x & 0xffffu)); ov[1] = fmaf(ov[1], alpha, ex * bf(vu.x >> 16));
        ov[2] = fmaf(ov[2], alpha, ex * bf(vu.y & 0xffffu)); ov[3] = fmaf(ov[3], alpha, ex * bf(vu.y >> 16));
        ov[4] = fmaf(ov[4], alpha, ex * bf(vu.z & 0xffffu)); ov[5] = fmaf(ov[5], alpha, ex * bf(vu.z >> 16));
        ov[6] = fmaf(ov[6], alpha, ex * bf(vu.w & 0xffffu)); ov[7] = fmaf(ov[7], alpha, ex * bf(vu.w >> 16));
    }
    if (l == 0) { sh_m[w] = mw; sh_l[w] = lw; }
    *(float4*)(&sh_o[w][l * 8]) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(ov[4], ov[5], ov[6], ov[7]);
    __syncthreads();
    float mg_loc = -INFINITY_F;
    for (int i = 0; i < 8; i++) mg_loc = fmaxf(mg_loc, sh_m[i]);
    float lg_loc = 0.f, val_loc = 0.f;
    for (int i = 0; i < 8; i++) {
        float sc = sh_m[i] > -1e29f ? __expf(sh_m[i] - mg_loc) : 0.f;
        lg_loc += sh_l[i] * sc; val_loc += sh_o[i][t] * sc;
    }
    float o_loc = lg_loc > 0.f ? (val_loc / lg_loc) : 0.f;
    float lse_loc = lg_loc > 0.f ? (mg_loc + __logf(lg_loc)) : -1e30f;

    // Recompute q_bank and (o_bnk, lse_bnk)
    const float* aq_h = lora_q_a + (size_t)h * MES_RANK * HD;
    const float* bq_h = lora_q_b + (size_t)h * HD * MES_RANK;
    for (int rc = 0; rc < 4; ++rc) {
        int r_idx = w * 4 + rc;
        const float* a_row = aq_h + (size_t)r_idx * HD;
        float dot = 0.f;
        for (int k = 0; k < 8; ++k) dot += q[l * 8 + k] * a_row[l * 8 + k];
        dot = warp_sum(dot);
        if (l == 0) r_sh[r_idx] = dot;
    }
    __syncthreads();
    float dq_f = 0.f;
    for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) dq_f += bq_h[(size_t)t * MES_RANK + r_idx] * r_sh[r_idx];
    qb_sh[t] = q[t] + dq_f;
    __syncthreads();

    float4 qba = *(const float4*)(qb_sh + l * 8), qbb = *(const float4*)(qb_sh + l * 8 + 4);
    int bcap = (meta[6] > 0) ? meta[6] : MES_BANK_CAP;
    const float* my_lbm = log_bmass + (size_t)kh * bcap;
    float mb = -INFINITY_F, lb = 0.f;
    float ob[8] = {};
    for (int idx = w; idx < act; idx += 8) {
        size_t kvb = ((size_t)(MES_BANK_OFF + idx) * NKV + kh) * HD + l * 8;
        uint4 ku = *((const uint4*)(kc + kvb)), vu = *((const uint4*)(vc + kvb));
        float s = bf(ku.x & 0xffffu) * qba.x + bf(ku.x >> 16) * qba.y + bf(ku.y & 0xffffu) * qba.z + bf(ku.y >> 16) * qba.w
                + bf(ku.z & 0xffffu) * qbb.x + bf(ku.z >> 16) * qbb.y + bf(ku.w & 0xffffu) * qbb.z + bf(ku.w >> 16) * qbb.w;
        s = warp_sum(s) * 0.0625f + fminf(my_lbm[idx], 0.0f);
        float mn = fmaxf(mb, s);
        float alpha = mb > -1e29f ? __expf(mb - mn) : 0.f;
        float ex = __expf(s - mn);
        lb = fmaf(lb, alpha, ex); mb = mn;
        ob[0] = fmaf(ob[0], alpha, ex * bf(vu.x & 0xffffu)); ob[1] = fmaf(ob[1], alpha, ex * bf(vu.x >> 16));
        ob[2] = fmaf(ob[2], alpha, ex * bf(vu.y & 0xffffu)); ob[3] = fmaf(ob[3], alpha, ex * bf(vu.y >> 16));
        ob[4] = fmaf(ob[4], alpha, ex * bf(vu.z & 0xffffu)); ob[5] = fmaf(ob[5], alpha, ex * bf(vu.z >> 16));
        ob[6] = fmaf(ob[6], alpha, ex * bf(vu.w & 0xffffu)); ob[7] = fmaf(ob[7], alpha, ex * bf(vu.w >> 16));
    }
    __syncthreads();
    if (l == 0) { sh_m[w] = mb; sh_l[w] = lb; }
    *(float4*)(&sh_o[w][l * 8]) = make_float4(ob[0], ob[1], ob[2], ob[3]);
    *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(ob[4], ob[5], ob[6], ob[7]);
    __syncthreads();
    float mg_bnk = -INFINITY_F;
    for (int i = 0; i < 8; i++) mg_bnk = fmaxf(mg_bnk, sh_m[i]);
    float lg_bnk = 0.f, val_bnk = 0.f;
    for (int i = 0; i < 8; i++) {
        float sc = sh_m[i] > -1e29f ? __expf(sh_m[i] - mg_bnk) : 0.f;
        lg_bnk += sh_l[i] * sc; val_bnk += sh_o[i][t] * sc;
    }
    if (lg_bnk <= 0.f || mg_bnk <= -1e25f) return;
    float o_bnk = val_bnk / lg_bnk;
    float lse_bnk = mg_bnk + __logf(lg_bnk);
    float gglb = gate_stage[(size_t)b * 20 + 4 + h];
    float w_bank = sigm_exact(lse_bnk - lse_loc + gglb);

    float g_sig = sigm(qg[(size_t)b * qg_stride + h * 2 * HD + HD + t]);
    size_t y_idx = ((size_t)b * NH + h) * HD + t;
    float d_wo_u = d_y_wo[y_idx] * g_sig;
    float d_lo_u = d_y_lora[y_idx] * g_sig;
    float d_tot_u = d_wo_u + d_lo_u;
    float d_ob_t = w_bank * d_tot_u;
    do_bnk_sh[t] = d_ob_t;

    float dw_part = d_tot_u * o_bnk - d_wo_u * o_loc;
    float dw_bank = block_sum(dw_part);
    float d_diff = dw_bank * w_bank * (1.0f - w_bank);
    float dot_do_ob = block_sum(d_ob_t * o_bnk);

    // Accumulate d_w_gglb (row 4 + h) and d_b_gglb
    const float* xb = xin + (size_t)b * D;
    float* dw_gg = d_w_gates + (size_t)(4 + h) * D;
    for (int j = t; j < D; j += 256) {
        atomicAdd(&dw_gg[j], d_diff * xb[j]);
    }
    if (t == 0) atomicAdd(&d_b_gates[4 + h], d_diff);

    // Backprop through bank softmax -> d_q_bank, d_bk_slot, d_bv_slot, d_lbm_slot
    float4 do_a = *(const float4*)(do_bnk_sh + l * 8);
    float4 do_b = *(const float4*)(do_bnk_sh + l * 8 + 4);
    float dqb_acc[8] = {};
    for (int idx = w; idx < act; idx += 8) {
        size_t kvb = ((size_t)(MES_BANK_OFF + idx) * NKV + kh) * HD + l * 8;
        uint4 ku = *((const uint4*)(kc + kvb)), vu = *((const uint4*)(vc + kvb));
        float k0 = bf(ku.x & 0xffffu), k1 = bf(ku.x >> 16), k2 = bf(ku.y & 0xffffu), k3 = bf(ku.y >> 16);
        float k4 = bf(ku.z & 0xffffu), k5 = bf(ku.z >> 16), k6 = bf(ku.w & 0xffffu), k7 = bf(ku.w >> 16);
        float v0 = bf(vu.x & 0xffffu), v1 = bf(vu.x >> 16), v2 = bf(vu.y & 0xffffu), v3 = bf(vu.y >> 16);
        float v4 = bf(vu.z & 0xffffu), v5 = bf(vu.z >> 16), v6 = bf(vu.w & 0xffffu), v7 = bf(vu.w >> 16);

        float s = warp_sum(k0 * qba.x + k1 * qba.y + k2 * qba.z + k3 * qba.w
                         + k4 * qbb.x + k5 * qbb.y + k6 * qbb.z + k7 * qbb.w) * 0.0625f + fminf(my_lbm[idx], 0.0f);
        float p = __expf(s - lse_bnk);
        float do_dot_v = warp_sum(do_a.x * v0 + do_a.y * v1 + do_a.z * v2 + do_a.w * v3
                                + do_b.x * v4 + do_b.y * v5 + do_b.z * v6 + do_b.w * v7);
        float ds = p * (do_dot_v - dot_do_ob + d_diff);
        float ds_sc = ds * 0.0625f;

        dqb_acc[0] += ds_sc * k0; dqb_acc[1] += ds_sc * k1; dqb_acc[2] += ds_sc * k2; dqb_acc[3] += ds_sc * k3;
        dqb_acc[4] += ds_sc * k4; dqb_acc[5] += ds_sc * k5; dqb_acc[6] += ds_sc * k6; dqb_acc[7] += ds_sc * k7;

        if (d_bk_slot && d_bv_slot && d_lbm_slot) {
            size_t sl = ((size_t)kh * bcap + idx) * HD + l * 8;
            atomicAdd(&d_bk_slot[sl + 0], ds_sc * qba.x); atomicAdd(&d_bk_slot[sl + 1], ds_sc * qba.y);
            atomicAdd(&d_bk_slot[sl + 2], ds_sc * qba.z); atomicAdd(&d_bk_slot[sl + 3], ds_sc * qba.w);
            atomicAdd(&d_bk_slot[sl + 4], ds_sc * qbb.x); atomicAdd(&d_bk_slot[sl + 5], ds_sc * qbb.y);
            atomicAdd(&d_bk_slot[sl + 6], ds_sc * qbb.z); atomicAdd(&d_bk_slot[sl + 7], ds_sc * qbb.w);
            atomicAdd(&d_bv_slot[sl + 0], p * do_a.x);    atomicAdd(&d_bv_slot[sl + 1], p * do_a.y);
            atomicAdd(&d_bv_slot[sl + 2], p * do_a.z);    atomicAdd(&d_bv_slot[sl + 3], p * do_a.w);
            atomicAdd(&d_bv_slot[sl + 4], p * do_b.x);    atomicAdd(&d_bv_slot[sl + 5], p * do_b.y);
            atomicAdd(&d_bv_slot[sl + 6], p * do_b.z);    atomicAdd(&d_bv_slot[sl + 7], p * do_b.w);
            if (l == 0) atomicAdd(&d_lbm_slot[(size_t)kh * bcap + idx], ds);
        }
    }
    __syncthreads();
    *(float4*)(&sh_o[w][l * 8]) = make_float4(dqb_acc[0], dqb_acc[1], dqb_acc[2], dqb_acc[3]);
    *(float4*)(&sh_o[w][l * 8 + 4]) = make_float4(dqb_acc[4], dqb_acc[5], dqb_acc[6], dqb_acc[7]);
    __syncthreads();

    float dqb_t = 0.f;
    for (int i = 0; i < 8; ++i) dqb_t += sh_o[i][t];
    dq_bnk_sh[t] = dqb_t;
    __syncthreads();

    // Accumulate d_lora_q_b[h, t, r] += dqb_t * r_sh[r], and d_lora_q_a[h, r, t] += (dq_bnk @ B_q[:, r]) * q[t]
    float* dbq_h = d_lora_q_b + (size_t)h * HD * MES_RANK;
    for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
        atomicAdd(&dbq_h[(size_t)t * MES_RANK + r_idx], dqb_t * r_sh[r_idx]);
    }
    __shared__ float dr_sh[MES_RANK];
    for (int rc = 0; rc < 4; ++rc) {
        int r_idx = w * 4 + rc;
        float acc = 0.f;
        for (int k = 0; k < 8; ++k) {
            int dd = l * 8 + k;
            acc += dq_bnk_sh[dd] * bq_h[(size_t)dd * MES_RANK + r_idx];
        }
        acc = warp_sum(acc);
        if (l == 0) dr_sh[r_idx] = acc;
    }
    __syncthreads();
    float* daq_h = d_lora_q_a + (size_t)h * MES_RANK * HD;
    for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
        atomicAdd(&daq_h[(size_t)r_idx * HD + t], dr_sh[r_idx] * q[t]);
    }
}

// Saves single-layer chunk forward activations into per-token training tape at `pos0 = *pp + pos_off`.
// Grid: n, Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_train_save_tape(
    const float* xin, const bf16* kc, const bf16* vc,
    const float* qs_save, const float* gate_stage,
    const int* pp, int pos_off,
    float* xin_tape, float* k_raw_tape, float* v_raw_tape,
    float* q_grp_tape, float* gate_tape) {
    int b = blockIdx.x, tid = threadIdx.x;
    int p = *pp + pos_off + b;
    for (int d = tid; d < D; d += 256) {
        xin_tape[(size_t)p * D + d] = xin[(size_t)b * D + d];
    }
    if (tid < 20) {
        gate_tape[(size_t)p * 20 + tid] = gate_stage[(size_t)b * 20 + tid];
    }
    for (int kh = 0; kh < NKV; ++kh) {
        size_t stg_off = ((size_t)(MES_STAGE_OFF + b) * NKV + kh) * HD + tid;
        size_t tp_off = ((size_t)p * NKV + kh) * HD + tid;
        k_raw_tape[tp_off] = bf(kc[stg_off]);
        v_raw_tape[tp_off] = bf(vc[stg_off]);
        float qm = 0.f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            qm += qs_save[((size_t)b * NH + (kh * 8 + g)) * HD + tid];
        }
        q_grp_tape[tp_off] = qm * 0.125f;
    }
}

// Analytic backward from bank slot gradients (d_bk_slot, d_bv_slot, d_lbm_slot) to evicted tokens `p in 0..bank_end-1`:
// accumulates gradients into d_lora_k_{a,b}, d_lora_v_{a,b}, d_w_gates[0..4] (beta & ks), and d_b_gates[0..4]!
// Grid: (NKV, bank_end), Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_train_bwd_kv_gates(
    const float* d_bk_slot, const float* d_bv_slot, const float* d_lbm_slot,
    const float* bk_f32, const float* bv_f32, const float* bmass,
    const int* slot_epoch, const int* tok_slot, const int* tok_epoch,
    const float* xin_tape, const float* k_raw_tape, const float* v_raw_tape,
    const float* q_grp_tape, const float* gate_tape,
    const float* lora_k_a, const float* lora_k_b,
    const float* lora_v_a, const float* lora_v_b,
    float* d_lora_k_a, float* d_lora_k_b,
    float* d_lora_v_a, float* d_lora_v_b,
    float* d_w_gates, float* d_b_gates,
    int bank_cap) {
    __shared__ float s_ksh[HD];
    __shared__ float s_vrw[HD];
    __shared__ float s_dkad[HD];
    __shared__ float s_dvad[HD];
    __shared__ float s_rk[MES_RANK];
    __shared__ float s_rv[MES_RANK];
    __shared__ float s_drk[MES_RANK];
    __shared__ float s_drv[MES_RANK];

    int bcap = (bank_cap > 0) ? bank_cap : MES_BANK_CAP;
    int kh = blockIdx.x, p = blockIdx.y;
    int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    int m = tok_slot[(size_t)p * NKV + kh];
    int ep = tok_epoch[(size_t)p * NKV + kh];
    if (m < 0 || m >= bcap) return;
    if (ep <= 0 || ep != slot_epoch[(size_t)kh * bcap + m]) return;

    float bm = bmass[(size_t)kh * bcap + m];
    if (bm <= 1e-12f) return;

    float beta_raw = gate_tape[(size_t)p * 20 + kh];
    float b_log = fminf(fmaxf(beta_raw, -4.0f), 4.0f);
    float alpha = expf(b_log) / bm;

    size_t tp_off = ((size_t)p * NKV + kh) * HD + tid;
    float kr = k_raw_tape[tp_off];
    float vr = v_raw_tape[tp_off];
    float prev_q = (p > 0) ? q_grp_tape[((size_t)(p - 1) * NKV + kh) * HD + tid] : 0.0f;
    float ks_raw = gate_tape[(size_t)p * 20 + 2 + kh];
    float sig_ks = sigm_exact(ks_raw);
    float sn = 0.0f, cs = 1.0f;
    float ksh = kr;
    if (p > 0) {
        sincosf(1.5707963268f * sig_ks, &sn, &cs);
        ksh = cs * kr + sn * prev_q;
    }
    s_ksh[tid] = ksh;
    s_vrw[tid] = vr;
    __syncthreads();

    const float* lka = lora_k_a + (size_t)kh * MES_RANK * HD;
    const float* lkb = lora_k_b + (size_t)kh * HD * MES_RANK;
    const float* lva = lora_v_a + (size_t)kh * MES_RANK * HD;
    const float* lvb = lora_v_b + (size_t)kh * HD * MES_RANK;

    for (int rc = 0; rc < 4; ++rc) {
        int r_idx = w * 4 + rc;
        const float* ak_r = lka + (size_t)r_idx * HD;
        const float* av_r = lva + (size_t)r_idx * HD;
        float dk = 0.f, dv = 0.f;
        for (int k = 0; k < 8; ++k) {
            int dd = l * 8 + k;
            dk += s_ksh[dd] * ak_r[dd];
            dv += s_vrw[dd] * av_r[dd];
        }
        dk = warp_sum(dk);
        dv = warp_sum(dv);
        if (l == 0) { s_rk[r_idx] = dk; s_rv[r_idx] = dv; }
    }
    __syncthreads();

    float kad = ksh, vad = vr;
    for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
        kad += lkb[(size_t)tid * MES_RANK + r_idx] * s_rk[r_idx];
        vad += lvb[(size_t)tid * MES_RANK + r_idx] * s_rv[r_idx];
    }

    size_t sl_off = ((size_t)kh * bcap + m) * HD + tid;
    float dbk = d_bk_slot[sl_off];
    float dbv = d_bv_slot[sl_off];
    float dlbm = d_lbm_slot[(size_t)kh * bcap + m];
    float bkm = bk_f32[sl_off];
    float bvm = bv_f32[sl_off];

    float d_kad = alpha * dbk;
    float d_vad = alpha * dbv;
    s_dkad[tid] = d_kad;
    s_dvad[tid] = d_vad;

    float beta_dot = block_sum(dbk * (kad - bkm) + dbv * (vad - bvm));
    float dlbm_eff = (bm < 1.0f) ? dlbm : 0.0f;
    float d_beta = (beta_raw > -4.0f && beta_raw < 4.0f) ? (alpha * (dlbm_eff + beta_dot)) : 0.0f;

    const float* xp = xin_tape + (size_t)p * D;
    if (d_beta != 0.0f) {
        float* dw_b = d_w_gates + (size_t)kh * D;
        for (int j = tid; j < D; j += 256) {
            atomicAdd(&dw_b[j], d_beta * xp[j]);
        }
        if (tid == 0) atomicAdd(&d_b_gates[kh], d_beta);
    }

    float* dlkb = d_lora_k_b + (size_t)kh * HD * MES_RANK;
    float* dlvb = d_lora_v_b + (size_t)kh * HD * MES_RANK;
    for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
        atomicAdd(&dlkb[(size_t)tid * MES_RANK + r_idx], d_kad * s_rk[r_idx]);
        atomicAdd(&dlvb[(size_t)tid * MES_RANK + r_idx], d_vad * s_rv[r_idx]);
    }
    __syncthreads();

    for (int rc = 0; rc < 4; ++rc) {
        int r_idx = w * 4 + rc;
        float ak_acc = 0.f, av_acc = 0.f;
        for (int k = 0; k < 8; ++k) {
            int dd = l * 8 + k;
            ak_acc += s_dkad[dd] * lkb[(size_t)dd * MES_RANK + r_idx];
            av_acc += s_dvad[dd] * lvb[(size_t)dd * MES_RANK + r_idx];
        }
        ak_acc = warp_sum(ak_acc);
        av_acc = warp_sum(av_acc);
        if (l == 0) { s_drk[r_idx] = ak_acc; s_drv[r_idx] = av_acc; }
    }
    __syncthreads();

    float* dlka = d_lora_k_a + (size_t)kh * MES_RANK * HD;
    float* dlva = d_lora_v_a + (size_t)kh * MES_RANK * HD;
    float d_ksh = d_kad;
    for (int r_idx = 0; r_idx < MES_RANK; ++r_idx) {
        atomicAdd(&dlka[(size_t)r_idx * HD + tid], s_drk[r_idx] * ksh);
        atomicAdd(&dlva[(size_t)r_idx * HD + tid], s_drv[r_idx] * vr);
        d_ksh += lka[(size_t)r_idx * HD + tid] * s_drk[r_idx];
    }

    if (p > 0) {
        float d_theta = block_sum(d_ksh * (-sn * kr + cs * prev_q));
        float d_ks = d_theta * 1.5707963268f * sig_ks * (1.0f - sig_ks);
        if (d_ks != 0.0f) {
            float* dw_ks = d_w_gates + (size_t)(2 + kh) * D;
            for (int j = tid; j < D; j += 256) {
                atomicAdd(&dw_ks[j], d_ks * xp[j]);
            }
            if (tid == 0) atomicAdd(&d_b_gates[2 + kh], d_ks);
        }
    }
}

// Fast exact FP32 online log-softmax NLL over 248,320-vocab logits: out_nll[b] = logsumexp(logits[b]) - logits[b, targets[b]].
// Grid: n, Block: 256
extern "C" __global__ void __launch_bounds__(256) mes_eval_nll_rows(
    const float* logits, const unsigned* targets, float* out_nll) {
    __shared__ float sh_m[8], sh_l[8];
    int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const float* row = logits + (size_t)b * VOCAB;
    float m = -INFINITY_F, s = 0.f;
    for (int i = tid; i < VOCAB; i += 256) {
        float v = row[i];
        float mn = fmaxf(m, v);
        s = s * (m > -1e29f ? expf(m - mn) : 0.f) + expf(v - mn);
        m = mn;
    }
    // Warp reduce (m, s)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_xor_sync(0xffffffffu, m, off);
        float so = __shfl_xor_sync(0xffffffffu, s, off);
        float mn = fmaxf(m, mo);
        s = s * (m > -1e29f ? expf(m - mn) : 0.f) + so * (mo > -1e29f ? expf(mo - mn) : 0.f);
        m = mn;
    }
    if (l == 0) { sh_m[w] = m; sh_l[w] = s; }
    __syncthreads();
    if (tid == 0) {
        float gm = -INFINITY_F;
        for (int i = 0; i < 8; ++i) gm = fmaxf(gm, sh_m[i]);
        float gs = 0.f;
        for (int i = 0; i < 8; ++i) {
            gs += sh_l[i] * (sh_m[i] > -1e29f ? expf(sh_m[i] - gm) : 0.f);
        }
        float lse = gm + logf(gs);
        unsigned tgt = targets[b];
        out_nll[b] = (tgt < (unsigned)VOCAB) ? (lse - row[tgt]) : 0.f;
    }
}
