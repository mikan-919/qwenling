//! GPU (CUDA sm_120) 極限最適化版の順伝播。
//! - 重みはロード時にコアレスド平面/タイル (S8_K, S6_K 8行ワープタイル, MoE S1.5/S2_E8P/S3_K/S4_K) に並列再配置
//! - GDN 状態は 256 スレッド・レジスタ常駐 float4 で更新し、snap バッファ (503 MB) を撤廃
//! - Full Attention の KV キャッシュは BF16 (42 MB)
//! - 埋め込み表 (520 MB) と CPU-GPU I/O は Mapped Pinned Host Memory (VRAM 0 B, zero-sync spin-wait)
//! - PLE 表 (11.5 GB) は _mm_prefetch 先読み付きゼロスレッド起動コストの直接デコード
//! - 全カーネルを PDL (Programmatic Dependent Launch) + L2 Prefetch + CUDA Graph + 即時 WDDM フラッシュで駆動

use crate::model::{self, D, HC, HCD, MAX_CTX, Mixer, VOCAB, Weights};
use crate::strata::{self, Mat};
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaStream, result, sys};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use rayon::prelude::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

pub(crate) type P = u64; // デバイスのポインタ

/// 1回にまとめて処理する行の上限 (decode / verify: gpu.cu の NB)
pub const NB: usize = 8;
/// Prefill の 1 チャンク最大トークン数 (1024 で 10.3 GB 重み読み出しと起動コストをさらに半減!)
pub const PF: usize = 1024;
/// PF=1024 & PF_MT=32 時の MoE チャンクタスクリスト上限 (厳密上限 = 248 + PF/4 = 504 <= 512)
const MAX_PF_TASKS: usize = 512;
const GDN_STATE: usize = 32 * 128 * 128; // 1層の GDN の状態 (f32 の数)

// Mapped Host Memory (Hio) のバイトオフセット (64B キャッシュライン境界で分離)
const HIO_TOKS: usize = 0;
const HIO_POS: usize = PF * 4;
const HIO_KEEP: usize = HIO_POS + 4;
const HIO_ANCHOR: usize = HIO_KEEP + 4;
const HIO_DPOS: usize = HIO_ANCHOR + 4;
const HIO_PLE: usize = (HIO_DPOS + 4).next_multiple_of(64);
const HIO_AM: usize = HIO_PLE + PF * D * 4;
const HIO_DRAFTS: usize = HIO_AM + 64;
const HIO_FLAG: usize = HIO_DRAFTS + 64;
const HIO_SIZE: usize = HIO_FLAG + 64;

const MAX_STAMPS: usize = 16384;

const KERNELS: &[&str] = &[
    "stamp",
    "signal_done",
    "embed_h_init",
    "embed_one",
    "fwht",
    "fwht_quant_q8",
    "rms_fwht_hc",
    "rms_group",
    "mv_s8k_n1",
    "mv_s8k_n1_inj",
    "mv_s8k_n1_swiglu",
    "mv_s8k_n1_lm",
    "mv_s8k_tc",
    "mv_s8k_tc_inj",
    "mv_s8k_tc_swiglu",
    "mv_s8k_tc_lm",
    "mv_s8k_pf",
    "mv_s8k_pf_inj",
    "mv_s8k_pf_swiglu",
    "unpack_argmax",
    "hc_down_inj_n1",
    "hc_down_inj_tc",
    "hc_down_inj_pf",
    "hc_t1_reduce_fwht_pf",
    "hc_up_mix_n1",
    "hc_up_mix_tc",
    "hc_up_mix_pf",
    "gdn_qkvz_s6_n1",
    "gdn_qkvz_s6_tc",
    "gdn_qkvz_s6_pf",
    "gdn_ab_bf16",
    "gdn_ab_bf16_pf",
    "gdn_step_reg",
    "gdn_commit_reg",
    "gdn_pf_wy",
    "gdn_pf_state_tc",
    "qk_prep_bf16",
    "attn_bf16_fwht",
    "attn_prefill_tc",
    "dr_attn_bf16",
    "router_topk_n1",
    "router_topk_sort",
    "router_gemm_pf",
    "router_topk_pf",
    "router_sort_pf",
    "router_topk_sort_pf",
    "moe_gu_n1",
    "moe_gu_t",
    "moe_gu_pf",
    "moe_dn_n1",
    "moe_dn_t",
    "moe_dn_pf",
    "moe_finish_inject",
    "ple_gate",
    "ple_conv",
    "ple_commit",
    "quant_rows_bf16",
    "mv_fp8_n1",
    "mv_fp8_tc",
    "mv_fp8_tc_add",
    "mv_fp8_tc_swiglu",
    "quant_rows_bf16_q4",
    "mv_q4_n1",
    "mv_q4_tc",
    "mv_q4_tc_add",
    "mv_q4_tc_swiglu",
    "swiglu",
    "add2",
    "add3",
    "select_row",
    "dr_init",
    "dr_qk",
    "dr_cattn_bf16",
    "build_lm_q1",
    "build_lm_q1_t",
    "build_lm_q2",
    "quant_x_lm",
    "quant_x_lm_bp6",
    "quant_x_lm_dyn",
    "lm_q1_topk",
    "lm_q1_topk_batch",
    "lm_q1_dyn_topk",
    "lm_q2_topk",
    "lm_q2_topk_batch",
    "lm_s8k_rescore",
    "lm_s8k_rescore_mt",
];

pub(crate) trait Arg {
    fn bits(self) -> u64;
}
impl Arg for u64 {
    fn bits(self) -> u64 {
        self
    }
}
impl Arg for i32 {
    fn bits(self) -> u64 {
        self as u32 as u64
    }
}
impl Arg for u32 {
    fn bits(self) -> u64 {
        self as u64
    }
}
impl Arg for usize {
    fn bits(self) -> u64 {
        self as u32 as u64
    }
}
impl Arg for f32 {
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
}

macro_rules! k {
    ($g:expr, $name:expr, $grid:expr, $block:expr, $smem:expr; $($a:expr),* $(,)?) => {
        $g.launch($name, $grid, $block as u32, $smem as u32, &[$(Arg::bits($a)),*])
    };
}

#[path = "dfly.rs"]
mod dfly;

/// コアレスド再配置済み S8_K 行列
#[derive(Clone, Copy)]
pub(super) struct MatS8 {
    pub(super) q: P,
    pub(super) eff: P,
    pub(super) logical_rows: usize,
    pub(super) padded_rows: usize,
    pub(super) cols: usize,
}

/// 32 行タイル再配置済み S6_K 行列 (cols = 2048)
#[derive(Clone, Copy)]
struct MatS6 {
    p: P,
    rows: usize,
}

struct GHyper {
    norm: P,
    down_inj: MatS8, // [260, 8192] (out_hc は [256, 8192])
    up: MatS8,       // [8192, 256] (4本インターリーブ済み)
    has_inj: bool,
}

enum GMixer {
    Gdn {
        qkvz: MatS6, // [12288, 2048] (qkv 8192 + z 4096)
        ab: P,       // BF16 [64, 2048] (a 32 + b 32)
        out: MatS8,  // [2048, 4096]
        a_neg: P,
        dt_bias: P,
        conv: P,
        norm: P,
        hist: P, // [8192][3] f32
        s: P,    // [GDN_STATE] f32 (snap なし！)
        raw: P,  // [NB][8192] f32 (commit まで保持)
        ga: P,   // [NB][32] f32 (commit まで保持)
        gb: P,   // [NB][32] f32 (commit まで保持)
    },
    Attn {
        qkv: MatS8, // [9216, 2048] (q 8192 + k 512 + v 512)
        o: MatS8,   // [2048, 4096]
        q_norm: P,
        k_norm: P,
        kc: P, // [MAX_CTX][512] bf16
        vc: P, // [MAX_CTX][512] bf16
    },
}

struct GPle {
    key: MatS8,
    value: MatS8,
    conv: P,
    norm_key: P,
    norm_query: P,
    norm_conv: P,
    hist: P,
    gvn: P, // [NB][HCD]
}

struct GLayer {
    attn_hc: GHyper,
    mlp_hc: GHyper,
    mixer: GMixer,
    router_sg: P, // BF16 [257, 2048] (router 256 + shared_expert_gate 1)
    sh_gu: MatS8, // [1024, 2048] (gate/up 交互)
    sh_dn: MatS8, // [2048, 512]
    ple: Option<GPle>,
}

/// 作業用バッファ (Prefill の PF=1024 行分まで確保し、Decode の NB=8 でも共用する)
pub(super) struct Bufs {
    h: P,
    hn: P,
    xr: P,
    t1: P,
    t2: P,
    t3: P, // [PF][D] (sh_dn 専用; ple query は hn, attn qs は t2 を共用)
    pub(super) xin: P,
    inj: P,
    inj_part: P, // [4][PF][HC]
    big: P,      // [PF][9216] (Attn qkv & Prefill GDN raw 共用)
    z: P,        // [PF][4096]
    xq: P,       // [PF][D/4] u32
    xss: P,      // [PF][D/64] float2
    act: P,      // [PF*8][512] f32
    aq: P,       // [PF*8][FF/4] u32
    ass: P,      // [PF*8][FF/64] float2
    yd: P,       // [PF*8][D] f32
    ids: P,      // [PF*8] i32
    wts: P,      // [PF*8] f32
    sg: P,       // [PF] f32
    order: P,    // [PF*8] i32
    off: P,      // [257] i32
    act_list: P, // [NB*8] i32 (Decode 専用)
    act_cnt: P,  // [1] i32
    task_e: P,   // [MAX_PF_TASKS] i32 (Prefill MoE 負荷分散タスクリスト)
    task_beg: P, // [MAX_PF_TASKS] i32
    task_cnt: P, // [MAX_PF_TASKS] i32
    ntasks: P,   // [1] i32
    done: P,     // [1] u32
    gdn_done: P, // [40][16] u32 (gdn_commit_reg の hk ごと完了カウンタ)
    part: P,     // [4 * NB * 257] f32 (Decode router 専用)
    best: P,     // [NB] u64
    lm_xq: P,    // [NB][D/4] u32 (Target lm_head 量子化入力)
    lm_qsum: P,  // [NB] f32
    cand_v: P,   // [NB][288] f32
    cand_i: P,   // [NB][288] i32
    logits: P,   // [NB][VOCAB] (QWENLING_TF 時のみ確保)
    am: P,       // [NB] i32
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TargetLmMode {
    Q1,
    Q2,
    Exact,
}

pub struct Gpu {
    w: &'static Weights,
    stream: Arc<CudaStream>,
    f: HashMap<&'static str, CudaFunction>,
    pub(super) embed_dev: P,
    s15_lut: P,
    e8p_lut: P,
    exp_meta: P,
    layers: Vec<GLayer>,
    out_hc: GHyper,
    pub(super) lm_head: MatS8,
    pub(super) lm_mode: TargetLmMode,
    pub(super) lm_q: P,
    pub(super) lm_sc: P,
    pub(super) b: Bufs,
    // Mapped Host Memory
    hio_dev: P,
    hio_host: usize,
    ple_buf: Box<[f32]>,
    ple_rows: Box<[u64]>,
    pub pos: usize,
    ple_ctx: [u32; 2],
    last_keep: usize,
    // CUDA Graphs (グラフ本体と、QWENLING_STAMP=1 時のカーネル名列)
    step1_graph: Option<(CudaGraph, Vec<&'static str>)>,
    verify_graph: Option<(CudaGraph, Vec<&'static str>)>,
    commit_graph: Option<(CudaGraph, Vec<&'static str>)>,
    prefill_full_graph: Option<(CudaGraph, Vec<&'static str>)>,
    logits_graphs: HashMap<usize, (CudaGraph, Vec<&'static str>)>,
    dfly: Option<Box<dfly::Dfly>>,
    pub vram: usize,
    pub rounds: usize,
    pub prof: Option<RefCell<HashMap<String, f64>>>,
    // QWENLING_STAMP=1 / QWENLING_STAMP_PF=1 用
    stamp_enabled: bool,
    stamp_pf_enabled: bool,
    stamp_buf: P,
    stamping: Cell<bool>,
    stamp_names: RefCell<Vec<&'static str>>,
    stamp_totals: RefCell<HashMap<&'static str, (u64, usize)>>,
    pub verify_ns: u64,
    pub commit_draft_ns: u64,
    draft_has_stamp: bool,
    ple_ns: Cell<u64>,
    launch_ns: Cell<u64>,
    wait_ns: Cell<u64>,
    stamp_dtoh_ns: Cell<u64>,
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: POD スライスをバイト列として読むだけ
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// gpu.cu の 128-bit コンテンツハッシュで PTX をディスクキャッシュし、2 回目以降の起動で NVRTC (~4.5 秒) をスキップする
fn load_or_compile_ptx(src: &str, arch: &'static str) -> Ptx {
    if std::env::var_os("QWENLING_NO_PTX_CACHE").is_none() {
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        for &b in src.as_bytes().iter().chain(arch.as_bytes()) {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(b as u64 + 1);
            h2 ^= h2 >> 29;
        }
        let dir = std::env::var_os("XDG_CACHE_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
            .unwrap_or_else(std::env::temp_dir)
            .join("qwenling");
        let path = dir.join(format!("gpu_{arch}_{h1:016x}_{h2:016x}.ptx"));
        if let Ok(cached) = std::fs::read_to_string(&path) {
            return Ptx::from_src(cached);
        }
        let ptx = compile_ptx_with_opts(src, CompileOptions { arch: Some(arch), ..Default::default() })
            .unwrap_or_else(|e| panic!("CUDA カーネルのコンパイルに失敗: {e}"));
        if std::fs::create_dir_all(&dir).is_ok() {
            let tmp = dir.join(format!("gpu_{arch}_{h1:016x}_{h2:016x}.{}.tmp", std::process::id()));
            if std::fs::write(&tmp, ptx.to_src()).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
        return ptx;
    }
    compile_ptx_with_opts(src, CompileOptions { arch: Some(arch), ..Default::default() }).unwrap_or_else(|e| panic!("CUDA カーネルのコンパイルに失敗: {e}"))
}

/// GPU から直接読み書きできるページ固定の主記憶を確保する
fn mapped(bytes: usize, zero: bool) -> (P, usize) {
    // SAFETY: DEVICEMAP で確保した領域の GPU 側ポインタを取得する。プロセス終了まで解放しない
    unsafe {
        let h = result::malloc_host(bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP).unwrap_or_else(|e| panic!("主記憶を {bytes} B 固定できない: {e}"));
        if zero {
            std::ptr::write_bytes(h, 0, bytes);
        }
        let mut d: sys::CUdeviceptr = 0;
        sys::cuMemHostGetDevicePointer_v2(&mut d, h, 0).result().unwrap();
        (d, h as usize)
    }
}

/// ピン留めホストメモリによるダブルバッファ非同期 HtoD パイプライン
pub(super) struct Up {
    pub(super) stream: Arc<CudaStream>,
    pub(super) total: usize,
    slots: [*mut u8; 2],
    evs: [sys::CUevent; 2],
    used: [bool; 2],
    cap: usize,
    cur: usize,
}

impl Up {
    pub(super) fn new(stream: Arc<CudaStream>, stage_cap: usize) -> Self {
        let mut slots = [std::ptr::null_mut(); 2];
        let mut evs = [std::ptr::null_mut(); 2];
        if stage_cap > 0 {
            unsafe {
                for i in 0..2 {
                    slots[i] = result::malloc_host(stage_cap, 0).unwrap_or_else(|e| panic!("ピン留めステージング ({stage_cap} B) を確保できない: {e}")).cast();
                    sys::cuEventCreate(&mut evs[i], sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32).result().unwrap();
                }
            }
        }
        Self { stream, total: 0, slots, evs, used: [false; 2], cap: stage_cap, cur: 0 }
    }

    pub(super) fn acquire_slot(&mut self) -> (usize, &mut [u8]) {
        assert!(self.cap > 0);
        let s = self.cur;
        self.cur ^= 1;
        if self.used[s] {
            unsafe { sys::cuEventSynchronize(self.evs[s]).result().unwrap() };
            self.used[s] = false;
        }
        let slice = unsafe { std::slice::from_raw_parts_mut(self.slots[s], self.cap) };
        (s, slice)
    }

    pub(super) fn submit_slot(&mut self, s: usize, dst: P, len: usize) {
        if len == 0 {
            return;
        }
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(dst, self.slots[s] as *const c_void, len, self.stream.cu_stream()).result().unwrap();
            sys::cuEventRecord(self.evs[s], self.stream.cu_stream()).result().unwrap();
        }
        self.used[s] = true;
    }

    pub(super) fn alloc(&mut self, n: usize) -> P {
        let p = unsafe { result::malloc_sync(n.max(16)) }.unwrap_or_else(|e| panic!("VRAM を {n} バイト確保できない: {e}"));
        self.total += n;
        p
    }
    pub(super) fn zeros(&mut self, n: usize) -> P {
        let p = self.alloc(n);
        unsafe { result::memset_d8_async(p, 0, n.max(16), self.stream.cu_stream()) }.unwrap();
        p
    }
    pub(super) fn f4(&mut self, n: usize) -> P {
        self.zeros(n * 4)
    }
    pub(super) fn bytes(&mut self, src: &[u8]) -> P {
        let p = self.alloc(src.len());
        if self.cap == 0 {
            for (i, c) in src.chunks(256 << 20).enumerate() {
                unsafe { result::memcpy_htod_async(p + (i * (256 << 20)) as u64, c, self.stream.cu_stream()) }.unwrap();
            }
            self.stream.synchronize().unwrap();
            return p;
        }
        let mut off = 0usize;
        while off < src.len() {
            let len = (src.len() - off).min(self.cap);
            let (s, buf) = self.acquire_slot();
            if len >= (8 << 20) {
                let dst_addr = buf.as_mut_ptr() as usize;
                let src_chunk = &src[off..off + len];
                src_chunk.par_chunks(2 << 20).enumerate().for_each(|(ci, ch)| unsafe {
                    std::ptr::copy_nonoverlapping(ch.as_ptr(), (dst_addr + ci * (2 << 20)) as *mut u8, ch.len());
                });
            } else {
                buf[..len].copy_from_slice(&src[off..off + len]);
            }
            self.submit_slot(s, p + off as u64, len);
            off += len;
        }
        p
    }
    pub(super) fn f32s(&mut self, v: &[f32]) -> P {
        self.bytes(as_bytes(v))
    }
    fn s8(&mut self, mats: &[&Mat], interleave: usize) -> MatS8 {
        let (q, sc, logical_rows, padded_rows, cols) = strata::repack_s8(mats, interleave);
        MatS8 { q: self.bytes(&q), eff: self.bytes(&sc), logical_rows, padded_rows, cols }
    }
    fn s6(&mut self, mats: &[&Mat]) -> MatS6 {
        let (data, rows, _) = strata::repack_s6(mats);
        MatS6 { p: self.bytes(&data), rows }
    }
    fn bf16(&mut self, mats: &[&Mat]) -> P {
        let (data, _, _) = strata::repack_bf16(mats);
        self.bytes(&data)
    }
    fn hyper(&mut self, h: &model::Hyper) -> GHyper {
        let (down_inj, has_inj) = match &h.inject {
            Some(inj) => (self.s8(&[&h.down, inj], 1), true),
            None => (self.s8(&[&h.down], 1), false),
        };
        GHyper { norm: self.f32s(&h.norm), down_inj, up: self.s8(&[&h.up], 4), has_inj }
    }
}

impl Drop for Up {
    fn drop(&mut self) {
        if self.cap > 0 {
            unsafe {
                for i in 0..2 {
                    if self.used[i] {
                        let _ = sys::cuEventSynchronize(self.evs[i]);
                    }
                    let _ = sys::cuEventDestroy_v2(self.evs[i]);
                    let _ = result::free_host(self.slots[i].cast());
                }
            }
        }
    }
}

impl Gpu {
    pub fn new(w: Weights) -> Self {
        let w: &'static Weights = Box::leak(Box::new(w));
        let ctx = CudaContext::new(0).expect("GPU を開けない");
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let ptx = load_or_compile_ptx(include_str!("gpu.cu"), "sm_120");
        let module = ctx.load_module(ptx).unwrap();
        let f: HashMap<&'static str, CudaFunction> = KERNELS.iter().map(|&n| (n, module.load_function(n).unwrap())).collect();
        unsafe {
            sys::cuFuncSetAttribute(f["gdn_pf_wy"].cu_function(), sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 50176)
                .result()
                .unwrap();
            sys::cuFuncSetAttribute(f["gdn_pf_state_tc"].cu_function(), sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 86016)
                .result()
                .unwrap();
        }

        // embed_tokens (520 MB) を Mapped Pinned Host Memory に並列コピー (VRAM 0 B!)
        let Mat::Sk { code: 8, data: emb_raw, .. } = w.embed else { panic!("S8_K 以外の embed は未対応") };
        let (embed_dev, embed_host) = mapped(emb_raw.len(), false);
        emb_raw.par_chunks(4 << 20).enumerate().for_each(|(ci, ch)| unsafe {
            std::ptr::copy_nonoverlapping(ch.as_ptr(), (embed_host + ci * (4 << 20)) as *mut u8, ch.len());
        });

        let p = &w.pack;
        // Experts 40 層を層ごとにピン留めダブルバッファへ直接並列リパック & 非同期 HtoD パイプライン転送!
        let mut layer_sizes = Vec::with_capacity(model::N_LAYER);
        let mut total_exp_bytes = 0usize;
        let mut max_layer_sz = 0usize;
        for il in 0..model::N_LAYER {
            let mut sz = 0usize;
            for ex in &p.experts[il * 256..][..256] {
                sz += (2 * 512usize).next_multiple_of(16);
                sz += strata::exp_mat_bytes(ex.gu, 1024, D);
                sz += strata::exp_mat_bytes(ex.dn, D, 512);
            }
            layer_sizes.push(sz);
            max_layer_sz = max_layer_sz.max(sz);
            total_exp_bytes += sz;
        }
        let mut up = Up::new(stream.clone(), max_layer_sz.max(64 << 20));
        let s15_lut = up.bytes(as_bytes(&strata::build_s15_lut()));
        let e8p_lut = up.bytes(as_bytes(&strata::build_e8p_lut(&p.e8p)));

        let exp_base = up.alloc(total_exp_bytes);
        let mut all_metas: Vec<[u64; 4]> = Vec::with_capacity(model::N_LAYER * 256);
        let mut cur_off = 0u64;
        for (il, &sz) in layer_sizes.iter().enumerate() {
            let (slot, buf) = up.acquire_slot();
            let metas = strata::repack_expert_layer_into(p, il, &mut buf[..sz]);
            up.submit_slot(slot, exp_base + cur_off, sz);
            let layer_ptr = exp_base + cur_off;
            for m in metas {
                all_metas.push([layer_ptr + m[0], layer_ptr + m[1], layer_ptr + m[2], m[3]]);
            }
            cur_off += sz as u64;
        }
        let exp_meta = up.bytes(as_bytes(&all_metas));

        let layers = w
            .layers
            .iter()
            .map(|l| {
                let mixer = match &l.mixer {
                    Mixer::Gdn { qkv, z, a, b, out, a_neg, dt_bias, conv, norm } => GMixer::Gdn {
                        qkvz: up.s6(&[qkv, z]),
                        ab: up.bf16(&[a, b]),
                        out: up.s8(&[out], 1),
                        a_neg: up.f32s(a_neg),
                        dt_bias: up.f32s(dt_bias),
                        conv: up.f32s(conv),
                        norm: up.f32s(norm),
                        hist: up.f4(8192 * 3),
                        s: up.f4(GDN_STATE),
                        raw: up.f4(NB * 8192),
                        ga: up.f4(NB * 32),
                        gb: up.f4(NB * 32),
                    },
                    Mixer::Attn { q, k, v, o, q_norm, k_norm } => GMixer::Attn {
                        qkv: up.s8(&[q, k, v], 1),
                        o: up.s8(&[o], 1),
                        q_norm: up.f32s(q_norm),
                        k_norm: up.f32s(k_norm),
                        kc: up.zeros(MAX_CTX * 512 * 2), // BF16!
                        vc: up.zeros(MAX_CTX * 512 * 2), // BF16!
                    },
                };
                let ple = l.ple.as_ref().map(|q| GPle {
                    key: up.s8(&[&q.key], 1),
                    value: up.s8(&[&q.value], 1),
                    conv: up.f32s(&q.conv),
                    norm_key: up.f32s(&q.norm_key),
                    norm_query: up.f32s(&q.norm_query),
                    norm_conv: up.f32s(&q.norm_conv),
                    hist: up.f4(9 * HCD),
                    gvn: up.f4(NB * HCD),
                });
                // router [256, 2048] + shared_expert_gate [1, 2048] を BF16 結合
                let sg_u16: Vec<u16> = l.shared_gate.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
                let Mat::Bf16 { data: r_data, .. } = l.router else { panic!("BF16 router のみ対応") };
                let mut r_sg = Vec::with_capacity(r_data.len() + sg_u16.len() * 2);
                r_sg.extend_from_slice(r_data);
                r_sg.extend_from_slice(as_bytes(&sg_u16));
                GLayer {
                    attn_hc: up.hyper(&l.attn_hc),
                    mlp_hc: up.hyper(&l.mlp_hc),
                    mixer,
                    router_sg: up.bytes(&r_sg),
                    sh_gu: up.s8(&[&l.sh_gate, &l.sh_up], 2),
                    sh_dn: up.s8(&[&l.sh_down], 1),
                    ple,
                }
            })
            .collect();
        let out_hc = up.hyper(&w.out_hc);
        let lm_head = up.s8(&[&w.lm_head], 1);
        let lm_mode = match std::env::var("QWENLING_LM").ok().as_deref() {
            Some("1") | Some("q1") => TargetLmMode::Q1,
            Some("2") | Some("q2") => TargetLmMode::Q2,
            Some("exact") => TargetLmMode::Exact,
            _ if std::env::var_os("QWENLING_EXACT_LM").is_some() => TargetLmMode::Exact,
            _ => TargetLmMode::Q2,
        };
        let (lm_q, lm_sc) = match lm_mode {
            TargetLmMode::Q1 => (up.alloc(VOCAB * (D / 32) * 4), up.alloc(VOCAB * 4)),
            TargetLmMode::Q2 => (up.alloc(VOCAB * (D / 16) * 4), up.alloc(VOCAB * 4)),
            TargetLmMode::Exact => (0, 0),
        };
        let need_logits_buf = std::env::var_os("QWENLING_TF").is_some();
        // big/z/hn (Attn & GDN 専用) と yd/act/aq (MoE 専用) は生存期間が完全に排他なので単一プールでエイリアス共有する!
        let union_pool = up.f4(PF * (9216 + 4096 + HCD));
        let big = union_pool;
        let z = big + (PF * 9216 * 4) as u64;
        let hn = z + (PF * 4096 * 4) as u64;
        let yd = union_pool;
        let act = yd + (PF * 8 * D * 4) as u64;
        let aq = act + (PF * 8 * 512 * 4) as u64;
        let b = Bufs {
            h: up.f4(PF * HCD),
            hn,
            xr: up.f4(PF * HCD),
            t1: up.f4(PF * HCD),
            t2: up.f4(PF * HCD),
            t3: up.f4(PF * D),
            xin: up.f4(PF * D),
            inj: up.f4(PF * HC),
            inj_part: up.f4(4 * PF * HC),
            big,
            z,
            xq: up.f4(PF * (D / 4)),
            xss: up.f4(PF * (D / 64) * 2),
            act,
            aq,
            ass: up.f4(PF * 8 * (512 / 64) * 2),
            yd,
            ids: up.f4(PF * 8),
            wts: up.f4(PF * 8),
            sg: up.f4(PF),
            order: up.f4(PF * 8),
            off: up.f4(257),
            act_list: up.f4(NB * 8),
            act_cnt: up.f4(1),
            task_e: up.f4(MAX_PF_TASKS),
            task_beg: up.f4(MAX_PF_TASKS),
            task_cnt: up.f4(MAX_PF_TASKS),
            ntasks: up.f4(1),
            done: up.f4(1),
            gdn_done: up.zeros(40 * 16 * 4),
            part: up.f4(4 * NB * 257),
            best: up.zeros(NB * 8),
            lm_xq: up.f4(NB * (D / 4)),
            lm_qsum: up.f4(NB),
            cand_v: up.f4(NB * 288),
            cand_i: up.f4(NB * 288),
            logits: if need_logits_buf { up.f4(NB * VOCAB) } else { 0 },
            am: up.f4(NB),
        };
        let stamp_enabled = std::env::var_os("QWENLING_STAMP").is_some();
        let stamp_pf_enabled = std::env::var_os("QWENLING_STAMP_PF").is_some();
        let stamp_buf = if stamp_enabled || stamp_pf_enabled { up.zeros(MAX_STAMPS * 8) } else { 0 };
        let vram = up.total;
        drop(up);
        let (hio_dev, hio_host) = mapped(HIO_SIZE, true);
        let prof = std::env::var_os("QWENLING_PROF").map(|_| Default::default());
        let gpu = Self {
            w,
            stream: stream.clone(),
            f,
            embed_dev,
            s15_lut,
            e8p_lut,
            exp_meta,
            layers,
            out_hc,
            lm_head,
            lm_mode,
            lm_q,
            lm_sc,
            b,
            hio_dev,
            hio_host,
            ple_buf: vec![0f32; PF * D].into_boxed_slice(),
            ple_rows: vec![0u64; PF * 16].into_boxed_slice(),
            pos: 0,
            ple_ctx: [model::EOS; 2],
            last_keep: 1,
            step1_graph: None,
            verify_graph: None,
            commit_graph: None,
            prefill_full_graph: None,
            logits_graphs: HashMap::new(),
            dfly: None,
            vram,
            rounds: 0,
            prof,
            stamp_enabled,
            stamp_pf_enabled,
            stamp_buf,
            stamping: Cell::new(false),
            stamp_names: RefCell::new(vec![]),
            stamp_totals: RefCell::new(HashMap::new()),
            verify_ns: 0,
            commit_draft_ns: 0,
            draft_has_stamp: false,
            ple_ns: Cell::new(0),
            launch_ns: Cell::new(0),
            wait_ns: Cell::new(0),
            stamp_dtoh_ns: Cell::new(0),
        };
        match lm_mode {
            TargetLmMode::Q1 => {
                k!(&gpu, "build_lm_q1", VOCAB, 64, 0; gpu.lm_head.q, gpu.lm_head.eff, gpu.lm_q, gpu.lm_sc, VOCAB as i32, gpu.lm_head.padded_rows as i32);
            }
            TargetLmMode::Q2 => {
                k!(&gpu, "build_lm_q2", VOCAB, 128, 0; gpu.lm_head.q, gpu.lm_head.eff, gpu.lm_q, gpu.lm_sc, VOCAB as i32, gpu.lm_head.padded_rows as i32);
            }
            TargetLmMode::Exact => {}
        }
        stream.synchronize().unwrap();
        gpu
    }

    pub(super) fn launch(&self, name: &'static str, grid: impl Into<Grid>, block: u32, smem: u32, args: &[u64]) {
        let g: Grid = grid.into();
        let mut vals = [0u64; 16];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 16];
        let argc = args.len();
        debug_assert!(argc <= vals.len());
        vals[..argc].copy_from_slice(args);
        for i in 0..argc {
            ptrs[i] = (&mut vals[i] as *mut u64).cast();
        }
        let mut attr = sys::CUlaunchAttribute {
            id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value: sys::CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
        };
        let cfg = sys::CUlaunchConfig {
            gridDimX: g.0,
            gridDimY: g.1,
            gridDimZ: g.2,
            blockDimX: block,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: smem,
            hStream: self.stream.cu_stream(),
            attrs: &mut attr,
            numAttrs: 1,
        };
        let t = self.prof.as_ref().map(|_| {
            self.stream.synchronize().unwrap();
            std::time::Instant::now()
        });
        unsafe { sys::cuLaunchKernelEx(&cfg, self.f[name].cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        if let (Some(p), Some(t)) = (&self.prof, t) {
            self.stream.synchronize().unwrap();
            *p.borrow_mut().entry(name.to_owned()).or_default() += t.elapsed().as_secs_f64();
        }
        if name != "stamp" && self.stamping.get() {
            let idx = self.stamp_names.borrow().len();
            if idx + 1 < MAX_STAMPS {
                self.stamp_names.borrow_mut().push(name);
                self.launch("stamp", 1usize, 32, 0, &[self.stamp_buf, (idx + 1) as u64]);
            }
        }
    }

    fn hio_ptr<T>(&self, off: usize) -> *mut T {
        (self.hio_host + off) as *mut T
    }

    fn clear_flag(&self) {
        unsafe { std::ptr::write_volatile(self.hio_ptr::<u32>(HIO_FLAG), 0) };
        fence(Ordering::Release);
    }

    fn wait_flag(&self) {
        let t = (self.stamp_enabled || self.stamp_pf_enabled).then(std::time::Instant::now);
        while unsafe { std::ptr::read_volatile(self.hio_ptr::<u32>(HIO_FLAG)) } == 0 {
            std::hint::spin_loop();
        }
        fence(Ordering::Acquire);
        if let Some(t) = t {
            self.wait_ns.set(self.wait_ns.get() + t.elapsed().as_nanos() as u64);
        }
    }

    /// PLE n-gram 埋め込みを L1/L2 キャッシュ常駐の self.ple_buf[..n*D] へデコードする。
    /// n >= 32 (Prefill チャンク) では rayon で並列化し、Decode (n <= 8) ではスレッド起動コストを避けて直列実行する。
    fn decode_ple_into_buf(&mut self, toks: &[u32], mut ctx: [u32; 2], do_advise: bool) {
        let t = (self.stamp_enabled || self.stamp_pf_enabled).then(std::time::Instant::now);
        let n = toks.len();
        let total = n * 16;
        for (b, &tok) in toks.iter().enumerate() {
            let rows = self.w.ple_hash.rows(&ctx, tok);
            ctx = [ctx[1], tok];
            self.ple_rows[b * 16..][..16].copy_from_slice(&rows);
        }
        let tbl = &self.w.ple_table;
        if do_advise {
            tbl.advise_rows(&self.ple_rows[..total]);
        }
        let hd = D / 16;
        if n >= 32 {
            let rows = &self.ple_rows[..total];
            self.ple_buf[..n * D].par_chunks_exact_mut(D).enumerate().for_each(|(b, tok_dst)| {
                let r = &rows[b * 16..][..16];
                for &row in &r[..4] {
                    tbl.prefetch_row(row as usize);
                }
                for (i, dst) in tok_dst.chunks_exact_mut(hd).enumerate() {
                    if i + 4 < 16 {
                        tbl.prefetch_row(r[i + 4] as usize);
                    }
                    tbl.row(r[i] as usize, dst);
                }
            });
        } else {
            let pre = total.min(8);
            for &r in &self.ple_rows[..pre] {
                tbl.prefetch_row(r as usize);
            }
            for (idx, dst) in self.ple_buf[..n * D].chunks_exact_mut(hd).enumerate() {
                if idx + 8 < total {
                    tbl.prefetch_row(self.ple_rows[idx + 8] as usize);
                }
                tbl.row(self.ple_rows[idx] as usize, dst);
            }
        }
        if let Some(t) = t {
            self.ple_ns.set(self.ple_ns.get() + t.elapsed().as_nanos() as u64);
        }
    }

    fn copy_toks_and_ple(&self, toks: &[u32], pos: usize) {
        let p = self.hio_ptr::<i32>(HIO_TOKS);
        for (i, &t) in toks.iter().enumerate() {
            unsafe { *p.add(i) = t as i32 };
        }
        unsafe { *self.hio_ptr::<i32>(HIO_POS) = pos as i32 };
        unsafe {
            std::ptr::copy_nonoverlapping(self.ple_buf.as_ptr(), self.hio_ptr::<f32>(HIO_PLE), toks.len() * D);
        }
    }

    fn write_toks(&mut self, toks: &[u32], pos: usize) {
        self.decode_ple_into_buf(toks, self.ple_ctx, true);
        self.copy_toks_and_ple(toks, pos);
    }

    fn replay(&self, g: &mut Option<(CudaGraph, Vec<&'static str>)>, track_stamp: bool, f: impl FnOnce(&Self)) {
        if self.prof.is_some() {
            return f(self);
        }
        if g.is_none() {
            let do_stamp = self.stamp_enabled && track_stamp;
            if do_stamp {
                self.stamp_names.borrow_mut().clear();
                self.stamping.set(true);
            }
            self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
            if do_stamp {
                self.launch("stamp", 1usize, 32, 0, &[self.stamp_buf, 0u64]);
            }
            f(self);
            let cg = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().unwrap();
            let names = if do_stamp {
                self.stamping.set(false);
                std::mem::take(&mut *self.stamp_names.borrow_mut())
            } else {
                vec![]
            };
            *g = Some((cg, names));
        }
        let t = self.stamp_enabled.then(std::time::Instant::now);
        g.as_ref().unwrap().0.launch().unwrap();
        // WDDM (WSL2) でコマンドバッファがバッチ保留されないよう、即座に GPU へフラッシュする
        let _ = unsafe { sys::cuStreamQuery(self.stream.cu_stream()) };
        if let Some(t) = t {
            self.launch_ns.set(self.launch_ns.get() + t.elapsed().as_nanos() as u64);
        }
    }

    fn collect_stamps(&self, names: &[&'static str]) -> u64 {
        if !(self.stamp_enabled || self.stamp_pf_enabled) || names.is_empty() {
            return 0;
        }
        let t = std::time::Instant::now();
        let n = names.len() + 1;
        let mut ts = vec![0u64; n];
        unsafe { result::memcpy_dtoh_sync(&mut ts, self.stamp_buf) }.unwrap();
        let mut tot = self.stamp_totals.borrow_mut();
        let mut sum = 0u64;
        for (i, &name) in names.iter().enumerate() {
            let dt = ts[i + 1].saturating_sub(ts[i]);
            let e = tot.entry(name).or_insert((0, 0));
            e.0 += dt;
            e.1 += 1;
            sum += dt;
        }
        self.stamp_dtoh_ns.set(self.stamp_dtoh_ns.get() + t.elapsed().as_nanos() as u64);
        sum
    }

    pub fn print_stamps(&self) {
        if !(self.stamp_enabled || self.stamp_pf_enabled) {
            return;
        }
        eprintln!(
            "=== CPU 内訳 (全フェーズ): ple {:.2} ms, launch {:.2} ms, wait {:.2} ms, stamp_dtoh {:.2} ms ===",
            self.ple_ns.get() as f64 / 1e6,
            self.launch_ns.get() as f64 / 1e6,
            self.wait_ns.get() as f64 / 1e6,
            self.stamp_dtoh_ns.get() as f64 / 1e6
        );
        let tot = self.stamp_totals.borrow();
        if tot.is_empty() {
            return;
        }
        let mut v: Vec<(&'static str, u64, usize)> = tot.iter().map(|(&k, &(ns, cnt))| (k, ns, cnt)).collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.1));
        let sum_ns: u64 = v.iter().map(|x| x.1).sum();
        eprintln!("=== GPU STAMP 合計 {:.2} ms ===", sum_ns as f64 / 1e6);
        for (name, ns, cnt) in v.iter().take(16) {
            eprintln!(
                "  {:20} {:7.2} ms ({:5.1}%)  x{:5} ({:6.1} us/call)",
                name,
                *ns as f64 / 1e6,
                100.0 * *ns as f64 / sum_ns.max(1) as f64,
                cnt,
                (*ns as f64 / *cnt as f64) / 1e3
            );
        }
    }

    /// S8_K 行列積 (n=1 は 8 行/ブロック、n>1 は 16 行/ブロック Tensor Core)
    fn mv_s8(&self, m: &MatS8, x: P, y: P, n: usize) {
        if n == 1 {
            k!(self, "mv_s8k_n1", m.padded_rows / 8, 128, 0; m.q, m.eff, x, y, m.logical_rows as i32, m.padded_rows as i32, m.cols as i32);
        } else {
            k!(self, "mv_s8k_tc", m.padded_rows / 16, 128, 0; m.q, m.eff, x, y, m.logical_rows as i32, m.padded_rows as i32, m.cols as i32, n as i32);
        }
    }

    fn mv_s8_inj(&self, m: &MatS8, x: P, n: usize) {
        if n == 1 {
            k!(self, "mv_s8k_n1_inj", m.padded_rows / 8, 128, 0; m.q, m.eff, x, self.b.h, self.b.inj, m.logical_rows as i32, m.padded_rows as i32, m.cols as i32);
        } else {
            k!(self, "mv_s8k_tc_inj", m.padded_rows / 16, 128, 0; m.q, m.eff, x, self.b.h, self.b.inj, m.logical_rows as i32, m.padded_rows as i32, m.cols as i32, n as i32);
        }
    }

    fn mv_s8_pf(&self, m: &MatS8, x: P, y: P, n: usize) {
        let grid = (n.div_ceil(64), m.logical_rows.div_ceil(64));
        k!(self, "mv_s8k_pf", grid, 256, 0; m.q, m.eff, x, y, m.logical_rows as i32, m.padded_rows as i32, m.cols as i32, n as i32);
    }

    fn mv_s8_pf_inj(&self, m: &MatS8, x: P, n: usize) {
        let grid = (n.div_ceil(64), m.logical_rows.div_ceil(64));
        k!(self, "mv_s8k_pf_inj", grid, 256, 0; m.q, m.eff, x, self.b.h, self.b.inj, m.logical_rows as i32, m.padded_rows as i32, m.cols as i32, n as i32);
    }

    fn hyper_n1_from(&self, hc: &GHyper, h_ptr: P) {
        let b = &self.b;
        k!(self, "rms_fwht_hc", HC, 256, 0; h_ptr, hc.norm, b.hn, b.xr);
        let inj_ptr = if hc.has_inj { b.inj } else { 0u64 };
        k!(self, "hc_down_inj_n1", hc.down_inj.padded_rows / 4, 128, 0; hc.down_inj.q, hc.down_inj.eff, b.xr, b.t1, inj_ptr, hc.down_inj.logical_rows as i32, hc.down_inj.padded_rows as i32);
        k!(self, "hc_up_mix_n1", 128usize, 128, 0; hc.up.q, hc.up.eff, b.t1, b.hn, b.xin);
    }

    fn hyper_pf(&self, hc: &GHyper, n: usize) {
        let b = &self.b;
        k!(self, "rms_fwht_hc", HC * n, 256, 0; b.h, hc.norm, b.hn, b.xr);
        let inj_part = if hc.has_inj { b.inj_part } else { 0u64 };
        let inj_out = if hc.has_inj { b.inj } else { 0u64 };
        k!(self, "hc_down_inj_pf", (n.div_ceil(64), hc.down_inj.logical_rows.div_ceil(64), 4), 256, 0; hc.down_inj.q, hc.down_inj.eff, b.xr, b.t1, inj_part, hc.down_inj.logical_rows as i32, hc.down_inj.padded_rows as i32, n as i32);
        k!(self, "hc_t1_reduce_fwht_pf", n, 64, 0; b.t1, b.inj_part, b.t2, inj_out, n as i32);
        k!(self, "hc_up_mix_pf", (n.div_ceil(64), 128usize), 256, 0; hc.up.q, hc.up.eff, b.t2, b.hn, b.xin, n as i32);
    }

    fn hyper(&self, hc: &GHyper, n: usize) {
        let b = &self.b;
        if n == 1 {
            self.hyper_n1_from(hc, b.h);
        } else {
            k!(self, "rms_fwht_hc", HC * n, 256, 0; b.h, hc.norm, b.hn, b.xr);
            let inj_part = if hc.has_inj { b.inj_part } else { 0u64 };
            let inj_out = if hc.has_inj { b.inj } else { 0u64 };
            k!(self, "hc_down_inj_tc", (hc.down_inj.padded_rows / 16, 4), 128, 0; hc.down_inj.q, hc.down_inj.eff, b.xr, b.t1, inj_part, hc.down_inj.logical_rows as i32, hc.down_inj.padded_rows as i32, n as i32);
            k!(self, "hc_t1_reduce_fwht_pf", n, 64, 0; b.t1, b.inj_part, b.t2, inj_out, n as i32);
            k!(self, "hc_up_mix_tc", 256usize, 128, 0; hc.up.q, hc.up.eff, b.t2, b.hn, b.xin, n as i32);
        }
    }

    /// 順伝播本体 (Decode / Verify / 小チャンク用: n <= NB)。commit_inplace なら GDN/PLE の状態をその場で確定する。
    /// lm_mode: 0=スキップ (prefill途中), 1=最終行のみ out_hc + argmax (prefill末尾), 2=全行 argmax (step1/verify), 3=全行 logits 書出し (TF比較)
    fn body(&self, n: usize, commit_inplace: bool, lm_mode: usize) {
        let b = &self.b;
        let pos_ptr = self.hio_dev + HIO_POS as u64;
        let ple_ptr = self.hio_dev + HIO_PLE as u64;
        let ci = commit_inplace as i32;
        k!(self, "embed_h_init", (n, D / 128), 32, 0; self.embed_dev, self.hio_dev + HIO_TOKS as u64, b.h);

        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                k!(self, "fwht", n * D / 128, 32, 0; ple_ptr, b.xr);
                self.mv_s8(&p.key, b.xr, b.t1, n);
                k!(self, "rms_group", HC * n, 256, 0; b.t1, p.norm_key, b.t2, D as i32, HC as i32);
                self.mv_s8(&p.value, b.xr, b.t1, n);
                k!(self, "rms_group", HC * n, 256, 0; b.h, p.norm_query, b.hn, D as i32, HC as i32);
                k!(self, "ple_gate", HC * n, 256, 0; b.t2, b.hn, b.t1, b.xr);
                k!(self, "rms_group", HC * n, 256, 0; b.xr, p.norm_conv, p.gvn, D as i32, HC as i32);
                k!(self, "ple_conv", HCD / 256, 256, 0; b.xr, p.gvn, p.conv, p.hist, b.h, n as i32, ci);
            }
            self.hyper(&l.attn_hc, n);
            match &l.mixer {
                GMixer::Gdn { qkvz, ab, out, a_neg, dt_bias, conv, norm, hist, s, raw, ga, gb } => {
                    k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                    if n == 1 {
                        k!(self, "gdn_qkvz_s6_n1", qkvz.rows / 32, 128, 0; qkvz.p, b.xr, *raw, b.z);
                    } else {
                        k!(self, "gdn_qkvz_s6_tc", qkvz.rows / 16, 128, 0; qkvz.p, b.xr, *raw, b.z, n as i32);
                    }
                    k!(self, "gdn_ab_bf16", 64usize, 32, 0; *ab, b.xin, *ga, *gb, n as i32);
                    let done16 = b.gdn_done + (il * 16 * 4) as u64;
                    k!(self, "gdn_step_reg", 32usize, 256, 0; *raw, *conv, *hist, *ga, *gb, *a_neg, *dt_bias, *s, b.z, *norm, b.hn, n as i32, ci, done16);
                    self.mv_s8_inj(out, b.hn, n);
                }
                GMixer::Attn { qkv, o, q_norm, k_norm, kc, vc } => {
                    k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                    self.mv_s8(qkv, b.xr, b.big, n);
                    k!(self, "qk_prep_bf16", (18, n), 256, 0; b.big, *q_norm, *k_norm, b.t2, *kc, *vc, pos_ptr, 9216i32);
                    k!(self, "attn_bf16_fwht", (16, n), 256, 0; b.t2, *kc, *vc, b.big, b.hn, pos_ptr);
                    self.mv_s8_inj(o, b.hn, n);
                }
            }
            self.hyper(&l.mlp_hc, n);
            self.moe(l, il, n);
        }

        match lm_mode {
            0 => {}
            1 => {
                let last_h = b.h + ((n - 1) * HCD * 4) as u64;
                self.hyper_n1_from(&self.out_hc, last_h);
                self.lm_argmax(1);
            }
            2 => {
                self.hyper(&self.out_hc, n);
                self.lm_argmax(n);
            }
            3 => {
                self.hyper(&self.out_hc, n);
                k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                self.mv_s8(&self.lm_head, b.xr, b.logits, n);
            }
            _ => unreachable!(),
        }
    }

    /// Target model lm_head argmax (Q2/Q1 Coarse-to-Fine + 全候補並列 S8_K 厳密再採点、または Exact S8_K 全語彙)
    fn lm_argmax(&self, n: usize) {
        let b = &self.b;
        const LM_GRID: usize = 144;
        const LM_CANDS: usize = LM_GRID * 2;
        match self.lm_mode {
            TargetLmMode::Q2 => {
                k!(self, "quant_x_lm", n, 512, 0; b.xin, b.xr, b.lm_xq, b.lm_qsum);
                if n == 1 {
                    k!(self, "lm_q2_topk", LM_GRID, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32);
                } else {
                    k!(self, "lm_q2_topk_batch", LM_GRID, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32, n as i32);
                }
                k!(self, "lm_s8k_rescore_mt", (LM_CANDS.div_ceil(16), n), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, b.xr, b.cand_v, b.cand_i, LM_CANDS as i32, b.best);
                k!(self, "unpack_argmax", 1usize, 32, 0; b.best, b.am, n as i32);
            }
            TargetLmMode::Q1 => {
                if n == 1 {
                    k!(self, "quant_x_lm_bp6", 1usize, 512, 0; b.xin, b.xr, b.lm_xq, b.lm_qsum);
                    k!(self, "lm_q1_topk", LM_GRID, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32);
                } else {
                    k!(self, "quant_x_lm", n, 512, 0; b.xin, b.xr, b.lm_xq, b.lm_qsum);
                    k!(self, "lm_q1_topk_batch", LM_GRID, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32, n as i32);
                }
                k!(self, "lm_s8k_rescore_mt", (LM_CANDS.div_ceil(16), n), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, b.xr, b.cand_v, b.cand_i, LM_CANDS as i32, b.best);
                k!(self, "unpack_argmax", 1usize, 32, 0; b.best, b.am, n as i32);
            }
            TargetLmMode::Exact => {
                k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                if n == 1 {
                    k!(self, "mv_s8k_n1_lm", 288usize, 256, 0; self.lm_head.q, self.lm_head.eff, b.xr, 0u64, b.best, self.lm_head.logical_rows as i32, self.lm_head.padded_rows as i32, D as i32);
                } else {
                    k!(self, "mv_s8k_tc_lm", 288usize, 256, 0; self.lm_head.q, self.lm_head.eff, b.xr, 0u64, b.best, self.lm_head.logical_rows as i32, self.lm_head.padded_rows as i32, D as i32, n as i32);
                }
                k!(self, "unpack_argmax", 1usize, 32, 0; b.best, b.am, n as i32);
            }
        }
    }

    /// Prefill 専用バッチ順伝播 (9 <= n <= PF=1024)。常に in-place commit し、層ごとのバッファを拡張せず共有バッファをエイリアスする。
    fn body_prefill(&self, n: usize, is_last: bool) {
        let b = &self.b;
        let pos_ptr = self.hio_dev + HIO_POS as u64;
        let ple_ptr = self.hio_dev + HIO_PLE as u64;
        let max_tasks = if n <= 32 { n * 8 } else { (248 + n.div_ceil(4)).min(MAX_PF_TASKS) };
        let pf_old = std::env::var("QWENLING_PF_OLD").ok();
        let old_gdn = matches!(pf_old.as_deref(), Some("1" | "gdn"));
        let old_attn = matches!(pf_old.as_deref(), Some("1" | "attn"));
        k!(self, "embed_h_init", (n, D / 128), 32, 0; self.embed_dev, self.hio_dev + HIO_TOKS as u64, b.h);

        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                k!(self, "fwht", n * D / 128, 32, 0; ple_ptr, b.xr);
                self.mv_s8_pf(&p.key, b.xr, b.t1, n);
                k!(self, "rms_group", HC * n, 256, 0; b.t1, p.norm_key, b.t2, D as i32, HC as i32);
                self.mv_s8_pf(&p.value, b.xr, b.t1, n);
                k!(self, "rms_group", HC * n, 256, 0; b.h, p.norm_query, b.hn, D as i32, HC as i32);
                k!(self, "ple_gate", HC * n, 256, 0; b.t2, b.hn, b.t1, b.xr);
                k!(self, "rms_group", HC * n, 256, 0; b.xr, p.norm_conv, b.t2, D as i32, HC as i32);
                k!(self, "ple_conv", HCD / 256, 256, 0; b.xr, b.t2, p.conv, p.hist, b.h, n as i32, 1i32);
            }
            self.hyper_pf(&l.attn_hc, n);
            match &l.mixer {
                GMixer::Gdn { qkvz, ab, out, a_neg, dt_bias, conv, norm, hist, s, .. } => {
                    let ga = b.t1;
                    let gb = b.t1 + (PF * 32 * 4) as u64;
                    k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                    k!(self, "gdn_qkvz_s6_pf", (n.div_ceil(64), qkvz.rows / 64), 256, 0; qkvz.p, b.xr, b.big, b.z, n as i32);
                    k!(self, "gdn_ab_bf16_pf", (n.div_ceil(32), 4usize), 128, 0; *ab, b.xin, ga, gb, n as i32);
                    let done16 = b.gdn_done + (il * 16 * 4) as u64;
                    if old_gdn {
                        k!(self, "gdn_step_reg", 32usize, 256, 0; b.big, *conv, *hist, ga, gb, *a_neg, *dt_bias, *s, b.z, *norm, b.hn, n as i32, 1i32, done16);
                    } else {
                        let nchunks = n.div_ceil(64);
                        let align256 = |x: usize| (x + 255) & !255;
                        let off_q = 0usize;
                        let off_k = align256(off_q + n * 16 * 128 * 2);
                        let off_w = align256(off_k + n * 16 * 128 * 2);
                        let off_u = align256(off_w + n * 32 * 128 * 2);
                        let off_a = align256(off_u + n * 32 * 128 * 2);
                        let off_g = align256(off_a + nchunks * 32 * 64 * 64 * 2);
                        debug_assert!(off_g + n * 32 * 4 <= PF * HCD * 4);
                        let (bq, bk, bw, bu, ba, bg) =
                            (b.xr + off_q as u64, b.xr + off_k as u64, b.xr + off_w as u64, b.xr + off_u as u64, b.xr + off_a as u64, b.xr + off_g as u64);
                        k!(self, "gdn_pf_wy", (32usize, nchunks), 256, 49664usize; b.big, *conv, *hist, ga, gb, *a_neg, *dt_bias, bq, bk, bw, bu, ba, bg, n as i32);
                        k!(self, "gdn_pf_state_tc", 32usize, 256, 85760usize; bq, bk, bw, bu, ba, bg, b.big, *hist, *s, b.z, *norm, b.hn, n as i32, done16);
                    }
                    self.mv_s8_pf_inj(out, b.hn, n);
                }
                GMixer::Attn { qkv, o, q_norm, k_norm, kc, vc } => {
                    k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                    self.mv_s8_pf(qkv, b.xr, b.big, n);
                    k!(self, "qk_prep_bf16", (18, n), 256, 0; b.big, *q_norm, *k_norm, b.t2, *kc, *vc, pos_ptr, 9216i32);
                    if old_attn {
                        k!(self, "attn_bf16_fwht", (16, n), 256, 0; b.t2, *kc, *vc, b.big, b.hn, pos_ptr);
                    } else {
                        k!(self, "attn_prefill_tc", (n.div_ceil(16), 16usize), 128, 0; b.t2, *kc, *vc, b.big, b.hn, pos_ptr, n as i32);
                    }
                    self.mv_s8_pf_inj(o, b.hn, n);
                }
            }
            self.hyper_pf(&l.mlp_hc, n);
            k!(self, "router_gemm_pf", (n.div_ceil(32), 16usize), 128, 0; l.router_sg, b.xin, b.t1, n as i32);
            k!(self, "router_topk_pf", n.div_ceil(8), 256, 0; b.t1, b.ids, b.wts, b.sg, n as i32);
            k!(self, "router_sort_pf", 1usize, 256, 0; b.ids, b.order, b.off, b.task_e, b.task_beg, b.task_cnt, b.ntasks, n as i32);
            k!(self, "fwht_quant_q8", (D / 128, n), 32, 0; b.xin, b.xr, b.xq, b.xss, D as i32);
            k!(self, "moe_gu_pf", (max_tasks, 8usize), 128, 0; self.exp_meta, il as i32, b.order, b.task_e, b.task_beg, b.task_cnt, b.ntasks, b.xq, b.xss, b.act, self.s15_lut, self.e8p_lut);
            k!(self, "fwht_quant_q8", (512 / 128, n * 8), 32, 0; b.act, 0u64, b.aq, b.ass, 512i32);
            k!(self, "moe_dn_pf", (max_tasks, D / 128), 128, 0; self.exp_meta, il as i32, b.order, b.task_e, b.task_beg, b.task_cnt, b.ntasks, b.aq, b.ass, b.yd, self.s15_lut, self.e8p_lut);
            k!(self, "mv_s8k_pf_swiglu", (n.div_ceil(64), l.sh_gu.logical_rows.div_ceil(64)), 256, 0; l.sh_gu.q, l.sh_gu.eff, b.xr, b.t1, l.sh_gu.logical_rows as i32, l.sh_gu.padded_rows as i32, D as i32, n as i32);
            k!(self, "fwht", n * 512 / 128, 32, 0; b.t1, b.t2);
            self.mv_s8_pf(&l.sh_dn, b.t2, b.t3, n);
            k!(self, "moe_finish_inject", n * D / 256, 256, 0; b.yd, b.wts, b.t3, b.sg, b.inj, b.h, n as i32);
        }

        if is_last {
            let last_h = b.h + ((n - 1) * HCD * 4) as u64;
            self.hyper_n1_from(&self.out_hc, last_h);
            self.lm_argmax(1);
        }
    }

    fn moe(&self, l: &GLayer, il: usize, n: usize) {
        let b = &self.b;
        if n == 1 {
            k!(self, "router_topk_n1", 32usize, 256, 0; l.router_sg, b.xin, b.ids, b.wts, b.sg, b.done, b.part);
            k!(self, "fwht_quant_q8", (D / 128, 1), 32, 0; b.xin, b.xr, b.xq, b.xss, D as i32);
            k!(self, "moe_gu_n1", (32, 8), 128, 0; self.exp_meta, il as i32, b.ids, b.xq, b.xss, b.act, self.s15_lut, self.e8p_lut);
            k!(self, "fwht_quant_q8", (512 / 128, 8), 32, 0; b.act, 0u64, b.aq, b.ass, 512i32);
            k!(self, "moe_dn_n1", (D / 64, 8), 128, 0; self.exp_meta, il as i32, b.ids, b.aq, b.ass, b.yd, self.s15_lut, self.e8p_lut);
            k!(self, "mv_s8k_n1_swiglu", l.sh_gu.padded_rows / 8, 128, 0; l.sh_gu.q, l.sh_gu.eff, b.xr, b.t1, l.sh_gu.logical_rows as i32, l.sh_gu.padded_rows as i32, D as i32);
        } else {
            k!(self, "router_topk_sort", 32usize, 256, 0; l.router_sg, b.xin, b.ids, b.wts, b.sg, b.order, b.off, b.act_list, b.act_cnt, b.done, b.part, n as i32);
            k!(self, "fwht_quant_q8", (D / 128, n), 32, 0; b.xin, b.xr, b.xq, b.xss, D as i32);
            k!(self, "moe_gu_t", (16, n * 8), 128, 0; self.exp_meta, il as i32, b.order, b.off, b.act_list, b.act_cnt, b.xq, b.xss, b.act, self.s15_lut, self.e8p_lut);
            k!(self, "fwht_quant_q8", (512 / 128, n * 8), 32, 0; b.act, 0u64, b.aq, b.ass, 512i32);
            k!(self, "moe_dn_t", (D / 128, n * 8), 128, 0; self.exp_meta, il as i32, b.order, b.off, b.act_list, b.act_cnt, b.aq, b.ass, b.yd, self.s15_lut, self.e8p_lut);
            k!(self, "mv_s8k_tc_swiglu", l.sh_gu.padded_rows / 16, 128, 0; l.sh_gu.q, l.sh_gu.eff, b.xr, b.t1, l.sh_gu.logical_rows as i32, l.sh_gu.padded_rows as i32, D as i32, n as i32);
        }
        k!(self, "fwht", n * 512 / 128, 32, 0; b.t1, b.t2);
        self.mv_s8(&l.sh_dn, b.t2, b.t3, n);
        k!(self, "moe_finish_inject", n * D / 256, 256, 0; b.yd, b.wts, b.t3, b.sg, b.inj, b.h, n as i32);
    }

    fn commit_body(&self) {
        let keep_ptr = self.hio_dev + HIO_KEEP as u64;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                k!(self, "ple_commit", HCD / 256, 256, 0; p.gvn, p.hist, keep_ptr);
            }
            if let GMixer::Gdn { raw, conv, hist, ga, gb, a_neg, dt_bias, s, .. } = &l.mixer {
                let done16 = self.b.gdn_done + (il * 16 * 4) as u64;
                k!(self, "gdn_commit_reg", (32usize, 4usize), 128, 0; *raw, *conv, *hist, *ga, *gb, *a_neg, *dt_bias, *s, keep_ptr, done16);
            }
        }
    }

    pub fn has_dfly(&self) -> bool {
        self.dfly.is_some()
    }

    /// 対話履歴の状態 (pos, PLE履歴, GDN状態/conv履歴) を瞬時にリセットする (重み・CUDA Graph は保持!)
    pub fn reset(&mut self) {
        let s = self.stream.cu_stream();
        for l in &self.layers {
            if let Some(p) = &l.ple {
                unsafe { result::memset_d8_async(p.hist, 0, 9 * HCD * 4, s) }.unwrap();
            }
            if let GMixer::Gdn { hist, s: gs, .. } = &l.mixer {
                unsafe {
                    result::memset_d8_async(*hist, 0, 8192 * 3 * 4, s).unwrap();
                    result::memset_d8_async(*gs, 0, GDN_STATE * 4, s).unwrap();
                }
            }
        }
        self.stream.synchronize().unwrap();
        self.pos = 0;
        self.ple_ctx = [model::EOS; 2];
        self.last_keep = 1;
        self.rounds = 0;
        self.verify_ns = 0;
        self.commit_draft_ns = 0;
        self.draft_has_stamp = false;
    }

    /// プロンプト全体を PF=1024 チャンクのバッチ Prefill で処理し、最初の生成トークン (argmax) を返す。
    /// 途中チャンクの out_hc/lm_head はスキップし、次チャンクの CPU PLE デコードを GPU 実行の裏でオーバーラップする。
    pub fn prefill_prompt(&mut self, ids: &[u32]) -> u32 {
        assert!(!ids.is_empty());
        assert!(self.pos + ids.len() <= MAX_CTX, "ponytail: QSA の indexer は未実装なので {MAX_CTX} トークンまで");
        let chunk_sz = std::env::var("QWENLING_PF_CHUNK").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(PF).clamp(1, PF);
        // プロンプト全トークンの PLE ページを 1 回の process_madvise で一括非同期先読みし、各チャンク開始時の ple_ctx を計算
        let chunks: Vec<&[u32]> = ids.chunks(chunk_sz).collect();
        let mut chunk_ctxs = Vec::with_capacity(chunks.len());
        let mut ctx = self.ple_ctx;
        {
            let mut all = Vec::with_capacity(ids.len() * 16);
            for &c in &chunks {
                chunk_ctxs.push(ctx);
                for &tok in c {
                    let rows = self.w.ple_hash.rows(&ctx, tok);
                    ctx = [ctx[1], tok];
                    all.extend_from_slice(&rows);
                }
            }
            self.w.ple_table.advise_rows(&all);
        }
        let end_ctx = ctx;

        // チャンク 0 の PLE を CPU で並列デコード (チャンク 1 以降は前チャンク GPU 実行の裏で隠蔽する!)
        self.decode_ple_into_buf(chunks[0], chunk_ctxs[0], false);

        let last_idx = chunks.len() - 1;
        // PF=1024 のフル途中チャンクが 2 回以上出現する場合のみ CUDA Graph をキャプチャ再利用 (WSL2 での起動オーバーヘッドをゼロ化)
        let full_non_last = chunks.iter().enumerate().filter(|&(i, c)| i != last_idx && c.len() == PF).count();
        for (ci, &c) in chunks.iter().enumerate() {
            let n = c.len();
            let is_last = ci == last_idx;
            self.copy_toks_and_ple(c, self.pos);
            self.clear_flag();

            let do_stamp = self.stamp_pf_enabled;
            let names = if !is_last && n == PF && full_non_last >= 2 && !do_stamp {
                let mut g = self.prefill_full_graph.take();
                self.replay(&mut g, false, |s| {
                    s.body_prefill(PF, false);
                    k!(s, "signal_done", 1usize, 32, 0; 0u64, 0u64, 0i32, s.hio_dev + HIO_FLAG as u64, 1u32);
                });
                self.prefill_full_graph = g;
                vec![]
            } else {
                let t_launch = (self.stamp_enabled || do_stamp).then(std::time::Instant::now);
                if do_stamp {
                    self.stamp_names.borrow_mut().clear();
                    self.stamping.set(true);
                    self.launch("stamp", 1usize, 32, 0, &[self.stamp_buf, 0u64]);
                }
                if n > NB {
                    self.body_prefill(n, is_last);
                } else {
                    self.body(n, true, if is_last { 1 } else { 0 });
                }
                if is_last {
                    k!(self, "signal_done", 1usize, 32, 0; self.b.am, self.hio_dev + HIO_AM as u64, 1i32, self.hio_dev + HIO_FLAG as u64, 1u32);
                } else {
                    k!(self, "signal_done", 1usize, 32, 0; 0u64, 0u64, 0i32, self.hio_dev + HIO_FLAG as u64, 1u32);
                }
                let _ = unsafe { sys::cuStreamQuery(self.stream.cu_stream()) };
                let ns = if do_stamp {
                    self.stamping.set(false);
                    std::mem::take(&mut *self.stamp_names.borrow_mut())
                } else {
                    vec![]
                };
                if let Some(t) = t_launch {
                    self.launch_ns.set(self.launch_ns.get() + t.elapsed().as_nanos() as u64);
                }
                ns
            };

            // GPU がチャンク ci を処理している裏で、次チャンク ci+1 の PLE を self.ple_buf に先読みデコード!
            if ci + 1 < chunks.len() {
                self.decode_ple_into_buf(chunks[ci + 1], chunk_ctxs[ci + 1], false);
            }
            self.wait_flag();
            if do_stamp {
                self.collect_stamps(&names);
            }
            self.pos += n;
        }
        self.ple_ctx = end_ctx;
        // 末尾チャンクは常に最終トークン 1 行だけを out_hc -> b.xin[0..D] に書き出している (DFly2 select_row 用)
        self.last_keep = 1;
        unsafe { *self.hio_ptr::<i32>(HIO_AM) as u32 }
    }

    /// DFly2 なし用: 1 トークンを in-place で進めて次の argmax トークンを返す (1 Graph Launch + 1 spin-wait)
    pub fn step_single(&mut self, tok: u32) -> u32 {
        assert!(self.pos < MAX_CTX, "ponytail: QSA の indexer は未実装なので {MAX_CTX} トークンまで");
        self.write_toks(&[tok], self.pos);
        self.clear_flag();
        let mut g = self.step1_graph.take();
        self.replay(&mut g, true, |s| {
            s.body(1, true, 2);
            k!(s, "signal_done", 1usize, 32, 0; s.b.am, s.hio_dev + HIO_AM as u64, 1i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        self.step1_graph = g;
        self.wait_flag();
        if let Some((_, names)) = &self.step1_graph {
            self.collect_stamps(names);
        }
        self.ple_ctx = [self.ple_ctx[1], tok];
        self.pos += 1;
        self.last_keep = 1;
        unsafe { *self.hio_ptr::<i32>(HIO_AM) as u32 }
    }

    /// DFly2 初回用: commit なしで草稿だけを非同期起動する (prefill 直後に 1 回呼ぶ)
    pub fn start_draft_only(&mut self, anchor: u32) {
        assert!(self.pos + NB <= MAX_CTX);
        unsafe {
            *self.hio_ptr::<i32>(HIO_KEEP) = self.last_keep as i32;
            *self.hio_ptr::<i32>(HIO_ANCHOR) = anchor as i32;
            *self.hio_ptr::<i32>(HIO_DPOS) = self.pos as i32;
        }
        self.clear_flag();
        let mut d = self.dfly.take().expect("DFly2 を読み込んでいない");
        let mut g = d.draft_only_graph.take();
        self.replay(&mut g, false, |s| {
            s.draft_body(&d, s.hio_dev + HIO_ANCHOR as u64, s.hio_dev + HIO_DPOS as u64, s.hio_dev + HIO_KEEP as u64);
            k!(s, "signal_done", 1usize, 32, 0; d.drafts, s.hio_dev + HIO_DRAFTS as u64, (NB - 1) as i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        d.draft_only_graph = g;
        self.dfly = Some(d);
        self.draft_has_stamp = false;
    }

    /// 非同期起動した草稿 (または commit + 草稿) の完了を待ち、7 語の草稿を受け取る
    pub fn wait_draft(&mut self) -> [u32; NB - 1] {
        self.wait_flag();
        if self.stamp_enabled && self.draft_has_stamp {
            let names: Vec<&'static str> = self.dfly.as_ref().and_then(|d| d.commit_draft_graph.as_ref()).map(|(_, n)| n.clone()).unwrap_or_default();
            self.commit_draft_ns += self.collect_stamps(&names);
        }
        self.draft_has_stamp = false;
        let p = self.hio_ptr::<i32>(HIO_DRAFTS);
        std::array::from_fn(|i| unsafe { *p.add(i) as u32 })
    }

    /// DFly2 検証: [anchor, d0..d6] の 8 行を一括順伝播して各行の argmax [8] を返す (状態は未確定)
    pub fn verify_step(&mut self, toks: &[u32; NB]) -> [u32; NB] {
        assert!(self.pos + NB <= MAX_CTX);
        self.write_toks(toks, self.pos);
        self.clear_flag();
        let mut g = self.verify_graph.take();
        self.replay(&mut g, true, |s| {
            s.body(NB, false, 2);
            k!(s, "signal_done", 1usize, 32, 0; s.b.am, s.hio_dev + HIO_AM as u64, NB as i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        self.verify_graph = g;
        self.wait_flag();
        if let Some((_, names)) = &self.verify_graph {
            self.verify_ns += self.collect_stamps(names);
        }
        let p = self.hio_ptr::<i32>(HIO_AM);
        std::array::from_fn(|i| unsafe { *p.add(i) as u32 })
    }

    /// DFly2 確定 + 次の草稿を 1 本の CUDA Graph で非同期起動する (GPU 実行中に CPU で出力をデコード可能!)
    pub fn start_commit_and_draft(&mut self, committed_toks: &[u32], anchor: u32) {
        let keep = committed_toks.len();
        for &t in committed_toks {
            self.ple_ctx = [self.ple_ctx[1], t];
        }
        self.pos += keep;
        self.last_keep = keep;
        self.rounds += 1;
        unsafe {
            *self.hio_ptr::<i32>(HIO_KEEP) = keep as i32;
            *self.hio_ptr::<i32>(HIO_ANCHOR) = anchor as i32;
            *self.hio_ptr::<i32>(HIO_DPOS) = self.pos as i32;
        }
        self.clear_flag();
        let mut d = self.dfly.take().expect("DFly2 を読み込んでいない");
        let mut g = d.commit_draft_graph.take();
        self.replay(&mut g, true, |s| {
            s.commit_body();
            s.draft_body(&d, s.hio_dev + HIO_ANCHOR as u64, s.hio_dev + HIO_DPOS as u64, s.hio_dev + HIO_KEEP as u64);
            k!(s, "signal_done", 1usize, 32, 0; d.drafts, s.hio_dev + HIO_DRAFTS as u64, (NB - 1) as i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        d.commit_draft_graph = g;
        self.dfly = Some(d);
        self.draft_has_stamp = true;
        // GPU が commit+draft (3.5 ms) を実行している裏で、次ラウンド先頭 anchor の PLE 16 行を先読みする
        let anchor_rows = self.w.ple_hash.rows(&self.ple_ctx, anchor);
        self.w.ple_table.advise_rows(&anchor_rows);
    }

    /// 確定だけ行う (終了時や MAX_CTX 付近でのフォールバック)
    pub fn commit_only(&mut self, committed_toks: &[u32]) {
        let keep = committed_toks.len();
        for &t in committed_toks {
            self.ple_ctx = [self.ple_ctx[1], t];
        }
        self.pos += keep;
        self.last_keep = keep;
        unsafe { *self.hio_ptr::<i32>(HIO_KEEP) = keep as i32 };
        self.clear_flag();
        let mut g = self.commit_graph.take();
        self.replay(&mut g, false, |s| {
            s.commit_body();
            k!(s, "signal_done", 1usize, 32, 0; 0u64, 0u64, 0i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        self.commit_graph = g;
        self.wait_flag();
    }

    /// QWENLING_TF (教師強制比較) 用の互換 API: toks を進めて全行の logits [n][VOCAB] を返す
    pub fn forward(&mut self, toks: &[u32]) -> Vec<f32> {
        let n = toks.len();
        assert!((1..=NB).contains(&n));
        assert!(self.pos + n <= MAX_CTX);
        if self.b.logits == 0 {
            let mut up = Up::new(self.stream.clone(), 0);
            self.b.logits = up.f4(NB * VOCAB);
            self.vram += up.total;
        }
        self.write_toks(toks, self.pos);
        let mut g = self.logits_graphs.remove(&n);
        self.replay(&mut g, false, |s| s.body(n, true, 3));
        if let Some(g) = g {
            self.logits_graphs.insert(n, g);
        }
        let mut v = vec![0f32; n * VOCAB];
        unsafe { result::memcpy_dtoh_async(&mut v, self.b.logits, self.stream.cu_stream()) }.unwrap();
        self.stream.synchronize().unwrap();
        for &t in toks {
            self.ple_ctx = [self.ple_ctx[1], t];
        }
        self.pos += n;
        self.last_keep = n;
        v
    }
}

pub(crate) struct Grid(u32, u32, u32);
impl From<usize> for Grid {
    fn from(n: usize) -> Self {
        Grid(n as u32, 1, 1)
    }
}
impl From<(usize, usize)> for Grid {
    fn from(n: (usize, usize)) -> Self {
        Grid(n.0 as u32, n.1 as u32, 1)
    }
}
impl From<(usize, usize, usize)> for Grid {
    fn from(n: (usize, usize, usize)) -> Self {
        Grid(n.0 as u32, n.1 as u32, n.2 as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-CPU NVRTC 構文・シンボル検証 (GPU コンテキストを一切作らず sm_120 PTX を生成確認)
    #[test]
    fn nvrtc_compile_sm120_ptx_only() {
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu"), CompileOptions { arch: Some("sm_120"), ..Default::default() })
            .unwrap_or_else(|e| panic!("NVRTC 失敗:\n{e}"));
        let text = ptx.to_src();
        for &k in KERNELS {
            assert!(text.contains(k), "カーネル {k} が PTX に見つからない");
        }
    }

    #[test]
    fn cuda_kernels_compile_for_sm120() {
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu"), CompileOptions { arch: Some("sm_120"), ..Default::default() })
            .unwrap_or_else(|e| panic!("NVRTC 失敗:\n{e}"));
        let text = ptx.to_src();
        for &k in KERNELS {
            assert!(text.contains(k), "カーネル {k} が PTX に見つからない");
        }
        if let Ok(ctx) = CudaContext::new(0) {
            ctx.bind_to_thread().unwrap();
            let module = ctx.load_module(ptx).unwrap();
            for name in [
                "gdn_qkvz_s6_n1",
                "gdn_qkvz_s6_tc",
                "gdn_qkvz_s6_pf",
                "gdn_ab_bf16",
                "gdn_ab_bf16_pf",
                "gdn_step_reg",
                "gdn_commit_reg",
                "gdn_pf_wy",
                "gdn_pf_state_tc",
                "attn_bf16_fwht",
                "attn_prefill_tc",
                "dr_cattn_bf16",
                "hc_down_inj_n1",
                "hc_down_inj_tc",
                "hc_down_inj_pf",
                "hc_t1_reduce_fwht_pf",
                "hc_up_mix_n1",
                "hc_up_mix_tc",
                "hc_up_mix_pf",
                "moe_gu_n1",
                "moe_gu_t",
                "moe_gu_pf",
                "moe_dn_n1",
                "moe_dn_t",
                "moe_dn_pf",
                "mv_s8k_n1",
                "mv_s8k_tc",
                "mv_s8k_pf",
                "mv_s8k_pf_inj",
                "mv_s8k_pf_swiglu",
                "mv_q4_n1",
                "mv_q4_tc",
                "mv_q4_tc_swiglu",
                "quant_x_lm_bp6",
                "quant_x_lm_dyn",
                "lm_q1_topk",
                "lm_q1_topk_batch",
                "lm_q1_dyn_topk",
                "lm_q2_topk",
                "lm_q2_topk_batch",
                "lm_s8k_rescore",
                "lm_s8k_rescore_mt",
                "router_topk_sort",
                "router_gemm_pf",
                "router_topk_pf",
                "router_sort_pf",
                "router_topk_sort_pf",
                "ple_conv",
            ] {
                let func = module.load_function(name).unwrap();
                let mut regs = 0i32;
                let mut local = 0i32;
                let mut smem = 0i32;
                unsafe {
                    sys::cuFuncGetAttribute(&mut regs, sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS, func.cu_function()).result().unwrap();
                    sys::cuFuncGetAttribute(&mut local, sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func.cu_function()).result().unwrap();
                    sys::cuFuncGetAttribute(&mut smem, sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func.cu_function()).result().unwrap();
                }
                eprintln!("  {name:20} regs={regs:3}  local={local:4}B  smem={smem:5}B");
            }
        }
    }

    #[test]
    fn prefill_kernels_match_tc_reference() {
        let Ok(ctx) = CudaContext::new(0) else { return };
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu"), CompileOptions { arch: Some("sm_120"), ..Default::default() }).unwrap();
        let module = ctx.load_module(ptx).unwrap();
        unsafe {
            let f_wy = module.load_function("gdn_pf_wy").unwrap();
            sys::cuFuncSetAttribute(f_wy.cu_function(), sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 50176).result().unwrap();
            let f_st = module.load_function("gdn_pf_state_tc").unwrap();
            sys::cuFuncSetAttribute(f_st.cu_function(), sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 86016).result().unwrap();
        }
        let launch_smem = |name: &str, g: (u32, u32, u32), block: u32, smem: u32, args: &[u64]| {
            let func = module.load_function(name).unwrap();
            let mut vals = [0u64; 16];
            let mut ptrs = [std::ptr::null_mut::<c_void>(); 16];
            vals[..args.len()].copy_from_slice(args);
            for i in 0..args.len() {
                ptrs[i] = (&mut vals[i] as *mut u64).cast();
            }
            let cfg = sys::CUlaunchConfig {
                gridDimX: g.0,
                gridDimY: g.1,
                gridDimZ: g.2,
                blockDimX: block,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: smem,
                hStream: stream.cu_stream(),
                attrs: std::ptr::null_mut(),
                numAttrs: 0,
            };
            unsafe { sys::cuLaunchKernelEx(&cfg, func.cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }.unwrap();
        };
        let launch = |name: &str, g: (u32, u32, u32), block: u32, args: &[u64]| launch_smem(name, g, block, 0, args);
        let mut up = Up::new(stream.clone(), 0);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rng = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as i32 as f32) / (i32::MAX as f32)
        };
        let dtoh = |p: P, n: usize| -> Vec<f32> {
            let mut v = vec![0f32; n];
            unsafe { result::memcpy_dtoh_sync(&mut v, p) }.unwrap();
            v
        };
        let check = |tag: &str, a: &[f32], b: &[f32], tol: f32| {
            assert_eq!(a.len(), b.len());
            let mut mx_rel = 0f32;
            let mut mx_i = 0usize;
            for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
                let rel = (x - y).abs() / (1.0 + x.abs().max(y.abs()));
                if rel > mx_rel {
                    mx_rel = rel;
                    mx_i = idx;
                }
            }
            eprintln!("  parity {tag:22} max_rel_diff = {mx_rel:.2e}");
            assert!(mx_rel <= tol, "{tag}: max_rel_diff = {mx_rel} > {tol} at idx={mx_i} (a={}, b={})", a[mx_i], b[mx_i]);
        };

        let make_s8_sc = |pr: usize, cols: usize, d_f16: u16, rng: &mut dyn FnMut() -> f32| -> Vec<u8> {
            let nsb = cols / 256;
            let mut sc = vec![0u8; nsb * pr * 6];
            let (dp, up) = sc.split_at_mut(nsb * pr * 2);
            for c in dp.as_chunks_mut::<2>().0 {
                *c = d_f16.to_le_bytes();
            }
            for b in up {
                *b = ((rng().abs() * 200.0) as u8).max(1);
            }
            sc
        };

        // 1. mv_s8k_pf / _inj / _swiglu vs mv_s8k_tc / _inj / _swiglu & mv_s8k_n1 at T = 70 (crosses BN=64 & t_warp=32!)
        {
            let (lr, pr, cols, t) = (260usize, 288usize, 256usize, 70usize);
            let wq: Vec<u8> = (0..pr * cols).map(|_| ((rng() * 120.0) as i8) as u8).collect();
            let wsc = make_s8_sc(pr, cols, 0x2c00, &mut rng); // d = 0.0625
            let x: Vec<f32> = (0..t * cols).map(|_| rng()).collect();
            let dwq = up.bytes(&wq);
            let dweff = up.bytes(&wsc);
            let dx = up.f32s(&x);
            let y_tc = up.f4(t * lr);
            let y_pf = up.f4(t * lr);
            let y_n1 = up.f4(lr);
            let ys_tc = up.f4(t * (lr / 2));
            let ys_pf = up.f4(t * (lr / 2));
            let ys_n1 = up.f4(lr / 2);
            for off_t in (0..t).step_by(NB) {
                let n = (t - off_t).min(NB);
                launch(
                    "mv_s8k_tc",
                    ((pr / 16) as u32, 1, 1),
                    128,
                    &[dwq, dweff, dx + (off_t * cols * 4) as u64, y_tc + (off_t * lr * 4) as u64, lr as u64, pr as u64, cols as u64, n as u64],
                );
                launch(
                    "mv_s8k_tc_swiglu",
                    ((pr / 16) as u32, 1, 1),
                    128,
                    &[dwq, dweff, dx + (off_t * cols * 4) as u64, ys_tc + (off_t * (lr / 2) * 4) as u64, lr as u64, pr as u64, cols as u64, n as u64],
                );
            }
            launch("mv_s8k_n1", ((pr / 8) as u32, 1, 1), 128, &[dwq, dweff, dx, y_n1, lr as u64, pr as u64, cols as u64]);
            launch("mv_s8k_n1_swiglu", ((pr / 8) as u32, 1, 1), 128, &[dwq, dweff, dx, ys_n1, lr as u64, pr as u64, cols as u64]);
            launch("mv_s8k_pf", (t.div_ceil(64) as u32, lr.div_ceil(64) as u32, 1), 256, &[dwq, dweff, dx, y_pf, lr as u64, pr as u64, cols as u64, t as u64]);
            launch(
                "mv_s8k_pf_swiglu",
                (t.div_ceil(64) as u32, lr.div_ceil(64) as u32, 1),
                256,
                &[dwq, dweff, dx, ys_pf, lr as u64, pr as u64, cols as u64, t as u64],
            );
            stream.synchronize().unwrap();
            let y_tc_h = dtoh(y_tc, t * lr);
            let ys_tc_h = dtoh(ys_tc, t * (lr / 2));
            check("mv_s8k_pf_t70", &y_tc_h, &dtoh(y_pf, t * lr), 1e-4);
            check("mv_s8k_pf_swiglu_t70", &ys_tc_h, &dtoh(ys_pf, t * (lr / 2)), 1e-4);
            check("mv_s8k_n1_vs_tc", &y_tc_h[..lr], &dtoh(y_n1, lr), 1e-3);
            check("mv_s8k_n1_swiglu_tc", &ys_tc_h[..lr / 2], &dtoh(ys_n1, lr / 2), 1e-3);

            // Also mv_s8k_pf_inj with logical_rows = D = 2048
            let (lr2, pr2) = (D, D);
            let wq2: Vec<u8> = (0..pr2 * cols).map(|_| ((rng() * 120.0) as i8) as u8).collect();
            let wsc2 = make_s8_sc(pr2, cols, 0x2c00, &mut rng);
            let inj: Vec<f32> = (0..t * HC).map(|_| rng()).collect();
            let (dwq2, dweff2, dinj) = (up.bytes(&wq2), up.bytes(&wsc2), up.f32s(&inj));
            let (h_tc, h_pf) = (up.f4(t * HCD), up.f4(t * HCD));
            for off_t in (0..t).step_by(NB) {
                let n = (t - off_t).min(NB);
                launch(
                    "mv_s8k_tc_inj",
                    ((pr2 / 16) as u32, 1, 1),
                    128,
                    &[
                        dwq2,
                        dweff2,
                        dx + (off_t * cols * 4) as u64,
                        h_tc + (off_t * HCD * 4) as u64,
                        dinj + (off_t * HC * 4) as u64,
                        lr2 as u64,
                        pr2 as u64,
                        cols as u64,
                        n as u64,
                    ],
                );
            }
            launch(
                "mv_s8k_pf_inj",
                (t.div_ceil(64) as u32, lr2.div_ceil(64) as u32, 1),
                256,
                &[dwq2, dweff2, dx, h_pf, dinj, lr2 as u64, pr2 as u64, cols as u64, t as u64],
            );
            stream.synchronize().unwrap();
            check("mv_s8k_pf_inj_t70", &dtoh(h_tc, t * HCD), &dtoh(h_pf, t * HCD), 1e-4);
        }

        // 2. hc_down_inj_pf + hc_t1_reduce_fwht_pf + hc_up_mix_pf vs _tc & _n1 (T = 70)
        {
            let (lr, pr, t) = (260usize, 288usize, 70usize);
            let wdq: Vec<u8> = (0..pr * HCD).map(|_| ((rng() * 100.0) as i8) as u8).collect();
            let wde = make_s8_sc(pr, HCD, 0x211e, &mut rng); // d = 0.01
            let wuq: Vec<u8> = (0..HCD * 256).map(|_| ((rng() * 100.0) as i8) as u8).collect();
            let wue = make_s8_sc(HCD, 256, 0x211e, &mut rng);
            let xr: Vec<f32> = (0..t * HCD).map(|_| rng()).collect();
            let hn: Vec<f32> = (0..t * HCD).map(|_| rng()).collect();
            let (dwdq, dwde, dwuq, dwue, dxr, dhn) = (up.bytes(&wdq), up.bytes(&wde), up.bytes(&wuq), up.bytes(&wue), up.f32s(&xr), up.f32s(&hn));
            let (t1_tc, t1_pf, t1_n1, injp_tc, injp_pf, inj_tc, inj_pf, inj_n1, t1h_tc, t1h, xin_tc, xin_pf, xin_n1) = (
                up.f4(4 * NB * 256),
                up.f4(4 * t * 256),
                up.f4(256),
                up.f4(4 * NB * HC),
                up.f4(4 * t * HC),
                up.f4(t * HC),
                up.f4(t * HC),
                up.f4(HC),
                up.f4(NB * 128),
                up.f4(t * 128),
                up.f4(t * D),
                up.f4(t * D),
                up.f4(D),
            );
            for off_t in (0..t).step_by(NB) {
                let n = (t - off_t).min(NB);
                launch(
                    "hc_down_inj_tc",
                    ((pr / 16) as u32, 4, 1),
                    128,
                    &[dwdq, dwde, dxr + (off_t * HCD * 4) as u64, t1_tc, injp_tc, lr as u64, pr as u64, n as u64],
                );
                launch("hc_t1_reduce_fwht_pf", (n as u32, 1, 1), 64, &[t1_tc, injp_tc, t1h_tc, inj_tc + (off_t * HC * 4) as u64, n as u64]);
                launch("hc_up_mix_tc", (256, 1, 1), 128, &[dwuq, dwue, t1h_tc, dhn + (off_t * HCD * 4) as u64, xin_tc + (off_t * D * 4) as u64, n as u64]);
            }
            launch("hc_down_inj_n1", ((pr / 4) as u32, 1, 1), 128, &[dwdq, dwde, dxr, t1_n1, inj_n1, lr as u64, pr as u64]);
            launch("hc_up_mix_n1", (128, 1, 1), 128, &[dwuq, dwue, t1_n1, dhn, xin_n1]);
            launch(
                "hc_down_inj_pf",
                (t.div_ceil(64) as u32, lr.div_ceil(64) as u32, 4),
                256,
                &[dwdq, dwde, dxr, t1_pf, injp_pf, lr as u64, pr as u64, t as u64],
            );
            launch("hc_t1_reduce_fwht_pf", (t as u32, 1, 1), 64, &[t1_pf, injp_pf, t1h, inj_pf, t as u64]);
            launch("hc_up_mix_pf", (t.div_ceil(64) as u32, 128, 1), 256, &[dwuq, dwue, t1h, dhn, xin_pf, t as u64]);
            stream.synchronize().unwrap();
            let inj_tc_h = dtoh(inj_tc, t * HC);
            let xin_tc_h = dtoh(xin_tc, t * D);
            check("hc_inj_pf_t70", &inj_tc_h, &dtoh(inj_pf, t * HC), 1e-3);
            check("hc_up_mix_pf_t70", &xin_tc_h, &dtoh(xin_pf, t * D), 2e-3);
            check("hc_inj_n1_vs_tc", &inj_tc_h[..HC], &dtoh(inj_n1, HC), 2e-3);
            check("hc_up_mix_n1_vs_tc", &xin_tc_h[..D], &dtoh(xin_n1, D), 2e-3);
        }

        // 3. gdn_qkvz_s6_pf & gdn_qkvz_s6_n1 & gdn_ab_bf16_pf & router_gemm_pf+router_topk_sort_pf vs _tc (T = 70)
        {
            let t = 70usize;
            let n_tiles8 = 12288 / 8;
            let mut w_s6 = vec![0u8; n_tiles8 * 12672];
            for tile in w_s6.as_chunks_mut::<12672>().0 {
                for b in &mut tile[..12544] {
                    *b = ((rng().abs() * 250.0) as u8).max(1);
                }
                for c in tile[12544..].as_chunks_mut::<2>().0 {
                    *c = 0x2400u16.to_le_bytes();
                } // d = 1/64
            }
            let x: Vec<f32> = (0..t * D).map(|_| rng()).collect();
            let (dw, dx) = (up.bytes(&w_s6), up.f32s(&x));
            let (raw_tc, z_tc, raw_pf, z_pf, raw_n1, z_n1) = (up.f4(t * 8192), up.f4(t * 4096), up.f4(t * 8192), up.f4(t * 4096), up.f4(8192), up.f4(4096));
            for off_t in (0..t).step_by(NB) {
                let n = (t - off_t).min(NB);
                launch(
                    "gdn_qkvz_s6_tc",
                    (12288 / 16, 1, 1),
                    128,
                    &[dw, dx + (off_t * D * 4) as u64, raw_tc + (off_t * 8192 * 4) as u64, z_tc + (off_t * 4096 * 4) as u64, n as u64],
                );
            }
            launch("gdn_qkvz_s6_n1", (12288 / 32, 1, 1), 128, &[dw, dx, raw_n1, z_n1]);
            launch("gdn_qkvz_s6_pf", (t.div_ceil(64) as u32, 12288 / 64, 1), 256, &[dw, dx, raw_pf, z_pf, t as u64]);
            stream.synchronize().unwrap();
            let raw_tc_h = dtoh(raw_tc, t * 8192);
            let z_tc_h = dtoh(z_tc, t * 4096);
            check("gdn_qkvz_s6_pf_raw70", &raw_tc_h, &dtoh(raw_pf, t * 8192), 1e-4);
            check("gdn_qkvz_s6_pf_z70", &z_tc_h, &dtoh(z_pf, t * 4096), 1e-4);
            check("gdn_qkvz_s6_n1_raw", &raw_tc_h[..8192], &dtoh(raw_n1, 8192), 5e-3);
            check("gdn_qkvz_s6_n1_z", &z_tc_h[..4096], &dtoh(z_n1, 4096), 5e-3);

            // gdn_ab_bf16_pf vs gdn_ab_bf16
            let w_ab: Vec<u16> = (0..64 * D).map(|_| (rng().to_bits() >> 16) as u16).collect();
            let dw_ab = up.bytes(as_bytes(&w_ab));
            let (ga_tc, gb_tc, ga_pf, gb_pf) = (up.f4(t * 32), up.f4(t * 32), up.f4(t * 32), up.f4(t * 32));
            for off_t in (0..t).step_by(NB) {
                let n = (t - off_t).min(NB);
                launch(
                    "gdn_ab_bf16",
                    (64, 1, 1),
                    32,
                    &[dw_ab, dx + (off_t * D * 4) as u64, ga_tc + (off_t * 32 * 4) as u64, gb_tc + (off_t * 32 * 4) as u64, n as u64],
                );
            }
            launch("gdn_ab_bf16_pf", (t.div_ceil(32) as u32, 4, 1), 128, &[dw_ab, dx, ga_pf, gb_pf, t as u64]);
            stream.synchronize().unwrap();
            check("gdn_ab_bf16_pf_ga70", &dtoh(ga_tc, t * 32), &dtoh(ga_pf, t * 32), 1e-4);
            check("gdn_ab_bf16_pf_gb70", &dtoh(gb_tc, t * 32), &dtoh(gb_pf, t * 32), 1e-4);

            // router_gemm_pf + router_topk_pf + router_sort_pf vs router_topk_sort
            let w_rt: Vec<u16> = (0..257 * D).map(|_| (rng().to_bits() >> 16) as u16).collect();
            let dw_rt = up.bytes(as_bytes(&w_rt));
            let (ids_tc, wts_tc, sg_tc, ids_pf, wts_pf, sg_pf) = (up.f4(t * 8), up.f4(t * 8), up.f4(t), up.f4(t * 8), up.f4(t * 8), up.f4(t));
            let (ord_tc, off_tc, al_tc, ac_tc, done_tc, part_tc) = (up.f4(NB * 8), up.f4(257), up.f4(NB * 8), up.f4(1), up.f4(1), up.f4(4 * NB * 257));
            let (rls_pf, ord_pf, off_pf, te, tb, tc_b, nt_b) = (up.f4(t * 257), up.f4(t * 8), up.f4(257), up.f4(512), up.f4(512), up.f4(512), up.f4(1));
            for off_t in (0..t).step_by(NB) {
                let n = (t - off_t).min(NB);
                launch(
                    "router_topk_sort",
                    (32, 1, 1),
                    256,
                    &[
                        dw_rt,
                        dx + (off_t * D * 4) as u64,
                        ids_tc + (off_t * 8 * 4) as u64,
                        wts_tc + (off_t * 8 * 4) as u64,
                        sg_tc + (off_t * 4) as u64,
                        ord_tc,
                        off_tc,
                        al_tc,
                        ac_tc,
                        done_tc,
                        part_tc,
                        n as u64,
                    ],
                );
            }
            launch("router_gemm_pf", (t.div_ceil(32) as u32, 16, 1), 128, &[dw_rt, dx, rls_pf, t as u64]);
            launch("router_topk_pf", (t.div_ceil(8) as u32, 1, 1), 256, &[rls_pf, ids_pf, wts_pf, sg_pf, t as u64]);
            launch("router_sort_pf", (1, 1, 1), 256, &[ids_pf, ord_pf, off_pf, te, tb, tc_b, nt_b, t as u64]);
            stream.synchronize().unwrap();
            check("router_sg_pf_t70", &dtoh(sg_tc, t), &dtoh(sg_pf, t), 1e-4);
            check("router_wts_pf_t70", &dtoh(wts_tc, t * 8), &dtoh(wts_pf, t * 8), 1e-4);
        }

        // 4. moe_gu_pf & moe_dn_pf (INT8 Tensor Core mma_s8, PF_MT=32 -> cnt=29 crossing all 4 N-tiles!) vs moe_gu_t & moe_dn_t (dp4a) for all 4 codes (1, 7, 3, 4)
        {
            let t = 29usize;
            let codes = [1u32, 7u32, 3u32, 4u32];
            let s15_lut = up.bytes(as_bytes(&strata::build_s15_lut()));
            let fake_e8p: Vec<[u8; 8]> = (0..256).map(|i| std::array::from_fn(|j| (((i + j) % 7) as i8 - 3) as u8)).collect();
            let e8p_lut = up.bytes(as_bytes(&strata::build_e8p_lut(&fake_e8p)));
            let xq_v: Vec<u32> = (0..t * (D / 4))
                .map(|_| {
                    let mut w = 0u32;
                    for b in 0..4 {
                        w |= (((rng() * 100.0) as i8) as u8 as u32) << (8 * b);
                    }
                    w
                })
                .collect();
            let xss_v: Vec<f32> = (0..t * (D / 64) * 2).map(|i| if i % 2 == 0 { rng().abs() * 0.02 } else { rng() * 50.0 }).collect();
            let dxq = up.bytes(as_bytes(&xq_v));
            let dxss = up.f32s(&xss_v);
            let aq_v: Vec<u32> = (0..t * 8 * (512 / 4))
                .map(|_| {
                    let mut w = 0u32;
                    for b in 0..4 {
                        w |= (((rng() * 100.0) as i8) as u8 as u32) << (8 * b);
                    }
                    w
                })
                .collect();
            let ass_v: Vec<f32> = (0..t * 8 * (512 / 64) * 2).map(|i| if i % 2 == 0 { rng().abs() * 0.02 } else { rng() * 50.0 }).collect();
            let daq = up.bytes(as_bytes(&aq_v));
            let dass = up.f32s(&ass_v);

            let mut metas = vec![[0u64; 4]; 256];
            for (e, &code) in codes.iter().enumerate() {
                let gu_bytes = strata::exp_mat_bytes(code as u8, 1024, D);
                let dn_bytes = strata::exp_mat_bytes(code as u8, D, 512);
                let mut gu_d = vec![0u8; gu_bytes];
                let mut dn_d = vec![0u8; dn_bytes];
                for b in &mut gu_d {
                    *b = ((rng().abs() * 250.0) as u8).max(1);
                }
                for b in &mut dn_d {
                    *b = ((rng().abs() * 250.0) as u8).max(1);
                }
                let set_d_ones = |buf: &mut [u8], rows: usize, cols: usize| {
                    let nsb = cols / 256;
                    let d_off = buf.len() - nsb * rows * 2;
                    for c in buf[d_off..].as_chunks_mut::<2>().0 {
                        *c = 0x3c00u16.to_le_bytes();
                    }
                };
                set_d_ones(&mut gu_d, 1024, D);
                set_d_ones(&mut dn_d, D, 512);
                let sxd_d: Vec<u8> = (0..512).flat_map(|_| 0x3c00u16.to_le_bytes()).collect();
                let (p_gu, p_dn, p_sxd) = (up.bytes(&gu_d), up.bytes(&dn_d), up.bytes(&sxd_d));
                metas[e] = [p_gu, p_dn, p_sxd, (code as u64) | ((code as u64) << 32)];
            }
            let dmeta = up.bytes(as_bytes(&metas));
            // Reference: run moe_gu_t / moe_dn_t across cnt=1, 3, 7, 8, 6, 4 (sum=29, covering cnt==1, 2..=4, >4!)
            let act_t = up.f4(t * 8 * 512);
            let yd_t = up.f4(t * 8 * D);
            let act_list = [0i32, 1, 2, 3];
            let dact_list = up.bytes(as_bytes(&act_list));
            let dact_cnt = up.bytes(as_bytes(&[4i32]));
            for (tok_off, n) in [(0usize, 1usize), (1usize, 3usize), (4usize, 7usize), (11usize, 8usize), (19usize, 6usize), (25usize, 4usize)] {
                let mut order = vec![0i32; 4 * n];
                let mut off = vec![0i32; 257];
                for e in 0..4 {
                    off[e] = (e * n) as i32;
                    for c in 0..n {
                        order[e * n + c] = ((tok_off + c) * 8 + e) as i32;
                    }
                }
                off[4..=256].fill((4 * n) as i32);
                let (dorder, doff) = (up.bytes(as_bytes(&order)), up.bytes(as_bytes(&off)));
                launch("moe_gu_t", (16, 4, 1), 128, &[dmeta, 0, dorder, doff, dact_list, dact_cnt, dxq, dxss, act_t, s15_lut, e8p_lut]);
                launch("moe_dn_t", ((D / 128) as u32, 4, 1), 128, &[dmeta, 0, dorder, doff, dact_list, dact_cnt, daq, dass, yd_t, s15_lut, e8p_lut]);
            }
            // Also test moe_gu_n1 & moe_dn_n1 (Split-K=4 / Split-K=2) on tok 0 across all 4 codes!
            let ids_n1 = [0i32, 1, 2, 3, 0, 1, 2, 3];
            let dids_n1 = up.bytes(as_bytes(&ids_n1));
            let act_n1 = up.f4(8 * 512);
            let yd_n1 = up.f4(8 * D);
            launch("moe_gu_n1", (32, 8, 1), 128, &[dmeta, 0, dids_n1, dxq, dxss, act_n1, s15_lut, e8p_lut]);
            launch("moe_dn_n1", ((D / 64) as u32, 8, 1), 128, &[dmeta, 0, dids_n1, daq, dass, yd_n1, s15_lut, e8p_lut]);
            // PF_MT=32: single task of cnt=29 per expert (crosses all 4 N-tiles: 8+8+8+5)!
            let mut order_pf = vec![0i32; 4 * t];
            let task_beg = [0i32, t as i32, (2 * t) as i32, (3 * t) as i32];
            let task_cnt = [t as i32; 4];
            for e in 0..4 {
                for c in 0..t {
                    order_pf[e * t + c] = (c * 8 + e) as i32;
                }
            }
            let (dorder_pf, dtask_beg, dtask_cnt) = (up.bytes(as_bytes(&order_pf)), up.bytes(as_bytes(&task_beg)), up.bytes(as_bytes(&task_cnt)));
            let act_pf = up.f4(t * 8 * 512);
            let yd_pf = up.f4(t * 8 * D);
            launch("moe_gu_pf", (4, 8, 1), 128, &[dmeta, 0, dorder_pf, dact_list, dtask_beg, dtask_cnt, dact_cnt, dxq, dxss, act_pf, s15_lut, e8p_lut]);
            launch(
                "moe_dn_pf",
                (4, (D / 128) as u32, 1),
                128,
                &[dmeta, 0, dorder_pf, dact_list, dtask_beg, dtask_cnt, dact_cnt, daq, dass, yd_pf, s15_lut, e8p_lut],
            );
            stream.synchronize().unwrap();
            let act_pf_h = dtoh(act_pf, t * 8 * 512);
            let yd_pf_h = dtoh(yd_pf, t * 8 * D);
            check("moe_gu_pf_tc32_all4", &dtoh(act_t, t * 8 * 512), &act_pf_h, 1e-4);
            check("moe_dn_pf_tc32_all4", &dtoh(yd_t, t * 8 * D), &yd_pf_h, 1e-4);
            check("moe_gu_n1_all4", &dtoh(act_n1, 4 * 512), &act_pf_h[..4 * 512], 1e-4);
            check("moe_dn_n1_all4", &dtoh(yd_n1, 4 * D), &yd_pf_h[..4 * D], 1e-4);
        }

        // 5. gdn_step_reg (n=8 vs 8x n=1) & gdn_commit_reg (V-split=4 keep=5 vs 5x n=1 on S4 & hist!)
        {
            let n = 8usize;
            let keep = 5usize;
            let raw_v: Vec<f32> = (0..n * 8192).map(|_| rng() * 0.5).collect();
            let conv_v: Vec<f32> = (0..8192 * 4).map(|_| rng() * 0.5).collect();
            let hist0: Vec<f32> = (0..8192 * 3).map(|_| rng() * 0.5).collect();
            let ga_v: Vec<f32> = (0..n * 32).map(|_| rng()).collect();
            let gb_v: Vec<f32> = (0..n * 32).map(|_| rng()).collect();
            let a_neg_v: Vec<f32> = (0..32).map(|_| -rng().abs() - 0.1).collect();
            let dtb_v: Vec<f32> = (0..32).map(|_| rng() * 0.5).collect();
            let s0: Vec<f32> = (0..32 * 128 * 128).map(|_| rng() * 0.2).collect();
            let z_v: Vec<f32> = (0..n * 4096).map(|_| rng()).collect();
            let norm_v: Vec<f32> = (0..128).map(|_| 0.5 + rng().abs()).collect();

            let (draw, dconv, dga, dgb, dan, ddtb, dz, dnorm) =
                (up.f32s(&raw_v), up.f32s(&conv_v), up.f32s(&ga_v), up.f32s(&gb_v), up.f32s(&a_neg_v), up.f32s(&dtb_v), up.f32s(&z_v), up.f32s(&norm_v));
            // Reference: 8x n=1 in-place, saving S4 & hist after keep=5
            let (ds_ref, dhist_ref, dout_ref, ddone16) = (up.f32s(&s0), up.f32s(&hist0), up.f4(n * 4096), up.zeros(16 * 4));
            let mut s_ref5 = vec![];
            let mut h_ref5 = vec![];
            for b in 0..n {
                launch(
                    "gdn_step_reg",
                    (32, 1, 1),
                    256,
                    &[
                        draw + (b * 8192 * 4) as u64,
                        dconv,
                        dhist_ref,
                        dga + (b * 32 * 4) as u64,
                        dgb + (b * 32 * 4) as u64,
                        dan,
                        ddtb,
                        ds_ref,
                        dz + (b * 4096 * 4) as u64,
                        dnorm,
                        dout_ref + (b * 4096 * 4) as u64,
                        1,
                        1,
                        ddone16,
                    ],
                );
                if b + 1 == keep {
                    stream.synchronize().unwrap();
                    s_ref5 = dtoh(ds_ref, 32 * 128 * 128);
                    h_ref5 = dtoh(dhist_ref, 8192 * 3);
                }
            }
            // Test A: n=8 commit_inplace=1
            let (ds_n8, dhist_n8, dout_n8) = (up.f32s(&s0), up.f32s(&hist0), up.f4(n * 4096));
            launch("gdn_step_reg", (32, 1, 1), 256, &[draw, dconv, dhist_n8, dga, dgb, dan, ddtb, ds_n8, dz, dnorm, dout_n8, n as u64, 1, ddone16]);
            // Test B: gdn_commit_reg V-split=4 keep=5
            let (ds_cm, dhist_cm, dkeep) = (up.f32s(&s0), up.f32s(&hist0), up.bytes(as_bytes(&[keep as i32])));
            launch("gdn_commit_reg", (32, 4, 1), 128, &[draw, dconv, dhist_cm, dga, dgb, dan, ddtb, ds_cm, dkeep, ddone16]);
            stream.synchronize().unwrap();
            check("gdn_step_n8_out", &dtoh(dout_ref, n * 4096), &dtoh(dout_n8, n * 4096), 1e-5);
            check("gdn_step_n8_state", &dtoh(ds_ref, 32 * 128 * 128), &dtoh(ds_n8, 32 * 128 * 128), 1e-5);
            check("gdn_step_n8_hist", &dtoh(dhist_ref, 8192 * 3), &dtoh(dhist_n8, 8192 * 3), 1e-6);
            check("gdn_commit_k5_state", &s_ref5, &dtoh(ds_cm, 32 * 128 * 128), 1e-5);
            check("gdn_commit_k5_hist", &h_ref5, &dtoh(dhist_cm, 8192 * 3), 1e-6);
            let done_after = dtoh(ddone16, 16);
            assert!(done_after.iter().all(|&x| x.to_bits() == 0), "gdn_commit_reg did not reset done16");
        }

        // 6. DFly2 Q4_32 (quant_rows_bf16_q4 + mv_q4_n1 vs mv_q4_tc / _add / _swiglu) & Dynamic Top-K 1-bit lm_head (K=D bit-exact!)
        {
            let (rows, cols, t) = (128usize, 2048usize, 8usize);
            let w_bf16: Vec<u16> = (0..rows * cols).map(|_| ((rng() * 0.5).to_bits() >> 16) as u16).collect();
            let x_v: Vec<f32> = (0..t * cols).map(|_| rng()).collect();
            let base_v: Vec<f32> = (0..rows).map(|_| rng() * 0.3).collect();
            let (dw_bf16, dx, dbase) = (up.bytes(as_bytes(&w_bf16)), up.f32s(&x_v), up.f32s(&base_v));
            let (dw_q4, dsc_q4) = (up.alloc(rows * (cols / 2)), up.alloc(rows * (cols / 32) * 2));
            launch("quant_rows_bf16_q4", (rows as u32, 1, 1), 256, &[dw_bf16, cols as u64, dw_q4, dsc_q4]);
            let (y_n1, y_n1_b, y_tc, y_tc_add, y_tc_sw) = (up.f4(rows), up.f4(rows), up.f4(t * rows), up.f32s(&base_v), up.f4(t * (rows / 2)));
            launch("mv_q4_n1", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_q4, dsc_q4, dx, 0, y_n1, rows as u64, cols as u64]);
            launch("mv_q4_n1", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_q4, dsc_q4, dx, dbase, y_n1_b, rows as u64, cols as u64]);
            launch("mv_q4_tc", (rows.div_ceil(32) as u32, 1, 1), 256, &[dw_q4, dsc_q4, dx, y_tc, rows as u64, cols as u64, t as u64]);
            launch("mv_q4_tc_add", (rows.div_ceil(32) as u32, 1, 1), 256, &[dw_q4, dsc_q4, dx, y_tc_add, rows as u64, cols as u64, 1]);
            launch("mv_q4_tc_swiglu", (rows.div_ceil(32) as u32, 1, 1), 256, &[dw_q4, dsc_q4, dx, y_tc_sw, rows as u64, cols as u64, t as u64]);
            stream.synchronize().unwrap();
            let y_n1_h = dtoh(y_n1, rows);
            let y_tc_h = dtoh(y_tc, t * rows);
            check("mv_q4_n1_vs_tc", &y_n1_h, &y_tc_h[..rows], 1e-4);
            check("mv_q4_n1_base_vs_add", &dtoh(y_n1_b, rows), &dtoh(y_tc_add, rows), 1e-4);
            let sw_ref: Vec<f32> = (0..t * (rows / 2))
                .map(|idx| {
                    let b = idx / (rows / 2);
                    let i = idx % (rows / 2);
                    let g = y_tc_h[b * rows + 2 * i];
                    let u = y_tc_h[b * rows + 2 * i + 1];
                    (g / (1.0 + (-g).exp())) * u
                })
                .collect();
            check("mv_q4_tc_swiglu", &sw_ref, &dtoh(y_tc_sw, t * (rows / 2)), 1e-4);

            // build_lm_q1_t + quant_x_lm_dyn (K=D=2048) + lm_q1_dyn_topk vs build_lm_q1 + lm_q1_topk (must find EXACT same argmax!)
            let (vrows, vpr, ng32_pad) = (2048usize, 2048usize, 64usize); // 2 tiles of 1024 rows
            let mut wq_lm: Vec<u8> = (0..vpr * D).map(|_| ((rng() * 120.0) as i8) as u8).collect();
            let wsc_lm = make_s8_sc(vpr, D, 0x2c00, &mut rng);
            let x_lm: Vec<f32> = (0..D).map(|_| rng()).collect();
            // Plant a strong signal in row 1337 so argmax is unambiguous!
            let mut x_rot = x_lm.clone();
            strata::fwht128(&mut x_rot);
            for c in 0..D {
                wq_lm[1337 * D + c] = (if x_rot[c] >= 0.0 { 120i8 } else { -120i8 }) as u8;
            }
            let (dwq_lm, dwsc_lm, dx_lm) = (up.bytes(&wq_lm), up.bytes(&wsc_lm), up.f32s(&x_lm));
            let (dq1, dsc1, dq1_t, dsc1_t) = (up.alloc(vrows * (D / 32) * 4), up.f4(vrows), up.alloc(D * ng32_pad * 4), up.f4(vrows));
            launch("build_lm_q1", (vrows as u32, 1, 1), 64, &[dwq_lm, dwsc_lm, dq1, dsc1, vrows as u64, vpr as u64]);
            launch("build_lm_q1_t", (ng32_pad as u32, 1, 1), 256, &[dwq_lm, dwsc_lm, dq1_t, dsc1_t, vrows as u64, vpr as u64, ng32_pad as u64]);
            let (dh1_r, dsel, dxp1, dxp2, dqsum1, dqsum2, dcv1, dci1, dcv2, dci2) =
                (up.f4(D), up.alloc(D * 2), up.f4(384), up.f4(384), up.f4(1), up.f4(1), up.f4(16), up.f4(16), up.f4(16), up.f4(16));
            launch("quant_x_lm_bp6", (1, 1, 1), 512, &[dx_lm, dh1_r, dxp1, dqsum1]);
            launch("lm_q1_topk", (4, 1, 1), 256, &[dq1, dsc1, dxp1, dqsum1, dcv1, dci1, vrows as u64]);
            launch("quant_x_lm_dyn", (1, 1, 1), 512, &[dx_lm, dh1_r, dsel, dxp2, dqsum2, D as u64]);
            launch(
                "lm_q1_dyn_topk",
                ((ng32_pad / 32) as u32, 1, 1),
                128,
                &[dq1_t, dsc1_t, dsel, dxp2, dqsum2, dcv2, dci2, vrows as u64, ng32_pad as u64, D as u64],
            );
            stream.synchronize().unwrap();
            check("build_lm_q1_t_sc1", &dtoh(dsc1, vrows), &dtoh(dsc1_t, vrows), 1e-5);
            let cv1 = dtoh(dcv1, 8);
            let cv2 = dtoh(dcv2, 4);
            let max1 = cv1.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let max2 = cv2.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let diff_dyn = (max1 - max2).abs() / (1.0 + max1.abs());
            eprintln!("  parity lm_q1_dyn_k2048_top1   max_rel_diff = {diff_dyn:.2e} (top1={max2:.2})");
            assert!(diff_dyn <= 1e-5, "lm_q1_dyn_topk K=2048 mismatch: {max1} vs {max2}");

            // mma_s8 lm_q1_topk_batch + lm_q2_topk_batch + lm_s8k_rescore_mt (n = 8 tokens, distinct winning rows!)
            let targets = [13usize, 137, 511, 777, 1024, 1337, 1789, 2040];
            let mut x_b8 = vec![0f32; NB * D];
            let mut wq_b = wq_lm.clone();
            for (b, &row_id) in targets.iter().enumerate() {
                for c in 0..D {
                    x_b8[b * D + c] = rng();
                }
                let mut xr = x_b8[b * D..(b + 1) * D].to_vec();
                strata::fwht128(&mut xr);
                for c in 0..D {
                    wq_b[row_id * D + c] = (if xr[c] >= 0.0 { 120i8 } else { -120i8 }) as u8;
                }
            }
            let (dwq_b, dx_b8) = (up.bytes(&wq_b), up.f32s(&x_b8));
            let (dq1_b, dsc1_b, dq2_b, dsc2_b) = (up.alloc(vrows * (D / 32) * 4), up.f4(vrows), up.alloc(vrows * (D / 16) * 4), up.f4(vrows));
            launch("build_lm_q1", (vrows as u32, 1, 1), 64, &[dwq_b, dwsc_lm, dq1_b, dsc1_b, vrows as u64, vpr as u64]);
            launch("build_lm_q2", (vrows as u32, 1, 1), 128, &[dwq_b, dwsc_lm, dq2_b, dsc2_b, vrows as u64, vpr as u64]);
            let (dxr_b, dxq_b, dqsum_b, dcv_b, dci_b, dbest_b, dam_b) =
                (up.f4(NB * D), up.f4(NB * (D / 4)), up.f4(NB), up.f4(NB * 16), up.f4(NB * 16), up.zeros(NB * 8), up.f4(NB));
            launch("quant_x_lm", (NB as u32, 1, 1), 512, &[dx_b8, dxr_b, dxq_b, dqsum_b]);
            for (tag, kname, dq, dsc) in [("lm_q1_batch_mma", "lm_q1_topk_batch", dq1_b, dsc1_b), ("lm_q2_batch_mma", "lm_q2_topk_batch", dq2_b, dsc2_b)] {
                launch(kname, (4, 1, 1), 256, &[dq, dsc, dxq_b, dqsum_b, dcv_b, dci_b, vrows as u64, NB as u64]);
                launch("lm_s8k_rescore_mt", (1, NB as u32, 1), 256, &[dwq_b, dwsc_lm, vpr as u64, dxr_b, dcv_b, dci_b, 8, dbest_b]);
                launch("unpack_argmax", (1, 1, 1), 32, &[dbest_b, dam_b, NB as u64]);
                stream.synchronize().unwrap();
                let mut am = [0i32; NB];
                unsafe { result::memcpy_dtoh_sync(&mut am, dam_b) }.unwrap();
                let got: Vec<usize> = am.iter().map(|&v| v as usize).collect();
                eprintln!("  parity {tag:22} got={got:?}");
                assert_eq!(got, targets, "{tag} argmax mismatch");
            }
        }

        // 7. Chunkwise Parallel GDN Prefill (gdn_pf_wy + gdn_pf_state_tc) vs gdn_step_reg at T = 130 (2x64 + 2 tail!)
        {
            let t = 130usize;
            let nchunks = t.div_ceil(64);
            let raw_v: Vec<f32> = (0..t * 8192).map(|_| rng() * 0.5).collect();
            let conv_v: Vec<f32> = (0..8192 * 4).map(|_| rng() * 0.5).collect();
            let hist0: Vec<f32> = (0..8192 * 3).map(|_| rng() * 0.5).collect();
            let ga_v: Vec<f32> = (0..t * 32).map(|_| rng()).collect();
            let gb_v: Vec<f32> = (0..t * 32).map(|_| rng()).collect();
            let a_neg_v: Vec<f32> = (0..32).map(|_| -rng().abs() - 0.1).collect();
            let dtb_v: Vec<f32> = (0..32).map(|_| rng() * 0.5).collect();
            let s0: Vec<f32> = (0..32 * 128 * 128).map(|_| rng() * 0.2).collect();
            let z_v: Vec<f32> = (0..t * 4096).map(|_| rng()).collect();
            let norm_v: Vec<f32> = (0..128).map(|_| 0.5 + rng().abs()).collect();

            let (draw, dconv, dga, dgb, dan, ddtb, dz, dnorm, ddone16) = (
                up.f32s(&raw_v),
                up.f32s(&conv_v),
                up.f32s(&ga_v),
                up.f32s(&gb_v),
                up.f32s(&a_neg_v),
                up.f32s(&dtb_v),
                up.f32s(&z_v),
                up.f32s(&norm_v),
                up.zeros(16 * 4),
            );
            let (ds_ref, dhist_ref, dout_ref) = (up.f32s(&s0), up.f32s(&hist0), up.f4(t * 4096));
            launch("gdn_step_reg", (32, 1, 1), 256, &[draw, dconv, dhist_ref, dga, dgb, dan, ddtb, ds_ref, dz, dnorm, dout_ref, t as u64, 1, ddone16]);

            let (ds_pf, dhist_pf, dout_pf) = (up.f32s(&s0), up.f32s(&hist0), up.f4(t * 4096));
            let align256 = |x: usize| (x + 255) & !255;
            let off_q = 0usize;
            let off_k = align256(off_q + t * 16 * 128 * 2);
            let off_w = align256(off_k + t * 16 * 128 * 2);
            let off_u = align256(off_w + t * 32 * 128 * 2);
            let off_a = align256(off_u + t * 32 * 128 * 2);
            let off_g = align256(off_a + nchunks * 32 * 64 * 64 * 2);
            let scratch = up.alloc(off_g + t * 32 * 4);
            let (bq, bk, bw, bu, ba, bg) = (
                scratch + off_q as u64,
                scratch + off_k as u64,
                scratch + off_w as u64,
                scratch + off_u as u64,
                scratch + off_a as u64,
                scratch + off_g as u64,
            );
            launch_smem("gdn_pf_wy", (32, nchunks as u32, 1), 256, 49664, &[draw, dconv, dhist_pf, dga, dgb, dan, ddtb, bq, bk, bw, bu, ba, bg, t as u64]);
            launch_smem("gdn_pf_state_tc", (32, 1, 1), 256, 85760, &[bq, bk, bw, bu, ba, bg, draw, dhist_pf, ds_pf, dz, dnorm, dout_pf, t as u64, ddone16]);
            stream.synchronize().unwrap();
            check("gdn_pf_t130_out", &dtoh(dout_ref, t * 4096), &dtoh(dout_pf, t * 4096), 5e-3);
            check("gdn_pf_t130_state", &dtoh(ds_ref, 32 * 128 * 128), &dtoh(ds_pf, 32 * 128 * 128), 5e-3);
            check("gdn_pf_t130_hist", &dtoh(dhist_ref, 8192 * 3), &dtoh(dhist_pf, 8192 * 3), 1e-6);
            let done_after = dtoh(ddone16, 16);
            assert!(done_after.iter().all(|&x| x.to_bits() == 0), "gdn_pf_state_tc did not reset done16");
        }

        // 8. FlashAttention-2 TC Prefill (attn_prefill_tc) vs attn_bf16_fwht at T = 70, pos0 = 25 & ple_conv shift-register parity
        {
            let (t, pos0) = (70usize, 25usize);
            let kv_tot = pos0 + t;
            let qs_v: Vec<f32> = (0..t * 16 * 256).map(|_| rng() * 0.5).collect();
            let kc_v: Vec<u16> = (0..kv_tot * 2 * 256).map(|_| ((rng() * 0.5).to_bits() >> 16) as u16).collect();
            let vc_v: Vec<u16> = (0..kv_tot * 2 * 256).map(|_| ((rng() * 0.5).to_bits() >> 16) as u16).collect();
            let qkv_v: Vec<f32> = (0..t * 9216).map(|_| rng()).collect();
            let (dqs, dkc, dvc, dqkv, dpp) =
                (up.f32s(&qs_v), up.bytes(as_bytes(&kc_v)), up.bytes(as_bytes(&vc_v)), up.f32s(&qkv_v), up.bytes(as_bytes(&[pos0 as i32])));
            let (dout_ref, dout_pf) = (up.f4(t * 4096), up.f4(t * 4096));
            launch("attn_bf16_fwht", (16, t as u32, 1), 256, &[dqs, dkc, dvc, dqkv, dout_ref, dpp]);
            launch("attn_prefill_tc", (t.div_ceil(16) as u32, 16, 1), 128, &[dqs, dkc, dvc, dqkv, dout_pf, dpp, t as u64]);
            stream.synchronize().unwrap();
            check("attn_prefill_tc_t70", &dtoh(dout_ref, t * 4096), &dtoh(dout_pf, t * 4096), 5e-3);

            // ple_conv shift-register parity vs exact CPU formula (n = 15 > 9!)
            let n_ple = 15usize;
            let gv_v: Vec<f32> = (0..n_ple * HCD).map(|_| rng() * 0.5).collect();
            let gvn_v: Vec<f32> = (0..n_ple * HCD).map(|_| rng() * 0.5).collect();
            let w_v: Vec<f32> = (0..HCD * 4).map(|_| rng() * 0.5).collect();
            let hist_v: Vec<f32> = (0..9 * HCD).map(|_| rng() * 0.5).collect();
            let h0_v: Vec<f32> = (0..n_ple * HCD).map(|_| rng() * 0.5).collect();
            let (dgv, dgvn, dw, dhist, dh) = (up.f32s(&gv_v), up.f32s(&gvn_v), up.f32s(&w_v), up.f32s(&hist_v), up.f32s(&h0_v));
            launch("ple_conv", ((HCD / 256) as u32, 1, 1), 256, &[dgv, dgvn, dw, dhist, dh, n_ple as u64, 1]);
            stream.synchronize().unwrap();
            let mut h_cpu = h0_v.clone();
            let mut hist_cpu = vec![0f32; 9 * HCD];
            let at = |t_idx: usize, c: usize| if t_idx < 9 { hist_v[t_idx * HCD + c] } else { gvn_v[(t_idx - 9) * HCD + c] };
            for c in 0..HCD {
                let (k0, k1, k2, k3) = (w_v[c * 4], w_v[c * 4 + 1], w_v[c * 4 + 2], w_v[c * 4 + 3]);
                for b in 0..n_ple {
                    let x = k0 * at(b, c) + k1 * at(b + 3, c) + k2 * at(b + 6, c) + k3 * at(b + 9, c);
                    h_cpu[b * HCD + c] += gv_v[b * HCD + c] + x / (1.0 + (-x).exp());
                }
                for i in 0..9 {
                    hist_cpu[i * HCD + c] = at(n_ple + i, c);
                }
            }
            check("ple_conv_h", &h_cpu, &dtoh(dh, n_ple * HCD), 1e-5);
            check("ple_conv_hist", &hist_cpu, &dtoh(dhist, 9 * HCD), 1e-6);
        }
    }
}
