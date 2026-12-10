//! GPU (CUDA sm_120) 極限最適化版の順伝播。
//! - 重みはロード時にコアレスド平面/タイル (S8_K, S6_K 8行ワープタイル, MoE S1.5/S2_E8P/S3_K/S4_K) に並列再配置
//! - GDN 状態は 256 スレッド・レジスタ常駐 float4 で更新し、snap バッファ (503 MB) を撤廃
//! - Full Attention の KV キャッシュは BF16 (42 MB)
//! - 埋め込み表 (520 MB) と CPU-GPU I/O は Mapped Pinned Host Memory (VRAM 0 B, zero-sync spin-wait)
//! - PLE 表 (11.5 GB) は _mm_prefetch 先読み付きゼロスレッド起動コストの直接デコード
//! - 全カーネルを PDL (Programmatic Dependent Launch) + L2 Prefetch + CUDA Graph + 即時 WDDM フラッシュで駆動

use crate::model::{self, D, HC, HCD, IX_BLK, IX_HD, IX_NH, IX_TOPK, Mixer, VOCAB, Weights};
use crate::sampling::{self, Rng, SampleConfig};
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

/// Target Full Attention の qkv + index_qk 結合出力ストライド (8192 + 512 + 512 + 640)
const QKV_IX_STRIDE: usize = 9856;

/// KV キャッシュの保存形式・配置先 (QWENLING_KV=auto|bf16|q8|bf16-host|q8-host)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    Bf16,
    Q8,
    Bf16Host,
    Q8Host,
}

impl KvMode {
    pub fn is_q8(self) -> bool {
        matches!(self, Self::Q8 | Self::Q8Host)
    }

    pub fn is_host(self) -> bool {
        matches!(self, Self::Bf16Host | Self::Q8Host)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Bf16Host => "bf16-host",
            Self::Q8Host => "q8-host",
        }
    }
}

fn resolve_kv_mode(max_ctx: usize, free_vram: usize, reserve_vram: usize) -> KvMode {
    let env = std::env::var("QWENLING_KV").ok();
    match env.as_deref().map(str::trim) {
        Some("bf16") => return KvMode::Bf16,
        Some("q8") | Some("int8") => return KvMode::Q8,
        Some("bf16-host") | Some("bf16_host") => return KvMode::Bf16Host,
        Some("q8-host") | Some("q8_host") | Some("int8-host") | Some("host") => return KvMode::Q8Host,
        Some("auto") | Some("") | None => {}
        Some(other) => panic!("不正な QWENLING_KV: {other} (auto|bf16|q8|bf16-host|q8-host を指定してください)"),
    }
    let n_full = (0..model::N_LAYER).filter(|&il| model::is_full(il)).count();
    let bf16_bytes = n_full * max_ctx * 512 * 2 * 2;
    let q8_bytes = n_full * max_ctx * (512 * 2 + 8 * 2 * 2);
    if bf16_bytes.saturating_add(reserve_vram) <= free_vram {
        KvMode::Bf16
    } else if q8_bytes.saturating_add(reserve_vram) <= free_vram {
        eprintln!("KV キャッシュを Q8 に自動切替します (max_ctx={max_ctx}, 空き VRAM {:.2} GB)", free_vram as f64 / 1e9);
        KvMode::Q8
    } else {
        eprintln!("KV キャッシュを Host Mapped Q8 に自動切替します (max_ctx={max_ctx}, 空き VRAM {:.2} GB)", free_vram as f64 / 1e9);
        KvMode::Q8Host
    }
}

/// 1回にまとめて処理する行の上限 (decode / verify: gpu.cu の NB)
pub const NB: usize = 8;
/// Prefill の 1 チャンク最大トークン数 (1024 で 10.3 GB 重み読み出しと起動コストをさらに半減!)
pub const PF: usize = 1024;
/// サンプリング時の Coarse-to-Fine lm_head グリッド/候補数 (288 ブロック x 2 = 576 候補)
pub(super) const LM_GRID_SAMPLE: usize = 288;
pub(super) const LM_CANDS_SAMPLE: usize = LM_GRID_SAMPLE * 2;
/// PF=1024 & PF_MT=32 時の MoE チャンクタスクリスト上限 (厳密上限 = 248 + PF/4 = 504 <= 512)
const MAX_PF_TASKS: usize = 512;
const GDN_STATE: usize = 32 * 128 * 128; // 1層の GDN の状態 (f32 の数)

/// gpu.cu の `struct SampleParams` と完全一致する POD 構造体 (32 B, 8 B アライン)
#[repr(C)]
#[derive(Clone, Copy)]
struct SampleParams {
    temp: f32,
    top_p: f32,
    min_p: f32,
    top_k: i32,
    seed: u64,
    pad: u64,
}

// Mapped Host Memory (Hio) のバイトオフセット (64B キャッシュライン境界で分離)
const HIO_TOKS: usize = 0;
const HIO_POS: usize = PF * 4;
const HIO_KEEP: usize = HIO_POS + 4;
const HIO_ANCHOR: usize = HIO_KEEP + 4;
const HIO_DPOS: usize = HIO_ANCHOR + 4;
pub(super) const HIO_SAMPLE_PARAMS: usize = (HIO_DPOS + 4).next_multiple_of(64);
const HIO_PLE: usize = HIO_SAMPLE_PARAMS + 64;
const HIO_AM: usize = HIO_PLE + PF * D * 4;
const HIO_DRAFTS: usize = HIO_AM + 64;
const HIO_CAND_I: usize = HIO_DRAFTS + 64;
const HIO_CAND_V: usize = (HIO_CAND_I + NB * LM_CANDS_SAMPLE * 4).next_multiple_of(64);
pub(super) const HIO_DR_Q_LEN: usize = (HIO_CAND_V + NB * LM_CANDS_SAMPLE * 4).next_multiple_of(64);
pub(super) const HIO_DR_Q_IDS: usize = (HIO_DR_Q_LEN + (NB - 1) * 4).next_multiple_of(64);
pub(super) const HIO_DR_Q_PROBS: usize = (HIO_DR_Q_IDS + (NB - 1) * LM_CANDS_SAMPLE * 4).next_multiple_of(64);
const HIO_FLAG: usize = (HIO_DR_Q_PROBS + (NB - 1) * LM_CANDS_SAMPLE * 4).next_multiple_of(64);
const HIO_SIZE: usize = HIO_FLAG + 64;

const MAX_STAMPS: usize = 16384;

const KERNELS: &[&str] = &[
    "stamp",
    "signal_done",
    "embed_h_init",
    "embed_one",
    "embed_one_rms",
    "fwht",
    "fwht_f16",
    "fwht_quant_q8",
    "rms_fwht_hc",
    "rms_fwht_hc_f16",
    "rms_group",
    "mv_s8k_n1",
    "mv_s8k_n1_inj",
    "mv_s8k_n1_swiglu",
    "mv_s8k_n1_w4_inj",
    "mv_s8k_n1_w4_swiglu",
    "mv_s8k_n1_lm",
    "mv_s8k_tc",
    "mv_s8k_tc_inj",
    "mv_s8k_tc_swiglu",
    "mv_s8k_tc_f16",
    "mv_s8k_tc_inj_f16",
    "mv_s8k_tc_swiglu_f16",
    "mv_s8k_tc_sk4_f16",
    "inj_rms_fwht_hc_f16",
    "mv_s8k_tc_lm",
    "mv_s8k_pf",
    "mv_s8k_pf_inj",
    "mv_s8k_pf_swiglu",
    "unpack_argmax",
    "hc_down_inj_n1",
    "hc_down_inj_n1_r1",
    "hc_down_inj_tc",
    "hc_down_inj_tc_fused_f16",
    "hc_down_inj_pf",
    "hc_t1_reduce_fwht_pf",
    "hc_up_mix_n1",
    "hc_up_mix_n1_256",
    "hc_up_mix_tc",
    "hc_up_mix_pf",
    "gdn_qkvz_s6_n1",
    "gdn_qkvz_s6_n1_v2",
    "gdn_qkvz_s6_n1_v2_fwht",
    "gdn_qkvz_s6_tc",
    "gdn_qkvz_s6_tc_f16",
    "gdn_qkvz_s6_pf",
    "gdn_ab_bf16",
    "gdn_ab_bf16_pf",
    "gdn_step_reg",
    "gdn_step_reg_k4",
    "gdn_step_reg_k4_f16",
    "gdn_commit_reg",
    "gdn_commit_batch",
    "gdn_pf_wy",
    "gdn_pf_state_tc",
    "qk_prep_bf16",
    "qk_prep_q8",
    "ix_key_append",
    "ix_key_commit",
    "ix_key_commit_batch",
    "qsa_score_decode",
    "qsa_score_pf",
    "qsa_topk_512",
    "copy_sel_row",
    "attn_bf16_fwht",
    "attn_q8_fwht",
    "attn_bf16_fwht_f16",
    "attn_q8_fwht_f16",
    "attn_prefill_tc",
    "attn_prefill_tc_q8",
    "attn_prefill_qsa_bf16",
    "attn_prefill_qsa_q8",
    "dr_attn_bf16",
    "dr_attn_q8",
    "router_topk_n1",
    "router_topk_sort",
    "router_topk_n1_fused",
    "router_topk_sort_fused",
    "router_gemm_pf",
    "router_topk_pf",
    "router_sort_pf",
    "router_topk_sort_pf",
    "moe_gu_n1",
    "moe_gu_t",
    "moe_gu_t_fused",
    "moe_gu_pf",
    "moe_dn_n1",
    "moe_dn_t",
    "moe_dn_pf",
    "moe_finish_inject",
    "moe_finish_inject_rms_fwht",
    "moe_finish_inject_rms_fwht_f16",
    "ple_gate",
    "ple_conv",
    "ple_commit",
    "quant_rows_bf16",
    "mv_fp8_n1",
    "mv_fp8_n1_in_swiglu",
    "mv_fp8_n1_add2",
    "mv_fp8_tc",
    "mv_fp8_tc_add",
    "mv_fp8_tc_swiglu",
    "mv_fp8_tc16",
    "mv_fp8_tc16_add",
    "mv_fp8_tc16_swiglu",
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
    "dr_cattn_q8",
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
    "lm_s8k_rescore_write",
    "gpu_sample_cands",
    "dfly_write_greedy_q",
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

macro_rules! k_on {
    ($g:expr, $stream:expr, $name:expr, $grid:expr, $block:expr, $smem:expr; $($a:expr),* $(,)?) => {
        $g.launch_on($stream, $name, $grid, $block as u32, $smem as u32, &[$(Arg::bits($a)),*])
    };
}

macro_rules! k_l2 {
    ($g:expr, $stream:expr, $name:expr, $grid:expr, $block:expr, $smem:expr, $l2:expr; $($a:expr),* $(,)?) => {
        $g.launch_on_l2($stream, $name, $grid, $block as u32, $smem as u32, &[$(Arg::bits($a)),*], $l2)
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
        qkv_ix: MatS8, // [9856, 2048] (q 8192 + k 512 + v 512 + ix_qk 640)
        o: MatS8,      // [2048, 4096]
        q_norm: P,
        k_norm: P,
        ix_q_norm: P, // [128] f32
        ix_k_norm: P, // [128] f32
        kc: P,        // BF16: [max_ctx][512] u16, Q8: [max_ctx][512] i8
        vc: P,        // BF16: [max_ctx][512] u16, Q8: [max_ctx][512] i8
        ks: P,        // Q8: [max_ctx][8] f16, BF16: 0
        vs: P,        // Q8: [max_ctx][8] f16, BF16: 0
        ix_pooled: P, // [max_blocks][128] bf16
        ix_tail: P,   // [3][128] f32
        ix_raw: P,    // [NB][128] f32 (verify -> commit 用)
        last_sel: P,  // [NB][512] i32 (直近の QSA 選択ブロック ID; DFly2 共有)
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
    cand_v: P,   // [NB][LM_CANDS_SAMPLE] f32
    cand_i: P,   // [NB][LM_CANDS_SAMPLE] i32
    logits: P,   // [NB][VOCAB] (QWENLING_TF または SampleExact 時のみ確保)
    am: P,       // [NB] i32
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TargetLmMode {
    Q1,
    Q2,
    Exact,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LmOutKind {
    Greedy = 0,
    SampleCands = 1,
    SampleExact = 2,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BodyLm {
    Skip,
    Last(LmOutKind),
    All(LmOutKind),
    AllLogits,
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
    logits_host: Vec<f32>,
    pub pos: usize,
    pub max_ctx: usize,
    pub(super) max_blocks: usize,
    pub kv_mode: KvMode,
    ple_ctx: [u32; 2],
    last_keep: usize,
    // CUDA Graphs (グラフ本体と、QWENLING_STAMP=1 時のカーネル名列; LmOutKind ごとに保持)
    step1_graphs: [Option<(CudaGraph, Vec<&'static str>)>; 3],
    verify_graphs: [Option<(CudaGraph, Vec<&'static str>)>; 3],
    commit_graph: Option<(CudaGraph, Vec<&'static str>)>,
    prefill_full_graph: Option<(CudaGraph, Vec<&'static str>)>,
    prefill_qsa_graph: Option<(CudaGraph, Vec<&'static str>)>,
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
    draft_is_sample: bool,
    ple_ns: Cell<u64>,
    launch_ns: Cell<u64>,
    wait_ns: Cell<u64>,
    stamp_dtoh_ns: Cell<u64>,
    // Decode/DFly2 マルチストリーム並列・バッチ Commit・短文グラフ・L2 永続化ウィンドウ
    stream2: Arc<CudaStream>,
    stream_commit: Arc<CudaStream>,
    ev_fork: sys::CUevent,
    ev_join: sys::CUevent,
    ev_cfork: sys::CUevent,
    ev_cjoin: sys::CUevent,
    gdn_commit_descs: P,
    ix_commit_descs: P,
    n_gdn_commit: usize,
    n_ix_commit: usize,
    step1_short_graphs: [Option<(CudaGraph, Vec<&'static str>)>; 3],
    verify_short_graphs: [Option<(CudaGraph, Vec<&'static str>)>; 3],
    l2_window_max: usize,
    persist_l2_bytes: usize,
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
    pub fn new(w: Weights, max_ctx: usize) -> Self {
        let max_ctx = max_ctx.clamp(model::MIN_CTX, model::MODEL_MAX_CTX).next_multiple_of(IX_BLK).min(model::MODEL_MAX_CTX);
        let max_blocks = max_ctx / IX_BLK;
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

        let mut layers: Vec<GLayer> = w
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
                    Mixer::Attn { q, k, v, o, q_norm, k_norm, ix_qk, ix_q_norm, ix_k_norm } => GMixer::Attn {
                        qkv_ix: up.s8(&[q, k, v, ix_qk], 1),
                        o: up.s8(&[o], 1),
                        q_norm: up.f32s(q_norm),
                        k_norm: up.f32s(k_norm),
                        ix_q_norm: up.f32s(ix_q_norm),
                        ix_k_norm: up.f32s(ix_k_norm),
                        kc: 0,
                        vc: 0,
                        ks: 0,
                        vs: 0,
                        ix_pooled: 0,
                        ix_tail: up.f4(3 * IX_HD),
                        ix_raw: up.f4(NB * IX_HD),
                        last_sel: up.zeros(NB * IX_TOPK * 4),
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
        let union_pool = up.f4(PF * (QKV_IX_STRIDE + 4096 + HCD));
        let big = union_pool;
        let z = big + (PF * QKV_IX_STRIDE * 4) as u64;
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
            cand_v: up.f4(NB * LM_CANDS_SAMPLE),
            cand_i: up.f4(NB * LM_CANDS_SAMPLE),
            logits: if need_logits_buf { up.f4(NB * VOCAB) } else { 0 },
            am: up.f4(NB),
        };
        let stamp_enabled = std::env::var_os("QWENLING_STAMP").is_some();
        let stamp_pf_enabled = std::env::var_os("QWENLING_STAMP_PF").is_some();
        let stamp_buf = if stamp_enabled || stamp_pf_enabled { up.zeros(MAX_STAMPS * 8) } else { 0 };

        // 本体重み・作業バッファ確保後の空き VRAM に基づき、QSA Indexer 圧縮キーと KV キャッシュを配置する
        let n_full = layers.iter().filter(|l| matches!(l.mixer, GMixer::Attn { .. })).count();
        let ix_pooled_one = max_blocks * IX_HD * 2; // BF16
        let ix_pooled_total = n_full * ix_pooled_one;
        let dfly_reserve = if std::env::var_os("QWENLING_DFLY").is_some() {
            if std::env::var_os("QWENLING_DFLY_Q4").is_some() { 320usize << 20 } else { 480usize << 20 }
        } else {
            0
        };
        let mut free_vram = 0usize;
        let mut _total_vram = 0usize;
        let _ = unsafe { sys::cuMemGetInfo_v2(&mut free_vram, &mut _total_vram) };
        let safety_margin = 384usize << 20;
        let kv_mode = resolve_kv_mode(max_ctx, free_vram, ix_pooled_total + dfly_reserve + safety_margin);
        let ix_on_host = kv_mode.is_host() && ix_pooled_total + dfly_reserve + safety_margin > free_vram;
        for l in &mut layers {
            if let GMixer::Attn { kc, vc, ks, vs, ix_pooled, .. } = &mut l.mixer {
                *ix_pooled = if ix_on_host { mapped(ix_pooled_one, true).0 } else { up.zeros(ix_pooled_one) };
                if kv_mode.is_q8() {
                    let data_b = max_ctx * 512;
                    let sc_b = max_ctx * 8 * 2;
                    if kv_mode.is_host() {
                        *kc = mapped(data_b, true).0;
                        *vc = mapped(data_b, true).0;
                        *ks = mapped(sc_b, true).0;
                        *vs = mapped(sc_b, true).0;
                    } else {
                        *kc = up.zeros(data_b);
                        *vc = up.zeros(data_b);
                        *ks = up.zeros(sc_b);
                        *vs = up.zeros(sc_b);
                    }
                } else {
                    let data_b = max_ctx * 512 * 2;
                    if kv_mode.is_host() {
                        *kc = mapped(data_b, true).0;
                        *vc = mapped(data_b, true).0;
                    } else {
                        *kc = up.zeros(data_b);
                        *vc = up.zeros(data_b);
                    }
                }
            }
        }

        let vram = up.total;
        drop(up);
        let (hio_dev, hio_host) = mapped(HIO_SIZE, true);
        let prof = std::env::var_os("QWENLING_PROF").map(|_| Default::default());
        let stream2 = ctx.new_stream().unwrap();
        let stream_commit = ctx.new_stream().unwrap();
        let make_ev = || -> sys::CUevent {
            let mut ev = std::ptr::null_mut();
            unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32).result().unwrap() };
            ev
        };
        let (ev_fork, ev_join, ev_cfork, ev_cjoin) = (make_ev(), make_ev(), make_ev(), make_ev());
        let mut gdn_descs: Vec<[u64; 9]> = Vec::new();
        let mut ix_descs: Vec<[u64; 4]> = Vec::new();
        for (il, l) in layers.iter().enumerate() {
            match &l.mixer {
                GMixer::Gdn { raw, conv, hist, ga, gb, a_neg, dt_bias, s, .. } => {
                    let done16 = b.gdn_done + (il * 16 * 4) as u64;
                    gdn_descs.push([*raw, *conv, *hist, *ga, *gb, *a_neg, *dt_bias, *s, done16]);
                }
                GMixer::Attn { ix_raw, ix_k_norm, ix_tail, ix_pooled, .. } => {
                    ix_descs.push([*ix_raw, *ix_k_norm, *ix_tail, *ix_pooled]);
                }
            }
        }
        let upload_small = |bytes: &[u8]| -> P {
            let p = unsafe { result::malloc_sync(bytes.len().max(16)) }.unwrap();
            if !bytes.is_empty() {
                unsafe { result::memcpy_htod_sync(p, bytes) }.unwrap();
            }
            p
        };
        let n_gdn_commit = gdn_descs.len();
        let n_ix_commit = ix_descs.len();
        let gdn_commit_descs = upload_small(as_bytes(&gdn_descs));
        let ix_commit_descs = upload_small(as_bytes(&ix_descs));
        let (l2_window_max, persist_l2_bytes) = unsafe {
            let mut dev: sys::CUdevice = 0;
            if sys::cuCtxGetDevice(&mut dev) == sys::CUresult::CUDA_SUCCESS {
                let mut max_win: i32 = 0;
                let mut max_pers: i32 = 0;
                let _ = sys::cuDeviceGetAttribute(&mut max_win, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, dev);
                let _ = sys::cuDeviceGetAttribute(&mut max_pers, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev);
                let mut pers = 0usize;
                if std::env::var_os("QWENLING_DFLY").is_some() && max_pers > 0 {
                    let target = (max_pers as usize).min(24usize << 20);
                    if sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, target) == sys::CUresult::CUDA_SUCCESS {
                        pers = target;
                    }
                }
                (max_win.max(0) as usize, pers)
            } else {
                (0, 0)
            }
        };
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
            logits_host: Vec::new(),
            pos: 0,
            max_ctx,
            max_blocks,
            kv_mode,
            ple_ctx: [model::EOS; 2],
            last_keep: 1,
            step1_graphs: [None, None, None],
            verify_graphs: [None, None, None],
            commit_graph: None,
            prefill_full_graph: None,
            prefill_qsa_graph: None,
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
            draft_is_sample: false,
            ple_ns: Cell::new(0),
            launch_ns: Cell::new(0),
            wait_ns: Cell::new(0),
            stamp_dtoh_ns: Cell::new(0),
            stream2,
            stream_commit,
            ev_fork,
            ev_join,
            ev_cfork,
            ev_cjoin,
            gdn_commit_descs,
            ix_commit_descs,
            n_gdn_commit,
            n_ix_commit,
            step1_short_graphs: [None, None, None],
            verify_short_graphs: [None, None, None],
            l2_window_max,
            persist_l2_bytes,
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
        self.launch_ex(&self.stream, name, grid, block, smem, args, None);
    }

    pub(super) fn launch_on(&self, stream: &CudaStream, name: &'static str, grid: impl Into<Grid>, block: u32, smem: u32, args: &[u64]) {
        self.launch_ex(stream, name, grid, block, smem, args, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_on_l2(
        &self,
        stream: &CudaStream,
        name: &'static str,
        grid: impl Into<Grid>,
        block: u32,
        smem: u32,
        args: &[u64],
        l2_window: Option<(P, usize, sys::CUaccessProperty)>,
    ) {
        self.launch_ex(stream, name, grid, block, smem, args, l2_window);
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_ex(
        &self,
        stream: &CudaStream,
        name: &'static str,
        grid: impl Into<Grid>,
        block: u32,
        smem: u32,
        args: &[u64],
        l2_window: Option<(P, usize, sys::CUaccessProperty)>,
    ) {
        let g: Grid = grid.into();
        let mut vals = [0u64; 20];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 20];
        let argc = args.len();
        debug_assert!(argc <= vals.len());
        vals[..argc].copy_from_slice(args);
        for i in 0..argc {
            ptrs[i] = (&mut vals[i] as *mut u64).cast();
        }
        let mut attrs = [
            sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
            },
            sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    accessPolicyWindow: sys::CUaccessPolicyWindow {
                        base_ptr: std::ptr::null_mut(),
                        num_bytes: 0,
                        hitRatio: 0.0,
                        hitProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                        missProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                    },
                },
            },
        ];
        let mut num_attrs = 1u32;
        if let Some((base, bytes, prop)) = l2_window
            && bytes > 0
            && self.l2_window_max > 0
            && (prop != sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING || self.persist_l2_bytes > 0)
        {
            attrs[1].value = sys::CUlaunchAttributeValue {
                accessPolicyWindow: sys::CUaccessPolicyWindow {
                    base_ptr: base as *mut c_void,
                    num_bytes: bytes.min(self.l2_window_max),
                    hitRatio: 1.0,
                    hitProp: prop,
                    missProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                },
            };
            num_attrs = 2;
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
            attrs: attrs.as_mut_ptr(),
            numAttrs: num_attrs,
        };
        let t = self.prof.as_ref().map(|_| {
            stream.synchronize().unwrap();
            std::time::Instant::now()
        });
        unsafe { sys::cuLaunchKernelEx(&cfg, self.f[name].cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        if let (Some(p), Some(t)) = (&self.prof, t) {
            stream.synchronize().unwrap();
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

    pub(super) fn fork_join(&self, on_s1: impl FnOnce(&Self), on_s2: impl FnOnce(&Self, &CudaStream)) {
        if self.stamping.get() || self.prof.is_some() {
            on_s1(self);
            on_s2(self, &self.stream);
            return;
        }
        let s1 = self.stream.cu_stream();
        let s2 = self.stream2.cu_stream();
        unsafe {
            sys::cuEventRecord(self.ev_fork, s1).result().unwrap();
            sys::cuStreamWaitEvent(s2, self.ev_fork, 0).result().unwrap();
        }
        on_s1(self);
        on_s2(self, &self.stream2);
        unsafe {
            sys::cuEventRecord(self.ev_join, s2).result().unwrap();
            sys::cuStreamWaitEvent(s1, self.ev_join, 0).result().unwrap();
        }
    }

    fn fork_join_commit(&self, on_s1: impl FnOnce(&Self), on_commit: impl FnOnce(&Self, &CudaStream)) {
        if self.stamping.get() || self.prof.is_some() {
            on_commit(self, &self.stream);
            on_s1(self);
            return;
        }
        let s1 = self.stream.cu_stream();
        let sc = self.stream_commit.cu_stream();
        unsafe {
            sys::cuEventRecord(self.ev_cfork, s1).result().unwrap();
            sys::cuStreamWaitEvent(sc, self.ev_cfork, 0).result().unwrap();
        }
        on_commit(self, &self.stream_commit);
        on_s1(self);
        unsafe {
            sys::cuEventRecord(self.ev_cjoin, sc).result().unwrap();
            sys::cuStreamWaitEvent(s1, self.ev_cjoin, 0).result().unwrap();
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

    #[allow(dead_code)]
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

    fn hyper_n1_ready(&self, hc: &GHyper) {
        let b = &self.b;
        let inj_ptr = if hc.has_inj { b.inj } else { 0u64 };
        k!(self, "hc_down_inj_n1_r1", hc.down_inj.logical_rows, 128, 0; hc.down_inj.q, hc.down_inj.eff, b.xr, b.t1, inj_ptr, hc.down_inj.logical_rows as i32, hc.down_inj.padded_rows as i32);
        k!(self, "hc_up_mix_n1_256", 256usize, 128, 0; hc.up.q, hc.up.eff, b.t1, b.hn, b.xin);
    }

    fn hyper_n1_from(&self, hc: &GHyper, h_ptr: P) {
        let b = &self.b;
        k!(self, "rms_fwht_hc", HC, 256, 0; h_ptr, hc.norm, b.hn, b.xr);
        self.hyper_n1_ready(hc);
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

    fn hyper_tc_ready(&self, hc: &GHyper, n: usize) {
        let b = &self.b;
        let inj_part = if hc.has_inj { b.inj_part } else { 0u64 };
        let inj_out = if hc.has_inj { b.inj } else { 0u64 };
        k!(self, "hc_down_inj_tc_fused_f16", (hc.down_inj.logical_rows.div_ceil(16), 4), 128, 0;
            hc.down_inj.q, hc.down_inj.eff, b.xr, b.t1, inj_part, b.t2, inj_out, b.done,
            hc.down_inj.logical_rows as i32, hc.down_inj.padded_rows as i32, n as i32);
        k!(self, "hc_up_mix_tc", 256usize, 128, 0; hc.up.q, hc.up.eff, b.t2, b.hn, b.xin, n as i32);
    }

    fn hyper(&self, hc: &GHyper, n: usize) {
        let b = &self.b;
        if n == 1 {
            self.hyper_n1_from(hc, b.h);
        } else {
            k!(self, "rms_fwht_hc_f16", HC * n, 256, 0; b.h, hc.norm, b.hn, b.xr);
            self.hyper_tc_ready(hc, n);
        }
    }

    /// 順伝播本体 (Decode / Verify / 小チャンク用: n <= NB)。commit_inplace なら GDN/PLE の状態をその場で確定する。
    fn body(&self, n: usize, commit_inplace: bool, body_lm: BodyLm) {
        self.body_impl(n, commit_inplace, body_lm, false);
    }

    fn body_impl(&self, n: usize, commit_inplace: bool, body_lm: BodyLm, skip_qsa: bool) {
        let b = &self.b;
        let pos_ptr = self.hio_dev + HIO_POS as u64;
        let ple_ptr = self.hio_dev + HIO_PLE as u64;
        let ci = commit_inplace as i32;
        k!(self, "embed_h_init", (n, D / 128), 32, 0; self.embed_dev, self.hio_dev + HIO_TOKS as u64, b.h);

        let mut next_hc_ready = false;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                debug_assert!(!next_hc_ready);
                k!(self, "fwht", n * D / 128, 32, 0; ple_ptr, b.xr);
                self.mv_s8(&p.key, b.xr, b.t1, n);
                k!(self, "rms_group", HC * n, 256, 0; b.t1, p.norm_key, b.t2, D as i32, HC as i32);
                self.mv_s8(&p.value, b.xr, b.t1, n);
                k!(self, "rms_group", HC * n, 256, 0; b.h, p.norm_query, b.hn, D as i32, HC as i32);
                k!(self, "ple_gate", HC * n, 256, 0; b.t2, b.hn, b.t1, b.xr);
                k!(self, "rms_group", HC * n, 256, 0; b.xr, p.norm_conv, p.gvn, D as i32, HC as i32);
                k!(self, "ple_conv", HCD / 256, 256, 0; b.xr, p.gvn, p.conv, p.hist, b.h, n as i32, ci);
            }
            if next_hc_ready {
                if n == 1 {
                    self.hyper_n1_ready(&l.attn_hc);
                } else {
                    self.hyper_tc_ready(&l.attn_hc, n);
                }
            } else {
                self.hyper(&l.attn_hc, n);
            }
            let mut mlp_hc_ready = false;
            match &l.mixer {
                GMixer::Gdn { qkvz, ab, out, a_neg, dt_bias, conv, norm, hist, s, raw, ga, gb } => {
                    let done16 = b.gdn_done + (il * 16 * 4) as u64;
                    if n == 1 {
                        self.fork_join(
                            |s| k!(s, "gdn_qkvz_s6_n1_v2_fwht", qkvz.rows / 16, 128, 0; qkvz.p, b.xin, *raw, b.z),
                            |s, s2| k_on!(s, s2, "gdn_ab_bf16", 64usize, 32, 0; *ab, b.xin, *ga, *gb, 1i32),
                        );
                        k!(self, "gdn_step_reg_k4", 32usize, 512, 0; *raw, *conv, *hist, *ga, *gb, *a_neg, *dt_bias, *s, b.z, *norm, b.hn, 1i32, ci, done16);
                        k!(self, "mv_s8k_n1_w4_inj", out.logical_rows.div_ceil(4), 128, 0; out.q, out.eff, b.hn, b.h, b.inj, out.logical_rows as i32, out.padded_rows as i32, out.cols as i32);
                    } else {
                        self.fork_join(
                            |s| {
                                k!(s, "fwht_f16", n * D / 128, 32, 0; b.xin, b.xr);
                                k!(s, "gdn_qkvz_s6_tc_f16", qkvz.rows / 16, 128, 0; qkvz.p, b.xr, *raw, b.z, n as i32);
                            },
                            |s, s2| k_on!(s, s2, "gdn_ab_bf16", 64usize, 32, 0; *ab, b.xin, *ga, *gb, n as i32),
                        );
                        k!(self, "gdn_step_reg_k4_f16", 32usize, 512, 0; *raw, *conv, *hist, *ga, *gb, *a_neg, *dt_bias, *s, b.z, *norm, b.hn, n as i32, ci, done16);
                        if out.cols.is_multiple_of(1024) {
                            k!(self, "mv_s8k_tc_sk4_f16", (out.logical_rows.div_ceil(16), 4), 128, 0; out.q, out.eff, b.hn, b.t1, out.logical_rows as i32, out.padded_rows as i32, out.cols as i32, n as i32);
                            k!(self, "inj_rms_fwht_hc_f16", HC * n, 256, 0; b.t1, b.inj, b.h, l.mlp_hc.norm, b.hn, b.xr, n as i32);
                            mlp_hc_ready = true;
                        } else {
                            k!(self, "mv_s8k_tc_inj_f16", out.padded_rows / 16, 128, 0; out.q, out.eff, b.hn, b.h, b.inj, out.logical_rows as i32, out.padded_rows as i32, out.cols as i32, n as i32);
                        }
                    }
                }
                GMixer::Attn { qkv_ix, o, q_norm, k_norm, ix_q_norm, ix_k_norm, kc, vc, ks, vs, ix_pooled, ix_tail, ix_raw, last_sel } => {
                    if n == 1 {
                        k!(self, "fwht", D / 128, 32, 0; b.xin, b.xr);
                        self.mv_s8(qkv_ix, b.xr, b.big, 1);
                    } else {
                        k!(self, "fwht_f16", n * D / 128, 32, 0; b.xin, b.xr);
                        k!(self, "mv_s8k_tc_f16", qkv_ix.padded_rows / 16, 128, 0; qkv_ix.q, qkv_ix.eff, b.xr, b.big, qkv_ix.logical_rows as i32, qkv_ix.padded_rows as i32, qkv_ix.cols as i32, n as i32);
                    }
                    let qk_name = if self.kv_mode.is_q8() { "qk_prep_q8" } else { "qk_prep_bf16" };
                    let ix_q = b.t1;
                    self.fork_join(
                        |s| k!(s, qk_name, (22usize, n), 256, 0; b.big, *q_norm, *k_norm, *ix_q_norm, b.t2, *kc, *vc, *ks, *vs, ix_q, pos_ptr, QKV_IX_STRIDE as i32),
                        |s, s2| k_on!(s, s2, "ix_key_append", 1usize, 128, 0; b.big, QKV_IX_STRIDE as i32, (9216 + IX_NH * IX_HD) as i32, *ix_k_norm, *ix_tail, *ix_raw, *ix_pooled, pos_ptr, n as i32, ci),
                    );
                    if !skip_qsa {
                        k!(self, "qsa_score_decode", 72usize, 256, 0; ix_q, *ix_pooled, pos_ptr, n as i32, self.max_blocks as i32, b.xr);
                        k!(self, "qsa_topk_512", n, 256, 0; b.xr, pos_ptr, 0i32, self.max_blocks as i32, *last_sel);
                    }
                    if n == 1 {
                        let attn_name = if self.kv_mode.is_q8() { "attn_q8_fwht" } else { "attn_bf16_fwht" };
                        k!(self, attn_name, (16usize, 1usize), 256, 0; b.t2, *kc, *vc, *ks, *vs, b.big, QKV_IX_STRIDE as i32, *last_sel, b.hn, pos_ptr);
                        k!(self, "mv_s8k_n1_w4_inj", o.logical_rows.div_ceil(4), 128, 0; o.q, o.eff, b.hn, b.h, b.inj, o.logical_rows as i32, o.padded_rows as i32, o.cols as i32);
                    } else {
                        let attn_name = if self.kv_mode.is_q8() { "attn_q8_fwht_f16" } else { "attn_bf16_fwht_f16" };
                        k!(self, attn_name, (16usize, n), 256, 0; b.t2, *kc, *vc, *ks, *vs, b.big, QKV_IX_STRIDE as i32, *last_sel, b.hn, pos_ptr);
                        if matches!(body_lm, BodyLm::Last(_)) && !skip_qsa {
                            k!(self, "copy_sel_row", 1usize, 256, 0; *last_sel, (n - 1) as i32, *last_sel);
                        }
                        if o.cols.is_multiple_of(1024) {
                            k!(self, "mv_s8k_tc_sk4_f16", (o.logical_rows.div_ceil(16), 4), 128, 0; o.q, o.eff, b.hn, b.t1, o.logical_rows as i32, o.padded_rows as i32, o.cols as i32, n as i32);
                            k!(self, "inj_rms_fwht_hc_f16", HC * n, 256, 0; b.t1, b.inj, b.h, l.mlp_hc.norm, b.hn, b.xr, n as i32);
                            mlp_hc_ready = true;
                        } else {
                            k!(self, "mv_s8k_tc_inj_f16", o.padded_rows / 16, 128, 0; o.q, o.eff, b.hn, b.h, b.inj, o.logical_rows as i32, o.padded_rows as i32, o.cols as i32, n as i32);
                        }
                    }
                }
            }
            if mlp_hc_ready {
                self.hyper_tc_ready(&l.mlp_hc, n);
            } else {
                self.hyper(&l.mlp_hc, n);
            }
            let next_norm = if il + 1 < self.layers.len() {
                if self.layers[il + 1].ple.is_none() { Some(self.layers[il + 1].attn_hc.norm) } else { None }
            } else if n == 1 {
                if !matches!(body_lm, BodyLm::Skip) { Some(self.out_hc.norm) } else { None }
            } else if matches!(body_lm, BodyLm::All(_) | BodyLm::AllLogits) {
                Some(self.out_hc.norm)
            } else {
                None
            };
            self.moe_with_next(l, il, n, next_norm);
            next_hc_ready = next_norm.is_some();
        }

        match body_lm {
            BodyLm::Skip => {}
            BodyLm::Last(kind) => {
                if n == 1 && next_hc_ready {
                    self.hyper_n1_ready(&self.out_hc);
                } else {
                    let last_h = b.h + ((n - 1) * HCD * 4) as u64;
                    self.hyper_n1_from(&self.out_hc, last_h);
                }
                self.lm_head_emit(1, kind);
            }
            BodyLm::All(kind) => {
                if next_hc_ready {
                    if n == 1 {
                        self.hyper_n1_ready(&self.out_hc);
                    } else {
                        self.hyper_tc_ready(&self.out_hc, n);
                    }
                } else {
                    self.hyper(&self.out_hc, n);
                }
                self.lm_head_emit(n, kind);
            }
            BodyLm::AllLogits => {
                if next_hc_ready {
                    if n == 1 {
                        self.hyper_n1_ready(&self.out_hc);
                    } else {
                        self.hyper_tc_ready(&self.out_hc, n);
                    }
                } else {
                    self.hyper(&self.out_hc, n);
                }
                k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                self.mv_s8(&self.lm_head, b.xr, b.logits, n);
            }
        }
    }

    fn lm_out_kind(&self, cfg: SampleConfig) -> LmOutKind {
        if cfg.is_greedy() {
            LmOutKind::Greedy
        } else if self.lm_mode != TargetLmMode::Exact && cfg.top_k > 0 && cfg.top_k <= 64 {
            LmOutKind::SampleCands
        } else {
            LmOutKind::SampleExact
        }
    }

    fn ensure_logits_buf(&mut self) {
        if self.b.logits == 0 {
            let mut up = Up::new(self.stream.clone(), 0);
            self.b.logits = up.f4(NB * VOCAB);
            self.vram += up.total;
        }
    }

    fn write_sample_params(&self, cfg: SampleConfig, seed: u64) {
        let p = SampleParams { temp: cfg.temperature, top_p: cfg.top_p, min_p: cfg.min_p, top_k: cfg.top_k.min(i32::MAX as usize) as i32, seed, pad: 0 };
        unsafe { std::ptr::write_volatile(self.hio_ptr::<SampleParams>(HIO_SAMPLE_PARAMS), p) };
        fence(Ordering::Release);
    }

    fn read_cands_dist(&self, row: usize, cfg: SampleConfig) -> Vec<(u32, f32)> {
        let base = row * LM_CANDS_SAMPLE;
        let pi = self.hio_ptr::<i32>(HIO_CAND_I);
        let pv = self.hio_ptr::<f32>(HIO_CAND_V);
        let mut cands = Vec::with_capacity(LM_CANDS_SAMPLE);
        for i in 0..LM_CANDS_SAMPLE {
            let id = unsafe { *pi.add(base + i) } as u32;
            let v = unsafe { *pv.add(base + i) };
            cands.push((id, v));
        }
        sampling::build_probs_from_cands(&cands, cfg)
    }

    fn read_exact_dists(&mut self, n: usize, cfg: SampleConfig) -> Vec<Vec<(u32, f32)>> {
        let total = n * VOCAB;
        if self.logits_host.len() < total {
            self.logits_host.resize(total, 0.0);
        }
        unsafe { result::memcpy_dtoh_sync(&mut self.logits_host[..total], self.b.logits) }.unwrap();
        (0..n).map(|row| sampling::build_probs_full(&self.logits_host[row * VOCAB..(row + 1) * VOCAB], cfg)).collect()
    }

    /// Target model lm_head 出力 (Greedy argmax / SampleCands 576候補厳密再採点 / SampleExact 全語彙厳密 logits)
    fn lm_head_emit(&self, n: usize, kind: LmOutKind) {
        match kind {
            LmOutKind::Greedy => self.lm_argmax(n),
            LmOutKind::SampleCands => {
                let b = &self.b;
                match self.lm_mode {
                    TargetLmMode::Q2 => {
                        k!(self, "quant_x_lm", n, 512, 0; b.xin, b.xr, b.lm_xq, b.lm_qsum);
                        if n == 1 {
                            k!(self, "lm_q2_topk", LM_GRID_SAMPLE, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32);
                        } else {
                            k!(self, "lm_q2_topk_batch", LM_GRID_SAMPLE, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32, n as i32);
                        }
                    }
                    TargetLmMode::Q1 => {
                        if n == 1 {
                            k!(self, "quant_x_lm_bp6", 1usize, 512, 0; b.xin, b.xr, b.lm_xq, b.lm_qsum);
                            k!(self, "lm_q1_topk", LM_GRID_SAMPLE, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32);
                        } else {
                            k!(self, "quant_x_lm", n, 512, 0; b.xin, b.xr, b.lm_xq, b.lm_qsum);
                            k!(self, "lm_q1_topk_batch", LM_GRID_SAMPLE, 256, 0; self.lm_q, self.lm_sc, b.lm_xq, b.lm_qsum, b.cand_v, b.cand_i, VOCAB as i32, n as i32);
                        }
                    }
                    TargetLmMode::Exact => unreachable!("Exact モードでは SampleExact を使用する"),
                }
                k!(self, "lm_s8k_rescore_write", (LM_CANDS_SAMPLE.div_ceil(16), n), 256, 0;
                    self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, b.xr, b.cand_v, b.cand_i, LM_CANDS_SAMPLE as i32,
                    self.hio_dev + HIO_CAND_V as u64, self.hio_dev + HIO_CAND_I as u64, 1i32);
            }
            LmOutKind::SampleExact => {
                let b = &self.b;
                debug_assert_ne!(b.logits, 0);
                k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                if n == 1 {
                    k!(self, "mv_s8k_n1_lm", 288usize, 256, 0; self.lm_head.q, self.lm_head.eff, b.xr, b.logits, 0u64, self.lm_head.logical_rows as i32, self.lm_head.padded_rows as i32, D as i32);
                } else {
                    k!(self, "mv_s8k_tc_lm", 288usize, 256, 0; self.lm_head.q, self.lm_head.eff, b.xr, b.logits, 0u64, self.lm_head.logical_rows as i32, self.lm_head.padded_rows as i32, D as i32, n as i32);
                }
            }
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
    fn body_prefill(&self, n: usize, last_lm: Option<LmOutKind>, use_qsa: bool) {
        let is_last = last_lm.is_some();
        let b = &self.b;
        let pos_ptr = self.hio_dev + HIO_POS as u64;
        let ple_ptr = self.hio_dev + HIO_PLE as u64;
        let max_tasks = if n <= 32 { n * 8 } else { (248 + n.div_ceil(4)).min(MAX_PF_TASKS) };
        let pf_old = std::env::var("QWENLING_PF_OLD").ok();
        let old_gdn = matches!(pf_old.as_deref(), Some("1" | "gdn"));
        let old_attn = matches!(pf_old.as_deref(), Some("1" | "attn"));
        let sb_cap = ((PF * HCD) / self.max_blocks).clamp(1, 64);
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
                GMixer::Attn { qkv_ix, o, q_norm, k_norm, ix_q_norm, ix_k_norm, kc, vc, ks, vs, ix_pooled, ix_tail, last_sel, .. } => {
                    k!(self, "fwht", n * D / 128, 32, 0; b.xin, b.xr);
                    self.mv_s8_pf(qkv_ix, b.xr, b.big, n);
                    let qk_name = if self.kv_mode.is_q8() { "qk_prep_q8" } else { "qk_prep_bf16" };
                    let ix_q = b.t1;
                    let pf_sel = b.t1 + (PF * IX_NH * IX_HD * 4) as u64;
                    k!(self, qk_name, (22usize, n), 256, 0; b.big, *q_norm, *k_norm, *ix_q_norm, b.t2, *kc, *vc, *ks, *vs, ix_q, pos_ptr, QKV_IX_STRIDE as i32);
                    k!(self, "ix_key_append", 1usize, 128, 0; b.big, QKV_IX_STRIDE as i32, (9216 + IX_NH * IX_HD) as i32, *ix_k_norm, *ix_tail, 0u64, *ix_pooled, pos_ptr, n as i32, 1i32);
                    if use_qsa {
                        for q_off in (0..n).step_by(sb_cap) {
                            let sb = (n - q_off).min(sb_cap);
                            k!(self, "qsa_score_pf", (36usize, sb.div_ceil(16)), 128, 0; ix_q, *ix_pooled, pos_ptr, q_off as i32, sb as i32, self.max_blocks as i32, b.xr);
                            let dst_sel = pf_sel + (q_off * IX_TOPK * 4) as u64;
                            k!(self, "qsa_topk_512", sb, 256, 0; b.xr, pos_ptr, q_off as i32, self.max_blocks as i32, dst_sel);
                        }
                        if is_last {
                            k!(self, "copy_sel_row", 1usize, 256, 0; pf_sel, (n - 1) as i32, *last_sel);
                        }
                        let qsa_attn = if self.kv_mode.is_q8() { "attn_prefill_qsa_q8" } else { "attn_prefill_qsa_bf16" };
                        k!(self, qsa_attn, (n, 2usize), 128, 0; b.t2, *kc, *vc, *ks, *vs, b.big, QKV_IX_STRIDE as i32, pf_sel, b.hn, pos_ptr, n as i32);
                    } else if old_attn {
                        let attn_name = if self.kv_mode.is_q8() { "attn_q8_fwht" } else { "attn_bf16_fwht" };
                        k!(self, attn_name, (16usize, n), 256, 0; b.t2, *kc, *vc, *ks, *vs, b.big, QKV_IX_STRIDE as i32, 0u64, b.hn, pos_ptr);
                    } else {
                        let tc_name = if self.kv_mode.is_q8() { "attn_prefill_tc_q8" } else { "attn_prefill_tc" };
                        k!(self, tc_name, (n.div_ceil(16), 16usize), 128, 0; b.t2, *kc, *vc, *ks, *vs, b.big, QKV_IX_STRIDE as i32, b.hn, pos_ptr, n as i32);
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

        if let Some(kind) = last_lm {
            let last_h = b.h + ((n - 1) * HCD * 4) as u64;
            self.hyper_n1_from(&self.out_hc, last_h);
            self.lm_head_emit(1, kind);
        }
    }

    fn moe_with_next(&self, l: &GLayer, il: usize, n: usize, next_norm: Option<P>) {
        let b = &self.b;
        if n == 1 {
            k!(self, "router_topk_n1_fused", 32usize, 256, 0; l.router_sg, b.xin, b.ids, b.wts, b.sg, b.done, b.part, b.xr, b.xq, b.xss);
            self.fork_join(
                |s| {
                    k!(s, "moe_gu_n1", (32, 8), 128, 0; s.exp_meta, il as i32, b.ids, b.xq, b.xss, b.act, s.s15_lut, s.e8p_lut);
                    k!(s, "fwht_quant_q8", (512 / 128, 8), 32, 0; b.act, 0u64, b.aq, b.ass, 512i32);
                    k!(s, "moe_dn_n1", (D / 64, 8), 128, 0; s.exp_meta, il as i32, b.ids, b.aq, b.ass, b.yd, s.s15_lut, s.e8p_lut);
                },
                |s, s2| {
                    k_on!(s, s2, "mv_s8k_n1_w4_swiglu", l.sh_gu.logical_rows.div_ceil(4), 128, 0; l.sh_gu.q, l.sh_gu.eff, b.xr, b.t1, l.sh_gu.logical_rows as i32, l.sh_gu.padded_rows as i32, D as i32);
                    k_on!(s, s2, "fwht", 512 / 128, 32, 0; b.t1, b.t2);
                    k_on!(s, s2, "mv_s8k_n1", l.sh_dn.padded_rows / 8, 128, 0; l.sh_dn.q, l.sh_dn.eff, b.t2, b.t3, l.sh_dn.logical_rows as i32, l.sh_dn.padded_rows as i32, l.sh_dn.cols as i32);
                },
            );
            if let Some(wn) = next_norm {
                k!(self, "moe_finish_inject_rms_fwht", HC, 256, 0; b.yd, b.wts, b.t3, b.sg, b.inj, b.h, wn, b.hn, b.xr);
            } else {
                k!(self, "moe_finish_inject", D / 256, 256, 0; b.yd, b.wts, b.t3, b.sg, b.inj, b.h, 1i32);
            }
        } else {
            k!(self, "router_topk_sort_fused", 32usize, 256, 0; l.router_sg, b.xin, b.ids, b.wts, b.sg, b.order, b.off, b.act_list, b.act_cnt, b.done, b.part, n as i32, b.xr, b.xq, b.xss);
            self.fork_join(
                |s| {
                    k!(s, "moe_gu_t_fused", (4, n * 8), 256, 0; s.exp_meta, il as i32, b.order, b.off, b.act_list, b.act_cnt, b.xq, b.xss, b.aq, b.ass, s.s15_lut, s.e8p_lut);
                    k!(s, "moe_dn_t", (D / 128, n * 8), 128, 0; s.exp_meta, il as i32, b.order, b.off, b.act_list, b.act_cnt, b.aq, b.ass, b.yd, s.s15_lut, s.e8p_lut);
                },
                |s, s2| {
                    k_on!(s, s2, "mv_s8k_tc_swiglu_f16", l.sh_gu.padded_rows / 16, 128, 0; l.sh_gu.q, l.sh_gu.eff, b.xr, b.t1, l.sh_gu.logical_rows as i32, l.sh_gu.padded_rows as i32, D as i32, n as i32);
                    k_on!(s, s2, "fwht_f16", n * 512 / 128, 32, 0; b.t1, b.t2);
                    k_on!(s, s2, "mv_s8k_tc_f16", l.sh_dn.padded_rows / 16, 128, 0; l.sh_dn.q, l.sh_dn.eff, b.t2, b.t3, l.sh_dn.logical_rows as i32, l.sh_dn.padded_rows as i32, l.sh_dn.cols as i32, n as i32);
                },
            );
            if let Some(wn) = next_norm {
                k!(self, "moe_finish_inject_rms_fwht_f16", HC * n, 256, 0; b.yd, b.wts, b.t3, b.sg, b.inj, b.h, wn, b.hn, b.xr);
            } else {
                k!(self, "moe_finish_inject", n * D / 256, 256, 0; b.yd, b.wts, b.t3, b.sg, b.inj, b.h, n as i32);
            }
        }
    }

    fn commit_body(&self) {
        self.commit_body_on(&self.stream);
    }

    fn commit_body_on(&self, stream: &CudaStream) {
        let pos_ptr = self.hio_dev + HIO_POS as u64;
        let keep_ptr = self.hio_dev + HIO_KEEP as u64;
        for l in &self.layers {
            if let Some(p) = &l.ple {
                k_on!(self, stream, "ple_commit", HCD / 256, 256, 0; p.gvn, p.hist, keep_ptr);
            }
        }
        if self.n_gdn_commit > 0 {
            k_on!(self, stream, "gdn_commit_batch", (32usize, 4usize, self.n_gdn_commit), 128, 0; self.gdn_commit_descs, keep_ptr);
        }
        if self.n_ix_commit > 0 {
            k_on!(self, stream, "ix_key_commit_batch", self.n_ix_commit, 128, 0; self.ix_commit_descs, pos_ptr, keep_ptr);
        }
    }

    pub fn has_dfly(&self) -> bool {
        self.dfly.is_some()
    }

    /// 対話履歴の状態 (pos, PLE履歴, GDN状態/conv履歴, QSA Indexer 末尾) を瞬時にリセットする (重み・CUDA Graph は保持!)
    pub fn reset(&mut self) {
        let s = self.stream.cu_stream();
        for l in &self.layers {
            if let Some(p) = &l.ple {
                unsafe { result::memset_d8_async(p.hist, 0, 9 * HCD * 4, s) }.unwrap();
            }
            match &l.mixer {
                GMixer::Gdn { hist, s: gs, .. } => unsafe {
                    result::memset_d8_async(*hist, 0, 8192 * 3 * 4, s).unwrap();
                    result::memset_d8_async(*gs, 0, GDN_STATE * 4, s).unwrap();
                },
                GMixer::Attn { ix_tail, .. } => unsafe {
                    result::memset_d8_async(*ix_tail, 0, 3 * IX_HD * 4, s).unwrap();
                },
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
        self.draft_is_sample = false;
    }

    /// プロンプト全体を PF=1024 チャンクのバッチ Prefill で処理し、最初の生成トークンを返す。
    /// 途中チャンクの out_hc/lm_head はスキップし、次チャンクの CPU PLE デコードを GPU 実行の裏でオーバーラップする。
    pub fn prefill_prompt(&mut self, ids: &[u32], cfg: SampleConfig, rng: &mut Rng) -> u32 {
        assert!(!ids.is_empty());
        assert!(self.pos + ids.len() <= self.max_ctx, "コンテキスト上限 ({}) を超えます", self.max_ctx);
        let kind = self.lm_out_kind(cfg);
        if kind == LmOutKind::SampleExact {
            self.ensure_logits_buf();
        }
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
        // PF=1024 のフル途中チャンクが同モード (密 / QSA) で 2 回以上出現する場合に CUDA Graph をキャプチャ再利用
        let (mut full_dense_cnt, mut full_qsa_cnt, mut sim_pos) = (0usize, 0usize, self.pos);
        for (i, &c) in chunks.iter().enumerate() {
            let n = c.len();
            if i != last_idx && n == PF {
                if (sim_pos + n) / IX_BLK > IX_TOPK {
                    full_qsa_cnt += 1;
                } else {
                    full_dense_cnt += 1;
                }
            }
            sim_pos += n;
        }

        for (ci, &c) in chunks.iter().enumerate() {
            let n = c.len();
            let is_last = ci == last_idx;
            let use_qsa = (self.pos + n) / IX_BLK > IX_TOPK;
            self.copy_toks_and_ple(c, self.pos);
            self.clear_flag();

            let do_stamp = self.stamp_pf_enabled;
            let can_graph = !is_last
                && n == PF
                && !do_stamp
                && (if use_qsa { full_qsa_cnt >= 2 || self.prefill_qsa_graph.is_some() } else { full_dense_cnt >= 2 || self.prefill_full_graph.is_some() });
            let names = if can_graph {
                if use_qsa {
                    let mut g = self.prefill_qsa_graph.take();
                    self.replay(&mut g, false, |s| {
                        s.body_prefill(PF, None, true);
                        k!(s, "signal_done", 1usize, 32, 0; 0u64, 0u64, 0i32, s.hio_dev + HIO_FLAG as u64, 1u32);
                    });
                    self.prefill_qsa_graph = g;
                } else {
                    let mut g = self.prefill_full_graph.take();
                    self.replay(&mut g, false, |s| {
                        s.body_prefill(PF, None, false);
                        k!(s, "signal_done", 1usize, 32, 0; 0u64, 0u64, 0i32, s.hio_dev + HIO_FLAG as u64, 1u32);
                    });
                    self.prefill_full_graph = g;
                }
                vec![]
            } else {
                let t_launch = (self.stamp_enabled || do_stamp).then(std::time::Instant::now);
                if do_stamp {
                    self.stamp_names.borrow_mut().clear();
                    self.stamping.set(true);
                    self.launch("stamp", 1usize, 32, 0, &[self.stamp_buf, 0u64]);
                }
                if n > NB {
                    self.body_prefill(n, is_last.then_some(kind), use_qsa);
                } else {
                    self.body(n, true, if is_last { BodyLm::Last(kind) } else { BodyLm::Skip });
                }
                if is_last && kind == LmOutKind::Greedy {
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
        // 末尾チャンクは常に最終トークン 1 行だけを out_hc -> b.xin[0..D] & last_sel[0] に書き出している (DFly2 select_row 用)
        self.last_keep = 1;
        match kind {
            LmOutKind::Greedy => unsafe { *self.hio_ptr::<i32>(HIO_AM) as u32 },
            LmOutKind::SampleCands => {
                let probs = self.read_cands_dist(0, cfg);
                sampling::sample_from_probs(&probs, rng)
            }
            LmOutKind::SampleExact => {
                let probs = self.read_exact_dists(1, cfg);
                sampling::sample_from_probs(&probs[0], rng)
            }
        }
    }

    /// DFly2 なし用: 1 トークンを in-place で進めて次のトークンを返す (1 Graph Launch + 1 spin-wait)
    pub fn step_single(&mut self, tok: u32, cfg: SampleConfig, rng: &mut Rng) -> u32 {
        assert!(self.pos < self.max_ctx, "コンテキスト上限 ({}) に達しました", self.max_ctx);
        let kind = self.lm_out_kind(cfg);
        if kind == LmOutKind::SampleExact {
            self.ensure_logits_buf();
        }
        self.write_toks(&[tok], self.pos);
        self.clear_flag();
        let short_ctx = (self.pos + 1) / IX_BLK <= IX_TOPK;
        let mut g = if short_ctx { self.step1_short_graphs[kind as usize].take() } else { self.step1_graphs[kind as usize].take() };
        self.replay(&mut g, true, |s| {
            s.body_impl(1, true, BodyLm::All(kind), short_ctx);
            if kind == LmOutKind::Greedy {
                k!(s, "signal_done", 1usize, 32, 0; s.b.am, s.hio_dev + HIO_AM as u64, 1i32, s.hio_dev + HIO_FLAG as u64, 1u32);
            } else {
                k!(s, "signal_done", 1usize, 32, 0; 0u64, 0u64, 0i32, s.hio_dev + HIO_FLAG as u64, 1u32);
            }
        });
        if short_ctx {
            self.step1_short_graphs[kind as usize] = g;
        } else {
            self.step1_graphs[kind as usize] = g;
        }
        self.wait_flag();
        let slot = if short_ctx { &self.step1_short_graphs[kind as usize] } else { &self.step1_graphs[kind as usize] };
        if let Some((_, names)) = slot {
            self.collect_stamps(names);
        }
        self.ple_ctx = [self.ple_ctx[1], tok];
        self.pos += 1;
        self.last_keep = 1;
        match kind {
            LmOutKind::Greedy => unsafe { *self.hio_ptr::<i32>(HIO_AM) as u32 },
            LmOutKind::SampleCands => {
                let probs = self.read_cands_dist(0, cfg);
                sampling::sample_from_probs(&probs, rng)
            }
            LmOutKind::SampleExact => {
                let probs = self.read_exact_dists(1, cfg);
                sampling::sample_from_probs(&probs[0], rng)
            }
        }
    }

    /// DFly2 初回用: commit なしで草稿だけを非同期起動する (prefill 直後に 1 回呼ぶ)
    pub fn start_draft_only(&mut self, anchor: u32, cfg: SampleConfig, rng: &mut Rng) {
        assert!(self.pos + NB <= self.max_ctx);
        let sample = !cfg.is_greedy();
        if sample {
            self.write_sample_params(cfg, rng.next_u64());
        }
        unsafe {
            *self.hio_ptr::<i32>(HIO_KEEP) = self.last_keep as i32;
            *self.hio_ptr::<i32>(HIO_ANCHOR) = anchor as i32;
            *self.hio_ptr::<i32>(HIO_DPOS) = self.pos as i32;
        }
        self.clear_flag();
        let mut d = self.dfly.take().expect("DFly2 を読み込んでいない");
        let mut g = if sample { d.draft_only_sample_graph.take() } else { d.draft_only_graph.take() };
        self.replay(&mut g, false, |s| {
            s.draft_body(&d, s.hio_dev + HIO_ANCHOR as u64, s.hio_dev + HIO_DPOS as u64, s.hio_dev + HIO_KEEP as u64, sample);
            k!(s, "signal_done", 1usize, 32, 0; d.drafts, s.hio_dev + HIO_DRAFTS as u64, (NB - 1) as i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        if sample {
            d.draft_only_sample_graph = g;
        } else {
            d.draft_only_graph = g;
        }
        self.dfly = Some(d);
        self.draft_has_stamp = false;
        self.draft_is_sample = sample;
    }

    /// 非同期起動した草稿 (または commit + 草稿) の完了を待ち、7 語の草稿を受け取る
    pub fn wait_draft(&mut self) -> [u32; NB - 1] {
        self.wait_flag();
        if self.stamp_enabled && self.draft_has_stamp {
            let names: Vec<&'static str> = self
                .dfly
                .as_ref()
                .and_then(|d| if self.draft_is_sample { d.commit_draft_sample_graph.as_ref() } else { d.commit_draft_graph.as_ref() })
                .map(|(_, n)| n.clone())
                .unwrap_or_default();
            self.commit_draft_ns += self.collect_stamps(&names);
        }
        self.draft_has_stamp = false;
        let p = self.hio_ptr::<i32>(HIO_DRAFTS);
        std::array::from_fn(|i| unsafe { *p.add(i) as u32 })
    }

    /// 非同期起動したサンプリング草稿の完了を待ち、7 語の草稿と各スロットの正規化分布 q を受け取る
    pub fn wait_draft_sample(&mut self) -> ([u32; NB - 1], [Vec<(u32, f32)>; NB - 1]) {
        let drafts = self.wait_draft();
        let p_len = self.hio_ptr::<i32>(HIO_DR_Q_LEN);
        let p_ids = self.hio_ptr::<i32>(HIO_DR_Q_IDS);
        let p_probs = self.hio_ptr::<f32>(HIO_DR_Q_PROBS);
        let dists = std::array::from_fn(|slot| {
            let len = (unsafe { *p_len.add(slot) } as usize).min(LM_CANDS_SAMPLE);
            let base = slot * LM_CANDS_SAMPLE;
            let mut v = Vec::with_capacity(len);
            for i in 0..len {
                let id = unsafe { *p_ids.add(base + i) } as u32;
                let prob = unsafe { *p_probs.add(base + i) };
                v.push((id, prob));
            }
            v
        });
        (drafts, dists)
    }

    /// DFly2 検証 (貪欲高速パス): [anchor, d0..d6] の 8 行を一括順伝播して各行の argmax [8] を返す (状態は未確定)
    pub fn verify_step(&mut self, toks: &[u32; NB]) -> [u32; NB] {
        assert!(self.pos + NB <= self.max_ctx);
        self.write_toks(toks, self.pos);
        self.clear_flag();
        let kind = LmOutKind::Greedy;
        let short_ctx = (self.pos + NB) / IX_BLK <= IX_TOPK;
        let mut g = if short_ctx { self.verify_short_graphs[kind as usize].take() } else { self.verify_graphs[kind as usize].take() };
        self.replay(&mut g, true, |s| {
            s.body_impl(NB, false, BodyLm::All(kind), short_ctx);
            k!(s, "signal_done", 1usize, 32, 0; s.b.am, s.hio_dev + HIO_AM as u64, NB as i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        if short_ctx {
            self.verify_short_graphs[kind as usize] = g;
        } else {
            self.verify_graphs[kind as usize] = g;
        }
        self.wait_flag();
        let slot = if short_ctx { &self.verify_short_graphs[kind as usize] } else { &self.verify_graphs[kind as usize] };
        if let Some((_, names)) = slot {
            self.verify_ns += self.collect_stamps(names);
        }
        let p = self.hio_ptr::<i32>(HIO_AM);
        std::array::from_fn(|i| unsafe { *p.add(i) as u32 })
    }

    /// DFly2 検証 (確率サンプリング): [anchor, d0..d6] の 8 行を一括順伝播して各行の正規化ターゲット分布 [8] を返す (状態は未確定)
    pub fn verify_step_sample(&mut self, toks: &[u32; NB], cfg: SampleConfig) -> [Vec<(u32, f32)>; NB] {
        assert!(self.pos + NB <= self.max_ctx);
        let kind = self.lm_out_kind(cfg);
        if kind == LmOutKind::SampleExact {
            self.ensure_logits_buf();
        }
        self.write_toks(toks, self.pos);
        self.clear_flag();
        let mut g = self.verify_graphs[kind as usize].take();
        self.replay(&mut g, true, |s| {
            s.body(NB, false, BodyLm::All(kind));
            if kind == LmOutKind::Greedy {
                k!(s, "signal_done", 1usize, 32, 0; s.b.am, s.hio_dev + HIO_AM as u64, NB as i32, s.hio_dev + HIO_FLAG as u64, 1u32);
            } else {
                k!(s, "signal_done", 1usize, 32, 0; 0u64, 0u64, 0i32, s.hio_dev + HIO_FLAG as u64, 1u32);
            }
        });
        self.verify_graphs[kind as usize] = g;
        self.wait_flag();
        if let Some((_, names)) = &self.verify_graphs[kind as usize] {
            self.verify_ns += self.collect_stamps(names);
        }
        match kind {
            LmOutKind::Greedy => {
                let p = self.hio_ptr::<i32>(HIO_AM);
                std::array::from_fn(|i| vec![(unsafe { *p.add(i) } as u32, 1.0)])
            }
            LmOutKind::SampleCands => std::array::from_fn(|i| self.read_cands_dist(i, cfg)),
            LmOutKind::SampleExact => {
                let mut iter = self.read_exact_dists(NB, cfg).into_iter();
                std::array::from_fn(|_| iter.next().unwrap())
            }
        }
    }

    /// DFly2 確定 + 次の草稿を 1 本の CUDA Graph で非同期起動する (GPU 実行中に CPU で出力をデコード可能!)
    pub fn start_commit_and_draft(&mut self, committed_toks: &[u32], anchor: u32, cfg: SampleConfig, rng: &mut Rng) {
        let keep = committed_toks.len();
        for &t in committed_toks {
            self.ple_ctx = [self.ple_ctx[1], t];
        }
        self.pos += keep;
        self.last_keep = keep;
        self.rounds += 1;
        let sample = !cfg.is_greedy();
        if sample {
            self.write_sample_params(cfg, rng.next_u64());
        }
        unsafe {
            *self.hio_ptr::<i32>(HIO_KEEP) = keep as i32;
            *self.hio_ptr::<i32>(HIO_ANCHOR) = anchor as i32;
            *self.hio_ptr::<i32>(HIO_DPOS) = self.pos as i32;
        }
        self.clear_flag();
        let mut d = self.dfly.take().expect("DFly2 を読み込んでいない");
        let mut g = if sample { d.commit_draft_sample_graph.take() } else { d.commit_draft_graph.take() };
        self.replay(&mut g, true, |s| {
            s.fork_join_commit(
                |s| s.draft_body(&d, s.hio_dev + HIO_ANCHOR as u64, s.hio_dev + HIO_DPOS as u64, s.hio_dev + HIO_KEEP as u64, sample),
                |s, sc| s.commit_body_on(sc),
            );
            k!(s, "signal_done", 1usize, 32, 0; d.drafts, s.hio_dev + HIO_DRAFTS as u64, (NB - 1) as i32, s.hio_dev + HIO_FLAG as u64, 1u32);
        });
        if sample {
            d.commit_draft_sample_graph = g;
        } else {
            d.commit_draft_graph = g;
        }
        self.dfly = Some(d);
        self.draft_has_stamp = true;
        self.draft_is_sample = sample;
        // GPU が commit+draft (3.5 ms) を実行している裏で、次ラウンド先頭 anchor の PLE 16 行を先読みする
        let anchor_rows = self.w.ple_hash.rows(&self.ple_ctx, anchor);
        self.w.ple_table.advise_rows(&anchor_rows);
    }

    /// 確定だけ行う (終了時や max_ctx 付近でのフォールバック)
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
        assert!(self.pos + n <= self.max_ctx);
        self.ensure_logits_buf();
        self.write_toks(toks, self.pos);
        let mut g = self.logits_graphs.remove(&n);
        self.replay(&mut g, false, |s| s.body(n, true, BodyLm::AllLogits));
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
                "gdn_qkvz_s6_n1_v2",
                "gdn_qkvz_s6_n1_v2_fwht",
                "gdn_qkvz_s6_tc",
                "gdn_qkvz_s6_tc_f16",
                "gdn_qkvz_s6_pf",
                "gdn_ab_bf16",
                "gdn_ab_bf16_pf",
                "gdn_step_reg",
                "gdn_step_reg_k4",
                "gdn_step_reg_k4_f16",
                "gdn_commit_reg",
                "gdn_commit_batch",
                "gdn_pf_wy",
                "gdn_pf_state_tc",
                "attn_bf16_fwht",
                "attn_q8_fwht",
                "attn_bf16_fwht_f16",
                "attn_q8_fwht_f16",
                "attn_prefill_tc",
                "attn_prefill_tc_q8",
                "attn_prefill_qsa_bf16",
                "attn_prefill_qsa_q8",
                "qk_prep_q8",
                "ix_key_append",
                "ix_key_commit",
                "ix_key_commit_batch",
                "qsa_score_decode",
                "qsa_score_pf",
                "qsa_topk_512",
                "dr_attn_bf16",
                "dr_attn_q8",
                "dr_cattn_bf16",
                "dr_cattn_q8",
                "hc_down_inj_n1",
                "hc_down_inj_n1_r1",
                "hc_down_inj_tc",
                "hc_down_inj_tc_fused_f16",
                "hc_down_inj_pf",
                "hc_t1_reduce_fwht_pf",
                "hc_up_mix_n1",
                "hc_up_mix_n1_256",
                "hc_up_mix_tc",
                "hc_up_mix_pf",
                "moe_gu_n1",
                "moe_gu_t",
                "moe_gu_t_fused",
                "moe_gu_pf",
                "moe_dn_n1",
                "moe_dn_t",
                "moe_dn_pf",
                "moe_finish_inject_rms_fwht",
                "moe_finish_inject_rms_fwht_f16",
                "mv_s8k_n1",
                "mv_s8k_n1_w4_inj",
                "mv_s8k_n1_w4_swiglu",
                "mv_s8k_tc",
                "mv_s8k_tc_f16",
                "mv_s8k_tc_sk4_f16",
                "inj_rms_fwht_hc_f16",
                "mv_s8k_pf",
                "mv_s8k_pf_inj",
                "mv_s8k_pf_swiglu",
                "mv_fp8_n1",
                "mv_fp8_n1_in_swiglu",
                "mv_fp8_n1_add2",
                "mv_fp8_tc16",
                "mv_fp8_tc16_add",
                "mv_fp8_tc16_swiglu",
                "embed_one_rms",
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
                "lm_s8k_rescore_write",
                "gpu_sample_cands",
                "dfly_write_greedy_q",
                "router_topk_sort",
                "router_topk_n1_fused",
                "router_topk_sort_fused",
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
            let mut vals = [0u64; 20];
            let mut ptrs = [std::ptr::null_mut::<c_void>(); 20];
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
            launch("attn_bf16_fwht", (16, t as u32, 1), 256, &[dqs, dkc, dvc, 0, 0, dqkv, 9216, 0, dout_ref, dpp]);
            launch("attn_prefill_tc", (t.div_ceil(16) as u32, 16, 1), 128, &[dqs, dkc, dvc, 0, 0, dqkv, 9216, dout_pf, dpp, t as u64]);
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

        // 9. QSA Indexer (ix_key_append/commit, qsa_score_decode vs qsa_score_pf vs CPU, qsa_topk_512)
        //    + Sparse Attention (2050/2051 境界またぎ & 3200+ 長文) + Q8 KV + DFly2 QSA (dr_attn & dr_cattn) パリティ
        {
            let max_ctx_t = 4096usize;
            let max_blks_t = max_ctx_t / IX_BLK;

            // 9a. ix_key_append + verify/rollback + ix_key_commit vs CPU 参照実装 (2061 トークン = 515 ブロック + 1 tail!)
            let n_toks = 2061usize;
            let raw_keys: Vec<f32> = (0..n_toks * IX_HD).map(|_| rng() * 0.7).collect();
            let ix_kw: Vec<f32> = (0..IX_HD).map(|_| rng() * 0.2).collect();
            let (draw, dkw) = (up.f32s(&raw_keys), up.f32s(&ix_kw));
            let (dtail1, dpool1) = (up.f4(3 * IX_HD), up.zeros(max_blks_t * IX_HD * 2));
            let dpp0 = up.bytes(as_bytes(&[0i32]));
            launch("ix_key_append", (1, 1, 1), 128, &[draw, IX_HD as u64, 0, dkw, dtail1, 0, dpool1, dpp0, n_toks as u64, 1]);

            // 分割 + 途中に verify(n=8, commit_inplace=0) -> commit(keep=5) を挟む (2049..2057 で 2051 をまたぐ!)
            let (dtail2, dpool2, draw_save) = (up.f4(3 * IX_HD), up.zeros(max_blks_t * IX_HD * 2), up.f4(NB * IX_HD));
            launch("ix_key_append", (1, 1, 1), 128, &[draw, IX_HD as u64, 0, dkw, dtail2, 0, dpool2, dpp0, 2049, 1]);
            let dpp_v = up.bytes(as_bytes(&[2049i32]));
            let dkeep5 = up.bytes(as_bytes(&[5i32]));
            // 偽の後半 3 トークンを混ぜた 8 トークンを verify(commit_inplace=0) -> keep=5 だけ commit!
            let mut verify_raw = raw_keys[2049 * IX_HD..(2049 + 5) * IX_HD].to_vec();
            verify_raw.extend((0..3 * IX_HD).map(|_| 99.0f32));
            let dverify_raw = up.f32s(&verify_raw);
            launch("ix_key_append", (1, 1, 1), 128, &[dverify_raw, IX_HD as u64, 0, dkw, dtail2, draw_save, dpool2, dpp_v, 8, 0]);
            launch("ix_key_commit", (1, 1, 1), 128, &[draw_save, dkw, dtail2, dpool2, dpp_v, dkeep5]);
            let dpp_rest = up.bytes(as_bytes(&[2054i32]));
            launch(
                "ix_key_append",
                (1, 1, 1),
                128,
                &[draw + (2054 * IX_HD * 4) as u64, IX_HD as u64, 0, dkw, dtail2, 0, dpool2, dpp_rest, (n_toks - 2054) as u64, 1],
            );
            stream.synchronize().unwrap();

            let n_blks_done = n_toks / IX_BLK;
            let mut pool1_bf16 = vec![0u16; n_blks_done * IX_HD];
            let mut pool2_bf16 = vec![0u16; n_blks_done * IX_HD];
            unsafe {
                result::memcpy_dtoh_sync(&mut pool1_bf16, dpool1).unwrap();
                result::memcpy_dtoh_sync(&mut pool2_bf16, dpool2).unwrap();
            }
            assert_eq!(pool1_bf16, pool2_bf16, "ix_key_commit rollback/commit mismatch!");
            let valid_tail = (n_toks % IX_BLK) * IX_HD;
            check("ix_key_tail_commit", &dtoh(dtail1, valid_tail), &dtoh(dtail2, valid_tail), 1e-6);

            // CPU 参照 (mean -> rms_norm(1+w) -> rope_at(4*b)) と比較
            let mut pool_cpu = vec![0f32; n_blks_done * IX_HD];
            for b in 0..n_blks_done {
                let mut mean = [0f32; IX_HD];
                for j in 0..IX_BLK {
                    for d in 0..IX_HD {
                        mean[d] += raw_keys[(b * IX_BLK + j) * IX_HD + d] * 0.25;
                    }
                }
                let r = 1.0 / (mean.iter().map(|v| v * v).sum::<f32>() / IX_HD as f32 + 1e-6).sqrt();
                let mut kn: Vec<f32> = mean.iter().zip(&ix_kw).map(|(m, w)| m * r * (1.0 + w)).collect();
                model::rope_at(&mut kn, b * IX_BLK);
                pool_cpu[b * IX_HD..][..IX_HD].copy_from_slice(&kn);
            }
            let pool1_f32: Vec<f32> = pool1_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
            check("ix_key_pooled_vs_cpu", &pool_cpu, &pool1_f32, 5e-3);

            // 9b. qsa_score_decode vs qsa_score_pf vs CPU & qsa_topk_512 vs model::qsa_select_blocks
            // 3200+ トークン分の圧縮キー (805 ブロック) を作り、境界 2048..2056 と長文 3200..3208 を検証!
            let total_blks = 805usize;
            let mut pooled_all = vec![0u16; total_blks * IX_HD];
            for v in &mut pooled_all {
                *v = ((rng() * 0.8).to_bits() >> 16) as u16;
            }
            let pooled_all_f32: Vec<f32> = pooled_all.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
            let dpool_all = up.bytes(as_bytes(&pooled_all));
            let nq = 8usize;
            let pos_q = 3200usize; // n_blk = 800..802 > 512
            let ix_q_v: Vec<f32> = (0..nq * IX_NH * IX_HD).map(|_| rng() * 0.8).collect();
            let (dix_q, dpp_q) = (up.f32s(&ix_q_v), up.bytes(as_bytes(&[pos_q as i32])));
            let (dsc_dec, dsc_pf, dsel_dec, dsel_pf) = (up.f4(nq * max_blks_t), up.f4(nq * max_blks_t), up.zeros(nq * IX_TOPK * 4), up.zeros(nq * IX_TOPK * 4));
            launch("qsa_score_decode", (72, 1, 1), 256, &[dix_q, dpool_all, dpp_q, nq as u64, max_blks_t as u64, dsc_dec]);
            launch("qsa_score_pf", (36, 1, 1), 128, &[dix_q, dpool_all, dpp_q, 0, nq as u64, max_blks_t as u64, dsc_pf]);
            launch("qsa_topk_512", (nq as u32, 1, 1), 256, &[dsc_dec, dpp_q, 0, max_blks_t as u64, dsel_dec]);
            launch("qsa_topk_512", (nq as u32, 1, 1), 256, &[dsc_pf, dpp_q, 0, max_blks_t as u64, dsel_pf]);
            stream.synchronize().unwrap();

            let sc_dec_h = dtoh(dsc_dec, nq * max_blks_t);
            let sc_pf_h = dtoh(dsc_pf, nq * max_blks_t);
            let mut sel_dec_h = vec![0i32; nq * IX_TOPK];
            unsafe { result::memcpy_dtoh_sync(&mut sel_dec_h, dsel_dec) }.unwrap();
            for b in 0..nq {
                let nb_b = (pos_q + b + 1) / IX_BLK;
                let cpu_sc: Vec<f32> = (0..nb_b)
                    .map(|blk| {
                        let kb = &pooled_all_f32[blk * IX_HD..][..IX_HD];
                        let mut sum = 0f32;
                        for h in 0..IX_NH {
                            let qh = &ix_q_v[(b * IX_NH + h) * IX_HD..][..IX_HD];
                            let d: f32 = qh.iter().zip(kb).map(|(x, y)| x * y).sum();
                            if d > 0.0 {
                                sum += d;
                            }
                        }
                        sum / (IX_HD as f32).sqrt()
                    })
                    .collect();
                check(&format!("qsa_score_dec_r{b}"), &cpu_sc, &sc_dec_h[b * max_blks_t..][..nb_b], 1e-4);
                check(&format!("qsa_score_pf_r{b}"), &cpu_sc, &sc_pf_h[b * max_blks_t..][..nb_b], 5e-3);

                let gpu_sel: Vec<usize> = sel_dec_h[b * IX_TOPK..][..IX_TOPK].iter().map(|&v| v as usize).collect();
                assert!(gpu_sel.windows(2).all(|w| w[0] < w[1]), "qsa_topk_512 昇順/重複なし違反");
                let cpu_sel = model::qsa_select_blocks(&ix_q_v[b * IX_NH * IX_HD..][..IX_NH * IX_HD], &pooled_all_f32, pos_q + b).unwrap();
                assert_eq!(gpu_sel, cpu_sel, "qsa_topk_512 vs CPU mismatch at row {b}");
            }
            // 全 0 スコアの極端な同点ケースでも安全に 512 個の重複なし昇順インデックスを返すことを検証
            let dsc_zero = up.f4(max_blks_t);
            let dsel_zero = up.zeros(IX_TOPK * 4);
            launch("qsa_topk_512", (1, 1, 1), 256, &[dsc_zero, dpp_q, 0, max_blks_t as u64, dsel_zero]);
            stream.synchronize().unwrap();
            let mut sz = vec![0i32; IX_TOPK];
            unsafe { result::memcpy_dtoh_sync(&mut sz, dsel_zero) }.unwrap();
            assert!(sz.windows(2).all(|w| w[0] < w[1]) && sz[0] >= 0 && (sz[IX_TOPK - 1] as usize) < pos_q / IX_BLK);

            // 9c. Sparse Attention (BF16 & Q8, Decode vs Prefill QSA TC, 2050/2051 境界またぎ & 3200 長文) + DFly2 QSA
            let t_sp = 8usize;
            let pos_edge = 2048usize; // b=0..2 (pos 2048..2050) は密、b=3..7 (pos 2051..2055) は QSA スパース!
            let kv_tot = 3216usize;
            // qk_prep_bf16 & qk_prep_q8 で KV キャッシュを構築
            let mut qkv_all = vec![0f32; kv_tot * QKV_IX_STRIDE];
            for v in &mut qkv_all {
                *v = rng() * 0.6;
            }
            let qw_v: Vec<f32> = (0..256).map(|_| rng() * 0.1).collect();
            let kw_v: Vec<f32> = (0..256).map(|_| rng() * 0.1).collect();
            let ix_qw_v: Vec<f32> = (0..IX_HD).map(|_| rng() * 0.1).collect();
            let (dqw, dkw_m, dix_qw) = (up.f32s(&qw_v), up.f32s(&kw_v), up.f32s(&ix_qw_v));
            let (dkc_bf, dvc_bf) = (up.zeros(kv_tot * 512 * 2), up.zeros(kv_tot * 512 * 2));
            let (dkc_q8, dvc_q8, dks_q8, dvs_q8) = (up.zeros(kv_tot * 512), up.zeros(kv_tot * 512), up.zeros(kv_tot * 8 * 2), up.zeros(kv_tot * 8 * 2));
            let (dqs_tmp, dixq_tmp) = (up.f4(256 * 16 * 256), up.f4(256 * IX_NH * IX_HD));
            for off in (0..kv_tot).step_by(256) {
                let n = (kv_tot - off).min(256);
                let dqkv_c = up.f32s(&qkv_all[off * QKV_IX_STRIDE..(off + n) * QKV_IX_STRIDE]);
                let dpp_c = up.bytes(as_bytes(&[off as i32]));
                launch(
                    "qk_prep_bf16",
                    (22, n as u32, 1),
                    256,
                    &[dqkv_c, dqw, dkw_m, dix_qw, dqs_tmp, dkc_bf, dvc_bf, 0, 0, dixq_tmp, dpp_c, QKV_IX_STRIDE as u64],
                );
                launch(
                    "qk_prep_q8",
                    (22, n as u32, 1),
                    256,
                    &[dqkv_c, dqw, dkw_m, dix_qw, dqs_tmp, dkc_q8, dvc_q8, dks_q8, dvs_q8, dixq_tmp, dpp_c, QKV_IX_STRIDE as u64],
                );
            }
            stream.synchronize().unwrap();

            // 境界 pos_edge = 2048 と長文 pos_q = 3200 の両方で Decode vs Prefill QSA TC (BF16 & Q8) を比較!
            for &(tag, pos_t) in &[("edge2048", pos_edge), ("long3200", pos_q)] {
                let dqkv_t = up.f32s(&qkv_all[pos_t * QKV_IX_STRIDE..(pos_t + t_sp) * QKV_IX_STRIDE]);
                let dpp_t = up.bytes(as_bytes(&[pos_t as i32]));
                let (dqs_t, dixq_t, dsc_t, dsel_t) = (up.f4(t_sp * 4096), up.f4(t_sp * IX_NH * IX_HD), up.f4(t_sp * max_blks_t), up.zeros(t_sp * IX_TOPK * 4));
                launch(
                    "qk_prep_bf16",
                    (22, t_sp as u32, 1),
                    256,
                    &[dqkv_t, dqw, dkw_m, dix_qw, dqs_t, dkc_bf, dvc_bf, 0, 0, dixq_t, dpp_t, QKV_IX_STRIDE as u64],
                );
                launch("qsa_score_decode", (72, 1, 1), 256, &[dixq_t, dpool_all, dpp_t, t_sp as u64, max_blks_t as u64, dsc_t]);
                launch("qsa_topk_512", (t_sp as u32, 1, 1), 256, &[dsc_t, dpp_t, 0, max_blks_t as u64, dsel_t]);
                let (o_dec_bf, o_pf_bf, o_dec_q8, o_pf_q8) = (up.f4(t_sp * 4096), up.f4(t_sp * 4096), up.f4(t_sp * 4096), up.f4(t_sp * 4096));
                launch("attn_bf16_fwht", (16, t_sp as u32, 1), 256, &[dqs_t, dkc_bf, dvc_bf, 0, 0, dqkv_t, QKV_IX_STRIDE as u64, dsel_t, o_dec_bf, dpp_t]);
                launch(
                    "attn_prefill_qsa_bf16",
                    (t_sp as u32, 2, 1),
                    128,
                    &[dqs_t, dkc_bf, dvc_bf, 0, 0, dqkv_t, QKV_IX_STRIDE as u64, dsel_t, o_pf_bf, dpp_t, t_sp as u64],
                );
                launch(
                    "attn_q8_fwht",
                    (16, t_sp as u32, 1),
                    256,
                    &[dqs_t, dkc_q8, dvc_q8, dks_q8, dvs_q8, dqkv_t, QKV_IX_STRIDE as u64, dsel_t, o_dec_q8, dpp_t],
                );
                launch(
                    "attn_prefill_qsa_q8",
                    (t_sp as u32, 2, 1),
                    128,
                    &[dqs_t, dkc_q8, dvc_q8, dks_q8, dvs_q8, dqkv_t, QKV_IX_STRIDE as u64, dsel_t, o_pf_q8, dpp_t, t_sp as u64],
                );
                stream.synchronize().unwrap();
                let dec_bf_h = dtoh(o_dec_bf, t_sp * 4096);
                let dec_q8_h = dtoh(o_dec_q8, t_sp * 4096);
                check(&format!("qsa_pf_bf16_{tag}"), &dec_bf_h, &dtoh(o_pf_bf, t_sp * 4096), 5e-3);
                check(&format!("qsa_pf_q8_{tag}"), &dec_q8_h, &dtoh(o_pf_q8, t_sp * 4096), 5e-3);
                check(&format!("qsa_q8_vs_bf16_{tag}"), &dec_bf_h, &dec_q8_h, 3e-2);
            }

            // 9d. DFly2 QSA (dr_attn_bf16/q8 & dr_cattn_bf16/q8) at anchor_pos = 3205 (n_blk=801, n_tail=1, keep=5!)
            let anchor_pos = 3205usize;
            let keep_val = 5i32;
            let dpp_dr = up.bytes(as_bytes(&[anchor_pos as i32]));
            let dkeep_dr = up.bytes(as_bytes(&[keep_val]));
            let qs_dr: Vec<f32> = (0..NB * 4096).map(|_| rng() * 0.5).collect();
            let qkv_dr: Vec<f32> = (0..NB * 9216).map(|_| rng()).collect();
            let (dqs_dr, dqkv_dr) = (up.f32s(&qs_dr), up.f32s(&qkv_dr));
            let (o_dra_bf, o_dra_q8) = (up.f4(NB * 4096), up.f4(NB * 4096));
            launch("dr_attn_bf16", (16, NB as u32, 1), 256, &[dqs_dr, dkc_bf, dvc_bf, 0, 0, dqkv_dr, dsel_dec, dkeep_dr, o_dra_bf, dpp_dr, NB as u64]);
            launch("dr_attn_q8", (16, NB as u32, 1), 256, &[dqs_dr, dkc_q8, dvc_q8, dks_q8, dvs_q8, dqkv_dr, dsel_dec, dkeep_dr, o_dra_q8, dpp_dr, NB as u64]);
            // dr_cattn_bf16 vs dr_cattn_q8
            let cq_v: Vec<f32> = (0..4096).map(|_| rng() * 0.5).collect();
            let kbc_v: Vec<f32> = (0..NB * 512).map(|_| rng() * 0.5).collect();
            let vbc_v: Vec<f32> = (0..NB * 512).map(|_| rng() * 0.5).collect();
            let sink_v: Vec<f32> = (0..16).map(|_| rng()).collect();
            let relb_v: Vec<f32> = (0..16 * 16).map(|_| rng() * 0.2).collect();
            let glin_v: Vec<f32> = (0..16).map(|_| rng()).collect();
            let gbias_v: Vec<f32> = (0..16 * 16).map(|_| rng() * 0.2).collect();
            let (dcq, dkbc, dvbc, dsink, drelb, dglin, dgbias) =
                (up.f32s(&cq_v), up.f32s(&kbc_v), up.f32s(&vbc_v), up.f32s(&sink_v), up.f32s(&relb_v), up.f32s(&glin_v), up.f32s(&gbias_v));
            let (o_drc_bf, o_drc_q8) = (up.f4(4096), up.f4(4096));
            launch(
                "dr_cattn_bf16",
                (16, 1, 1),
                256,
                &[dcq, dkc_bf, dvc_bf, 0, 0, dsel_dec, dkeep_dr, dpp_dr, dkbc, dvbc, 3, dsink, drelb, dglin, dgbias, o_drc_bf],
            );
            launch(
                "dr_cattn_q8",
                (16, 1, 1),
                256,
                &[dcq, dkc_q8, dvc_q8, dks_q8, dvs_q8, dsel_dec, dkeep_dr, dpp_dr, dkbc, dvbc, 3, dsink, drelb, dglin, dgbias, o_drc_q8],
            );
            stream.synchronize().unwrap();
            let o_dra_bf_h = dtoh(o_dra_bf, NB * 4096);
            let o_drc_bf_h = dtoh(o_drc_bf, 4096);
            check("dr_attn_qsa_q8_bf16", &o_dra_bf_h, &dtoh(o_dra_q8, NB * 4096), 3e-2);
            check("dr_cattn_qsa_q8_bf16", &o_drc_bf_h, &dtoh(o_drc_q8, 4096), 3e-2);

            // DFly2 QSA (dr_attn_bf16 & dr_cattn_bf16) vs CPU 厳密参照 (row = keep - 1 = 4 の 512 ブロック x4 + 1 tail [+ 8 draft])
            let mut kc_bf_h = vec![0u16; kv_tot * 512];
            let mut vc_bf_h = vec![0u16; kv_tot * 512];
            unsafe {
                result::memcpy_dtoh_sync(&mut kc_bf_h, dkc_bf).unwrap();
                result::memcpy_dtoh_sync(&mut vc_bf_h, dvc_bf).unwrap();
            }
            let bf_f = |u: u16| f32::from_bits((u as u32) << 16);
            let sel_row = &sel_dec_h[(keep_val as usize - 1) * IX_TOPK..][..IX_TOPK];
            let mut ctx_toks = Vec::with_capacity(model::IX_BUDGET + (anchor_pos % IX_BLK));
            for &blk in sel_row {
                let base = (blk as usize) * IX_BLK;
                ctx_toks.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
            }
            ctx_toks.extend((anchor_pos / IX_BLK) * IX_BLK..anchor_pos);
            let mut dra_toks = ctx_toks.clone();
            dra_toks.extend(anchor_pos..anchor_pos + NB);
            // dr_attn slot 0 の全 16 ヘッドを CPU で厳密計算して一致確認
            let mut dra_cpu0 = vec![0f32; 4096];
            for h in 0..16 {
                let kh = h / 8;
                let q = &qs_dr[h * 256..][..256];
                let mut sc: Vec<f32> = dra_toks.iter().map(|&p| (0..256).map(|d| bf_f(kc_bf_h[(p * 2 + kh) * 256 + d]) * q[d]).sum::<f32>() * 0.0625).collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                sc.iter_mut().for_each(|v| *v = (*v - mx).exp());
                let sum: f32 = sc.iter().sum();
                for (&p, &prob) in dra_toks.iter().zip(&sc) {
                    let w = prob / sum;
                    for d in 0..256 {
                        dra_cpu0[h * 256 + d] += w * bf_f(vc_bf_h[(p * 2 + kh) * 256 + d]);
                    }
                }
                for d in 0..256 {
                    let g = qkv_dr[h * 512 + 256 + d];
                    dra_cpu0[h * 256 + d] *= 1.0 / (1.0 + (-g).exp());
                }
            }
            check("dr_attn_qsa_vs_cpu", &dra_cpu0, &o_dra_bf_h[..4096], 5e-4);

            // dr_cattn (slot=3) の全 16 ヘッドを CPU で厳密計算して一致確認
            let mut drc_cpu = vec![0f32; 4096];
            let slot_c = 3usize;
            for h in 0..16 {
                let kh = h / 8;
                let q = &cq_v[h * 256..][..256];
                let mut sc: Vec<f32> = ctx_toks.iter().map(|&p| (0..256).map(|d| bf_f(kc_bf_h[(p * 2 + kh) * 256 + d]) * q[d]).sum::<f32>() * 0.0625).collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                sc.iter_mut().for_each(|v| *v = (*v - mx).exp());
                let sum: f32 = sc.iter().sum();
                for (&p, &prob) in ctx_toks.iter().zip(&sc) {
                    let w = prob / sum;
                    for d in 0..256 {
                        drc_cpu[h * 256 + d] += w * bf_f(vc_bf_h[(p * 2 + kh) * 256 + d]);
                    }
                }
                let mut bs = [0f32; 4];
                for j in 0..=slot_c {
                    let kk = &kbc_v[(j * 2 + kh) * 256..][..256];
                    bs[j] = kk.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * 0.0625 + relb_v[h * 16 + (slot_c - j)];
                }
                let bm = bs.iter().copied().fold(sink_v[h], f32::max);
                let tot = (sink_v[h] - bm).exp() + bs.iter().map(|&v| (v - bm).exp()).sum::<f32>();
                let gate = (glin_v[h] + gbias_v[h * 16 + slot_c]).tanh();
                for j in 0..=slot_c {
                    let p = (bs[j] - bm).exp() / tot;
                    for d in 0..256 {
                        drc_cpu[h * 256 + d] += p * vbc_v[(j * 2 + kh) * 256 + d] * gate;
                    }
                }
            }
            check("dr_cattn_qsa_vs_cpu", &drc_cpu, &o_drc_bf_h, 5e-4);
        }

        // 10. Sampling カーネル (lm_s8k_rescore_write / gpu_sample_cands / dfly_write_greedy_q) と CPU sampling.rs パリティ
        {
            // 10a. lm_s8k_rescore_write (Mapped Host Memory へ直接書出し + fence_sys=1) vs mv_s8k_tc
            let (vrows, vpr, ncands) = (2048usize, 2048usize, LM_CANDS_SAMPLE);
            let wq_lm: Vec<u8> = (0..vpr * D).map(|_| ((rng() * 120.0) as i8) as u8).collect();
            let wsc_lm = make_s8_sc(vpr, D, 0x2c00, &mut rng);
            let xr_v: Vec<f32> = (0..NB * D).map(|_| rng() * 0.5).collect();
            let (dwq, dwsc, dxr) = (up.bytes(&wq_lm), up.bytes(&wsc_lm), up.f32s(&xr_v));
            let y_exact = up.f4(NB * vrows);
            launch("mv_s8k_tc", ((vpr / 16) as u32, 1, 1), 128, &[dwq, dwsc, dxr, y_exact, vrows as u64, vpr as u64, D as u64, NB as u64]);

            let mut cv_in = vec![0f32; NB * ncands];
            let mut ci_in = vec![0i32; NB * ncands];
            for b in 0..NB {
                for c in 0..ncands {
                    let invalid = c == ncands - 1;
                    cv_in[b * ncands + c] = if invalid { -1e30f32 } else { 1.0f32 };
                    ci_in[b * ncands + c] = ((b * 131 + c * 3) % vrows) as i32;
                }
            }
            let (dcv_in, dci_in) = (up.f32s(&cv_in), up.bytes(as_bytes(&ci_in)));
            let (hout_v_dev, hout_v_host) = mapped(NB * ncands * 4, true);
            let (hout_i_dev, hout_i_host) = mapped(NB * ncands * 4, true);
            launch(
                "lm_s8k_rescore_write",
                (ncands.div_ceil(16) as u32, NB as u32, 1),
                256,
                &[dwq, dwsc, vpr as u64, dxr, dcv_in, dci_in, ncands as u64, hout_v_dev, hout_i_dev, 1u64],
            );
            stream.synchronize().unwrap();
            let exact_h = dtoh(y_exact, NB * vrows);
            let got_v = unsafe { std::slice::from_raw_parts(hout_v_host as *const f32, NB * ncands) };
            let got_i = unsafe { std::slice::from_raw_parts(hout_i_host as *const i32, NB * ncands) };
            let mut ref_valid = Vec::new();
            let mut got_valid = Vec::new();
            for b in 0..NB {
                for c in 0..ncands {
                    let idx = b * ncands + c;
                    if c == ncands - 1 {
                        assert!(got_v[idx].is_infinite() && got_v[idx].is_sign_negative());
                    } else {
                        assert_eq!(got_i[idx], ci_in[idx]);
                        ref_valid.push(exact_h[b * vrows + ci_in[idx] as usize]);
                        got_valid.push(got_v[idx]);
                    }
                }
            }
            check("lm_s8k_rescore_write", &ref_valid, &got_valid, 1e-3);

            // 10b. gpu_sample_cands (1024-elem Bitonic Sort + 重複排除 + softmax/min_p/top_p + SplitMix64) vs CPU sampling.rs
            let mut sc_v = vec![0f32; ncands];
            let mut sc_i = vec![0i32; ncands];
            for idx in 0..ncands {
                sc_v[idx] = rng() * 6.0;
                sc_i[idx] = (idx * 37 + 11) as i32;
            }
            // 同点 (tie-break: 最小 ID 優先)、重複 ID、-inf を意図的に混ぜる
            sc_v[5] = 12.0;
            sc_i[5] = 900;
            sc_v[17] = 12.0;
            sc_i[17] = 400; // 同点だが ID=400 < 900 なので 400 が先頭!
            sc_v[23] = 10.5;
            sc_i[23] = 400; // 重複 ID (低スコアなので除外されるべき)
            sc_v[99] = f32::NEG_INFINITY;
            sc_i[99] = 12345;
            let cpu_cands: Vec<(u32, f32)> = sc_i.iter().zip(&sc_v).map(|(&id, &v)| (id as u32, v)).collect();
            let (dsc_v, dsc_i) = (up.f32s(&sc_v), up.bytes(as_bytes(&sc_i)));
            let (hpar_dev, hpar_host) = mapped(64, true);
            let (hq_len_dev, hq_len_host) = mapped((NB - 1) * 4, true);
            let (hq_ids_dev, hq_ids_host) = mapped((NB - 1) * ncands * 4, true);
            let (hq_probs_dev, hq_probs_host) = mapped((NB - 1) * ncands * 4, true);
            let d_out_tok = up.zeros(4);

            let test_cfgs = [
                ("greedy", SampleConfig::greedy(), 1usize, 0x1111u64),
                ("default_t1_k20_p95", SampleConfig::default(), 2usize, 0x2222_3333_4444_5555u64),
                ("minp_topp_k0", SampleConfig { temperature: 0.7, top_k: 0, top_p: 0.85, min_p: 0.05, seed: None }, 4usize, 0x9999_8888u64),
                ("full_576_t12", SampleConfig { temperature: 1.2, top_k: 0, top_p: 1.0, min_p: 0.0, seed: None }, 7usize, 0xabcd_ef01_2345_6789u64),
            ];
            for (tag, cfg, slot, seed_val) in test_cfgs {
                let sp = SampleParams { temp: cfg.temperature, top_p: cfg.top_p, min_p: cfg.min_p, top_k: cfg.top_k as i32, seed: seed_val, pad: 0 };
                unsafe { std::ptr::write_volatile(hpar_host as *mut SampleParams, sp) };
                fence(Ordering::Release);
                launch(
                    "gpu_sample_cands",
                    (1, 1, 1),
                    256,
                    &[dsc_v, dsc_i, ncands as u64, hpar_dev, slot as u64, d_out_tok, hq_len_dev, hq_ids_dev, hq_probs_dev, ncands as u64],
                );
                stream.synchronize().unwrap();
                let mut got_tok = [0i32; 1];
                unsafe { result::memcpy_dtoh_sync(&mut got_tok, d_out_tok) }.unwrap();
                let q_len = unsafe { *(hq_len_host as *const i32).add(slot - 1) } as usize;
                let base = (slot - 1) * ncands;
                let q_ids = unsafe { std::slice::from_raw_parts((hq_ids_host as *const i32).add(base), q_len) };
                let q_probs = unsafe { std::slice::from_raw_parts((hq_probs_host as *const f32).add(base), q_len) };

                let cpu_dist = sampling::build_probs_from_cands(&cpu_cands, cfg);
                assert_eq!(q_len, cpu_dist.len(), "gpu_sample_cands {tag}: len mismatch");
                let cpu_ids: Vec<i32> = cpu_dist.iter().map(|&(id, _)| id as i32).collect();
                let cpu_probs: Vec<f32> = cpu_dist.iter().map(|&(_, p)| p).collect();
                assert_eq!(q_ids, cpu_ids.as_slice(), "gpu_sample_cands {tag}: id order mismatch");
                check(&format!("sample_q_{tag}"), &cpu_probs, q_probs, 1e-5);

                // 同一 SplitMix64 乱数でサンプルされたトークンも完全一致するはず
                let expected_tok = if cpu_dist.len() == 1 {
                    cpu_dist[0].0
                } else {
                    let r = sampling::splitmix64(seed_val.wrapping_add((slot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                    let u = sampling::u64_to_unit_f32(r) as f64;
                    let mut cum = 0.0f64;
                    let mut ch = cpu_dist[cpu_dist.len() - 1].0;
                    for &(id, p) in &cpu_dist {
                        cum += p as f64;
                        if u < cum {
                            ch = id;
                            break;
                        }
                    }
                    ch
                };
                assert_eq!(got_tok[0] as u32, expected_tok, "gpu_sample_cands {tag}: sampled token mismatch");
            }

            // 10c. dfly_write_greedy_q: best[0] を展開・クリアし単一点分布を書き出す
            let tok_expect = 1337u32;
            let packed = (0x8000_0000u64 << 32) | (0xffff_ffffu64 - tok_expect as u64);
            let dbest = up.bytes(as_bytes(&[packed]));
            let slot_g = 3usize;
            launch("dfly_write_greedy_q", (1, 1, 1), 32, &[dbest, slot_g as u64, d_out_tok, hq_len_dev, hq_ids_dev, hq_probs_dev, ncands as u64]);
            stream.synchronize().unwrap();
            let mut got_tok = [0i32; 1];
            let mut best_after = [0u64; 1];
            unsafe {
                result::memcpy_dtoh_sync(&mut got_tok, d_out_tok).unwrap();
                result::memcpy_dtoh_sync(&mut best_after, dbest).unwrap();
            }
            assert_eq!(got_tok[0] as u32, tok_expect);
            assert_eq!(best_after[0], 0);
            assert_eq!(unsafe { *(hq_len_host as *const i32).add(slot_g - 1) }, 1);
            assert_eq!(unsafe { *(hq_ids_host as *const i32).add((slot_g - 1) * ncands) } as u32, tok_expect);
            assert_eq!(unsafe { *(hq_probs_host as *const f32).add((slot_g - 1) * ncands) }, 1.0);
        }
    }

    #[test]
    fn decode_and_dfly2_opt_kernels_match_reference() {
        let Ok(ctx) = CudaContext::new(0) else { return };
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu"), CompileOptions { arch: Some("sm_120"), ..Default::default() }).unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let launch_on = |st: &Arc<CudaStream>, name: &str, g: (u32, u32, u32), block: u32, args: &[u64]| {
            let func = module.load_function(name).unwrap();
            let mut vals = [0u64; 20];
            let mut ptrs = [std::ptr::null_mut::<c_void>(); 20];
            vals[..args.len()].copy_from_slice(args);
            for i in 0..args.len() {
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
                sharedMemBytes: 0,
                hStream: st.cu_stream(),
                attrs: &mut attr,
                numAttrs: 1,
            };
            unsafe { sys::cuLaunchKernelEx(&cfg, func.cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result().unwrap() };
        };
        let launch = |name: &str, g: (u32, u32, u32), block: u32, args: &[u64]| launch_on(&stream, name, g, block, args);
        let mut up = Up::new(stream.clone(), 0);
        let mut seed = 0x51a7_cafe_1234_9876u64;
        let mut rng = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as i32 as f32) / (i32::MAX as f32)
        };
        let dtoh = |p: P, n: usize| -> Vec<f32> {
            let mut v = vec![0f32; n];
            unsafe { result::memcpy_dtoh_sync(&mut v, p) }.unwrap();
            v
        };
        let dtoh_u32 = |p: P, n: usize| -> Vec<u32> {
            let mut v = vec![0u32; n];
            unsafe { result::memcpy_dtoh_sync(&mut v, p) }.unwrap();
            v
        };
        let dtoh_u16 = |p: P, n: usize| -> Vec<u16> {
            let mut v = vec![0u16; n];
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
            eprintln!("  parity {tag:28} max_rel_diff = {mx_rel:.2e}");
            assert!(mx_rel <= tol, "{tag}: max_rel_diff = {mx_rel} > {tol} at idx={mx_i} (a={}, b={})", a[mx_i], b[mx_i]);
        };
        let make_s8_sc = |pr: usize, cols: usize, d_f16: u16, rng: &mut dyn FnMut() -> f32| -> Vec<u8> {
            let nsb = cols / 256;
            let mut sc = vec![0u8; nsb * pr * 6];
            let (dp, up_b) = sc.split_at_mut(nsb * pr * 2);
            for c in dp.as_chunks_mut::<2>().0 {
                *c = d_f16.to_le_bytes();
            }
            for b in up_b {
                *b = ((rng().abs() * 200.0) as u8).max(1);
            }
            sc
        };

        // 1. Hyper-Connection: hc_down_inj_n1_r1 + hc_up_mix_n1_256 (n=1) & rms_fwht_hc_f16 + hc_down_inj_tc_fused_f16 (n=8)
        {
            let t = NB;
            let (lr, pr) = (260usize, 288usize);
            let h_in: Vec<f32> = (0..t * HCD).map(|_| rng()).collect();
            let norm_w: Vec<f32> = (0..HCD).map(|_| rng() * 0.2).collect();
            let w_dn: Vec<u8> = (0..pr * HCD).map(|_| ((rng() * 100.0) as i8) as u8).collect();
            let sc_dn = make_s8_sc(pr, HCD, 0x2c00, &mut rng);
            let w_up: Vec<u8> = (0..HCD * 256).map(|_| ((rng() * 100.0) as i8) as u8).collect();
            let sc_up = make_s8_sc(HCD, 256, 0x2c00, &mut rng);
            let (dh, dnw, dwd, dscd, dwu, dscu) = (up.f32s(&h_in), up.f32s(&norm_w), up.bytes(&w_dn), up.bytes(&sc_dn), up.bytes(&w_up), up.bytes(&sc_up));
            // 1a. n=1
            let (hn, xr, t1_ref, inj_ref, xin_ref, t1_opt, inj_opt, xin_opt) =
                (up.f4(HCD), up.f4(HCD), up.f4(256), up.f4(HC), up.f4(D), up.f4(256), up.f4(HC), up.f4(D));
            launch("rms_fwht_hc", (HC as u32, 1, 1), 256, &[dh, dnw, hn, xr]);
            launch("hc_down_inj_n1", ((pr / 4) as u32, 1, 1), 128, &[dwd, dscd, xr, t1_ref, inj_ref, lr as u64, pr as u64]);
            launch("hc_up_mix_n1", (128, 1, 1), 128, &[dwu, dscu, t1_ref, hn, xin_ref]);
            launch("hc_down_inj_n1_r1", (lr as u32, 1, 1), 128, &[dwd, dscd, xr, t1_opt, inj_opt, lr as u64, pr as u64]);
            launch("hc_up_mix_n1_256", (256, 1, 1), 128, &[dwu, dscu, t1_opt, hn, xin_opt]);
            stream.synchronize().unwrap();
            check("hc_down_inj_n1_r1_t1", &dtoh(t1_ref, 256), &dtoh(t1_opt, 256), 1e-5);
            check("hc_down_inj_n1_r1_inj", &dtoh(inj_ref, HC), &dtoh(inj_opt, HC), 1e-5);
            check("hc_up_mix_n1_256", &dtoh(xin_ref, D), &dtoh(xin_opt, D), 1e-5);

            // 1b. n=8 fused FP16 HC (both has_inj=true & has_inj=false)
            let (hn_r, xr_r, t1p_r, injp_r, t2_r, inj_r, xin_r) =
                (up.f4(t * HCD), up.f4(t * HCD), up.f4(4 * t * 256), up.f4(4 * t * HC), up.f4(t * 256), up.f4(t * HC), up.f4(t * D));
            let (hn_o, xr_o, t1p_o, injp_o, t2_o, inj_o, xin_o, ddone) =
                (up.f4(t * HCD), up.f4(t * HCD), up.f4(4 * t * 256), up.f4(4 * t * HC), up.f4(t * 256), up.f4(t * HC), up.f4(t * D), up.zeros(4));
            launch("rms_fwht_hc", ((HC * t) as u32, 1, 1), 256, &[dh, dnw, hn_r, xr_r]);
            launch("hc_down_inj_tc", ((pr / 16) as u32, 4, 1), 128, &[dwd, dscd, xr_r, t1p_r, injp_r, lr as u64, pr as u64, t as u64]);
            launch("hc_t1_reduce_fwht_pf", (t as u32, 1, 1), 64, &[t1p_r, injp_r, t2_r, inj_r, t as u64]);
            launch("hc_up_mix_tc", (256, 1, 1), 128, &[dwu, dscu, t2_r, hn_r, xin_r, t as u64]);

            launch("rms_fwht_hc_f16", ((HC * t) as u32, 1, 1), 256, &[dh, dnw, hn_o, xr_o]);
            launch(
                "hc_down_inj_tc_fused_f16",
                (lr.div_ceil(16) as u32, 4, 1),
                128,
                &[dwd, dscd, xr_o, t1p_o, injp_o, t2_o, inj_o, ddone, lr as u64, pr as u64, t as u64],
            );
            launch("hc_up_mix_tc", (256, 1, 1), 128, &[dwu, dscu, t2_o, hn_o, xin_o, t as u64]);
            stream.synchronize().unwrap();
            assert_eq!(dtoh_u32(ddone, 1)[0], 0, "hc_down_inj_tc_fused_f16 did not reset done");
            check("hc_tc_fused_f16_inj", &dtoh(inj_r, t * HC), &dtoh(inj_o, t * HC), 1e-4);
            check("hc_tc_fused_f16_xin", &dtoh(xin_r, t * D), &dtoh(xin_o, t * D), 1e-4);

            // has_inj=false (lr=256, inj_part=0, inj_out=0)
            launch("hc_down_inj_tc_fused_f16", (256u32 / 16, 4, 1), 128, &[dwd, dscd, xr_o, t1p_o, 0, t2_o, 0, ddone, 256, pr as u64, t as u64]);
            stream.synchronize().unwrap();
            assert_eq!(dtoh_u32(ddone, 1)[0], 0, "hc_down_inj_tc_fused_f16(no_inj) did not reset done");
        }

        // 2. S8_K decode/verify: mv_s8k_n1_w4_inj / _swiglu & mv_s8k_tc_sk4_f16 + inj_rms_fwht_hc_f16
        {
            let (lr, pr, cols, t) = (D, D, 4096usize, NB);
            let wq: Vec<u8> = (0..pr * cols).map(|_| ((rng() * 110.0) as i8) as u8).collect();
            let wsc = make_s8_sc(pr, cols, 0x2c00, &mut rng);
            let x_raw: Vec<f32> = (0..t * cols).map(|_| rng()).collect();
            let h0: Vec<f32> = (0..t * HCD).map(|_| rng()).collect();
            let inj: Vec<f32> = (0..t * HC).map(|_| rng()).collect();
            let norm_w: Vec<f32> = (0..HCD).map(|_| rng() * 0.2).collect();
            let (dwq, dwsc, dx_raw, dinj, dnw) = (up.bytes(&wq), up.bytes(&wsc), up.f32s(&x_raw), up.f32s(&inj), up.f32s(&norm_w));
            let (dx_f32, dx_f16) = (up.f4(t * cols), up.f4(t * cols));
            launch("fwht", ((t * cols / 128) as u32, 1, 1), 32, &[dx_raw, dx_f32]);
            launch("fwht_f16", ((t * cols / 128) as u32, 1, 1), 32, &[dx_raw, dx_f16]);
            // 2a. n=1 w4_inj & w4_swiglu
            let (h_ref, h_opt) = (up.f32s(&h0[..HCD]), up.f32s(&h0[..HCD]));
            launch("mv_s8k_n1_inj", ((pr / 8) as u32, 1, 1), 128, &[dwq, dwsc, dx_f32, h_ref, dinj, lr as u64, pr as u64, cols as u64]);
            launch("mv_s8k_n1_w4_inj", (lr.div_ceil(4) as u32, 1, 1), 128, &[dwq, dwsc, dx_f32, h_opt, dinj, lr as u64, pr as u64, cols as u64]);
            let (sw_ref, sw_opt) = (up.f4(lr / 2), up.f4(lr / 2));
            launch("mv_s8k_n1_swiglu", ((pr / 8) as u32, 1, 1), 128, &[dwq, dwsc, dx_f32, sw_ref, lr as u64, pr as u64, cols as u64]);
            launch("mv_s8k_n1_w4_swiglu", (lr.div_ceil(4) as u32, 1, 1), 128, &[dwq, dwsc, dx_f32, sw_opt, lr as u64, pr as u64, cols as u64]);
            stream.synchronize().unwrap();
            check("mv_s8k_n1_w4_inj", &dtoh(h_ref, HCD), &dtoh(h_opt, HCD), 1e-5);
            check("mv_s8k_n1_w4_swiglu", &dtoh(sw_ref, lr / 2), &dtoh(sw_opt, lr / 2), 1e-5);

            // 2b. n=8 mv_s8k_tc_sk4_f16 + inj_rms_fwht_hc_f16 vs mv_s8k_tc_inj + rms_fwht_hc
            let (h_r8, hn_r8, xr_r8) = (up.f32s(&h0), up.f4(t * HCD), up.f4(t * HCD));
            let (h_o8, part8, hn_o8, xr_o8) = (up.f32s(&h0), up.f4(4 * t * lr), up.f4(t * HCD), up.f4(t * HCD));
            launch("mv_s8k_tc_inj", ((pr / 16) as u32, 1, 1), 128, &[dwq, dwsc, dx_f32, h_r8, dinj, lr as u64, pr as u64, cols as u64, t as u64]);
            launch("rms_fwht_hc", ((HC * t) as u32, 1, 1), 256, &[h_r8, dnw, hn_r8, xr_r8]);
            launch("mv_s8k_tc_sk4_f16", (lr.div_ceil(16) as u32, 4, 1), 128, &[dwq, dwsc, dx_f16, part8, lr as u64, pr as u64, cols as u64, t as u64]);
            launch("inj_rms_fwht_hc_f16", ((HC * t) as u32, 1, 1), 256, &[part8, dinj, h_o8, dnw, hn_o8, xr_o8, t as u64]);
            // Also check mv_s8k_tc_f16 & mv_s8k_tc_swiglu_f16
            let (y_tc_r, y_tc_o, ys_tc_r, ys_tc_o) = (up.f4(t * lr), up.f4(t * lr), up.f4(t * (lr / 2)), up.f4(t * (lr / 2)));
            launch("mv_s8k_tc", ((pr / 16) as u32, 1, 1), 128, &[dwq, dwsc, dx_f32, y_tc_r, lr as u64, pr as u64, cols as u64, t as u64]);
            launch("mv_s8k_tc_f16", ((pr / 16) as u32, 1, 1), 128, &[dwq, dwsc, dx_f16, y_tc_o, lr as u64, pr as u64, cols as u64, t as u64]);
            launch("mv_s8k_tc_swiglu", ((pr / 16) as u32, 1, 1), 128, &[dwq, dwsc, dx_f32, ys_tc_r, lr as u64, pr as u64, cols as u64, t as u64]);
            launch("mv_s8k_tc_swiglu_f16", ((pr / 16) as u32, 1, 1), 128, &[dwq, dwsc, dx_f16, ys_tc_o, lr as u64, pr as u64, cols as u64, t as u64]);
            stream.synchronize().unwrap();
            check("mv_s8k_tc_f16", &dtoh(y_tc_r, t * lr), &dtoh(y_tc_o, t * lr), 1e-5);
            check("mv_s8k_tc_swiglu_f16", &dtoh(ys_tc_r, t * (lr / 2)), &dtoh(ys_tc_o, t * (lr / 2)), 1e-5);
            check("mv_s8k_tc_sk4_f16_h", &dtoh(h_r8, t * HCD), &dtoh(h_o8, t * HCD), 1e-4);
            check("inj_rms_fwht_hc_f16_hn", &dtoh(hn_r8, t * HCD), &dtoh(hn_o8, t * HCD), 1e-4);
            let xr_o_f32: Vec<f32> = dtoh_u16(xr_o8, t * HCD).into_iter().map(strata::f16).collect();
            check("inj_rms_fwht_hc_f16_xr", &dtoh(xr_r8, t * HCD), &xr_o_f32, 1e-3);
        }

        // 3. GDN: gdn_qkvz_s6_n1_v2_fwht, gdn_qkvz_s6_tc_f16, gdn_step_reg_k4/_f16, gdn_commit_batch, ix_key_commit_batch
        {
            let rows = 8192 + 4096;
            let ntiles = rows / 8;
            let s6_tile = 8192 + 4096 + 256 + 128;
            let mut w_s6 = vec![0u8; ntiles * s6_tile];
            for tile in 0..ntiles {
                let b = &mut w_s6[tile * s6_tile..(tile + 1) * s6_tile];
                for x in &mut b[..8192 + 4096] {
                    *x = (rng().abs() * 255.0) as u8;
                }
                for x in &mut b[8192 + 4096..8192 + 4096 + 256] {
                    *x = ((rng().abs() * 200.0) as u8).max(1);
                }
                for c in b[8192 + 4096 + 256..].as_chunks_mut::<2>().0 {
                    *c = 0x2c00u16.to_le_bytes();
                }
            }
            let x_in: Vec<f32> = (0..NB * D).map(|_| rng()).collect();
            let (dw, dx_in) = (up.bytes(&w_s6), up.f32s(&x_in));
            let (dx_r, dx_h2) = (up.f4(NB * D), up.f4(NB * D));
            launch("fwht", ((NB * D / 128) as u32, 1, 1), 32, &[dx_in, dx_r]);
            launch("fwht_f16", ((NB * D / 128) as u32, 1, 1), 32, &[dx_in, dx_h2]);
            let (raw_r1, z_r1, raw_o1, z_o1) = (up.f4(8192), up.f4(4096), up.f4(8192), up.f4(4096));
            launch("gdn_qkvz_s6_n1", ((rows / 32) as u32, 1, 1), 128, &[dw, dx_r, raw_r1, z_r1]);
            launch("gdn_qkvz_s6_n1_v2_fwht", ((rows / 16) as u32, 1, 1), 128, &[dw, dx_in, raw_o1, z_o1]);
            let (raw_r8, z_r8, raw_o8, z_o8) = (up.f4(NB * 8192), up.f4(NB * 4096), up.f4(NB * 8192), up.f4(NB * 4096));
            launch("gdn_qkvz_s6_tc", ((rows / 16) as u32, 1, 1), 128, &[dw, dx_r, raw_r8, z_r8, NB as u64]);
            launch("gdn_qkvz_s6_tc_f16", ((rows / 16) as u32, 1, 1), 128, &[dw, dx_h2, raw_o8, z_o8, NB as u64]);
            stream.synchronize().unwrap();
            check("gdn_qkvz_s6_n1_v2_raw", &dtoh(raw_r1, 8192), &dtoh(raw_o1, 8192), 1e-5);
            check("gdn_qkvz_s6_n1_v2_z", &dtoh(z_r1, 4096), &dtoh(z_o1, 4096), 1e-5);
            check("gdn_qkvz_s6_tc_f16_raw", &dtoh(raw_r8, NB * 8192), &dtoh(raw_o8, NB * 8192), 1e-5);
            check("gdn_qkvz_s6_tc_f16_z", &dtoh(z_r8, NB * 4096), &dtoh(z_o8, NB * 4096), 1e-5);

            // gdn_step_reg_k4/_f16 vs gdn_step_reg + gdn_commit_batch (3 layers) vs 3x gdn_commit_reg
            let raw_v: Vec<f32> = (0..NB * 8192).map(|_| rng()).collect();
            let conv_w: Vec<f32> = (0..8192 * 4).map(|_| rng() * 0.3).collect();
            let hist0: Vec<f32> = (0..8192 * 3).map(|_| rng()).collect();
            let ga: Vec<f32> = (0..NB * 32).map(|_| rng()).collect();
            let gb: Vec<f32> = (0..NB * 32).map(|_| rng()).collect();
            let a_neg: Vec<f32> = (0..32).map(|_| -0.1 - rng().abs() * 0.5).collect();
            let dt_bias: Vec<f32> = (0..32).map(|_| rng() * 0.5).collect();
            let s0: Vec<f32> = (0..GDN_STATE).map(|_| rng() * 0.1).collect();
            let z_v: Vec<f32> = (0..NB * 4096).map(|_| rng()).collect();
            let norm: Vec<f32> = (0..128).map(|_| 0.8 + rng() * 0.2).collect();
            let (draw, dconv, dga, dgb, dan, ddtb, dz, dnorm) =
                (up.f32s(&raw_v), up.f32s(&conv_w), up.f32s(&ga), up.f32s(&gb), up.f32s(&a_neg), up.f32s(&dt_bias), up.f32s(&z_v), up.f32s(&norm));
            let (ds_r, dh_r, do_r, ddone) = (up.f32s(&s0), up.f32s(&hist0), up.f4(NB * 4096), up.zeros(16 * 4));
            let (ds_k4, dh_k4, do_k4, do_k4_f16) = (up.f32s(&s0), up.f32s(&hist0), up.f4(NB * 4096), up.f4(NB * 4096));
            launch("gdn_step_reg", (32, 1, 1), 256, &[draw, dconv, dh_r, dga, dgb, dan, ddtb, ds_r, dz, dnorm, do_r, NB as u64, 1, ddone]);
            launch("gdn_step_reg_k4", (32, 1, 1), 512, &[draw, dconv, dh_k4, dga, dgb, dan, ddtb, ds_k4, dz, dnorm, do_k4, NB as u64, 1, ddone]);
            let (ds_tmp, dh_tmp) = (up.f32s(&s0), up.f32s(&hist0));
            launch("gdn_step_reg_k4_f16", (32, 1, 1), 512, &[draw, dconv, dh_tmp, dga, dgb, dan, ddtb, ds_tmp, dz, dnorm, do_k4_f16, NB as u64, 0, ddone]);
            stream.synchronize().unwrap();
            assert!(dtoh_u32(ddone, 16).iter().all(|&x| x == 0), "gdn_step_reg_k4 did not reset done16");
            check("gdn_step_reg_k4_out", &dtoh(do_r, NB * 4096), &dtoh(do_k4, NB * 4096), 1e-5);
            check("gdn_step_reg_k4_state", &dtoh(ds_r, GDN_STATE), &dtoh(ds_k4, GDN_STATE), 1e-5);
            check("gdn_step_reg_k4_hist", &dtoh(dh_r, 8192 * 3), &dtoh(dh_k4, 8192 * 3), 1e-6);
            let k4_f16_v: Vec<f32> = dtoh_u16(do_k4_f16, NB * 4096).into_iter().map(strata::f16).collect();
            check("gdn_step_reg_k4_f16", &dtoh(do_r, NB * 4096), &k4_f16_v, 1e-3);

            // gdn_commit_batch (3 layers) vs 3x gdn_commit_reg
            let dkeep = up.bytes(&5i32.to_le_bytes());
            let mut ref_pairs = Vec::new();
            let mut bat_pairs = Vec::new();
            let mut descs: Vec<[u64; 9]> = Vec::new();
            for _ in 0..3 {
                let (sr, hr, dr) = (up.f32s(&s0), up.f32s(&hist0), up.zeros(16 * 4));
                let (sb, hb, db) = (up.f32s(&s0), up.f32s(&hist0), up.zeros(16 * 4));
                launch("gdn_commit_reg", (32, 4, 1), 128, &[draw, dconv, hr, dga, dgb, dan, ddtb, sr, dkeep, dr]);
                ref_pairs.push((sr, hr));
                bat_pairs.push((sb, hb, db));
                descs.push([draw, dconv, hb, dga, dgb, dan, ddtb, sb, db]);
            }
            let ddescs = up.bytes(as_bytes(&descs));
            launch("gdn_commit_batch", (32, 4, 3), 128, &[ddescs, dkeep]);
            stream.synchronize().unwrap();
            for l in 0..3 {
                assert!(dtoh_u32(bat_pairs[l].2, 16).iter().all(|&x| x == 0));
                check(&format!("gdn_commit_batch_s_{l}"), &dtoh(ref_pairs[l].0, GDN_STATE), &dtoh(bat_pairs[l].0, GDN_STATE), 1e-6);
                check(&format!("gdn_commit_batch_h_{l}"), &dtoh(ref_pairs[l].1, 8192 * 3), &dtoh(bat_pairs[l].1, 8192 * 3), 1e-6);
            }

            // ix_key_commit_batch (3 layers) vs 3x ix_key_commit
            let ix_raw: Vec<f32> = (0..NB * IX_HD).map(|_| rng()).collect();
            let ix_kw: Vec<f32> = (0..IX_HD).map(|_| rng() * 0.2).collect();
            let ix_tail0: Vec<f32> = (0..3 * IX_HD).map(|_| rng()).collect();
            let (dix_raw, dix_kw, dpp) = (up.f32s(&ix_raw), up.f32s(&ix_kw), up.bytes(&7i32.to_le_bytes()));
            let mut ix_refs = Vec::new();
            let mut ix_bats = Vec::new();
            let mut ix_descs: Vec<[u64; 4]> = Vec::new();
            for _ in 0..3 {
                let (tr, pr_b) = (up.f32s(&ix_tail0), up.zeros(16 * IX_HD * 2));
                let (tb, pb_b) = (up.f32s(&ix_tail0), up.zeros(16 * IX_HD * 2));
                launch("ix_key_commit", (1, 1, 1), 128, &[dix_raw, dix_kw, tr, pr_b, dpp, dkeep]);
                ix_refs.push((tr, pr_b));
                ix_bats.push((tb, pb_b));
                ix_descs.push([dix_raw, dix_kw, tb, pb_b]);
            }
            let dix_descs = up.bytes(as_bytes(&ix_descs));
            launch("ix_key_commit_batch", (3, 1, 1), 128, &[dix_descs, dpp, dkeep]);
            stream.synchronize().unwrap();
            for l in 0..3 {
                check(&format!("ix_commit_batch_tail_{l}"), &dtoh(ix_refs[l].0, 3 * IX_HD), &dtoh(ix_bats[l].0, 3 * IX_HD), 1e-6);
                assert_eq!(dtoh_u16(ix_refs[l].1, 16 * IX_HD), dtoh_u16(ix_bats[l].1, 16 * IX_HD));
            }
        }

        // 4. Router fused + MoE moe_gu_t_fused / moe_dn_t (cnt=1,3,8, all 4 codes!) + moe_finish_inject_rms_fwht/_f16
        {
            let t = NB;
            let w_r: Vec<u16> = (0..(256 + 1) * D).map(|_| (rng().to_bits() >> 16) as u16).collect();
            let x_r: Vec<f32> = (0..t * D).map(|_| rng()).collect();
            let (dwr, dxr) = (up.bytes(as_bytes(&w_r)), up.f32s(&x_r));
            // 4a. router_topk_n1_fused vs router_topk_n1 + fwht_quant_q8
            let (ids_r, wts_r, sg_r, xr_r, xq_r, xss_r, ddone, dpart) =
                (up.f4(8), up.f4(8), up.f4(1), up.f4(D), up.f4(D / 4), up.f4((D / 64) * 2), up.zeros(4), up.f4(4 * t * 257));
            let (ids_o, wts_o, sg_o, xr_o, xq_o, xss_o) = (up.f4(8), up.f4(8), up.f4(1), up.f4(D), up.f4(D / 4), up.f4((D / 64) * 2));
            launch("router_topk_n1", (32, 1, 1), 256, &[dwr, dxr, ids_r, wts_r, sg_r, ddone, dpart]);
            launch("fwht_quant_q8", ((D / 128) as u32, 1, 1), 32, &[dxr, xr_r, xq_r, xss_r, D as u64]);
            launch("router_topk_n1_fused", (32, 1, 1), 256, &[dwr, dxr, ids_o, wts_o, sg_o, ddone, dpart, xr_o, xq_o, xss_o]);
            stream.synchronize().unwrap();
            assert_eq!(dtoh_u32(ids_r, 8), dtoh_u32(ids_o, 8));
            assert_eq!(dtoh_u32(xq_r, D / 4), dtoh_u32(xq_o, D / 4));
            check("router_n1_fused_wts", &dtoh(wts_r, 8), &dtoh(wts_o, 8), 1e-6);
            check("router_n1_fused_xr", &dtoh(xr_r, D), &dtoh(xr_o, D), 1e-6);

            // 4b. router_topk_sort_fused vs router_topk_sort + fwht_quant_q8 (T=8)
            let (ids8_r, wts8_r, sg8_r, ord_r, off_r, al_r, ac_r, xr8_r, xq8_r, xss8_r) = (
                up.f4(t * 8),
                up.f4(t * 8),
                up.f4(t),
                up.f4(t * 8),
                up.f4(257),
                up.f4(t * 8),
                up.f4(1),
                up.f4(t * D),
                up.f4(t * (D / 4)),
                up.f4(t * (D / 64) * 2),
            );
            let (ids8_o, wts8_o, sg8_o, ord_o, off_o, al_o, ac_o, xr8_o, xq8_o, xss8_o) = (
                up.f4(t * 8),
                up.f4(t * 8),
                up.f4(t),
                up.f4(t * 8),
                up.f4(257),
                up.f4(t * 8),
                up.f4(1),
                up.f4(t * D),
                up.f4(t * (D / 4)),
                up.f4(t * (D / 64) * 2),
            );
            launch("router_topk_sort", (32, 1, 1), 256, &[dwr, dxr, ids8_r, wts8_r, sg8_r, ord_r, off_r, al_r, ac_r, ddone, dpart, t as u64]);
            launch("fwht_quant_q8", ((D / 128) as u32, t as u32, 1), 32, &[dxr, xr8_r, xq8_r, xss8_r, D as u64]);
            launch(
                "router_topk_sort_fused",
                (32, 1, 1),
                256,
                &[dwr, dxr, ids8_o, wts8_o, sg8_o, ord_o, off_o, al_o, ac_o, ddone, dpart, t as u64, xr8_o, xq8_o, xss8_o],
            );
            stream.synchronize().unwrap();
            assert_eq!(dtoh_u32(ids8_r, t * 8), dtoh_u32(ids8_o, t * 8));
            assert_eq!(dtoh_u32(xq8_r, t * (D / 4)), dtoh_u32(xq8_o, t * (D / 4)));
            assert_eq!(dtoh_u32(ac_r, 1), dtoh_u32(ac_o, 1));
            check("router_sort_fused_wts", &dtoh(wts8_r, t * 8), &dtoh(wts8_o, t * 8), 1e-6);
            let xr8_o_f32: Vec<f32> = dtoh_u16(xr8_o, t * D).into_iter().map(strata::f16).collect();
            check("router_sort_fused_xrf16", &dtoh(xr8_r, t * D), &xr8_o_f32, 1e-3);

            // 4c. moe_gu_t_fused vs moe_gu_t + fwht_quant_q8 across all 4 codes (1, 7, 3, 4) & cnt = 1, 3, 5, 8!
            let codes = [1u8, 7u8, 3u8, 4u8];
            let s15_lut = up.bytes(as_bytes(&strata::build_s15_lut()));
            let fake_e8p: Vec<[u8; 8]> = (0..256).map(|i| std::array::from_fn(|j| (((i + j) % 7) as i8 - 3) as u8)).collect();
            let e8p_lut = up.bytes(as_bytes(&strata::build_e8p_lut(&fake_e8p)));
            let mut metas = vec![[0u64; 4]; 256];
            for (e, &code) in codes.iter().enumerate() {
                let sxd_v: Vec<u16> = (0..512).map(|_| 0x3c00u16).collect();
                let mk_mat = |rows: usize, cols: usize, rng: &mut dyn FnMut() -> f32| -> Vec<u8> {
                    let mut buf = vec![0u8; strata::exp_mat_bytes(code, rows, cols)];
                    for b in &mut buf {
                        *b = ((rng().abs() * 250.0) as u8).max(1);
                    }
                    let nsb = cols / 256;
                    let d_off = buf.len() - nsb * rows * 2;
                    for c in buf[d_off..].as_chunks_mut::<2>().0 {
                        *c = 0x2c00u16.to_le_bytes();
                    }
                    buf
                };
                let gu_p = up.bytes(&mk_mat(1024, D, &mut rng));
                let dn_p = up.bytes(&mk_mat(D, 512, &mut rng));
                let sxd_p = up.bytes(as_bytes(&sxd_v));
                metas[e] = [gu_p, dn_p, sxd_p, (code as u64) | ((code as u64) << 32)];
            }
            let dmeta = up.bytes(as_bytes(&metas));
            // Assignments: expert 0 -> cnt=1, expert 1 -> cnt=3, expert 2 -> cnt=5, expert 3 -> cnt=8 (total 17 assignments across 8 tokens)
            let mut off_v = vec![0i32; 257];
            let cnts = [1i32, 3, 5, 8];
            let mut ord_v = Vec::new();
            let mut cur = 0i32;
            for (e, &c) in cnts.iter().enumerate() {
                off_v[e] = cur;
                for k in 0..c {
                    ord_v.push((k % NB as i32) * 8 + e as i32);
                }
                cur += c;
            }
            for x in &mut off_v[4..] {
                *x = cur;
            }
            let act_list = [0i32, 1, 2, 3];
            let (dord, doff, dal, dac) = (up.bytes(as_bytes(&ord_v)), up.bytes(as_bytes(&off_v)), up.bytes(as_bytes(&act_list)), up.bytes(&4i32.to_le_bytes()));
            let (act_r, aq_r, ass_r, aq_o, ass_o) = (up.f4(t * 8 * 512), up.f4(t * 8 * 128), up.f4(t * 8 * 16), up.f4(t * 8 * 128), up.f4(t * 8 * 16));
            launch("moe_gu_t", (16, 4, 1), 128, &[dmeta, 0, dord, doff, dal, dac, xq8_r, xss8_r, act_r, s15_lut, e8p_lut]);
            launch("fwht_quant_q8", (4, (t * 8) as u32, 1), 32, &[act_r, 0, aq_r, ass_r, 512]);
            launch("moe_gu_t_fused", (4, 4, 1), 256, &[dmeta, 0, dord, doff, dal, dac, xq8_r, xss8_r, aq_o, ass_o, s15_lut, e8p_lut]);
            let (yd_r, yd_o, yd_n1) = (up.f4(t * 8 * D), up.f4(t * 8 * D), up.f4(t * 8 * D));
            launch("moe_dn_t", ((D / 128) as u32, 4, 1), 128, &[dmeta, 0, dord, doff, dal, dac, aq_r, ass_r, yd_r, s15_lut, e8p_lut]);
            launch("moe_dn_t", ((D / 128) as u32, 4, 1), 128, &[dmeta, 0, dord, doff, dal, dac, aq_o, ass_o, yd_o, s15_lut, e8p_lut]);
            // Direct moe_dn_t (mma_s8) vs moe_dn_n1 (dp4a) verification on identical (aq_r, ass_r) across all 4 codes & cnt=1,3,5,8
            let mut ids_n1 = vec![0i32; t * 8];
            for (e, &c) in cnts.iter().enumerate() {
                for k in 0..c {
                    ids_n1[(k % NB as i32) as usize * 8 + e] = e as i32;
                }
            }
            let dids_n1 = up.bytes(as_bytes(&ids_n1));
            for tok in 0..t {
                launch(
                    "moe_dn_n1",
                    ((D / 64) as u32, 8, 1),
                    128,
                    &[
                        dmeta,
                        0,
                        dids_n1 + (tok * 8 * 4) as u64,
                        aq_r + (tok * 8 * 128 * 4) as u64,
                        ass_r + (tok * 8 * 16 * 4) as u64,
                        yd_n1 + (tok * 8 * D * 4) as u64,
                        s15_lut,
                        e8p_lut,
                    ],
                );
            }
            stream.synchronize().unwrap();
            for &asg in &ord_v {
                let a = asg as usize;
                // 1) Prove moe_dn_t (mma_s8) matches moe_dn_n1 (dp4a) to FP32 addition order (<5e-5)
                check(&format!("moe_dn_t_vs_n1_{a}"), &dtoh(yd_n1 + (a * D * 4) as u64, D), &dtoh(yd_r + (a * D * 4) as u64, D), 5e-5);
                // 2) Prove moe_gu_t_fused Q8 scales match to <1e-5 and every int8 element differs by at most 1 (Split-K FP32 rounding boundary)
                let ass_rv = dtoh(ass_r + (a * 16 * 4) as u64, 16);
                let ass_ov = dtoh(ass_o + (a * 16 * 4) as u64, 16);
                let sc_r: Vec<f32> = ass_rv.iter().step_by(2).copied().collect();
                let sc_o: Vec<f32> = ass_ov.iter().step_by(2).copied().collect();
                check(&format!("moe_gu_t_fused_sc_{a}"), &sc_r, &sc_o, 1e-5);
                let aq_rv = dtoh_u32(aq_r + (a * 128 * 4) as u64, 128);
                let aq_ov = dtoh_u32(aq_o + (a * 128 * 4) as u64, 128);
                let (mut max_qdiff, mut n_diff) = (0i32, 0usize);
                for (&wr, &wo) in aq_rv.iter().zip(aq_ov.iter()) {
                    for sh in [0, 8, 16, 24] {
                        let dr = ((wr >> sh) as i8) as i32;
                        let do_ = ((wo >> sh) as i8) as i32;
                        let d = (dr - do_).abs();
                        if d > 0 {
                            n_diff += 1;
                            max_qdiff = max_qdiff.max(d);
                        }
                    }
                }
                assert!(max_qdiff <= 1 && n_diff <= 4, "moe_gu_t_fused_q8_{a}: max_qdiff={max_qdiff}, n_diff={n_diff}");
                check(&format!("moe_gu_t_fused_yd_{a}"), &dtoh(yd_r + (a * D * 4) as u64, D), &dtoh(yd_o + (a * D * 4) as u64, D), 5e-4);
            }

            // 4d. moe_finish_inject_rms_fwht (n=1) & moe_finish_inject_rms_fwht_f16 (n=8)
            let yd_v: Vec<f32> = (0..t * 8 * D).map(|_| rng()).collect();
            let wts_v: Vec<f32> = (0..t * 8).map(|_| rng().abs()).collect();
            let sh_v: Vec<f32> = (0..t * D).map(|_| rng()).collect();
            let sg_v: Vec<f32> = (0..t).map(|_| rng()).collect();
            let inj_v: Vec<f32> = (0..t * HC).map(|_| rng()).collect();
            let h0_v: Vec<f32> = (0..t * HCD).map(|_| rng()).collect();
            let nw_v: Vec<f32> = (0..HCD).map(|_| rng() * 0.2).collect();
            let (dyd, dwts, dsh, dsg, dinj, dnw) = (up.f32s(&yd_v), up.f32s(&wts_v), up.f32s(&sh_v), up.f32s(&sg_v), up.f32s(&inj_v), up.f32s(&nw_v));
            let (h_r1, hn_r1, xr_r1, h_o1, hn_o1, xr_o1) = (up.f32s(&h0_v[..HCD]), up.f4(HCD), up.f4(HCD), up.f32s(&h0_v[..HCD]), up.f4(HCD), up.f4(HCD));
            launch("moe_finish_inject", ((D / 256) as u32, 1, 1), 256, &[dyd, dwts, dsh, dsg, dinj, h_r1, 1]);
            launch("rms_fwht_hc", (HC as u32, 1, 1), 256, &[h_r1, dnw, hn_r1, xr_r1]);
            launch("moe_finish_inject_rms_fwht", (HC as u32, 1, 1), 256, &[dyd, dwts, dsh, dsg, dinj, h_o1, dnw, hn_o1, xr_o1]);
            let (h_r8, hn_r8, xr_r8, h_o8, hn_o8, xr_o8) = (up.f32s(&h0_v), up.f4(t * HCD), up.f4(t * HCD), up.f32s(&h0_v), up.f4(t * HCD), up.f4(t * HCD));
            launch("moe_finish_inject", (((t * D) / 256) as u32, 1, 1), 256, &[dyd, dwts, dsh, dsg, dinj, h_r8, t as u64]);
            launch("rms_fwht_hc", ((HC * t) as u32, 1, 1), 256, &[h_r8, dnw, hn_r8, xr_r8]);
            launch("moe_finish_inject_rms_fwht_f16", ((HC * t) as u32, 1, 1), 256, &[dyd, dwts, dsh, dsg, dinj, h_o8, dnw, hn_o8, xr_o8]);
            stream.synchronize().unwrap();
            check("moe_fin_rms_n1_h", &dtoh(h_r1, HCD), &dtoh(h_o1, HCD), 1e-5);
            check("moe_fin_rms_n1_xr", &dtoh(xr_r1, HCD), &dtoh(xr_o1, HCD), 1e-5);
            check("moe_fin_rms_n8_h", &dtoh(h_r8, t * HCD), &dtoh(h_o8, t * HCD), 1e-5);
            check("moe_fin_rms_n8_hn", &dtoh(hn_r8, t * HCD), &dtoh(hn_o8, t * HCD), 1e-5);
            let xr_o8_f32: Vec<f32> = dtoh_u16(xr_o8, t * HCD).into_iter().map(strata::f16).collect();
            check("moe_fin_rms_n8_xr", &dtoh(xr_r8, t * HCD), &xr_o8_f32, 1e-3);
        }

        // 5. DFly2 FP8 (overflow-proof large |x|, mv_fp8_n1_in_swiglu, mv_fp8_n1_add2, mv_fp8_tc16*) + embed_one_rms + Multi-Stream Graph
        {
            let (rows, cols, t) = (512usize, 2048usize, NB);
            let w_bf16: Vec<u16> = (0..rows * cols).map(|_| ((rng() * 0.5).to_bits() >> 16) as u16).collect();
            let dw_bf = up.bytes(as_bytes(&w_bf16));
            let (dw_fp8, dsc_fp8) = (up.alloc(rows * cols), up.f4(rows));
            launch("quant_rows_bf16", (rows as u32, 1, 1), 256, &[dw_bf, cols as u64, dw_fp8, dsc_fp8]);
            // Large |x| up to 200.0 to stress FP16x2 x_scale overflow guard!
            let x_fp8: Vec<f32> = (0..t * cols).map(|_| rng() * 200.0).collect();
            let g_v: Vec<f32> = (0..cols).map(|_| rng() * 4.0).collect();
            let u_v: Vec<f32> = (0..cols).map(|_| rng() * 4.0).collect();
            let b1_v: Vec<f32> = (0..rows).map(|_| rng() * 10.0).collect();
            let b2_v: Vec<f32> = (0..rows).map(|_| rng() * 10.0).collect();
            let (dx_fp8, dg, du, db1, db2) = (up.f32s(&x_fp8), up.f32s(&g_v), up.f32s(&u_v), up.f32s(&b1_v), up.f32s(&b2_v));
            let (y_tc_r, y_tc16, y_n1, y_add_r, y_add16, ys_r, ys_16) = (
                up.f4(t * rows),
                up.f4(t * rows),
                up.f4(rows),
                up.f32s(&vec![1.5f32; t * rows]),
                up.f32s(&vec![1.5f32; t * rows]),
                up.f4(t * (rows / 2)),
                up.f4(t * (rows / 2)),
            );
            launch("mv_fp8_tc", (rows.div_ceil(32) as u32, 1, 1), 256, &[dw_fp8, dsc_fp8, dx_fp8, y_tc_r, rows as u64, cols as u64, t as u64]);
            launch("mv_fp8_tc16", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dx_fp8, y_tc16, rows as u64, cols as u64, t as u64]);
            launch("mv_fp8_n1", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dx_fp8, 0, y_n1, rows as u64, cols as u64]);
            launch("mv_fp8_tc_add", (rows.div_ceil(32) as u32, 1, 1), 256, &[dw_fp8, dsc_fp8, dx_fp8, y_add_r, rows as u64, cols as u64, t as u64]);
            launch("mv_fp8_tc16_add", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dx_fp8, y_add16, rows as u64, cols as u64, t as u64]);
            launch("mv_fp8_tc_swiglu", (rows.div_ceil(32) as u32, 1, 1), 256, &[dw_fp8, dsc_fp8, dx_fp8, ys_r, rows as u64, cols as u64, t as u64]);
            launch("mv_fp8_tc16_swiglu", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dx_fp8, ys_16, rows as u64, cols as u64, t as u64]);
            // mv_fp8_n1_in_swiglu vs swiglu + mv_fp8_n1; mv_fp8_n1_add2 vs mv_fp8_n1 + add3
            let (cg, y_isw_r, y_isw_o, ca, y_a2_r, y_a2_o) = (up.f4(cols), up.f4(rows), up.f4(rows), up.f4(rows), up.f4(rows), up.f4(rows));
            launch("swiglu", ((cols / 256) as u32, 1, 1), 256, &[dg, du, cg, cols as u64]);
            launch("mv_fp8_n1", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, cg, 0, y_isw_r, rows as u64, cols as u64]);
            launch("mv_fp8_n1_in_swiglu", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dg, du, 0, y_isw_o, rows as u64, cols as u64]);
            launch("mv_fp8_n1", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dx_fp8, 0, ca, rows as u64, cols as u64]);
            launch("add3", (rows.div_ceil(256) as u32, 1, 1), 256, &[y_a2_r, db1, db2, ca, rows as u64]);
            launch("mv_fp8_n1_add2", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dx_fp8, db1, db2, y_a2_o, rows as u64, cols as u64]);
            stream.synchronize().unwrap();
            let y_tc_h = dtoh(y_tc_r, t * rows);
            check("mv_fp8_tc16", &y_tc_h, &dtoh(y_tc16, t * rows), 1e-4);
            check("mv_fp8_n1_large_x", &y_tc_h[..rows], &dtoh(y_n1, rows), 2e-3);
            check("mv_fp8_tc16_add", &dtoh(y_add_r, t * rows), &dtoh(y_add16, t * rows), 1e-4);
            check("mv_fp8_tc16_swiglu", &dtoh(ys_r, t * (rows / 2)), &dtoh(ys_16, t * (rows / 2)), 1e-4);
            check("mv_fp8_n1_in_swiglu", &dtoh(y_isw_r, rows), &dtoh(y_isw_o, rows), 1e-5);
            check("mv_fp8_n1_add2", &dtoh(y_a2_r, rows), &dtoh(y_a2_o, rows), 1e-5);

            // embed_one_rms vs embed_one + rms_group
            let mut w_emb = vec![0u8; 4 * (D / 256) * 262];
            for sb in w_emb.as_chunks_mut::<262>().0 {
                sb[0..2].copy_from_slice(&0x3000u16.to_le_bytes());
                for u in &mut sb[2..6] {
                    *u = ((rng().abs() * 200.0) as u8).max(1);
                }
                for q in &mut sb[6..] {
                    *q = ((rng() * 120.0) as i8) as u8;
                }
            }
            let nw: Vec<f32> = (0..D).map(|_| rng() * 0.2).collect();
            let (demb, dtok, dnw, dep, out_r, out_o) = (up.bytes(&w_emb), up.bytes(&2i32.to_le_bytes()), up.f32s(&nw), up.f4(D), up.f4(D), up.f4(D));
            launch("embed_one", ((D / 128) as u32, 1, 1), 32, &[demb, dtok, dep]);
            launch("rms_group", (1, 1, 1), 256, &[dep, dnw, out_r, D as u64, 1]);
            launch("embed_one_rms", (1, 1, 1), 256, &[demb, dtok, dnw, out_o]);
            stream.synchronize().unwrap();
            check("embed_one_rms", &dtoh(out_r, D), &dtoh(out_o, D), 1e-6);

            // Multi-stream CUDA Graph fork-join capture & replay verification
            let stream2 = ctx.new_stream().unwrap();
            let (mut ev_f, mut ev_j) = (std::ptr::null_mut(), std::ptr::null_mut());
            unsafe {
                sys::cuEventCreate(&mut ev_f, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32).result().unwrap();
                sys::cuEventCreate(&mut ev_j, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32).result().unwrap();
            }
            let (g_out1, g_out2, g_sum) = (up.f4(rows), up.f4(rows), up.f4(rows));
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
            unsafe {
                sys::cuEventRecord(ev_f, stream.cu_stream()).result().unwrap();
                sys::cuStreamWaitEvent(stream2.cu_stream(), ev_f, 0).result().unwrap();
            }
            launch_on(&stream, "mv_fp8_n1", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dx_fp8, 0, g_out1, rows as u64, cols as u64]);
            launch_on(&stream2, "mv_fp8_n1_in_swiglu", (rows.div_ceil(16) as u32, 1, 1), 128, &[dw_fp8, dsc_fp8, dg, du, 0, g_out2, rows as u64, cols as u64]);
            unsafe {
                sys::cuEventRecord(ev_j, stream2.cu_stream()).result().unwrap();
                sys::cuStreamWaitEvent(stream.cu_stream(), ev_j, 0).result().unwrap();
            }
            launch_on(&stream, "add2", (rows.div_ceil(256) as u32, 1, 1), 256, &[g_sum, g_out1, g_out2, rows as u64]);
            let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().unwrap();
            graph.launch().unwrap();
            stream.synchronize().unwrap();
            let expected_sum: Vec<f32> = dtoh(y_n1, rows).iter().zip(dtoh(y_isw_o, rows)).map(|(&a, b)| a + b).collect();
            check("multistream_graph_forkjoin", &expected_sum, &dtoh(g_sum, rows), 1e-6);
            unsafe {
                let _ = sys::cuEventDestroy_v2(ev_f);
                let _ = sys::cuEventDestroy_v2(ev_j);
            }
        }

        // 6. attn_bf16_fwht_f16 & attn_q8_fwht_f16 vs attn_bf16_fwht & attn_q8_fwht (n=8)
        {
            let (t, pos0) = (NB, 40usize);
            let total_kv = pos0 + t;
            let qs: Vec<f32> = (0..t * 16 * 256).map(|_| rng()).collect();
            let qkv: Vec<f32> = (0..t * QKV_IX_STRIDE).map(|_| rng()).collect();
            let kc_bf: Vec<u16> = (0..total_kv * 2 * 256).map(|_| (rng().to_bits() >> 16) as u16).collect();
            let vc_bf: Vec<u16> = (0..total_kv * 2 * 256).map(|_| (rng().to_bits() >> 16) as u16).collect();
            let kc_q8: Vec<u8> = (0..total_kv * 2 * 256).map(|_| ((rng() * 110.0) as i8) as u8).collect();
            let vc_q8: Vec<u8> = (0..total_kv * 2 * 256).map(|_| ((rng() * 110.0) as i8) as u8).collect();
            let ks_q8: Vec<u16> = (0..total_kv * 2 * 4).map(|_| 0x2c00u16).collect();
            let vs_q8: Vec<u16> = (0..total_kv * 2 * 4).map(|_| 0x2c00u16).collect();
            let (dqs, dqkv, dk_bf, dv_bf, dk_q8, dv_q8, dks, dvs, dpp) = (
                up.f32s(&qs),
                up.f32s(&qkv),
                up.bytes(as_bytes(&kc_bf)),
                up.bytes(as_bytes(&vc_bf)),
                up.bytes(&kc_q8),
                up.bytes(&vc_q8),
                up.bytes(as_bytes(&ks_q8)),
                up.bytes(as_bytes(&vs_q8)),
                up.bytes(&(pos0 as i32).to_le_bytes()),
            );
            let (o_bf_r, o_bf_h, o_q8_r, o_q8_h) = (up.f4(t * 16 * 256), up.f4(t * 16 * 256), up.f4(t * 16 * 256), up.f4(t * 16 * 256));
            launch("attn_bf16_fwht", (16, t as u32, 1), 256, &[dqs, dk_bf, dv_bf, 0, 0, dqkv, QKV_IX_STRIDE as u64, 0, o_bf_r, dpp]);
            launch("attn_bf16_fwht_f16", (16, t as u32, 1), 256, &[dqs, dk_bf, dv_bf, 0, 0, dqkv, QKV_IX_STRIDE as u64, 0, o_bf_h, dpp]);
            launch("attn_q8_fwht", (16, t as u32, 1), 256, &[dqs, dk_q8, dv_q8, dks, dvs, dqkv, QKV_IX_STRIDE as u64, 0, o_q8_r, dpp]);
            launch("attn_q8_fwht_f16", (16, t as u32, 1), 256, &[dqs, dk_q8, dv_q8, dks, dvs, dqkv, QKV_IX_STRIDE as u64, 0, o_q8_h, dpp]);
            stream.synchronize().unwrap();
            let bf_h_f32: Vec<f32> = dtoh_u16(o_bf_h, t * 16 * 256).into_iter().map(strata::f16).collect();
            let q8_h_f32: Vec<f32> = dtoh_u16(o_q8_h, t * 16 * 256).into_iter().map(strata::f16).collect();
            check("attn_bf16_fwht_f16", &dtoh(o_bf_r, t * 16 * 256), &bf_h_f32, 1e-3);
            check("attn_q8_fwht_f16", &dtoh(o_q8_r, t * 16 * 256), &q8_h_f32, 1e-3);
        }
    }
}
