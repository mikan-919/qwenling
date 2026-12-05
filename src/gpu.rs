//! GPU (CUDA) 版の順伝播。計算の順序は model.rs の CPU 版と同じで、n 行 (n <= NB) のトークンをまとめて処理する。
//! 本体の行列と expert は .strata の S_K のまま VRAM に置く (Compact で約 10.8 GB)。埋め込みと PLE の表は主記憶に置き、行だけ送る。
//!
//! 1回の処理は run (n 行の順伝播) と commit (先頭 keep 行を採る) に分かれる。投機的デコードの検証で、外れた行の状態を捨てるため。

use crate::model::{self, D, HC, HCD, MAX_CTX, Mixer, VOCAB, Weights};
use crate::strata::Mat;
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaStream, result, sys};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

type P = u64; // デバイスのポインタ

/// 1回にまとめて処理する行の上限 (gpu.cu の NB)
pub const NB: usize = 8;
const GDN_STATE: usize = 32 * 128 * 128; // 1層の GDN の状態 (f32 の数)

const KERNELS: &[&str] = &[
    "sk_mv", "bf16_mv", "fwht", "rms_group", "silu_div", "hc_mix", "hc_inject", "gdn_conv", "gdn_conv_commit", "gdn_step", "gdn_commit", "qk_prep",
    "attn", "topk8", "moe_gu", "moe_dn", "add_gated", "swiglu", "ple_gate", "ple_conv", "ple_commit", "argmax", "embed_rows", "select_row", "dr_init", "add", "add3", "dr_qk", "dr_cattn",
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
    ($g:expr, $name:expr, $grid:expr, $block:expr; $($a:expr),* $(,)?) => {
        $g.launch($name, $grid, $block as u32, &[$(Arg::bits($a)),*])
    };
}

#[path = "dfly.rs"]
mod dfly;

/// VRAM の行列。S_K (code 1..8) か BF16 (code 0)
#[derive(Clone, Copy)]
struct M {
    p: P,
    code: i32,
    rows: usize,
    cols: usize,
}

struct GHyper {
    norm: P,
    down: M,
    up: M,
    inject: Option<M>,
}

enum GMixer {
    /// raw は畳み込み前の qkv [NB][8192] (commit まで残す)、snap は行ごとの状態 [NB][GDN_STATE]
    Gdn { qkv: M, z: M, a: M, b: M, out: M, a_neg: P, dt_bias: P, conv: P, norm: P, hist: P, s: P, raw: P, snap: P },
    Attn { q: M, k: M, v: M, o: M, q_norm: P, k_norm: P, kc: P, vc: P },
}

struct GPle {
    key: M,
    value: M,
    conv: P,
    norm_key: P,
    norm_query: P,
    norm_conv: P,
    hist: P,
    gvn: P, // [NB][HCD] (commit まで残す)
}

struct GLayer {
    attn_hc: GHyper,
    mlp_hc: GHyper,
    mixer: GMixer,
    router: M,
    shared_gate: M,
    sh_gate: M,
    sh_up: M,
    sh_down: M,
    ple: Option<GPle>,
}

/// 作業用のバッファ (f32)。どれも NB 行分
struct Bufs {
    h: P,      // [HCD] 残差の4本
    hn: P,     // [HCD]
    xr: P,     // [HCD] 回転した入力
    t1: P,     // [HCD]
    t2: P,     // [HCD]
    t3: P,     // [HCD]
    xin: P,    // [D] (最後は lm_head の入力 = hyper_connection_mixer の出力)
    out: P,    // [D]
    inj: P,    // [HC]
    big: P,    // [8192] (畳み込みの出力、q+gate など)
    ga: P,     // [32] GDN の a
    gb: P,     // [32] GDN の b
    act: P,    // [TOPK * FF]
    ids: P,    // [TOPK] i32
    wts: P,    // [TOPK]
    emb: P,    // [D] PLE の n-gram 埋め込み
    logits: P, // [VOCAB]
    am: P,     // i32 行ごとの argmax
    pos: P,    // i32 1行目の位置
    keep: P,   // i32 採る行の数
}

pub struct Gpu {
    w: &'static Weights,
    stream: Arc<CudaStream>,
    f: HashMap<&'static str, CudaFunction>,
    e8p: P,
    experts: P,
    eoff: P,
    edn: P,
    ecode: P,
    layers: Vec<GLayer>,
    out_hc: GHyper,
    lm_head: M,
    b: Bufs,
    pub pos: usize,
    ple_ctx: [u32; 2],
    /// run したが commit していない行
    pending: Vec<u32>,
    graphs: HashMap<usize, CudaGraph>,
    commit_graph: Option<CudaGraph>,
    dfly: Option<Box<dfly::Dfly>>,
    pub vram: usize,
    /// 投機的デコードの検証の回数
    pub rounds: usize,
    /// QWENLING_PROF=1 のとき、カーネルごとの時間の合計 (秒)
    pub prof: Option<std::cell::RefCell<HashMap<String, f64>>>,
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: f32/u64/u32 の配列をバイト列として読むだけ
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

struct Up {
    stream: Arc<CudaStream>,
    total: usize,
}

impl Up {
    fn alloc(&mut self, n: usize) -> P {
        // SAFETY: 確保するだけ。解放はしない (プロセスの終わりまで使う)
        let p = unsafe { result::malloc_sync(n.max(4)) }.unwrap_or_else(|e| panic!("VRAM を {n} バイト確保できない: {e}"));
        self.total += n;
        p
    }
    fn zeros(&mut self, n: usize) -> P {
        let p = self.alloc(n);
        // SAFETY: p は n.max(4) バイト確保してある
        unsafe { result::memset_d8_async(p, 0, n.max(4), self.stream.cu_stream()) }.unwrap();
        p
    }
    fn f4(&mut self, n: usize) -> P {
        self.zeros(n * 4)
    }
    fn bytes(&mut self, src: &[u8]) -> P {
        let p = self.alloc(src.len());
        for (i, c) in src.chunks(256 << 20).enumerate() {
            // SAFETY: p は src.len() バイトある。転送の終わりを待つ
            unsafe { result::memcpy_htod_sync(p + (i * (256 << 20)) as u64, c) }.unwrap();
        }
        p
    }
    fn f32s(&mut self, v: &[f32]) -> P {
        self.bytes(as_bytes(v))
    }
    fn mat(&mut self, m: &Mat) -> M {
        match *m {
            Mat::Sk { code, rows, cols, data } => M { p: self.bytes(data), code: code as i32, rows, cols },
            Mat::Bf16 { rows, cols, data } => M { p: self.bytes(data), code: 0, rows, cols },
        }
    }
    fn hyper(&mut self, h: &model::Hyper) -> GHyper {
        GHyper { norm: self.f32s(&h.norm), down: self.mat(&h.down), up: self.mat(&h.up), inject: h.inject.as_ref().map(|m| self.mat(m)) }
    }
}

impl Gpu {
    pub fn new(mut w: Weights) -> Self {
        // 埋め込みは毎トークン主記憶から読む。.strata のページキャッシュは追い出されるので、ヒープに写しておく
        let (Mat::Sk { data, .. } | Mat::Bf16 { data, .. }) = &mut w.embed;
        {
            *data = Box::leak(data.to_vec().into_boxed_slice());
        }
        let w: &'static Weights = Box::leak(Box::new(w));
        let ctx = CudaContext::new(0).expect("GPU を開けない");
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu"), CompileOptions { arch: Some("sm_120"), ..Default::default() })
            .unwrap_or_else(|e| panic!("CUDA カーネルのコンパイルに失敗: {e}"));
        let module = ctx.load_module(ptx).unwrap();
        let f = KERNELS.iter().map(|&n| (n, module.load_function(n).unwrap())).collect();
        let mut up = Up { stream: stream.clone(), total: 0 };
        let p = &w.pack;
        let e8p = up.bytes(&p.e8p.concat());
        let experts = up.bytes(p.sec4);
        let base = p.sec4.as_ptr() as usize;
        let eoff: Vec<u64> = p.experts.iter().map(|e| (e.body.as_ptr() as usize - base) as u64).collect();
        let edn: Vec<u32> = p.experts.iter().map(|e| e.dn_off as u32).collect();
        let ecode: Vec<u8> = p.experts.iter().flat_map(|e| [e.gu, e.dn]).collect();
        let (eoff, edn, ecode) = (up.bytes(as_bytes(&eoff)), up.bytes(as_bytes(&edn)), up.bytes(&ecode));
        let layers = w
            .layers
            .iter()
            .map(|l| {
                let mixer = match &l.mixer {
                    Mixer::Gdn { qkv, z, a, b, out, a_neg, dt_bias, conv, norm } => GMixer::Gdn {
                        qkv: up.mat(qkv),
                        z: up.mat(z),
                        a: up.mat(a),
                        b: up.mat(b),
                        out: up.mat(out),
                        a_neg: up.f32s(a_neg),
                        dt_bias: up.f32s(dt_bias),
                        conv: up.f32s(conv),
                        norm: up.f32s(norm),
                        hist: up.f4(8192 * 3),
                        s: up.f4(GDN_STATE),
                        raw: up.f4(NB * 8192),
                        snap: up.f4(NB * GDN_STATE),
                    },
                    Mixer::Attn { q, k, v, o, q_norm, k_norm } => GMixer::Attn {
                        q: up.mat(q),
                        k: up.mat(k),
                        v: up.mat(v),
                        o: up.mat(o),
                        q_norm: up.f32s(q_norm),
                        k_norm: up.f32s(k_norm),
                        kc: up.f4(MAX_CTX * 512),
                        vc: up.f4(MAX_CTX * 512),
                    },
                };
                let ple = l.ple.as_ref().map(|q| GPle {
                    key: up.mat(&q.key),
                    value: up.mat(&q.value),
                    conv: up.f32s(&q.conv),
                    norm_key: up.f32s(&q.norm_key),
                    norm_query: up.f32s(&q.norm_query),
                    norm_conv: up.f32s(&q.norm_conv),
                    hist: up.f4(9 * HCD),
                    gvn: up.f4(NB * HCD),
                });
                // shared_expert_gate は元が BF16 なので、上位 16 ビットに戻しても値は変わらない
                let sg: Vec<u16> = l.shared_gate.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
                GLayer {
                    attn_hc: up.hyper(&l.attn_hc),
                    mlp_hc: up.hyper(&l.mlp_hc),
                    mixer,
                    router: up.mat(&l.router),
                    shared_gate: M { p: up.bytes(as_bytes(&sg)), code: 0, rows: 1, cols: D },
                    sh_gate: up.mat(&l.sh_gate),
                    sh_up: up.mat(&l.sh_up),
                    sh_down: up.mat(&l.sh_down),
                    ple,
                }
            })
            .collect();
        let out_hc = up.hyper(&w.out_hc);
        let lm_head = up.mat(&w.lm_head);
        let b = Bufs {
            h: up.f4(NB * HCD),
            hn: up.f4(NB * HCD),
            xr: up.f4(NB * HCD),
            t1: up.f4(NB * HCD),
            t2: up.f4(NB * HCD),
            t3: up.f4(NB * HCD),
            xin: up.f4(NB * D),
            out: up.f4(NB * D),
            inj: up.f4(NB * HC),
            big: up.f4(NB * 8192),
            ga: up.f4(NB * 32),
            gb: up.f4(NB * 32),
            act: up.f4(NB * 8 * 512),
            ids: up.f4(NB * 8),
            wts: up.f4(NB * 8),
            emb: up.f4(NB * D),
            logits: up.f4(NB * VOCAB),
            am: up.f4(NB),
            pos: up.f4(1),
            keep: up.f4(1),
        };
        let vram = up.total;
        // .strata は VRAM に載せ終えたので、ページキャッシュを PLE の表に譲る
        w.ple_table.prefetch();
        let prof = std::env::var_os("QWENLING_PROF").map(|_| Default::default());
        Self {
            w,
            stream,
            f,
            e8p,
            experts,
            eoff,
            edn,
            ecode,
            layers,
            out_hc,
            lm_head,
            b,
            pos: 0,
            ple_ctx: [model::EOS; 2],
            pending: vec![],
            graphs: HashMap::new(),
            commit_graph: None,
            dfly: None,
            rounds: 0,
            vram,
            prof,
        }
    }

    fn launch(&self, name: &str, grid: impl Into<Grid>, block: u32, args: &[u64]) {
        let g: Grid = grid.into();
        let mut vals = args.to_vec();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        let cfg = sys::CUlaunchConfig {
            gridDimX: g.0,
            gridDimY: g.1,
            gridDimZ: g.2,
            blockDimX: block,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            hStream: self.stream.cu_stream(),
            attrs: std::ptr::null_mut(),
            numAttrs: 0,
        };
        let t = self.prof.as_ref().map(|_| {
            self.stream.synchronize().unwrap();
            std::time::Instant::now()
        });
        // SAFETY: 引数の数と型は gpu.cu の宣言に合わせてある。ポインタはどれも 64bit
        unsafe { sys::cuLaunchKernelEx(&cfg, self.f[name].cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        if let (Some(p), Some(t)) = (&self.prof, t) {
            self.stream.synchronize().unwrap();
            *p.borrow_mut().entry(name.to_owned()).or_default() += t.elapsed().as_secs_f64();
        }
    }

    fn htod<T>(&self, dst: P, src: &[T]) {
        // SAFETY: dst は src 以上の長さで確保してある。転送が終わるまで待つ
        unsafe { result::memcpy_htod_async(dst, src, self.stream.cu_stream()) }.unwrap();
        self.stream.synchronize().unwrap();
    }

    fn dtoh<T: Default + Clone>(&self, src: P, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        // SAFETY: src は n 要素以上ある。転送が終わるまで待つ
        unsafe { result::memcpy_dtoh_async(&mut v, src, self.stream.cu_stream()) }.unwrap();
        self.stream.synchronize().unwrap();
        v
    }

    /// 記録済みの CUDA Graph を再生する。なければ f を記録する。QWENLING_PROF のときは記録せずにそのまま流す
    fn replay(&self, g: &mut Option<CudaGraph>, f: impl FnOnce(&Self)) {
        if self.prof.is_some() {
            return f(self);
        }
        if g.is_none() {
            self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
            f(self);
            *g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap();
        }
        g.as_ref().unwrap().launch().unwrap();
    }

    /// y = W x (n 行)。rot なら x を fwht128 してから掛ける (x は書き換えない)
    fn mv(&self, m: &M, x: P, y: P, rot: bool, n: usize) {
        let x = if rot {
            k!(self, "fwht", n * m.cols / 128, 128; x, self.b.xr);
            self.b.xr
        } else {
            x
        };
        let grid = m.rows.div_ceil(8);
        if m.code == 0 {
            k!(self, "bf16_mv", grid, 256; m.p, x, y, m.rows, m.cols, n);
        } else {
            k!(self, "sk_mv", grid, 256; m.p, m.code, x, y, m.rows, m.cols, self.e8p, n);
        }
    }

    /// hyper-connection の入力を b.xin に、注入の重み (sigmoid 前) を b.inj に書く
    fn hyper(&self, hc: &GHyper, n: usize) {
        let b = &self.b;
        k!(self, "rms_group", HC * n, 256; b.h, hc.norm, b.hn, D, HC);
        self.mv(&hc.down, b.hn, b.t1, true, n);
        k!(self, "silu_div", n, 256; b.t1, 256 * n, HC as f32);
        self.mv(&hc.up, b.t1, b.t2, true, n);
        k!(self, "hc_mix", n * D / 256, 256; b.t2, b.hn, b.xin, n);
        if let Some(m) = &hc.inject {
            self.mv(m, b.hn, b.inj, true, n);
        }
    }

    /// toks を位置 pos.. に置いて順伝播し、logits を VRAM に残す。状態は commit まで進めない
    pub fn run(&mut self, toks: &[u32]) {
        let n = toks.len();
        assert!((1..=NB).contains(&n));
        assert!(self.pos + n <= MAX_CTX, "ponytail: QSA の indexer は未実装なので {MAX_CTX} トークンまで");
        let mut h = Vec::with_capacity(n * HCD);
        let mut emb = Vec::with_capacity(n * D);
        let mut ctx = self.ple_ctx;
        for &t in toks {
            let x = self.w.embed_row(t);
            (0..HC).for_each(|_| h.extend_from_slice(&x));
            emb.extend(self.w.ple_emb(&mut ctx, t));
        }
        self.htod(self.b.h, &h);
        self.htod(self.b.emb, &emb);
        self.htod(self.b.pos, &[self.pos as i32]);
        // 約 1500 回の起動を CPU から毎回出すと GPU が待つので、n ごとに最初の1回を CUDA Graph に記録して再生する
        let mut g = self.graphs.remove(&n);
        self.replay(&mut g, |s| s.body(n));
        if let Some(g) = g {
            self.graphs.insert(n, g);
        }
        self.pending = toks.to_vec();
    }

    /// 先頭 keep 行を採り、状態をその分だけ進める
    pub fn commit(&mut self, keep: usize) {
        assert!((1..=self.pending.len()).contains(&keep));
        self.htod(self.b.keep, &[keep as i32]);
        let mut g = self.commit_graph.take();
        self.replay(&mut g, |s| s.commit_body());
        self.commit_graph = g;
        for &t in &self.pending[..keep] {
            self.ple_ctx = [self.ple_ctx[1], t];
        }
        self.pos += keep;
        self.pending.clear();
    }

    pub fn has_dfly(&self) -> bool {
        self.dfly.is_some()
    }

    /// run した n 行の logits
    pub fn logits(&self, n: usize) -> Vec<f32> {
        self.dtoh(self.b.logits, n * VOCAB)
    }

    /// run した n 行の argmax
    pub fn argmax(&self, n: usize) -> Vec<u32> {
        k!(self, "argmax", n, 1024; self.b.logits, self.b.am);
        self.dtoh::<i32>(self.b.am, n).into_iter().map(|v| v as u32).collect()
    }

    /// toks をすべて採る順伝播。logits [n][VOCAB] を返す
    pub fn forward(&mut self, toks: &[u32]) -> Vec<f32> {
        self.run(toks);
        let l = self.logits(toks.len());
        self.commit(toks.len());
        l
    }

    /// b.h, b.emb, b.pos を入力に、b.logits を書く
    fn body(&self, n: usize) {
        let b = &self.b;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.mv(&p.key, b.emb, b.t1, true, n);
                k!(self, "rms_group", HC * n, 256; b.t1, p.norm_key, b.t2, D, HC); // key
                self.mv(&p.value, b.emb, b.out, true, n);
                k!(self, "rms_group", HC * n, 256; b.h, p.norm_query, b.t3, D, HC); // query
                k!(self, "ple_gate", HC * n, 256; b.t2, b.t3, b.out, b.t1); // gv
                k!(self, "rms_group", HC * n, 256; b.t1, p.norm_conv, p.gvn, D, HC); // gvn
                k!(self, "ple_conv", HCD / 256, 256; b.t1, p.gvn, p.conv, p.hist, b.h, n);
            }
            self.hyper(&l.attn_hc, n);
            match &l.mixer {
                GMixer::Gdn { qkv, z, a, b: bb, out, a_neg, dt_bias, conv, norm, hist, s, raw, snap } => {
                    self.mv(qkv, b.xin, *raw, true, n);
                    self.mv(z, b.xin, b.t2, true, n);
                    self.mv(a, b.xin, b.ga, false, n);
                    self.mv(bb, b.xin, b.gb, false, n);
                    k!(self, "gdn_conv", 8192 / 256, 256; *raw, *conv, *hist, b.big, n);
                    k!(self, "gdn_step", 32, 128; b.big, b.ga, b.gb, *a_neg, *dt_bias, *s, *snap, b.t2, *norm, b.hn, n);
                    self.mv(out, b.hn, b.out, true, n);
                }
                GMixer::Attn { q, k, v, o, q_norm, k_norm, kc, vc } => {
                    self.mv(q, b.xin, b.big, true, n);
                    self.mv(k, b.xin, b.t1, true, n);
                    self.mv(v, b.xin, b.t2, true, n);
                    k!(self, "qk_prep", (18, n), 256; b.big, b.t1, b.t2, *q_norm, *k_norm, b.t3, *kc, *vc, b.pos);
                    k!(self, "attn", (16, n), 256; b.t3, *kc, *vc, b.big, b.hn, b.pos, 0usize);
                    self.mv(o, b.hn, b.out, true, n);
                }
            }
            k!(self, "hc_inject", n * HCD / 256, 256; b.h, b.out, b.inj, n);
            self.hyper(&l.mlp_hc, n);
            self.moe(l, il, n);
            k!(self, "hc_inject", n * HCD / 256, 256; b.h, b.out, b.inj, n);
        }
        self.hyper(&self.out_hc, n);
        self.mv(&self.lm_head, b.xin, b.logits, true, n);
    }

    /// 再帰する状態を b.keep 行分だけ進める
    fn commit_body(&self) {
        let keep = self.b.keep;
        for l in &self.layers {
            if let Some(p) = &l.ple {
                k!(self, "ple_commit", HCD / 256, 256; p.gvn, p.hist, keep);
            }
            if let GMixer::Gdn { hist, s, raw, snap, .. } = &l.mixer {
                k!(self, "gdn_conv_commit", 8192 / 256, 256; *raw, *hist, keep);
                k!(self, "gdn_commit", GDN_STATE / 4 / 256, 256; *s, *snap, keep);
            }
        }
    }

    /// b.xin を入力に、MoE の出力を b.out に書く
    fn moe(&self, l: &GLayer, il: usize, n: usize) {
        let b = &self.b;
        self.mv(&l.router, b.xin, b.t1, false, n);
        k!(self, "topk8", n, 256; b.t1, b.ids, b.wts);
        k!(self, "fwht", n * D / 128, 128; b.xin, b.t2);
        k!(self, "moe_gu", (512 / 8, 8, n), 256; self.experts, self.eoff, self.edn, self.ecode, il, b.ids, b.t2, b.act, self.e8p);
        k!(self, "fwht", n * 8 * 512 / 128, 128; b.act, b.act);
        k!(self, "moe_dn", (D / 8, n), 256; self.experts, self.eoff, self.edn, self.ecode, il, b.ids, b.wts, b.act, b.out, self.e8p);
        // 共有 expert
        self.mv(&l.sh_gate, b.xin, b.t1, true, n);
        self.mv(&l.sh_up, b.xin, b.t2, true, n);
        k!(self, "swiglu", (n * 512).div_ceil(256), 256; b.t1, b.t2, b.t3, n * 512);
        self.mv(&l.sh_down, b.t3, b.t1, true, n);
        self.mv(&l.shared_gate, b.xin, b.t2, false, n);
        k!(self, "add_gated", n * D / 256, 256; b.out, b.t1, b.t2, n);
    }
}

struct Grid(u32, u32, u32);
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
