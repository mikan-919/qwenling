//! GPU (CUDA) 版の順伝播。計算の順序は model.rs の CPU 版と同じで、1トークンずつ処理する。
//! 本体の行列と expert は .strata の S_K のまま VRAM に置く (Compact で約 10.8 GB)。埋め込みと PLE の表は主記憶に置き、行だけ送る。

use crate::model::{self, D, HC, HCD, MAX_CTX, Mixer, VOCAB, Weights};
use crate::strata::Mat;
use cudarc::driver::{CudaContext, CudaGraph, CudaFunction, CudaStream, result, sys};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

type P = u64; // デバイスのポインタ

const KERNELS: &[&str] = &[
    "sk_mv", "bf16_mv", "fwht", "rms_group", "silu_div", "hc_mix", "hc_inject", "gdn_conv", "gdn_step", "qk_prep", "attn", "topk8", "moe_gu", "moe_dn",
    "add_gated", "swiglu", "ple_gate", "ple_conv",
];

trait Arg {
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
    Gdn { qkv: M, z: M, a: M, b: M, out: M, a_neg: P, dt_bias: P, conv: P, norm: P, hist: P, s: P },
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

/// 作業用のバッファ (f32)
struct Bufs {
    h: P,      // [HCD] 残差の4本
    hn: P,     // [HCD]
    xr: P,     // [HCD] 回転した入力
    t1: P,     // [HCD]
    t2: P,     // [HCD]
    t3: P,     // [HCD]
    xin: P,    // [D]
    out: P,    // [D]
    inj: P,    // [HC]
    big: P,    // [CONV_DIM] (qkv、q+gate など)
    act: P,    // [TOPK * FF]
    ids: P,    // [TOPK] i32
    wts: P,    // [TOPK]
    emb: P,    // [D] PLE の n-gram 埋め込み
    logits: P, // [VOCAB]
    pos: P,    // i32 いまの位置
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
    pos: usize,
    ple_ctx: [u32; 2],
    graph: Option<CudaGraph>,
    pub vram: usize,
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
                        hist: up.zeros(8192 * 3 * 4),
                        s: up.zeros(32 * 128 * 128 * 4),
                    },
                    Mixer::Attn { q, k, v, o, q_norm, k_norm } => GMixer::Attn {
                        q: up.mat(q),
                        k: up.mat(k),
                        v: up.mat(v),
                        o: up.mat(o),
                        q_norm: up.f32s(q_norm),
                        k_norm: up.f32s(k_norm),
                        kc: up.zeros(MAX_CTX * 512 * 4),
                        vc: up.zeros(MAX_CTX * 512 * 4),
                    },
                };
                let ple = l.ple.as_ref().map(|q| GPle {
                    key: up.mat(&q.key),
                    value: up.mat(&q.value),
                    conv: up.f32s(&q.conv),
                    norm_key: up.f32s(&q.norm_key),
                    norm_query: up.f32s(&q.norm_query),
                    norm_conv: up.f32s(&q.norm_conv),
                    hist: up.zeros(9 * HCD * 4),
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
        let f4 = |up: &mut Up, n: usize| up.zeros(n * 4);
        let b = Bufs {
            h: f4(&mut up, HCD),
            hn: f4(&mut up, HCD),
            xr: f4(&mut up, HCD),
            t1: f4(&mut up, HCD),
            t2: f4(&mut up, HCD),
            t3: f4(&mut up, HCD),
            xin: f4(&mut up, D),
            out: f4(&mut up, D),
            inj: f4(&mut up, HC),
            big: f4(&mut up, 8192),
            act: f4(&mut up, 8 * 512),
            ids: f4(&mut up, 8),
            wts: f4(&mut up, 8),
            emb: f4(&mut up, D),
            logits: f4(&mut up, VOCAB),
            pos: f4(&mut up, 1),
        };
        let vram = up.total;
        // .strata は VRAM に載せ終えたので、ページキャッシュを PLE の表に譲る
        w.ple_table.prefetch();
        Self { w, stream, f, e8p, experts, eoff, edn, ecode, layers, out_hc, lm_head, b, graph: None, pos: 0, ple_ctx: [model::EOS; 2], vram, prof: std::env::var_os("QWENLING_PROF").map(|_| Default::default()) }
    }

    fn launch(&self, name: &str, grid: impl Into<Grid>, block: u32, args: &[u64]) {
        let g: Grid = grid.into();
        let mut vals = args.to_vec();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        let cfg = sys::CUlaunchConfig {
            gridDimX: g.0,
            gridDimY: g.1,
            gridDimZ: 1,
            blockDimX: block,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            hStream: self.stream.cu_stream(),
            attrs: std::ptr::null_mut(),
            numAttrs: 0,
        };
        // SAFETY: 引数の数と型は gpu.cu の宣言に合わせてある。ポインタはどれも 64bit
        let t = self.prof.as_ref().map(|_| { self.stream.synchronize().unwrap(); std::time::Instant::now() });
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

    /// y = W x。rot なら x を fwht128 してから掛ける (x は書き換えない)
    fn mv(&self, m: &M, x: P, y: P, rot: bool) {
        let x = if rot {
            k!(self, "fwht", m.cols / 128, 128; x, self.b.xr);
            self.b.xr
        } else {
            x
        };
        let grid = m.rows.div_ceil(8);
        if m.code == 0 {
            k!(self, "bf16_mv", grid, 256; m.p, x, y, m.rows, m.cols);
        } else {
            k!(self, "sk_mv", grid, 256; m.p, m.code, x, y, m.rows, m.cols, self.e8p);
        }
    }

    /// hyper-connection の入力を b.xin に、注入の重み (sigmoid 前) を b.inj に書く
    fn hyper(&self, hc: &GHyper) {
        let b = &self.b;
        k!(self, "rms_group", HC, 256; b.h, hc.norm, b.hn, D);
        self.mv(&hc.down, b.hn, b.t1, true);
        k!(self, "silu_div", 1, 256; b.t1, 256usize, HC as f32);
        self.mv(&hc.up, b.t1, b.t2, true);
        k!(self, "hc_mix", D / 256, 256; b.t2, b.hn, b.xin);
        if let Some(m) = &hc.inject {
            self.mv(m, b.hn, b.inj, true);
        }
    }

    pub fn forward(&mut self, tok: u32) -> Vec<f32> {
        assert!(self.pos < MAX_CTX, "ponytail: QSA の indexer は未実装なので {MAX_CTX} トークンまで");
        let x = self.w.embed_row(tok);
        let h: Vec<f32> = (0..HC).flat_map(|_| x.iter().copied()).collect();
        self.htod(self.b.h, &h);
        let emb = self.w.ple_emb(&mut self.ple_ctx, tok);
        self.htod(self.b.emb, &emb);
        self.htod(self.b.pos, &[self.pos as i32]);
        // 約 1500 回の起動を CPU から毎回出すと GPU が待つので、最初の1回を CUDA Graph に記録して再生する
        if self.prof.is_some() {
            self.body();
        } else {
            if self.graph.is_none() {
                self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
                self.body();
                self.graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap();
            }
            self.graph.as_ref().unwrap().launch().unwrap();
        }
        self.pos += 1;
        self.dtoh(self.b.logits, VOCAB)
    }

    /// b.h, b.emb, b.pos を入力に、b.logits を書く
    fn body(&self) {
        let b = &self.b;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.mv(&p.key, b.emb, b.t1, true);
                k!(self, "rms_group", HC, 256; b.t1, p.norm_key, b.t2, D); // key
                self.mv(&p.value, b.emb, b.out, true);
                k!(self, "rms_group", HC, 256; b.h, p.norm_query, b.t3, D); // query
                k!(self, "ple_gate", HC, 256; b.t2, b.t3, b.out, b.t1); // gv
                k!(self, "rms_group", HC, 256; b.t1, p.norm_conv, b.t2, D); // gvn
                k!(self, "ple_conv", HCD / 256, 256; b.t1, b.t2, p.conv, p.hist, b.h);
            }
            self.hyper(&l.attn_hc);
            match &l.mixer {
                GMixer::Gdn { qkv, z, a, b: bb, out, a_neg, dt_bias, conv, norm, hist, s } => {
                    self.mv(qkv, b.xin, b.t1, true);
                    self.mv(z, b.xin, b.t2, true);
                    self.mv(a, b.xin, b.t3, false);
                    self.mv(bb, b.xin, b.t3 + 128, false);
                    k!(self, "gdn_conv", 8192 / 256, 256; b.t1, *conv, *hist, b.big);
                    k!(self, "gdn_step", 32, 128; b.big, b.t3, b.t3 + 128, *a_neg, *dt_bias, *s, b.t2, *norm, b.hn);
                    self.mv(out, b.hn, b.out, true);
                }
                GMixer::Attn { q, k, v, o, q_norm, k_norm, kc, vc } => {
                    self.mv(q, b.xin, b.big, true);
                    self.mv(k, b.xin, b.t1, true);
                    self.mv(v, b.xin, b.t2, true);
                    k!(self, "qk_prep", 18, 256; b.big, b.t1, b.t2, *q_norm, *k_norm, b.t3, *kc, *vc, b.pos);
                    k!(self, "attn", 16, 256; b.t3, *kc, *vc, b.big, b.hn, b.pos);
                    self.mv(o, b.hn, b.out, true);
                }
            }
            k!(self, "hc_inject", HCD / 256, 256; b.h, b.out, b.inj);
            self.hyper(&l.mlp_hc);
            self.moe(l, il);
            k!(self, "hc_inject", HCD / 256, 256; b.h, b.out, b.inj);
        }
        self.hyper(&self.out_hc);
        self.mv(&self.lm_head, b.xin, b.logits, true);
    }

    /// b.xin を入力に、MoE の出力を b.out に書く
    fn moe(&self, l: &GLayer, il: usize) {
        let b = &self.b;
        self.mv(&l.router, b.xin, b.t1, false);
        k!(self, "topk8", 1, 256; b.t1, b.ids, b.wts);
        k!(self, "fwht", D / 128, 128; b.xin, b.t2);
        k!(self, "moe_gu", (512 / 8, 8), 256; self.experts, self.eoff, self.edn, self.ecode, il, b.ids, b.t2, b.act, self.e8p);
        k!(self, "fwht", 8 * 512 / 128, 128; b.act, b.act);
        k!(self, "moe_dn", D / 8, 256; self.experts, self.eoff, self.edn, self.ecode, il, b.ids, b.wts, b.act, b.out, self.e8p);
        // 共有 expert
        self.mv(&l.sh_gate, b.xin, b.t1, true);
        self.mv(&l.sh_up, b.xin, b.t2, true);
        k!(self, "swiglu", 2, 256; b.t1, b.t2, b.t3, 512usize);
        self.mv(&l.sh_down, b.t3, b.t1, true);
        self.mv(&l.shared_gate, b.xin, b.t2, false);
        k!(self, "add_gated", D / 256, 256; b.out, b.t1, b.t2);
    }
}

struct Grid(u32, u32);
impl From<usize> for Grid {
    fn from(n: usize) -> Self {
        Grid(n as u32, 1)
    }
}
impl From<(usize, usize)> for Grid {
    fn from(n: (usize, usize)) -> Self {
        Grid(n.0 as u32, n.1 as u32)
    }
}
