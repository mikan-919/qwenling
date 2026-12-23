//! Qwen4-35B-A3B のテキスト部の順伝播 (CPU、1トークンずつ)。
//! 仕様は transformers の models/qwen4_moe/modeling_qwen4_moe.py に合わせている。
//! 40 層のうち (i+1)%4==0 の層が full attention、残りが Gated DeltaNet。残差は hyper-connection で 4 本並べる。

use crate::gguf::PleTable;
use crate::strata::{Mat, Pack, fwht128};
use rayon::prelude::*;

pub const D: usize = 2048;
pub const N_LAYER: usize = 40;
pub const HC: usize = 4;
pub const HCD: usize = HC * D;
pub const VOCAB: usize = 248320;
const EPS: f32 = 1e-6;
// full attention
const N_HEAD: usize = 16;
const N_KV: usize = 2;
const HD: usize = 256;
const ROPE: usize = 64;
const THETA: f32 = 1.0e7;
// Gated DeltaNet
const GK_HEADS: usize = 16;
const GV_HEADS: usize = 32;
const GDIM: usize = 128;
const KEY_DIM: usize = GK_HEADS * GDIM;
const VAL_DIM: usize = GV_HEADS * GDIM;
const CONV_DIM: usize = 2 * KEY_DIM + VAL_DIM;
// MoE
const N_EXP: usize = 256;
const TOP_K: usize = 8;
const FF: usize = 512;
// PLE (n-gram 埋め込み)。ple_layer_ids = [2] は layer_idx 1 を指す
pub const PLE_LAYER: usize = 1;
const NGRAM: usize = 3;
const PLE_HEADS: usize = (NGRAM - 1) * 8;
const PLE_DIM: usize = 2048;
const PLE_CONV: usize = 4;
pub const EOS: u32 = 248044;
// QSA (Qwen Sparse Attention) indexer: 4 トークンを 1 ブロックに圧縮し、上位 512 ブロック (2048 tok) + 未完成末尾 (0..3 tok) を選択
pub const IX_NH: usize = 4;
pub const IX_HD: usize = 128;
pub const IX_BLK: usize = 4;
pub const IX_BUDGET: usize = 2048;
pub const IX_TOPK: usize = IX_BUDGET / IX_BLK;
/// 既定の最大コンテキスト長 (QWENLING_CTX / --ctx で 2048..=1048576 の範囲で変更可能; MES-KV 定数メモリ時は 16M まで指定可能)
pub const DEFAULT_MAX_CTX: usize = 65_536;
pub const MIN_CTX: usize = IX_BUDGET;
pub const MODEL_MAX_CTX: usize = 1_048_576;
pub const MES_MAX_CTX: usize = 16_777_216;

pub fn parse_ctx_len(raw: &str) -> Result<usize, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("コンテキスト長が空です".into());
    }
    let (num_str, mult) = if let Some(p) = s.strip_suffix(['k', 'K']) {
        (p, 1024usize)
    } else if let Some(p) = s.strip_suffix(['m', 'M']) {
        (p, 1024usize * 1024)
    } else {
        (s, 1usize)
    };
    let base = num_str.trim().parse::<usize>().map_err(|_| format!("不正なコンテキスト長: {raw} (例: 32768, 64k, 128k, 1m, 16m)"))?;
    let val = base.checked_mul(mult).ok_or_else(|| format!("コンテキスト長が大きすぎます: {raw}"))?;
    if !(MIN_CTX..=MES_MAX_CTX).contains(&val) {
        return Err(format!("コンテキスト長は {MIN_CTX}..={MES_MAX_CTX} の範囲で指定してください (指定値: {val})"));
    }
    Ok(val.next_multiple_of(IX_BLK).min(MES_MAX_CTX))
}

pub fn resolve_max_ctx_for(cli_ctx: Option<usize>, is_mes: bool) -> usize {
    let cap = if is_mes { MES_MAX_CTX } else { MODEL_MAX_CTX };
    if let Some(v) = cli_ctx {
        return v.clamp(MIN_CTX, cap).next_multiple_of(IX_BLK).min(cap);
    }
    match std::env::var("QWENLING_CTX") {
        Ok(raw) if !raw.trim().is_empty() => parse_ctx_len(&raw).unwrap_or_else(|e| panic!("QWENLING_CTX: {e}")).min(cap),
        _ if is_mes => MODEL_MAX_CTX,
        _ => DEFAULT_MAX_CTX,
    }
}

pub fn is_full(il: usize) -> bool {
    (il + 1).is_multiple_of(4)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// group ごとの RMSNorm。重みは (1 + w) で掛ける (Qwen4MoeTextRMSNorm)
fn rms_group(x: &[f32], w: &[f32], group: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for ((o, x), w) in out.chunks_mut(group).zip(x.chunks(group)).zip(w.chunks(group)) {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / group as f32 + EPS).sqrt();
        o.iter_mut().zip(x).zip(w).for_each(|((o, x), w)| *o = x * r * (1.0 + w));
    }
    out
}

/// 回転済みの行列は fwht128 した入力で掛ける
fn mv(m: &Mat, x: &[f32], rot: bool, e8p: &[[u8; 8]]) -> Vec<f32> {
    let mut y = vec![0.0; m.rows()];
    if rot {
        let mut xr = x.to_vec();
        fwht128(&mut xr);
        m.matvec(&xr, &mut y, e8p);
    } else {
        m.matvec(x, &mut y, e8p);
    }
    y
}

pub(crate) struct Hyper {
    pub(crate) norm: Vec<f32>,
    pub(crate) down: Mat,
    pub(crate) up: Mat,
    pub(crate) inject: Option<Mat>,
}

impl Hyper {
    fn load(p: &Pack, pre: &str, inject: bool) -> Self {
        Self {
            norm: p.f32s(&format!("{pre}.hc_norm.weight")),
            down: p.mat(&format!("{pre}.input_mix_weight_down.weight")),
            up: p.mat(&format!("{pre}.input_mix_weight_up.weight")),
            inject: inject.then(|| p.mat(&format!("{pre}.block_inject_weight.weight"))),
        }
    }

    /// (混ぜた入力 [D], 注入の重み [HC])
    fn mix(&self, h: &[f32], e8p: &[[u8; 8]]) -> (Vec<f32>, [f32; HC]) {
        let hn = rms_group(h, &self.norm, D);
        let w: Vec<f32> = mv(&self.down, &hn, true, e8p).iter().map(|v| silu(v / HC as f32)).collect();
        let w = mv(&self.up, &w, true, e8p);
        let mut mixed = vec![0.0; D];
        for s in 0..HC {
            for i in 0..D {
                mixed[i] += sigmoid(w[s * D + i]) * hn[s * D + i] / HC as f32;
            }
        }
        let mut inj = [0.0; HC];
        if let Some(m) = &self.inject {
            let v = mv(m, &hn, true, e8p);
            (0..HC).for_each(|s| inj[s] = 2.0 * sigmoid(v[s] / HC as f32));
        }
        (mixed, inj)
    }
}

fn inject(h: &mut [f32], out: &[f32], inj: &[f32; HC]) {
    for s in 0..HC {
        h[s * D..][..D].iter_mut().zip(out).for_each(|(h, o)| *h += o * inj[s]);
    }
}

pub(crate) enum Mixer {
    Gdn { qkv: Mat, z: Mat, a: Mat, b: Mat, out: Mat, a_neg: Vec<f32>, dt_bias: Vec<f32>, conv: Vec<f32>, norm: Vec<f32> },
    Attn { q: Mat, k: Mat, v: Mat, o: Mat, q_norm: Vec<f32>, k_norm: Vec<f32>, ix_qk: Mat, ix_q_norm: Vec<f32>, ix_k_norm: Vec<f32> },
}

pub(crate) struct Ple {
    pub(crate) key: Mat,
    pub(crate) value: Mat,
    pub(crate) conv: Vec<f32>, // [HCD, PLE_CONV]
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
}

pub(crate) struct Layer {
    pub(crate) attn_hc: Hyper,
    pub(crate) mlp_hc: Hyper,
    pub(crate) mixer: Mixer,
    pub(crate) router: Mat,
    pub(crate) shared_gate: Vec<f32>,
    pub(crate) sh_gate: Mat,
    pub(crate) sh_up: Mat,
    pub(crate) sh_down: Mat,
    pub(crate) ple: Option<Ple>,
}

pub struct Weights {
    pub(crate) pack: Pack,
    pub(crate) ple_table: PleTable,
    pub(crate) embed: Mat,
    pub(crate) lm_head: Mat,
    pub(crate) out_hc: Hyper,
    pub(crate) layers: Vec<Layer>,
    pub(crate) ple_hash: PleHash,
}

/// 層ごとの状態
#[derive(Clone)]
enum LayerState {
    Gdn { conv: Vec<[f32; PLE_CONV - 1]>, s: Vec<f32> }, // conv: [CONV_DIM] の直前3トークン、s: [GV_HEADS, GDIM(k), GDIM(v)]
    Attn { k: Vec<f32>, v: Vec<f32>, ix_tail: Vec<f32>, ix_pooled: Vec<f32> }, // k/v: [pos, N_KV*HD], ix_tail: [0..3, IX_HD], ix_pooled: [n_blk, IX_HD]
}

#[derive(Clone)]
pub struct State {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<LayerState>,
    ple_ctx: [u32; NGRAM - 1],
    ple_conv: Vec<f32>, // 直前 (PLE_CONV-1)*NGRAM トークン分の norm_conv 出力 [9, HCD] (古い順)
}

impl State {
    pub fn new_with_ctx(max_ctx: usize) -> Self {
        let layers = (0..N_LAYER)
            .map(|il| {
                if is_full(il) {
                    LayerState::Attn { k: vec![], v: vec![], ix_tail: vec![], ix_pooled: vec![] }
                } else {
                    LayerState::Gdn { conv: vec![[0.0; 3]; CONV_DIM], s: vec![0.0; GV_HEADS * GDIM * GDIM] }
                }
            })
            .collect();
        Self { pos: 0, max_ctx, layers, ple_ctx: [EOS; NGRAM - 1], ple_conv: vec![0.0; (PLE_CONV - 1) * NGRAM * HCD] }
    }

    pub fn new() -> Self {
        Self::new_with_ctx(DEFAULT_MAX_CTX)
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

/// Qwen4MoeTextNGramEmbedding の hash。transformers の _build_layer_multipliers と _find_nth_prime_after に合わせる
pub struct PleHash {
    mult: [u64; NGRAM],
    vocab: [u64; PLE_HEADS],
    recip: [u64; PLE_HEADS],
    offset: [u64; PLE_HEADS],
}

#[inline(always)]
fn fast_mod_u64(x: u64, d: u64, recip: u64) -> u64 {
    let q = ((x as u128 * recip as u128) >> 64) as u64;
    let mut r = x.wrapping_sub(q.wrapping_mul(d));
    if r >= d {
        r -= d;
    }
    r
}

impl PleHash {
    pub fn new(vocab_base: u64, seed: u64, ple_index: u64) -> Self {
        fn splitmix(v: u64) -> u64 {
            let v = v.wrapping_add(0x9E3779B97F4A7C15);
            let v = (v ^ (v >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            let v = (v ^ (v >> 27)).wrapping_mul(0x94D049BB133111EB);
            v ^ (v >> 31)
        }
        fn is_prime(v: u64) -> bool {
            v >= 2 && (v == 2 || (!v.is_multiple_of(2) && (3..).step_by(2).take_while(|d| d * d <= v).all(|d| !v.is_multiple_of(d))))
        }
        let half = (((1u64 << 63) - 1) / VOCAB as u64 / 2).max(1);
        let base = seed + 10007 * ple_index;
        let mult = std::array::from_fn(|i| 2 * (splitmix(base.wrapping_add(0x9E3779B97F4A7C15u64.wrapping_mul(i as u64 + 1))) % half) + 1);
        let (mut vocab, mut recip, mut offset, mut total, mut p) = ([0; PLE_HEADS], [0; PLE_HEADS], [0; PLE_HEADS], 0, vocab_base - 1);
        for h in 0..PLE_HEADS {
            // 頭 h の大きさは base-1 の後の (ple_index*16 + h + 1) 番目の素数。ple_index は 0 なので順に次の素数を取ればよい
            assert_eq!(ple_index, 0);
            p += 1;
            while !is_prime(p) {
                p += 1;
            }
            vocab[h] = p;
            recip[h] = ((1u128 << 64) / p as u128) as u64;
            offset[h] = total;
            total += p;
        }
        Self { mult, vocab, recip, offset }
    }

    /// 現在のトークン tok と直前の ctx (古い順) から、16 個の表の行番号を求める。EOS を挟んだ文脈は EOS に置き換える
    #[inline]
    pub fn rows(&self, ctx: &[u32; NGRAM - 1], tok: u32) -> [u64; PLE_HEADS] {
        let hist = [ctx[0], ctx[1], tok];
        let p = NGRAM - 1;
        let sh: [u64; NGRAM] = std::array::from_fn(|s| if (p - s..p).any(|q| hist[q] == EOS) { EOS as u64 } else { hist[p - s] as u64 });
        let mut out = [0; PLE_HEADS];
        for g in 2..=NGRAM {
            let mut mixed = sh[0].wrapping_mul(self.mult[0]);
            for (&s, &m) in sh[1..g].iter().zip(&self.mult[1..g]) {
                mixed ^= s.wrapping_mul(m);
            }
            for hh in 0..8 {
                let head = (g - 2) * 8 + hh;
                out[head] = fast_mod_u64(mixed, self.vocab[head], self.recip[head]) + self.offset[head];
            }
        }
        out
    }
}

/// 先頭 ROPE (=64) 次元に位置 pos の回転位置埋め込みを適用する (Main Attn HD=256 / Indexer IX_HD=128 共通)
pub(crate) fn rope_at(x: &mut [f32], pos: usize) {
    let pos_f = pos as f64;
    let theta_f = THETA as f64;
    for i in 0..ROPE / 2 {
        let inv = theta_f.powf(-((2 * i) as f64) / ROPE as f64);
        let mut ang = (pos_f * inv).rem_euclid(std::f64::consts::TAU);
        if ang > std::f64::consts::PI {
            ang -= std::f64::consts::TAU;
        }
        let (s, c) = (ang as f32).sin_cos();
        let (a, b) = (x[i], x[i + ROPE / 2]);
        x[i] = a * c - b * s;
        x[i + ROPE / 2] = b * c + a * s;
    }
}

/// QSA Indexer のブロック選択 (transformers の Qwen4MoeTextQSAIndexer / select_compression_indices 準拠)。
/// pos までの完全ブロック n_blk = (pos + 1) / 4 が 512 以下なら None (全トークン選択 = 密な注意)。
/// 512 を超える場合は上位 512 ブロックの ID を昇順で返す (末尾の未完成 0..3 トークンは呼び出し側で常に含める)。
pub(crate) fn qsa_select_blocks(iq: &[f32], ix_pooled: &[f32], pos: usize) -> Option<Vec<usize>> {
    let n_blk = (pos + 1) / IX_BLK;
    if n_blk <= IX_TOPK {
        return None;
    }
    let scale = 1.0 / (IX_HD as f32).sqrt();
    let mut scored: Vec<(f32, usize)> = (0..n_blk)
        .map(|b| {
            let kb = &ix_pooled[b * IX_HD..][..IX_HD];
            let mut sum = 0.0f32;
            for h in 0..IX_NH {
                let qh = &iq[h * IX_HD..][..IX_HD];
                let d: f32 = qh.iter().zip(kb).map(|(a, b)| a * b).sum();
                if d > 0.0 {
                    sum += d;
                }
            }
            (sum * scale, b)
        })
        .collect();
    // スコア降順、同点時はブロック番号昇順で安定化
    scored.select_nth_unstable_by(IX_TOPK - 1, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut top: Vec<usize> = scored[..IX_TOPK].iter().map(|&(_, b)| b).collect();
    top.sort_unstable();
    Some(top)
}

impl Weights {
    pub fn load(pack: Pack, ple_table: PleTable) -> Self {
        let lm = "model.language_model.";
        let p = &pack;
        let layers = (0..N_LAYER)
            .map(|il| {
                let pre = format!("{lm}layers.{il}.");
                let m = |n: &str| p.mat(&format!("{pre}{n}"));
                let f = |n: &str| p.f32s(&format!("{pre}{n}"));
                let mixer = if is_full(il) {
                    Mixer::Attn {
                        q: m("self_attn.q_proj.weight"),
                        k: m("self_attn.k_proj.weight"),
                        v: m("self_attn.v_proj.weight"),
                        o: m("self_attn.o_proj.weight"),
                        q_norm: f("self_attn.q_norm.weight"),
                        k_norm: f("self_attn.k_norm.weight"),
                        ix_qk: m("self_attn.indexer.index_qk_proj.weight"),
                        ix_q_norm: f("self_attn.indexer.q_layernorm.weight"),
                        ix_k_norm: f("self_attn.indexer.k_layernorm.weight"),
                    }
                } else {
                    Mixer::Gdn {
                        qkv: m("linear_attn.in_proj_qkv.weight"),
                        z: m("linear_attn.in_proj_z.weight"),
                        a: m("linear_attn.in_proj_a.weight"),
                        b: m("linear_attn.in_proj_b.weight"),
                        out: m("linear_attn.out_proj.weight"),
                        a_neg: f("linear_attn.A_log").iter().map(|v| -v.exp()).collect(),
                        dt_bias: f("linear_attn.dt_bias"),
                        conv: f("linear_attn.conv1d.weight"),
                        norm: f("linear_attn.norm.weight"),
                    }
                };
                let ple = (il == PLE_LAYER).then(|| Ple {
                    key: m("ple.key_proj.weight"),
                    value: m("ple.value_proj.weight"),
                    conv: f("ple.conv1d.weight"),
                    norm_key: f("ple.norm_key.weight"),
                    norm_query: f("ple.norm_query.weight"),
                    norm_conv: f("ple.norm_conv.weight"),
                });
                Layer {
                    attn_hc: Hyper::load(p, &format!("{pre}attn_hyper_connection"), true),
                    mlp_hc: Hyper::load(p, &format!("{pre}mlp_hyper_connection"), true),
                    mixer,
                    router: m("mlp.gate.weight"),
                    shared_gate: f("mlp.shared_expert_gate.weight"),
                    sh_gate: m("mlp.shared_expert.gate_proj.weight"),
                    sh_up: m("mlp.shared_expert.up_proj.weight"),
                    sh_down: m("mlp.shared_expert.down_proj.weight"),
                    ple,
                }
            })
            .collect();
        let tc = &pack.manifest["config"]["text_config"];
        let vocab_base = tc["ngram_vocab_size_base"].as_u64().unwrap_or(10_000_000);
        let seed = tc["seed"].as_u64().unwrap_or(1234);
        Self {
            embed: pack.mat(&format!("{lm}embed_tokens.weight")),
            lm_head: pack.mat("lm_head.weight"),
            out_hc: Hyper::load(&pack, &format!("{lm}hyper_connection_mixer"), false),
            layers,
            ple_hash: PleHash::new(vocab_base, seed, 0),
            pack,
            ple_table,
        }
    }

    fn e8p(&self) -> &[[u8; 8]] {
        &self.pack.e8p
    }

    /// 埋め込みの行 (回転を戻したもの)
    pub(crate) fn embed_row(&self, tok: u32) -> Vec<f32> {
        let mut x = vec![0.0; D];
        self.embed.row(tok as usize, &mut x, self.e8p());
        fwht128(&mut x);
        x
    }

    /// PLE の n-gram 埋め込み (16 頭 x 128 = 2048)。ctx を tok の分だけ進める
    pub(crate) fn ple_emb(&self, ctx: &mut [u32; NGRAM - 1], tok: u32) -> Vec<f32> {
        let rows = self.ple_hash.rows(ctx, tok);
        *ctx = [ctx[1], tok];
        let hd = PLE_DIM / PLE_HEADS;
        let mut emb = vec![0.0; PLE_DIM];
        for (i, r) in rows.iter().enumerate() {
            self.ple_table.row(*r as usize, &mut emb[i * hd..][..hd]);
        }
        emb
    }

    /// 1トークン進めて logits を返す
    pub fn forward(&self, st: &mut State, tok: u32) -> Vec<f32> {
        assert!(st.pos < st.max_ctx, "コンテキスト上限 ({}) に達しました", st.max_ctx);
        let e8p = self.e8p();
        let x = self.embed_row(tok);
        let mut h: Vec<f32> = (0..HC).flat_map(|_| x.iter().copied()).collect();
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(ple) = &l.ple {
                let add = self.ple(ple, st, &h, tok);
                h.iter_mut().zip(&add).for_each(|(h, a)| *h += a);
            }
            let (xin, inj) = l.attn_hc.mix(&h, e8p);
            let out = match (&l.mixer, &mut st.layers[il]) {
                (m @ Mixer::Gdn { .. }, LayerState::Gdn { conv, s }) => self.gdn(m, conv, s, &xin),
                (m @ Mixer::Attn { .. }, LayerState::Attn { k, v, ix_tail, ix_pooled }) => self.attn(m, k, v, ix_tail, ix_pooled, st.pos, &xin),
                _ => unreachable!(),
            };
            inject(&mut h, &out, &inj);
            let (xin, inj) = l.mlp_hc.mix(&h, e8p);
            let out = self.moe(l, il, &xin);
            inject(&mut h, &out, &inj);
        }
        st.pos += 1;
        let (y, _) = self.out_hc.mix(&h, e8p);
        mv(&self.lm_head, &y, true, e8p)
    }

    fn gdn(&self, m: &Mixer, conv_st: &mut [[f32; 3]], s: &mut [f32], x: &[f32]) -> Vec<f32> {
        let Mixer::Gdn { qkv, z, a, b, out, a_neg, dt_bias, conv, norm } = m else { unreachable!() };
        let e8p = self.e8p();
        let raw = mv(qkv, x, true, e8p);
        let z = mv(z, x, true, e8p);
        let a = mv(a, x, false, e8p);
        let b = mv(b, x, false, e8p);
        // 因果的な深さ方向の畳み込み (幅 4) と silu。conv の重みは [ch, 4] で、最後が現在のトークン
        let mut c = vec![0.0; CONV_DIM];
        for ch in 0..CONV_DIM {
            let w = &conv[ch * 4..][..4];
            let hs = &mut conv_st[ch];
            c[ch] = silu(w[0] * hs[0] + w[1] * hs[1] + w[2] * hs[2] + w[3] * raw[ch]);
            *hs = [hs[1], hs[2], raw[ch]];
        }
        let (q, rest) = c.split_at_mut(KEY_DIM);
        let (k, v) = rest.split_at_mut(KEY_DIM);
        let l2 = |v: &mut [f32], scale: f32| {
            let r = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() + 1e-6).sqrt() * scale;
            v.iter_mut().for_each(|a| *a *= r);
        };
        q.chunks_mut(GDIM).for_each(|q| l2(q, 1.0 / (GDIM as f32).sqrt()));
        k.chunks_mut(GDIM).for_each(|k| l2(k, 1.0));
        let mut o = vec![0.0; VAL_DIM];
        o.par_chunks_mut(GDIM).zip(s.par_chunks_mut(GDIM * GDIM)).enumerate().for_each(|(hv, (o, s))| {
            let hk = hv / (GV_HEADS / GK_HEADS);
            let (q, k, v) = (&q[hk * GDIM..][..GDIM], &k[hk * GDIM..][..GDIM], &v[hv * GDIM..][..GDIM]);
            let decay = (a_neg[hv] * softplus(a[hv] + dt_bias[hv])).exp();
            let beta = sigmoid(b[hv]);
            s.iter_mut().for_each(|x| *x *= decay);
            // kv_mem[j] = sum_i S[i][j] k[i]
            let mut mem = [0f32; GDIM];
            for i in 0..GDIM {
                let row = &s[i * GDIM..][..GDIM];
                mem.iter_mut().zip(row).for_each(|(m, r)| *m += r * k[i]);
            }
            let mut delta = [0f32; GDIM];
            for j in 0..GDIM {
                delta[j] = (v[j] - mem[j]) * beta;
            }
            for i in 0..GDIM {
                let row = &mut s[i * GDIM..][..GDIM];
                row.iter_mut().zip(&delta).for_each(|(r, d)| *r += k[i] * d);
            }
            o.iter_mut().for_each(|x| *x = 0.0);
            for i in 0..GDIM {
                let row = &s[i * GDIM..][..GDIM];
                o.iter_mut().zip(row).for_each(|(o, r)| *o += r * q[i]);
            }
            // gated RMSNorm: 重みはそのまま掛け (1 + w ではない)、出力ゲートは sigmoid
            let r = 1.0 / (o.iter().map(|a| a * a).sum::<f32>() / GDIM as f32 + EPS).sqrt();
            let zz = &z[hv * GDIM..][..GDIM];
            o.iter_mut().zip(norm).zip(zz).for_each(|((o, w), z)| *o = *o * r * w * sigmoid(*z));
        });
        mv(out, &o, true, e8p)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(&self, m: &Mixer, kc: &mut Vec<f32>, vc: &mut Vec<f32>, ix_tail: &mut Vec<f32>, ix_pooled: &mut Vec<f32>, pos: usize, x: &[f32]) -> Vec<f32> {
        let Mixer::Attn { q, k, v, o, q_norm, k_norm, ix_qk, ix_q_norm, ix_k_norm } = m else { unreachable!() };
        let e8p = self.e8p();
        let qg = mv(q, x, true, e8p); // 頭ごとに [query 256, gate 256]
        let mut kk = mv(k, x, true, e8p);
        let vv = mv(v, x, true, e8p);
        let ix = mv(ix_qk, x, true, e8p);
        let mut qs = vec![0.0; N_HEAD * HD];
        for hh in 0..N_HEAD {
            let qn = rms_group(&qg[hh * 2 * HD..][..HD], q_norm, HD);
            qs[hh * HD..][..HD].copy_from_slice(&qn);
            rope_at(&mut qs[hh * HD..][..HD], pos);
        }
        for hh in 0..N_KV {
            let kn = rms_group(&kk[hh * HD..][..HD], k_norm, HD);
            kk[hh * HD..][..HD].copy_from_slice(&kn);
            rope_at(&mut kk[hh * HD..][..HD], pos);
        }
        kc.extend_from_slice(&kk);
        vc.extend_from_slice(&vv);

        // QSA Indexer: 4 トークンごとの raw key 平均 -> k_layernorm -> ブロック先頭位置の RoPE
        ix_tail.extend_from_slice(&ix[IX_NH * IX_HD..][..IX_HD]);
        if ix_tail.len() == IX_BLK * IX_HD {
            let mut mean = [0.0f32; IX_HD];
            for j in 0..IX_BLK {
                let s = &ix_tail[j * IX_HD..][..IX_HD];
                for (m, &v) in mean.iter_mut().zip(s) {
                    *m += v * (1.0 / IX_BLK as f32);
                }
            }
            let mut kn = rms_group(&mean, ix_k_norm, IX_HD);
            rope_at(&mut kn, (pos + 1) - IX_BLK);
            ix_pooled.extend_from_slice(&kn);
            ix_tail.clear();
        }
        let mut iq = vec![0.0; IX_NH * IX_HD];
        for hh in 0..IX_NH {
            let qn = rms_group(&ix[hh * IX_HD..][..IX_HD], ix_q_norm, IX_HD);
            iq[hh * IX_HD..][..IX_HD].copy_from_slice(&qn);
            rope_at(&mut iq[hh * IX_HD..][..IX_HD], pos);
        }

        let n = pos + 1;
        let selected: Option<Vec<usize>> = qsa_select_blocks(&iq, ix_pooled, pos).map(|blks| {
            let n_blk = n / IX_BLK;
            let tail_start = n_blk * IX_BLK;
            let mut toks = Vec::with_capacity(IX_BUDGET + (n - tail_start));
            for b in blks {
                let base = b * IX_BLK;
                toks.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
            }
            toks.extend(tail_start..n);
            toks
        });

        let mut out = vec![0.0; N_HEAD * HD];
        out.par_chunks_mut(HD).enumerate().for_each(|(hh, out)| {
            let kh = hh / (N_HEAD / N_KV);
            let q = &qs[hh * HD..][..HD];
            let scale = 1.0 / (HD as f32).sqrt();
            if let Some(toks) = &selected {
                let mut sc: Vec<f32> =
                    toks.iter().map(|&t| kc[t * N_KV * HD + kh * HD..][..HD].iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                sc.iter_mut().for_each(|s| *s = (*s - mx).exp());
                let sum: f32 = sc.iter().sum();
                for (&t, &p) in toks.iter().zip(&sc) {
                    out.iter_mut().zip(&vc[t * N_KV * HD + kh * HD..][..HD]).for_each(|(o, v)| *o += p / sum * v);
                }
            } else {
                let mut sc: Vec<f32> = (0..n).map(|t| kc[t * N_KV * HD + kh * HD..][..HD].iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                sc.iter_mut().for_each(|s| *s = (*s - mx).exp());
                let sum: f32 = sc.iter().sum();
                for (t, p) in sc.iter().enumerate() {
                    out.iter_mut().zip(&vc[t * N_KV * HD + kh * HD..][..HD]).for_each(|(o, v)| *o += p / sum * v);
                }
            }
            let g = &qg[hh * 2 * HD + HD..][..HD];
            out.iter_mut().zip(g).for_each(|(o, g)| *o *= sigmoid(*g));
        });
        mv(o, &out, true, e8p)
    }

    fn moe(&self, l: &Layer, il: usize, x: &[f32]) -> Vec<f32> {
        let e8p = self.e8p();
        let logits = mv(&l.router, x, false, e8p);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut idx: Vec<usize> = (0..N_EXP).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let top = &idx[..TOP_K];
        let ws: Vec<f32> = top.iter().map(|&e| (logits[e] - mx).exp()).collect();
        let wsum: f32 = ws.iter().sum();
        let mut xr = x.to_vec();
        fwht128(&mut xr);
        let outs: Vec<Vec<f32>> = top
            .par_iter()
            .map(|&e| {
                let ex = &self.pack.experts[il * N_EXP + e];
                let (gb, db) = (D / 256 * crate::strata::sb_bytes(ex.gu), FF / 256 * crate::strata::sb_bytes(ex.dn));
                let w = &ex.body[2 * FF..];
                let mut act = vec![0.0; FF];
                for i in 0..FF {
                    let g = crate::strata::dot_row(ex.gu, &w[i * gb..][..gb], &xr, e8p);
                    let u = crate::strata::dot_row(ex.gu, &w[(FF + i) * gb..][..gb], &xr, e8p);
                    let sxd = crate::strata::f16(u16::from_le_bytes([ex.body[2 * i], ex.body[2 * i + 1]]));
                    act[i] = silu(g) * u / sxd;
                }
                fwht128(&mut act);
                let dn = &ex.body[ex.dn_off..];
                (0..D).map(|r| crate::strata::dot_row(ex.dn, &dn[r * db..][..db], &act, e8p)).collect()
            })
            .collect();
        let mut y = vec![0.0; D];
        for (o, w) in outs.iter().zip(&ws) {
            y.iter_mut().zip(o).for_each(|(y, o)| *y += o * w / wsum);
        }
        // 共有 expert
        let g = mv(&l.sh_gate, x, true, e8p);
        let u = mv(&l.sh_up, x, true, e8p);
        let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let sh = mv(&l.sh_down, &act, true, e8p);
        let sg = sigmoid(l.shared_gate.iter().zip(x).map(|(a, b)| a * b).sum());
        y.iter_mut().zip(&sh).for_each(|(y, s)| *y += sg * s);
        y
    }

    fn ple(&self, p: &Ple, st: &mut State, h: &[f32], tok: u32) -> Vec<f32> {
        let e8p = self.e8p();
        let emb = self.ple_emb(&mut st.ple_ctx, tok);
        let key = rms_group(&mv(&p.key, &emb, true, e8p), &p.norm_key, D);
        let value = mv(&p.value, &emb, true, e8p);
        let q = rms_group(h, &p.norm_query, D);
        let mut gv = vec![0.0; HCD];
        for s in 0..HC {
            let g: f32 = key[s * D..][..D].iter().zip(&q[s * D..][..D]).map(|(a, b)| a * b).sum::<f32>() / (D as f32).sqrt();
            let g = g.abs().max(1e-6).sqrt() * g.signum();
            let sg = sigmoid(g);
            gv[s * D..][..D].iter_mut().zip(&value).for_each(|(o, v)| *o = sg * v);
        }
        let gvn = rms_group(&gv, &p.norm_conv, D);
        // 幅 4、間隔 NGRAM の因果的な畳み込み。履歴は 9 トークン分で、重み k は t - (3-k)*3 のトークンに掛かる
        let hist = &mut st.ple_conv;
        let past = |back: usize, ch: usize| hist[(9 - back) * HCD + ch];
        let mut out = gv.clone();
        for ch in 0..HCD {
            let w = &p.conv[ch * PLE_CONV..][..PLE_CONV];
            let c = w[0] * past(9, ch) + w[1] * past(6, ch) + w[2] * past(3, ch) + w[3] * gvn[ch];
            out[ch] += silu(c);
        }
        hist.copy_within(HCD.., 0);
        hist[8 * HCD..].copy_from_slice(&gvn);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PLE-Q4.gguf の qwen4exp.ple.* に書かれた値と一致する
    #[test]
    fn ple_hash_matches_gguf_metadata() {
        let h = PleHash::new(10_000_000, 1234, 0);
        assert_eq!(h.mult, [23703573157769, 20109073645365, 8052911324071]);
        assert_eq!(h.vocab[..3], [10000019, 10000079, 10000103]);
        assert_eq!(h.vocab[15], 10000339);
        assert_eq!(h.offset[15], 150002747);
    }

    #[test]
    fn rope_at_high_pos_preserves_relative_phase() {
        let mut q0: Vec<f32> = (0..ROPE).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut k0: Vec<f32> = (0..ROPE).map(|i| ((i as f32) * 0.29 + 0.4).cos()).collect();
        let mut q1 = q0.clone();
        let mut k1 = k0.clone();
        let mut q2 = q0.clone();
        let mut k2 = k0.clone();
        rope_at(&mut q0, 0);
        rope_at(&mut k0, 1);
        rope_at(&mut q1, 16_000_000);
        rope_at(&mut k1, 16_000_001);
        rope_at(&mut q2, 1_048_576);
        rope_at(&mut k2, 1_048_577);
        let dot0: f32 = q0.iter().zip(&k0).map(|(a, b)| a * b).sum();
        let dot1: f32 = q1.iter().zip(&k1).map(|(a, b)| a * b).sum();
        let dot2: f32 = q2.iter().zip(&k2).map(|(a, b)| a * b).sum();
        assert!((dot1 - dot0).abs() < 1e-4, "16M relative dot mismatch: dot0={dot0}, dot1={dot1}");
        assert!((dot2 - dot0).abs() < 1e-4, "1M relative dot mismatch: dot0={dot0}, dot2={dot2}");
    }

    #[test]
    fn parse_ctx_len_accepts_suffixes_and_validates_bounds() {
        assert_eq!(parse_ctx_len("2048").unwrap(), 2048);
        assert_eq!(parse_ctx_len("2050").unwrap(), 2052);
        assert_eq!(parse_ctx_len("64k").unwrap(), 65_536);
        assert_eq!(parse_ctx_len("128K").unwrap(), 131_072);
        assert_eq!(parse_ctx_len("1m").unwrap(), 1_048_576);
        assert_eq!(parse_ctx_len("16m").unwrap(), 16_777_216);
        assert!(parse_ctx_len("1024").is_err());
        assert!(parse_ctx_len("32m").is_err());
        assert!(parse_ctx_len("abc").is_err());
    }

    #[test]
    fn qsa_select_blocks_boundary_and_topk() {
        let iq = vec![1.0f32; IX_NH * IX_HD];
        let mut pooled = vec![0.0f32; 600 * IX_HD];
        for b in 0..600 {
            // ブロック番号 b が大きいほどスコアを高くする (ただし b=5 は突出させる)
            let v = if b == 5 { 1000.0 } else { (b as f32) * 0.01 };
            pooled[b * IX_HD] = v;
        }
        // pos=2050 -> n_blk = 512 -> 全ブロック選択 (None)
        assert!(qsa_select_blocks(&iq, &pooled, 2050).is_none());
        // pos=2051 -> n_blk = 513 -> 上位 512 ブロック (最小スコアの b=0 が落ち、b=1..=512 が残る)
        let sel = qsa_select_blocks(&iq, &pooled, 2051).unwrap();
        assert_eq!(sel.len(), IX_TOPK);
        assert!(!sel.contains(&0));
        assert!(sel.contains(&5));
        assert_eq!(sel[0], 1);
        assert_eq!(sel[IX_TOPK - 1], 512);
    }

    #[test]
    fn ple_hash_fastmod_matches_exact_modulo() {
        let h = PleHash::new(10_000_000, 1234, 0);
        // Check edge values (0, 1, d-1, d, d+1, u64::MAX, near-multiples) across all 16 prime vocab sizes
        for head in 0..PLE_HEADS {
            let d = h.vocab[head];
            let r = h.recip[head];
            for &x in &[0u64, 1, d - 1, d, d + 1, 2 * d - 1, 2 * d, u64::MAX - d, u64::MAX - 1, u64::MAX] {
                assert_eq!(fast_mod_u64(x, d, r), x % d, "head={head} d={d} x={x}");
            }
            let mut s = 0x1234_5678_9abc_def0_u64 ^ (head as u64);
            for _ in 0..10_000 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                assert_eq!(fast_mod_u64(s, d, r), s % d);
            }
        }
        // Check PleHash::rows end-to-end against naive modulo
        let mut ctx = [EOS, 42u32];
        for tok in [0u32, 1, 999, EOS, 123456, 248319] {
            let got = h.rows(&ctx, tok);
            let hist = [ctx[0], ctx[1], tok];
            let sh: [u64; NGRAM] = std::array::from_fn(|s| if (2 - s..2).any(|q| hist[q] == EOS) { EOS as u64 } else { hist[2 - s] as u64 });
            let mut exp = [0u64; PLE_HEADS];
            for g in 2..=NGRAM {
                let mut mixed = sh[0].wrapping_mul(h.mult[0]);
                for (&sv, &mv) in sh[1..g].iter().zip(&h.mult[1..g]) {
                    mixed ^= sv.wrapping_mul(mv);
                }
                for hh in 0..8 {
                    let head = (g - 2) * 8 + hh;
                    exp[head] = mixed % h.vocab[head] + h.offset[head];
                }
            }
            assert_eq!(got, exp);
            ctx = [ctx[1], tok];
        }
    }
}
