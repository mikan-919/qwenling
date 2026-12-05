//! DFly2 の草稿モデル (shisuiki/Qwen4-35B-A3B-DFly2)。1回で 7 トークンを草稿し、本体が 8 行まとめて検証する (貪欲法なので出力は本体だけの場合と同じ)。
//!
//! 4 層の decoder は、本体の全注意層 27/31/35/39 の KV キャッシュ (位置 0..pos-1) と、草稿ブロック 8 枠の自分の k/v を見る。
//! 自分の k/v は本体の KV キャッシュの位置 pos..pos+7 (まだ空いている行) に書いておき、1回の注意で両方を見る。直後の検証がその行を正しい値で上書きする。
//! そのあと HiddenStatesCorrection を枠ごとに順に通し、本体の lm_head で 1 語ずつ決める。
//! 文脈は 2048 トークン以下で使うので、QSA の選択 (上位 2048) は全位置と同じになる。

use super::{Arg, GMixer, Gpu, M, NB};
use crate::model::D;
use crate::strata::Mat;
use std::collections::HashMap;
use std::path::Path;

const LAYERS: [usize; 4] = [27, 31, 35, 39];
const FF: usize = 6144;

struct DLayer {
    in_norm: u64,
    q: M,
    k: M,
    v: M,
    o: M,
    q_norm: u64,
    k_norm: u64,
    post_norm: u64,
    gate: M,
    up: M,
    down: M,
}

pub struct Dfly {
    embed: M,
    mask: u64,
    fus_gate: u64,
    enorm: u64,
    hnorm: u64,
    eh: M,
    layers: Vec<DLayer>,
    norm: u64,
    // HiddenStatesCorrection
    c_hnorm: u64,
    c_enorm: u64,
    c_gate: M,
    c_up: M,
    c_down: M,
    c_qin: M,
    c_qnorm: u64,
    c_o: M,
    c_kb: M,
    c_vb: M,
    c_kbnorm: u64,
    c_sink: u64,
    c_relb: u64,
    c_bgate: M,
    c_gbias: u64,
    // 作業用
    par: u64, // i32 [anchor, pos]
    drafts: u64, // i32 [NB - 1]
    e0: u64,
    cat: u64,
    fo: u64,
    x: u64,
    hn: u64,
    qg: u64,
    kd: u64,
    vd: u64,
    qs: u64,
    ao: u64,
    tt: u64,
    g6: u64,
    u6: u64,
    hf: u64,
    ep: u64,
    cg: u64,
    cu: u64,
    cd: u64,
    cq: u64,
    kraw: u64,
    kbc: u64,
    vbc: u64,
    bg: u64,
    co: u64,
    ca: u64,
    h1: u64,
    graph: Option<cudarc::driver::CudaGraph>,
}

/// safetensors (BF16) を読む。名前 -> (形, バイト列)
fn safetensors(path: &Path) -> HashMap<String, (Vec<usize>, &'static [u8])> {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    // SAFETY: 読み取り専用で、実行中に書き換えられない前提
    let map: &'static memmap2::Mmap = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&file) }.unwrap()));
    let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&map[8..8 + n]).unwrap();
    let data = &map[8 + n..];
    head.as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| *k != "__metadata__")
        .map(|(k, v)| {
            assert_eq!(v["dtype"], "BF16", "{k}");
            let shape = v["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
            let o = v["data_offsets"].as_array().unwrap();
            (k.clone(), (shape, &data[o[0].as_u64().unwrap() as usize..o[1].as_u64().unwrap() as usize]))
        })
        .collect()
}

impl Gpu {
    /// DFly2 の重み (model.safetensors) を VRAM に載せる。本体の埋め込みも VRAM に置く
    pub fn load_dfly(&mut self, path: &Path) {
        let t = safetensors(path);
        let mut up = super::Up { stream: self.stream.clone(), total: 0 };
        let mat = |up: &mut super::Up, name: &str| {
            let (s, d) = &t[name];
            M { p: up.bytes(d), code: 0, rows: s[0], cols: s[1] }
        };
        let vecs = |up: &mut super::Up, name: &str| {
            let v: Vec<f32> = t[name].1.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
            up.f32s(&v)
        };
        let embed = match self.w.embed {
            Mat::Sk { code, rows, cols, data } => M { p: up.bytes(data), code: code as i32, rows, cols },
            Mat::Bf16 { .. } => panic!("BF16 の埋め込みは未対応"),
        };
        let layers = (0..4)
            .map(|i| {
                let p = format!("layers.{i}.");
                DLayer {
                    in_norm: vecs(&mut up, &format!("{p}input_layernorm.weight")),
                    q: mat(&mut up, &format!("{p}self_attn.q_proj.weight")),
                    k: mat(&mut up, &format!("{p}self_attn.k_proj.weight")),
                    v: mat(&mut up, &format!("{p}self_attn.v_proj.weight")),
                    o: mat(&mut up, &format!("{p}self_attn.o_proj.weight")),
                    q_norm: vecs(&mut up, &format!("{p}self_attn.q_norm.weight")),
                    k_norm: vecs(&mut up, &format!("{p}self_attn.k_norm.weight")),
                    post_norm: vecs(&mut up, &format!("{p}post_attention_layernorm.weight")),
                    gate: mat(&mut up, &format!("{p}mlp.gate_proj.weight")),
                    up: mat(&mut up, &format!("{p}mlp.up_proj.weight")),
                    down: mat(&mut up, &format!("{p}mlp.down_proj.weight")),
                }
            })
            .collect();
        let a = "hidden_correction.attention.";
        let d = Dfly {
            embed,
            mask: vecs(&mut up, "mask_embedding"),
            fus_gate: vecs(&mut up, "mtp_fusion.gate"),
            enorm: vecs(&mut up, "mtp_fusion.enorm.weight"),
            hnorm: vecs(&mut up, "mtp_fusion.hnorm.weight"),
            eh: mat(&mut up, "mtp_fusion.eh_proj.weight"),
            layers,
            norm: vecs(&mut up, "norm.weight"),
            c_hnorm: vecs(&mut up, "hidden_correction.hidden_norm.weight"),
            c_enorm: vecs(&mut up, "hidden_correction.embed_norm.weight"),
            c_gate: mat(&mut up, "hidden_correction.gate_proj.weight"),
            c_up: mat(&mut up, "hidden_correction.up_proj.weight"),
            c_down: mat(&mut up, "hidden_correction.down_proj.weight"),
            c_qin: mat(&mut up, &format!("{a}q_in.weight")),
            c_qnorm: vecs(&mut up, &format!("{a}q_norm.weight")),
            c_o: mat(&mut up, &format!("{a}o_proj.weight")),
            c_kb: mat(&mut up, &format!("{a}k_blk_proj.weight")),
            c_vb: mat(&mut up, &format!("{a}v_blk_proj.weight")),
            c_kbnorm: vecs(&mut up, &format!("{a}k_blk_norm.weight")),
            c_sink: vecs(&mut up, &format!("{a}block_sink")),
            c_relb: vecs(&mut up, &format!("{a}block_rel_bias")),
            c_bgate: mat(&mut up, &format!("{a}block_gate.weight")),
            c_gbias: vecs(&mut up, &format!("{a}block_gate_bias")),
            par: up.f4(2),
            drafts: up.f4(NB),
            e0: up.f4(D),
            cat: up.f4(2 * D),
            fo: up.f4(D),
            x: up.f4(NB * D),
            hn: up.f4(NB * D),
            qg: up.f4(NB * 8192),
            kd: up.f4(NB * 512),
            vd: up.f4(NB * 512),
            qs: up.f4(NB * 4096),
            ao: up.f4(NB * 4096),
            tt: up.f4(NB * D),
            g6: up.f4(NB * FF),
            u6: up.f4(NB * FF),
            hf: up.f4(NB * D),
            ep: up.f4(D),
            cg: up.f4(2048),
            cu: up.f4(2048),
            cd: up.f4(D),
            cq: up.f4(4096),
            kraw: up.f4(512),
            kbc: up.f4(NB * 512),
            vbc: up.f4(NB * 512),
            bg: up.f4(16),
            co: up.f4(4096),
            ca: up.f4(D),
            h1: up.f4(D),
            graph: None,
        };
        self.vram += up.total;
        self.dfly = Some(Box::new(d));
    }

    /// 位置 pos に置く anchor (本体が最後に出した語) に続く NB - 1 語を草稿する。
    /// 直前の run と commit が済んでいて、b.xin の採った最後の行が位置 pos - 1 の hyper_connection_mixer の出力であること
    pub fn draft(&mut self, anchor: u32) -> Vec<u32> {
        assert!(self.pos + NB <= crate::model::MAX_CTX);
        let mut d = self.dfly.take().expect("DFly2 を読み込んでいない");
        self.htod(d.par, &[anchor as i32, self.pos as i32]);
        let mut g = d.graph.take();
        self.replay(&mut g, |s| s.draft_body(&d));
        d.graph = g;
        let v = self.dtoh::<i32>(d.drafts, NB - 1);
        self.dfly = Some(d);
        v.into_iter().map(|v| v as u32).collect()
    }

    /// 埋め込みの行 (ids の先頭) を out [D] に書く
    fn embed_dev(&self, d: &Dfly, ids: u64, out: u64) {
        k!(self, "embed_rows", (1, D / 256), 32; d.embed.p, d.embed.code, ids, out, D, self.e8p);
        k!(self, "fwht", D / 128, 128; out, out);
    }

    fn draft_body(&self, d: &Dfly) {
        let b = &self.b;
        let pos = d.par + 4;
        let n = NB;
        // MTPFusion: 枠 0 = e + eh_proj([enorm(e), hnorm(h)]) * gate
        self.embed_dev(d, d.par, d.e0);
        k!(self, "select_row", D / 256, 256; b.xin, b.keep, d.fo, D);
        k!(self, "rms_group", 1, 256; d.e0, d.enorm, d.cat, D, 1);
        k!(self, "rms_group", 1, 256; d.fo, d.hnorm, d.cat + 4 * D as u64, D, 1);
        self.mv(&d.eh, d.cat, d.fo, false, 1);
        k!(self, "dr_init", n * D / 256, 256; d.x, d.e0, d.fo, d.fus_gate, d.mask);
        for (l, &tl) in d.layers.iter().zip(&LAYERS) {
            let GMixer::Attn { kc, vc, .. } = &self.layers[tl].mixer else { unreachable!("層 {tl} は全注意ではない") };
            k!(self, "rms_group", n, 256; d.x, l.in_norm, d.hn, D, 1);
            self.mv(&l.q, d.hn, d.qg, false, n);
            self.mv(&l.k, d.hn, d.kd, false, n);
            self.mv(&l.v, d.hn, d.vd, false, n);
            k!(self, "qk_prep", (18, n), 256; d.qg, d.kd, d.vd, l.q_norm, l.k_norm, d.qs, *kc, *vc, pos);
            k!(self, "attn", (16, n), 256; d.qs, *kc, *vc, d.qg, d.ao, pos, n);
            self.mv(&l.o, d.ao, d.tt, false, n);
            k!(self, "add", n * D / 256, 256; d.x, d.tt, n * D);
            k!(self, "rms_group", n, 256; d.x, l.post_norm, d.hn, D, 1);
            self.mv(&l.gate, d.hn, d.g6, false, n);
            self.mv(&l.up, d.hn, d.u6, false, n);
            k!(self, "swiglu", n * FF / 256, 256; d.g6, d.u6, d.g6, n * FF);
            self.mv(&l.down, d.g6, d.tt, false, n);
            k!(self, "add", n * D / 256, 256; d.x, d.tt, n * D);
        }
        k!(self, "rms_group", n, 256; d.x, d.norm, d.hf, D, 1);
        // HiddenStatesCorrection を枠ごとに。枠 0 はブロック内の k/v を作るだけ
        let GMixer::Attn { kc, vc, .. } = &self.layers[LAYERS[3]].mixer else { unreachable!() };
        for slot in 0..n {
            let hk = d.hf + (slot * D * 4) as u64;
            let ep = if slot < 2 { d.e0 } else { d.ep };
            if slot >= 2 {
                self.embed_dev(d, d.drafts + ((slot - 2) * 4) as u64, d.ep);
            }
            k!(self, "rms_group", 1, 256; hk, d.c_hnorm, d.cat, D, 1);
            k!(self, "rms_group", 1, 256; ep, d.c_enorm, d.cat + 4 * D as u64, D, 1);
            self.mv(&d.c_kb, d.cat, d.kraw, false, 1);
            self.mv(&d.c_vb, d.cat, d.vbc + (slot * 512 * 4) as u64, false, 1);
            self.mv(&d.c_qin, d.cat, d.cq, false, 1);
            k!(self, "dr_qk", 18, 256; d.cq, d.kraw, d.kbc, d.c_qnorm, d.c_kbnorm, slot, pos);
            if slot == 0 {
                continue;
            }
            self.mv(&d.c_gate, d.cat, d.cg, false, 1);
            self.mv(&d.c_up, d.cat, d.cu, false, 1);
            k!(self, "swiglu", 2048 / 256, 256; d.cg, d.cu, d.cg, 2048usize);
            self.mv(&d.c_down, d.cg, d.cd, false, 1);
            self.mv(&d.c_bgate, d.cat, d.bg, false, 1);
            k!(self, "dr_cattn", 16, 256; d.cq, *kc, *vc, pos, d.kbc, d.vbc, slot, d.c_sink, d.c_relb, d.bg, d.c_gbias, d.co);
            self.mv(&d.c_o, d.co, d.ca, false, 1);
            k!(self, "add3", D / 256, 256; d.h1, hk, d.cd, d.ca, D);
            self.mv(&self.lm_head, d.h1, b.logits, true, 1);
            k!(self, "argmax", 1, 1024; b.logits, d.drafts + ((slot - 1) * 4) as u64);
        }
    }
}
