//! DFly2 の草稿モデル (shisuiki/Qwen4-35B-A3B-DFly2) の RTX 5060 Ti (sm_120) 極限最適化版。
//! - 既定は FP8 E4M3 (ld.global.cs + 2段ソフトパイプライン、補正ループ c_all_e + c_down + c_o = 31.5 MB が 32 MB L2 に常駐し τ=3.28 維持; QWENLING_DFLY_Q4=1 で Q4_32 -140 MB モードも選択可)
//! - HiddenStatesCorrection の c_all [9232, 4096] を前半 (h_n 2048) と後半 (e_n 2048) に線形分解:
//!   前半は全 8 スロットを一括バッチ (Tensor Core)、後半の e0 分は slot 0/1 で共有し、帯域をほぼ半減！
//! - lm_head は既定でフル 2048 次元 1-bit Coarse-to-Fine + 全 288 候補マルチブロック並列 S8_K 厳密再採点 (QWENLING_DFLY_LM=dyn|1|2|exact で切替可)

use super::{Arg, GMixer, Gpu, HIO_DR_Q_IDS, HIO_DR_Q_LEN, HIO_DR_Q_PROBS, HIO_SAMPLE_PARAMS, LM_CANDS_SAMPLE, LM_GRID_SAMPLE, NB, P};
use crate::model::{D, VOCAB};
use cudarc::driver::result;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

const LAYERS: [usize; 4] = [27, 31, 35, 39];
const FF: usize = 6144;
const LM_GRID: usize = 144; // 36 SM x 4
const LM_CANDS: usize = LM_GRID * 2;
const NG32_PAD: usize = VOCAB.div_ceil(32).div_ceil(32) * 32; // 7776 (243 * 32)
const DYN_GRID: usize = NG32_PAD / 32; // 243
const DYN_CANDS: usize = DYN_GRID * 2; // 486
const CALL_ROWS: usize = 9232; // 512+512+4096+2048+2048+16

#[derive(Clone, Copy)]
struct DMat {
    w: P,
    sc: P,
    rows: usize,
    cols: usize,
    is_q4: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LmMode {
    Q1Dyn,
    Q1,
    Q2,
    Exact,
}

struct DLayer {
    in_norm: P,
    qkv: DMat, // [9216, 2048]
    o: DMat,   // [2048, 4096]
    q_norm: P,
    k_norm: P,
    post_norm: P,
    gu: DMat,   // [12288, 2048] (gate/up 交互)
    down: DMat, // [2048, 6144]
}

pub struct Dfly {
    mask: P,
    fus_gate: P,
    enorm: P,
    hnorm: P,
    eh: DMat,
    layers: Vec<DLayer>,
    norm: P,
    // HiddenStatesCorrection
    c_hnorm: P,
    c_enorm: P,
    c_all_h: DMat, // [9232, 2048] 前半 (全 8 スロット一括バッチ)
    c_all_e: DMat, // [9232, 2048] 後半 (e0 は slot 0/1 共有, slot 2..7 のみ逐次 — Q4 で 10.6 MB L2 常駐!)
    c_down: DMat,  // [2048, 2048] (Q4 で 2.4 MB L2 常駐!)
    c_qnorm: P,
    c_o: DMat, // [2048, 4096] (Q4 で 4.7 MB L2 常駐!)
    c_kbnorm: P,
    c_sink: P,
    c_relb: P,
    c_gbias: P,
    // Coarse-to-Fine lm_head
    lm_mode: LmMode,
    lm_dyn_k: usize,
    lm_q: P,
    lm_sc: P,
    // 作業用
    pub(super) drafts: P,
    e0: P,
    cat: P,
    fo: P,
    x: P,
    hn: P,
    qkv_out: P,
    qs: P,
    ao: P,
    act6: P,
    hf: P,
    ep: P,
    call_h: P,   // [NB][9232]
    call_e0: P,  // [9232]
    call_out: P, // [9232]
    cg: P,
    cd: P,
    cq: P,
    kbc: P,
    vbc: P,
    co: P,
    ca: P,
    h1: P,
    h1_rot: P,
    lm_sel_dim: P,
    lm_xq: P,
    lm_qsum: P,
    cand_v: P,
    cand_i: P,
    cand_v_exact: P,
    cand_i_exact: P,
    best: P,
    pub(super) draft_only_graph: Option<(cudarc::driver::CudaGraph, Vec<&'static str>)>,
    pub(super) commit_draft_graph: Option<(cudarc::driver::CudaGraph, Vec<&'static str>)>,
    pub(super) draft_only_sample_graph: Option<(cudarc::driver::CudaGraph, Vec<&'static str>)>,
    pub(super) commit_draft_sample_graph: Option<(cudarc::driver::CudaGraph, Vec<&'static str>)>,
}

fn safetensors(path: &Path) -> HashMap<String, (Vec<usize>, &'static [u8])> {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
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
    fn upload_dmat_async(&self, up: &mut super::Up, tmp_gpu: P, parts: &[(&[usize], &[u8])], interleave_pair: bool, use_q4: bool) -> DMat {
        let cols = parts[0].0[1];
        let rows: usize = parts
            .iter()
            .map(|(s, _)| {
                assert_eq!(s[1], cols);
                s[0]
            })
            .sum();
        let bytes = rows * cols * 2;
        let (slot, buf) = up.acquire_slot();
        if interleave_pair {
            assert_eq!(parts.len(), 2);
            let half = rows / 2;
            let rb = cols * 2;
            let dst_addr = buf.as_mut_ptr() as usize;
            let (p0, p1) = (parts[0].1, parts[1].1);
            (0..half).into_par_iter().for_each(|i| unsafe {
                std::ptr::copy_nonoverlapping(p0.as_ptr().add(i * rb), (dst_addr + (2 * i) * rb) as *mut u8, rb);
                std::ptr::copy_nonoverlapping(p1.as_ptr().add(i * rb), (dst_addr + (2 * i + 1) * rb) as *mut u8, rb);
            });
        } else {
            let mut off = 0usize;
            for &(_, d) in parts {
                buf[off..off + d.len()].copy_from_slice(d);
                off += d.len();
            }
        }
        up.submit_slot(slot, tmp_gpu, bytes);
        if use_q4 {
            let w = up.alloc(rows * (cols / 2));
            let sc = up.alloc(rows * (cols / 32) * 2);
            k!(self, "quant_rows_bf16_q4", rows, 256, 0; tmp_gpu, cols as i32, w, sc);
            DMat { w, sc, rows, cols, is_q4: true }
        } else {
            let w = up.alloc(rows * cols);
            let sc = up.alloc(rows * 4);
            k!(self, "quant_rows_bf16", rows, 256, 0; tmp_gpu, cols as i32, w, sc);
            DMat { w, sc, rows, cols, is_q4: false }
        }
    }

    /// [rows, 4096] の BF16 行列群を、前半 2048 列 (h 側) と後半 2048 列 (e 側) の 2 枚の行列に分割して非同期で載せる
    fn upload_dmat_split_cols_async(&self, up: &mut super::Up, tmp_gpu: P, parts: &[(&[usize], &[u8])], use_q4: bool) -> (DMat, DMat) {
        let rows: usize = parts
            .iter()
            .map(|(s, _)| {
                assert_eq!(s[1], 2 * D);
                s[0]
            })
            .sum();
        let half_b = D * 2;
        let full_b = 2 * half_b;
        let half_total = rows * half_b;

        let (slot_h, buf_h) = up.acquire_slot();
        let mut r_idx = 0usize;
        for &(s, d) in parts {
            for r in 0..s[0] {
                buf_h[r_idx * half_b..][..half_b].copy_from_slice(&d[r * full_b..][..half_b]);
                r_idx += 1;
            }
        }
        up.submit_slot(slot_h, tmp_gpu, half_total);
        let mh = if use_q4 {
            let wh = up.alloc(rows * (D / 2));
            let sch = up.alloc(rows * (D / 32) * 2);
            k!(self, "quant_rows_bf16_q4", rows, 256, 0; tmp_gpu, D as i32, wh, sch);
            DMat { w: wh, sc: sch, rows, cols: D, is_q4: true }
        } else {
            let wh = up.alloc(rows * D);
            let sch = up.alloc(rows * 4);
            k!(self, "quant_rows_bf16", rows, 256, 0; tmp_gpu, D as i32, wh, sch);
            DMat { w: wh, sc: sch, rows, cols: D, is_q4: false }
        };

        let (slot_e, buf_e) = up.acquire_slot();
        let mut r_idx = 0usize;
        for &(s, d) in parts {
            for r in 0..s[0] {
                buf_e[r_idx * half_b..][..half_b].copy_from_slice(&d[r * full_b + half_b..][..half_b]);
                r_idx += 1;
            }
        }
        up.submit_slot(slot_e, tmp_gpu, half_total);
        let me = if use_q4 {
            let we = up.alloc(rows * (D / 2));
            let sce = up.alloc(rows * (D / 32) * 2);
            k!(self, "quant_rows_bf16_q4", rows, 256, 0; tmp_gpu, D as i32, we, sce);
            DMat { w: we, sc: sce, rows, cols: D, is_q4: true }
        } else {
            let we = up.alloc(rows * D);
            let sce = up.alloc(rows * 4);
            k!(self, "quant_rows_bf16", rows, 256, 0; tmp_gpu, D as i32, we, sce);
            DMat { w: we, sc: sce, rows, cols: D, is_q4: false }
        };
        (mh, me)
    }

    fn mv_dmat_n1(&self, m: &DMat, x: P, base: P, y: P) {
        if m.is_q4 {
            k!(self, "mv_q4_n1", m.rows.div_ceil(16), 128, 0; m.w, m.sc, x, base, y, m.rows as i32, m.cols as i32);
        } else {
            k!(self, "mv_fp8_n1", m.rows.div_ceil(16), 128, 0; m.w, m.sc, x, base, y, m.rows as i32, m.cols as i32);
        }
    }

    fn mv_dmat_tc(&self, m: &DMat, x: P, y: P, n: usize, mode: u8) {
        let name = match (m.is_q4, mode) {
            (true, 0) => "mv_q4_tc",
            (true, 1) => "mv_q4_tc_add",
            (true, 2) => "mv_q4_tc_swiglu",
            (false, 0) => "mv_fp8_tc",
            (false, 1) => "mv_fp8_tc_add",
            (false, 2) => "mv_fp8_tc_swiglu",
            _ => unreachable!(),
        };
        k!(self, name, m.rows.div_ceil(32), 256, 0; m.w, m.sc, x, y, m.rows as i32, m.cols as i32, n as i32);
    }

    pub fn load_dfly(&mut self, path: &Path) {
        let t = safetensors(path);
        // 既定は FP8 (草稿採択長 τ=3.28 維持・最高スループット。QWENLING_DFLY_Q4=1 で Q4_32 -140 MB モードへ切替可)
        let use_q4 = std::env::var_os("QWENLING_DFLY_Q4").is_some();
        const MAX_TMP: usize = 12288 * D * 2; // 50.3 MB (gu が最大)
        let mut up = super::Up::new(self.stream.clone(), MAX_TMP);
        let tmp_gpu = unsafe { result::malloc_sync(MAX_TMP) }.expect("DFly2 変換用一時 VRAM を確保できない");
        let get = |name: &str| -> (&[usize], &[u8]) {
            let (s, d) = &t[name];
            (s.as_slice(), *d)
        };
        let vecs = |up: &mut super::Up, name: &str| {
            let v: Vec<f32> = t[name].1.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)).collect();
            up.f32s(&v)
        };
        let layers = (0..4)
            .map(|i| {
                let p = format!("layers.{i}.");
                DLayer {
                    in_norm: vecs(&mut up, &format!("{p}input_layernorm.weight")),
                    qkv: self.upload_dmat_async(
                        &mut up,
                        tmp_gpu,
                        &[
                            get(&format!("{p}self_attn.q_proj.weight")),
                            get(&format!("{p}self_attn.k_proj.weight")),
                            get(&format!("{p}self_attn.v_proj.weight")),
                        ],
                        false,
                        use_q4,
                    ),
                    o: self.upload_dmat_async(&mut up, tmp_gpu, &[get(&format!("{p}self_attn.o_proj.weight"))], false, use_q4),
                    q_norm: vecs(&mut up, &format!("{p}self_attn.q_norm.weight")),
                    k_norm: vecs(&mut up, &format!("{p}self_attn.k_norm.weight")),
                    post_norm: vecs(&mut up, &format!("{p}post_attention_layernorm.weight")),
                    gu: self.upload_dmat_async(
                        &mut up,
                        tmp_gpu,
                        &[get(&format!("{p}mlp.gate_proj.weight")), get(&format!("{p}mlp.up_proj.weight"))],
                        true,
                        use_q4,
                    ),
                    down: self.upload_dmat_async(&mut up, tmp_gpu, &[get(&format!("{p}mlp.down_proj.weight"))], false, use_q4),
                }
            })
            .collect();
        let a = "hidden_correction.attention.";
        let lm_mode = match std::env::var("QWENLING_DFLY_LM").ok().as_deref() {
            Some("dyn") => LmMode::Q1Dyn,
            Some("1") => LmMode::Q1,
            Some("2") => LmMode::Q2,
            Some("exact") => LmMode::Exact,
            _ if std::env::var_os("QWENLING_DFLY_EXACT_LM").is_some() => LmMode::Exact,
            _ => LmMode::Q1, // 既定: フル 2048 次元 1-bit + マルチブロック全 288 候補 S8_K 厳密再採点 (τ=3.28 維持!)
        };
        let lm_dyn_k =
            std::env::var("QWENLING_DFLY_LM_K").ok().and_then(|s| s.parse::<usize>().ok()).map(|k| k.next_multiple_of(32).clamp(128, D)).unwrap_or(640);
        let (lm_q, lm_sc) = match lm_mode {
            LmMode::Q1Dyn => {
                let q1_t = up.alloc(D * NG32_PAD * 4);
                let sc1 = up.alloc(VOCAB * 4);
                k!(self, "build_lm_q1_t", NG32_PAD, 256, 0; self.lm_head.q, self.lm_head.eff, q1_t, sc1, VOCAB as i32, self.lm_head.padded_rows as i32, NG32_PAD as i32);
                (q1_t, sc1)
            }
            LmMode::Q1 if self.lm_mode == super::TargetLmMode::Q1 => (self.lm_q, self.lm_sc),
            LmMode::Q2 if self.lm_mode == super::TargetLmMode::Q2 => (self.lm_q, self.lm_sc),
            LmMode::Q1 => {
                let q1 = up.alloc(VOCAB * (D / 32) * 4);
                let sc1 = up.alloc(VOCAB * 4);
                k!(self, "build_lm_q1", VOCAB, 64, 0; self.lm_head.q, self.lm_head.eff, q1, sc1, VOCAB as i32, self.lm_head.padded_rows as i32);
                (q1, sc1)
            }
            LmMode::Q2 => {
                let q2 = up.alloc(VOCAB * (D / 16) * 4);
                let sc2 = up.alloc(VOCAB * 4);
                k!(self, "build_lm_q2", VOCAB, 128, 0; self.lm_head.q, self.lm_head.eff, q2, sc2, VOCAB as i32, self.lm_head.padded_rows as i32);
                (q2, sc2)
            }
            LmMode::Exact => (0, 0),
        };
        let (c_all_h, c_all_e) = self.upload_dmat_split_cols_async(
            &mut up,
            tmp_gpu,
            &[
                get(&format!("{a}k_blk_proj.weight")),
                get(&format!("{a}v_blk_proj.weight")),
                get(&format!("{a}q_in.weight")),
                get("hidden_correction.gate_proj.weight"),
                get("hidden_correction.up_proj.weight"),
                get(&format!("{a}block_gate.weight")),
            ],
            use_q4,
        );
        let d = Dfly {
            mask: vecs(&mut up, "mask_embedding"),
            fus_gate: vecs(&mut up, "mtp_fusion.gate"),
            enorm: vecs(&mut up, "mtp_fusion.enorm.weight"),
            hnorm: vecs(&mut up, "mtp_fusion.hnorm.weight"),
            eh: self.upload_dmat_async(&mut up, tmp_gpu, &[get("mtp_fusion.eh_proj.weight")], false, use_q4),
            layers,
            norm: vecs(&mut up, "norm.weight"),
            c_hnorm: vecs(&mut up, "hidden_correction.hidden_norm.weight"),
            c_enorm: vecs(&mut up, "hidden_correction.embed_norm.weight"),
            c_all_h,
            c_all_e,
            c_down: self.upload_dmat_async(&mut up, tmp_gpu, &[get("hidden_correction.down_proj.weight")], false, use_q4),
            c_qnorm: vecs(&mut up, &format!("{a}q_norm.weight")),
            c_o: self.upload_dmat_async(&mut up, tmp_gpu, &[get(&format!("{a}o_proj.weight"))], false, use_q4),
            c_kbnorm: vecs(&mut up, &format!("{a}k_blk_norm.weight")),
            c_sink: vecs(&mut up, &format!("{a}block_sink")),
            c_relb: vecs(&mut up, &format!("{a}block_rel_bias")),
            c_gbias: vecs(&mut up, &format!("{a}block_gate_bias")),
            lm_mode,
            lm_dyn_k,
            lm_q,
            lm_sc,
            drafts: up.f4(NB),
            e0: up.f4(D),
            cat: up.f4(2 * D),
            fo: up.f4(D),
            x: up.f4(NB * D),
            hn: up.f4(NB * D),
            qkv_out: up.f4(NB * 9216),
            qs: up.f4(NB * 4096),
            ao: up.f4(NB * 4096),
            act6: up.f4(NB * FF),
            hf: up.f4(NB * D),
            ep: up.f4(D),
            call_h: up.f4(NB * CALL_ROWS),
            call_e0: up.f4(CALL_ROWS),
            call_out: up.f4(CALL_ROWS),
            cg: up.f4(2048),
            cd: up.f4(D),
            cq: up.f4(4096),
            kbc: up.f4(NB * 512),
            vbc: up.f4(NB * 512),
            co: up.f4(4096),
            ca: up.f4(D),
            h1: up.f4(D),
            h1_rot: up.f4(D),
            lm_sel_dim: up.alloc(D * 2),
            lm_xq: up.f4(D / 4),
            lm_qsum: up.f4(1),
            cand_v: up.f4(LM_CANDS_SAMPLE),
            cand_i: up.f4(LM_CANDS_SAMPLE),
            cand_v_exact: up.f4(LM_CANDS_SAMPLE),
            cand_i_exact: up.f4(LM_CANDS_SAMPLE),
            best: up.zeros(8),
            draft_only_graph: None,
            commit_draft_graph: None,
            draft_only_sample_graph: None,
            commit_draft_sample_graph: None,
        };
        self.stream.synchronize().unwrap();
        unsafe { result::free_sync(tmp_gpu) }.unwrap();
        self.vram += up.total;
        drop(up);
        self.dfly = Some(Box::new(d));
    }

    fn mv_dmat_tc16(&self, m: &DMat, x: P, y: P, n: usize, mode: u8) {
        if m.is_q4 {
            self.mv_dmat_tc(m, x, y, n, mode);
            return;
        }
        let name = match mode {
            0 => "mv_fp8_tc16",
            1 => "mv_fp8_tc16_add",
            2 => "mv_fp8_tc16_swiglu",
            _ => unreachable!(),
        };
        k!(self, name, m.rows.div_ceil(16), 128, 0; m.w, m.sc, x, y, m.rows as i32, m.cols as i32, n as i32);
    }

    fn mv_dmat_n1_persist(&self, stream: &cudarc::driver::CudaStream, m: &DMat, x: P, base: P, y: P) {
        let w_bytes = if m.is_q4 { m.rows * (m.cols / 2) } else { m.rows * m.cols };
        let l2 = Some((m.w, w_bytes, cudarc::driver::sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING));
        let name = if m.is_q4 { "mv_q4_n1" } else { "mv_fp8_n1" };
        k_l2!(self, stream, name, m.rows.div_ceil(16), 128, 0, l2; m.w, m.sc, x, base, y, m.rows as i32, m.cols as i32);
    }

    pub(super) fn draft_body(&self, d: &Dfly, anchor_ptr: P, pos_ptr: P, keep_ptr: P, sample: bool) {
        let _ = d.ep;
        let b = &self.b;
        let n = NB;
        // MTPFusion
        k!(self, "embed_one", D / 128, 32, 0; self.embed_dev, anchor_ptr, d.e0);
        k!(self, "select_row", D / 256, 256, 0; b.xin, keep_ptr, d.fo, D as i32);
        k!(self, "rms_group", 1, 256, 0; d.e0, d.enorm, d.cat, D as i32, 1i32);
        k!(self, "rms_group", 1, 256, 0; d.fo, d.hnorm, d.cat + 4 * D as u64, D as i32, 1i32);
        self.mv_dmat_n1(&d.eh, d.cat, 0u64, d.fo);
        k!(self, "dr_init", n * D / 256, 256, 0; d.x, d.e0, d.fo, d.fus_gate, d.mask);

        let is_q8 = self.kv_mode.is_q8();
        let qk_name = if is_q8 { "qk_prep_q8" } else { "qk_prep_bf16" };
        let dr_attn_name = if is_q8 { "dr_attn_q8" } else { "dr_attn_bf16" };
        let dr_cattn_name = if is_q8 { "dr_cattn_q8" } else { "dr_cattn_bf16" };

        for (l, &tl) in d.layers.iter().zip(&LAYERS) {
            let GMixer::Attn { kc, vc, ks, vs, last_sel, .. } = &self.layers[tl].mixer else { unreachable!("層 {tl} は全注意ではない") };
            k!(self, "rms_group", n, 256, 0; d.x, l.in_norm, d.hn, D as i32, 1i32);
            self.mv_dmat_tc16(&l.qkv, d.hn, d.qkv_out, n, 0);
            k!(self, qk_name, (18, n), 256, 0; d.qkv_out, l.q_norm, l.k_norm, 0u64, d.qs, *kc, *vc, *ks, *vs, 0u64, pos_ptr, 9216i32);
            k!(self, dr_attn_name, (16, n), 256, 0; d.qs, *kc, *vc, *ks, *vs, d.qkv_out, *last_sel, keep_ptr, d.ao, pos_ptr, n as i32);
            self.mv_dmat_tc16(&l.o, d.ao, d.x, n, 1);
            k!(self, "rms_group", n, 256, 0; d.x, l.post_norm, d.hn, D as i32, 1i32);
            self.mv_dmat_tc16(&l.gu, d.hn, d.act6, n, 2);
            self.mv_dmat_tc16(&l.down, d.act6, d.x, n, 1);
        }
        k!(self, "rms_group", n, 256, 0; d.x, d.norm, d.hf, D as i32, 1i32);

        // HiddenStatesCorrection 前半 (8 スロット一括 c_all_h) と slot 0/1 共通 c_all_e(e0) を 2 ストリーム並列実行！
        self.fork_join(
            |s| {
                k!(s, "rms_group", n, 256, 0; d.hf, d.c_hnorm, d.hn, D as i32, 1i32);
                s.mv_dmat_tc16(&d.c_all_h, d.hn, d.call_h, n, 0);
            },
            |s, s2| {
                k_on!(s, s2, "rms_group", 1, 256, 0; d.e0, d.c_enorm, d.cat, D as i32, 1i32);
                s.mv_dmat_n1_persist(s2, &d.c_all_e, d.cat, 0u64, d.call_e0);
            },
        );

        let stream_prop = cudarc::driver::sys::CUaccessProperty::CU_ACCESS_PROPERTY_STREAMING;
        let persist_prop = cudarc::driver::sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING;
        let lm_q1_l2 = Some((d.lm_q, VOCAB * (D / 32) * 4, stream_prop));
        let lm_q2_l2 = Some((d.lm_q, VOCAB * (D / 16) * 4, stream_prop));
        let cd_l2 = Some((d.c_down.w, d.c_down.rows * d.c_down.cols, persist_prop));

        let GMixer::Attn { kc, vc, ks, vs, last_sel, .. } = &self.layers[LAYERS[3]].mixer else { unreachable!() };
        for slot in 0..n {
            let hk = d.hf + (slot * D * 4) as u64;
            let ch_slot = d.call_h + (slot * CALL_ROWS * 4) as u64;
            if slot == 0 {
                k!(self, "add2", 5120usize.div_ceil(256), 256, 0; d.call_out, ch_slot, d.call_e0, 5120i32);
                k!(self, "dr_qk", 18, 256, 0; d.call_out, d.cq, d.kbc, d.vbc, d.c_qnorm, d.c_kbnorm, 0i32, pos_ptr);
                continue;
            }
            if slot == 1 {
                k!(self, "add2", CALL_ROWS.div_ceil(256), 256, 0; d.call_out, ch_slot, d.call_e0, CALL_ROWS as i32);
            } else {
                k!(self, "embed_one_rms", 1usize, 256, 0; self.embed_dev, d.drafts + ((slot - 2) * 4) as u64, d.c_enorm, d.cat);
                self.mv_dmat_n1_persist(&self.stream, &d.c_all_e, d.cat, ch_slot, d.call_out);
            }
            // Attention 経路 (dr_qk -> dr_cattn) と MLP 経路 (swiglu + c_down) を 2 ストリーム完全並列実行！
            self.fork_join(
                |s| {
                    k!(s, "dr_qk", 18, 256, 0; d.call_out, d.cq, d.kbc, d.vbc, d.c_qnorm, d.c_kbnorm, slot as i32, pos_ptr);
                    k!(s, dr_cattn_name, 16, 256, 0; d.cq, *kc, *vc, *ks, *vs, *last_sel, keep_ptr, pos_ptr, d.kbc, d.vbc, slot as i32, d.c_sink, d.c_relb, d.call_out + 9216 * 4, d.c_gbias, d.co);
                },
                |s, s2| {
                    if d.c_down.is_q4 {
                        k_on!(s, s2, "swiglu", 2048 / 256, 256, 0; d.call_out + 5120 * 4, d.call_out + 7168 * 4, d.cg, 2048i32);
                        s.mv_dmat_n1_persist(s2, &d.c_down, d.cg, 0u64, d.cd);
                    } else {
                        k_l2!(s, s2, "mv_fp8_n1_in_swiglu", d.c_down.rows.div_ceil(16), 128, 0, cd_l2;
                            d.c_down.w, d.c_down.sc, d.call_out + 5120 * 4, d.call_out + 7168 * 4, 0u64, d.cd, d.c_down.rows as i32, d.c_down.cols as i32);
                    }
                },
            );
            if d.c_o.is_q4 {
                self.mv_dmat_n1(&d.c_o, d.co, 0u64, d.ca);
                k!(self, "add3", D / 256, 256, 0; d.h1, hk, d.cd, d.ca, D as i32);
            } else {
                k!(self, "mv_fp8_n1_add2", d.c_o.rows.div_ceil(16), 128, 0; d.c_o.w, d.c_o.sc, d.co, hk, d.cd, d.h1, d.c_o.rows as i32, d.c_o.cols as i32);
            }
            let out_slot = d.drafts + ((slot - 1) * 4) as u64;
            if sample {
                let params_ptr = self.hio_dev + HIO_SAMPLE_PARAMS as u64;
                let q_len_ptr = self.hio_dev + HIO_DR_Q_LEN as u64;
                let q_ids_ptr = self.hio_dev + HIO_DR_Q_IDS as u64;
                let q_probs_ptr = self.hio_dev + HIO_DR_Q_PROBS as u64;
                match d.lm_mode {
                    LmMode::Q1Dyn => {
                        k!(self, "quant_x_lm_dyn", 1, 512, 0; d.h1, d.h1_rot, d.lm_sel_dim, d.lm_xq, d.lm_qsum, d.lm_dyn_k as i32);
                        k!(self, "lm_q1_dyn_topk", DYN_GRID, 128, 0; d.lm_q, d.lm_sc, d.lm_sel_dim, d.lm_xq, d.lm_qsum, d.cand_v, d.cand_i, VOCAB as i32, NG32_PAD as i32, d.lm_dyn_k as i32);
                        k!(self, "lm_s8k_rescore_write", (DYN_CANDS.div_ceil(16), 1usize), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, d.h1_rot, d.cand_v, d.cand_i, DYN_CANDS as i32, d.cand_v_exact, d.cand_i_exact, 0i32);
                        k!(self, "gpu_sample_cands", 1usize, 256, 0; d.cand_v_exact, d.cand_i_exact, DYN_CANDS as i32, params_ptr, slot as i32, out_slot, q_len_ptr, q_ids_ptr, q_probs_ptr, LM_CANDS_SAMPLE as i32);
                    }
                    LmMode::Q1 => {
                        k!(self, "quant_x_lm_bp6", 1, 512, 0; d.h1, d.h1_rot, d.lm_xq, d.lm_qsum);
                        k_l2!(self, &self.stream, "lm_q1_topk", LM_GRID_SAMPLE, 256, 0, lm_q1_l2; d.lm_q, d.lm_sc, d.lm_xq, d.lm_qsum, d.cand_v, d.cand_i, VOCAB as i32);
                        k!(self, "lm_s8k_rescore_write", (LM_CANDS_SAMPLE.div_ceil(16), 1usize), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, d.h1_rot, d.cand_v, d.cand_i, LM_CANDS_SAMPLE as i32, d.cand_v_exact, d.cand_i_exact, 0i32);
                        k!(self, "gpu_sample_cands", 1usize, 256, 0; d.cand_v_exact, d.cand_i_exact, LM_CANDS_SAMPLE as i32, params_ptr, slot as i32, out_slot, q_len_ptr, q_ids_ptr, q_probs_ptr, LM_CANDS_SAMPLE as i32);
                    }
                    LmMode::Q2 => {
                        k!(self, "quant_x_lm", 1, 512, 0; d.h1, d.h1_rot, d.lm_xq, d.lm_qsum);
                        k_l2!(self, &self.stream, "lm_q2_topk", LM_GRID_SAMPLE, 256, 0, lm_q2_l2; d.lm_q, d.lm_sc, d.lm_xq, d.lm_qsum, d.cand_v, d.cand_i, VOCAB as i32);
                        k!(self, "lm_s8k_rescore_write", (LM_CANDS_SAMPLE.div_ceil(16), 1usize), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, d.h1_rot, d.cand_v, d.cand_i, LM_CANDS_SAMPLE as i32, d.cand_v_exact, d.cand_i_exact, 0i32);
                        k!(self, "gpu_sample_cands", 1usize, 256, 0; d.cand_v_exact, d.cand_i_exact, LM_CANDS_SAMPLE as i32, params_ptr, slot as i32, out_slot, q_len_ptr, q_ids_ptr, q_probs_ptr, LM_CANDS_SAMPLE as i32);
                    }
                    LmMode::Exact => {
                        k!(self, "fwht", D / 128, 32, 0; d.h1, d.h1_rot);
                        k!(self, "mv_s8k_n1_lm", 288usize, 256, 0; self.lm_head.q, self.lm_head.eff, d.h1_rot, 0u64, d.best, self.lm_head.logical_rows as i32, self.lm_head.padded_rows as i32, D as i32);
                        k!(self, "dfly_write_greedy_q", 1usize, 32, 0; d.best, slot as i32, out_slot, q_len_ptr, q_ids_ptr, q_probs_ptr, LM_CANDS_SAMPLE as i32);
                    }
                }
            } else {
                match d.lm_mode {
                    LmMode::Q1Dyn => {
                        k!(self, "quant_x_lm_dyn", 1, 512, 0; d.h1, d.h1_rot, d.lm_sel_dim, d.lm_xq, d.lm_qsum, d.lm_dyn_k as i32);
                        k!(self, "lm_q1_dyn_topk", DYN_GRID, 128, 0; d.lm_q, d.lm_sc, d.lm_sel_dim, d.lm_xq, d.lm_qsum, d.cand_v, d.cand_i, VOCAB as i32, NG32_PAD as i32, d.lm_dyn_k as i32);
                        k!(self, "lm_s8k_rescore_mt", (DYN_CANDS.div_ceil(16), 1usize), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, d.h1_rot, d.cand_v, d.cand_i, DYN_CANDS as i32, d.best);
                        k!(self, "unpack_argmax", 1, 32, 0; d.best, out_slot, 1i32);
                    }
                    LmMode::Q1 => {
                        k!(self, "quant_x_lm_bp6", 1, 512, 0; d.h1, d.h1_rot, d.lm_xq, d.lm_qsum);
                        k_l2!(self, &self.stream, "lm_q1_topk", LM_GRID, 256, 0, lm_q1_l2; d.lm_q, d.lm_sc, d.lm_xq, d.lm_qsum, d.cand_v, d.cand_i, VOCAB as i32);
                        k!(self, "lm_s8k_rescore_mt", (LM_CANDS.div_ceil(16), 1usize), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, d.h1_rot, d.cand_v, d.cand_i, LM_CANDS as i32, d.best);
                        k!(self, "unpack_argmax", 1, 32, 0; d.best, out_slot, 1i32);
                    }
                    LmMode::Q2 => {
                        k!(self, "quant_x_lm", 1, 512, 0; d.h1, d.h1_rot, d.lm_xq, d.lm_qsum);
                        k_l2!(self, &self.stream, "lm_q2_topk", LM_GRID, 256, 0, lm_q2_l2; d.lm_q, d.lm_sc, d.lm_xq, d.lm_qsum, d.cand_v, d.cand_i, VOCAB as i32);
                        k!(self, "lm_s8k_rescore_mt", (LM_CANDS.div_ceil(16), 1usize), 256, 0; self.lm_head.q, self.lm_head.eff, self.lm_head.padded_rows as i32, d.h1_rot, d.cand_v, d.cand_i, LM_CANDS as i32, d.best);
                        k!(self, "unpack_argmax", 1, 32, 0; d.best, out_slot, 1i32);
                    }
                    LmMode::Exact => {
                        k!(self, "fwht", D / 128, 32, 0; d.h1, d.h1_rot);
                        k!(self, "mv_s8k_n1_lm", 288usize, 256, 0; self.lm_head.q, self.lm_head.eff, d.h1_rot, 0u64, d.best, self.lm_head.logical_rows as i32, self.lm_head.padded_rows as i32, D as i32);
                        k!(self, "unpack_argmax", 1, 32, 0; d.best, out_slot, 1i32);
                    }
                }
            }
        }
    }
}
