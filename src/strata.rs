//! Qwen4-35B-A3B の `.strata` v1.1 (Compact / Balanced / Ultra) を読む。
//! 形式は Strata (MIT) の terminal/tools/qwen4_strata_reader.py と engine/src/q4lite/q4_codec.hpp, q4_moe_cpu.cpp に合わせている。
//! 密な行列の多くは K 軸を 128 ごとに正規化 Hadamard で回した W·H で保存されている。W x = (W H)(H x) なので、入力に fwht128 をかけて掛ける。

use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub fn sb_bytes(code: u8) -> usize {
    match code {
        1 => 58,
        2 | 7 => 70,
        3 => 102,
        4 => 134,
        5 => 166,
        6 => 198,
        8 => 262,
        _ => panic!("未対応の S_K 形式 {code}"),
    }
}

fn code_of(fmt: &str) -> Option<u8> {
    Some(match fmt {
        "S1.5" => 1,
        "S2_K" => 2,
        "S3_K" => 3,
        "S4_K" => 4,
        "S5_K" => 5,
        "S6_K" => 6,
        "S2_E8P" => 7,
        "S8_K" => 8,
        _ => return None,
    })
}

pub fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 & 0x8000) << 16, (h as u32 >> 10) & 31, h as u32 & 0x3ff);
    let mag = match e {
        0 => m as f32 * f32::powi(2.0, -24),
        31 => f32::from_bits(0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    f32::from_bits(mag.to_bits() | s)
}

/// E8P の 256x8 の大きさの表。q4_codec.hpp の build_e8p_codebook と同じ順に作る
fn e8p_codebook() -> Vec<[u8; 8]> {
    let mut t = vec![[0u8; 8]];
    let comb = |n: usize, k: usize| -> Vec<Vec<usize>> {
        fn go(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if cur.len() == k {
                out.push(cur.clone());
                return;
            }
            for i in start..n {
                cur.push(i);
                go(i + 1, n, k, cur, out);
                cur.pop();
            }
        }
        let mut out = vec![];
        go(0, n, k, &mut vec![], &mut out);
        out
    };
    let with = |base: u8, pos: &[usize], val: u8| {
        let mut v = [base; 8];
        pos.iter().for_each(|&p| v[p] = val);
        v
    };
    t.extend(comb(8, 2).iter().map(|c| with(0, c, 2)));
    t.push([1; 8]);
    t.extend((0..8).map(|a| with(0, &[a], 4)));
    t.extend(comb(8, 4).iter().map(|c| with(0, c, 2)));
    t.extend((0..8).map(|a| with(1, &[a], 3)));
    t.extend(comb(8, 6).iter().map(|c| with(0, c, 2)));
    t.extend(comb(8, 2).iter().map(|c| with(1, c, 3)));
    for p4 in 0..8 {
        let rem: Vec<usize> = (0..8).filter(|&i| i != p4).collect();
        for c in comb(7, 2) {
            let (a, b) = (rem[c[0]], rem[c[1]]);
            if (p4 + a + b) % 2 == 0 {
                let mut v = with(0, &[a, b], 2);
                v[p4] = 4;
                t.push(v);
            }
        }
    }
    assert_eq!(t.len(), 256, "E8P の表は 256 行");
    t
}

/// 1 super-block (256 要素) を q と、64 要素ごとの倍率 eff に展開する。重みは (q - half) * eff
#[inline]
fn sb_decode(code: u8, b: &[u8], e8p: &[[u8; 8]], q: &mut [f32; 256]) -> [f32; 4] {
    let d = f16(u16::from_le_bytes([b[0], b[1]]));
    let eff = [0, 1, 2, 3].map(|g| d * (b[2 + g] as f32 / 255.0));
    let p = &b[6..];
    match code {
        1 => {
            for (i, q) in q.iter_mut().enumerate() {
                let mut v = p[i / 5] as u32;
                for _ in 0..i % 5 {
                    v /= 3;
                }
                *q = (v % 3) as f32 - 1.0;
            }
        }
        2 => (0..256).for_each(|i| q[i] = ((p[i >> 2] >> (2 * (i & 3))) & 3) as f32 - 1.5),
        3 => (0..256).for_each(|i| q[i] = (((p[i >> 2] >> (2 * (i & 3))) & 3) | (((p[64 + (i >> 3)] >> (i & 7)) & 1) << 2)) as f32 - 3.5),
        4 => (0..256).for_each(|i| q[i] = ((p[i >> 1] >> (4 * (i & 1))) & 15) as f32 - 7.5),
        5 => (0..256).for_each(|i| q[i] = (((p[i >> 1] >> (4 * (i & 1))) & 15) | (((p[128 + (i >> 3)] >> (i & 7)) & 1) << 4)) as f32 - 15.5),
        6 => (0..256).for_each(|i| q[i] = (((p[i >> 1] >> (4 * (i & 1))) & 15) | (((p[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4)) as f32 - 31.5),
        7 => {
            for l in 0..32 {
                let (idx, sg) = (p[2 * l] as usize, p[2 * l + 1]);
                for j in 0..8 {
                    let m = e8p[idx][j] as f32;
                    q[8 * l + j] = if (sg >> j) & 1 == 1 { -m } else { m };
                }
            }
        }
        8 => (0..256).for_each(|i| q[i] = p[i] as i8 as f32),
        _ => unreachable!(),
    }
    eff
}

/// S_K の行と x の内積
pub fn dot_row(code: u8, row: &[u8], x: &[f32], e8p: &[[u8; 8]]) -> f32 {
    let sbb = sb_bytes(code);
    let mut q = [0f32; 256];
    let mut acc = 0f32;
    for (s, xs) in x.as_chunks::<256>().0.iter().enumerate() {
        let eff = sb_decode(code, &row[s * sbb..][..sbb], e8p, &mut q);
        for g in 0..4 {
            let mut t = 0f32;
            for i in 0..64 {
                t += q[g * 64 + i] * xs[g * 64 + i];
            }
            acc += eff[g] * t;
        }
    }
    acc
}

pub fn decode_row(code: u8, row: &[u8], out: &mut [f32], e8p: &[[u8; 8]]) {
    let sbb = sb_bytes(code);
    let mut q = [0f32; 256];
    for (s, o) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let eff = sb_decode(code, &row[s * sbb..][..sbb], e8p, &mut q);
        (0..256).for_each(|i| o[i] = q[i] * eff[i / 64]);
    }
}

/// 128 要素ごとの正規化 Walsh-Hadamard 変換 (Sylvester 順)。自分自身が逆変換
pub fn fwht128(x: &mut [f32]) {
    for v in x.as_chunks_mut::<128>().0 {
        let mut h = 1;
        while h < 128 {
            for i in (0..128).step_by(2 * h) {
                for j in i..i + h {
                    let (a, c) = (v[j], v[j + h]);
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
            h *= 2;
        }
        v.iter_mut().for_each(|a| *a *= 0.088_388_346);
    }
}

pub struct Tensor {
    pub fmt: String,
    pub shape: Vec<usize>,
    pub data: &'static [u8],
}

/// 行列。S_K なら行ごとに展開しながら内積を取り、BF16/F32 はそのまま掛ける
pub enum Mat {
    Sk { code: u8, rows: usize, cols: usize, data: &'static [u8] },
    Bf16 { rows: usize, cols: usize, data: &'static [u8] },
}

pub struct Expert {
    pub gu: u8,
    pub dn: u8,
    pub body: &'static [u8],
    pub dn_off: usize,
}

pub struct Pack {
    pub manifest: Value,
    pub tensors: HashMap<String, Tensor>,
    pub experts: Vec<Expert>, // [層 * 256 + expert]
    pub e8p: Vec<[u8; 8]>,
}

impl Pack {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: 重みファイルは読み取り専用で、実行中に書き換えられない前提
        let map: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&file)? }));
        map.advise(memmap2::Advice::Sequential).ok();
        let bad = |m: &str| std::io::Error::other(format!("{}: {m}", path.display()));
        if map.len() < 4096 || &map[..8] != b"STRATA\0\x01" {
            return Err(bad(".strata v1 ではない"));
        }
        let u64_at = |o: usize| u64::from_le_bytes(map[o..o + 8].try_into().unwrap()) as usize;
        let table = if u64_at(0x10) < 4096 { 0x20 } else { 0x10 };
        let sec = |i: usize| -> std::io::Result<&'static [u8]> {
            let (o, n) = (u64_at(table + i * 64), u64_at(table + i * 64 + 8));
            map.get(o..o + n).ok_or_else(|| bad("セクションがファイルの外を指している"))
        };
        let mut text = vec![];
        ruzstd::decoding::StreamingDecoder::new(sec(0)?).map_err(|e| bad(&e.to_string()))?.read_to_end(&mut text)?;
        let manifest: Value = serde_json::from_slice(&text).map_err(|e| bad(&e.to_string()))?;
        if manifest["config"]["model_type"] != "qwen4_moe" {
            return Err(bad("Qwen4 (qwen4_moe) の pack ではない"));
        }
        let s1 = sec(1)?;
        let tensors = manifest["trunk_tensors"]
            .as_array()
            .ok_or_else(|| bad("trunk_tensors がない"))?
            .iter()
            .map(|t| {
                let n = |k: &str| t[k].as_u64().unwrap() as usize;
                let shape = t["shape"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap() as usize).collect()).unwrap_or_default();
                let data = &s1[n("offset")..][..n("bytes")];
                (t["name"].as_str().unwrap().to_owned(), Tensor { fmt: t["format"].as_str().unwrap_or("").to_owned(), shape, data })
            })
            .collect::<HashMap<_, _>>();
        let (s3, s4) = (sec(3)?, sec(4)?);
        let experts = s3
            .as_chunks::<32>()
            .0
            .iter()
            .map(|e| {
                let off = u64::from_le_bytes(e[8..16].try_into().unwrap()) as usize;
                let len = u32::from_le_bytes(e[16..20].try_into().unwrap()) as usize;
                let dn_off = u32::from_le_bytes(e[20..24].try_into().unwrap()) as usize;
                Expert { gu: e[2], dn: e[3], body: &s4[off..off + len], dn_off }
            })
            .collect();
        let e8p = match tensors.get("sq.e8p_tables") {
            Some(t) => t.data.as_chunks::<8>().0.to_vec(),
            None => e8p_codebook(),
        };
        Ok(Self { manifest, tensors, experts, e8p })
    }

    pub fn get(&self, name: &str) -> &Tensor {
        self.tensors.get(name).unwrap_or_else(|| panic!("{name} がない"))
    }

    /// F32 / BF16 / F16 のテンソルを f32 に広げる
    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let t = self.get(name);
        match t.fmt.as_str() {
            "F32" => t.data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            "BF16" => t.data.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)).collect(),
            "F16" => t.data.as_chunks::<2>().0.iter().map(|c| f16(u16::from_le_bytes(*c))).collect(),
            f => panic!("{name}: {f} は f32 に広げられない"),
        }
    }

    pub fn mat(&self, name: &str) -> Mat {
        let t = self.get(name);
        let (rows, cols) = (t.shape[0], t.shape[1..].iter().product());
        match (code_of(&t.fmt), t.fmt.as_str()) {
            (Some(code), _) => Mat::Sk { code, rows, cols, data: t.data },
            (None, "BF16") => Mat::Bf16 { rows, cols, data: t.data },
            (_, f) => panic!("{name}: 行列の形式 {f} は未対応"),
        }
    }
}

impl Mat {
    pub fn rows(&self) -> usize {
        match self {
            Mat::Sk { rows, .. } | Mat::Bf16 { rows, .. } => *rows,
        }
    }

    /// y[r] = W[r]·x (r in rows)。行ごとに並列にする
    pub fn matvec(&self, x: &[f32], y: &mut [f32], e8p: &[[u8; 8]]) {
        use rayon::prelude::*;
        match *self {
            Mat::Sk { code, cols, data, .. } => {
                assert_eq!(x.len(), cols);
                let rb = cols / 256 * sb_bytes(code);
                y.par_iter_mut().enumerate().with_min_len(16).for_each(|(r, y)| *y = dot_row(code, &data[r * rb..][..rb], x, e8p));
            }
            Mat::Bf16 { cols, data, .. } => {
                assert_eq!(x.len(), cols);
                y.par_iter_mut().enumerate().with_min_len(16).for_each(|(r, y)| {
                    *y = data[r * cols * 2..][..cols * 2]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(x)
                        .map(|(c, x)| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16) * x)
                        .sum()
                });
            }
        }
    }

    pub fn row(&self, r: usize, out: &mut [f32], e8p: &[[u8; 8]]) {
        match *self {
            Mat::Sk { code, cols, data, .. } => {
                let rb = cols / 256 * sb_bytes(code);
                decode_row(code, &data[r * rb..][..rb], out, e8p)
            }
            Mat::Bf16 { cols, data, .. } => data[r * cols * 2..][..cols * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(out)
                .for_each(|(c, o)| *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)),
        }
    }
}

// ---- GPU (sm_120) 向けコアレスド・リパッキング ----

/// S1.5 (code 1) の 1 バイト (5 trits in {-1, 0, +1}) -> [lo: 4 trits as i8x4, hi: 5th trit as u8 zero-ext]
pub fn build_s15_lut() -> Vec<[u32; 2]> {
    (0..256u32)
        .map(|b| {
            let mut v = b;
            let mut t = [0u8; 5];
            for slot in &mut t {
                let d = (v % 3) as i8 - 1;
                *slot = d as u8;
                v /= 3;
            }
            let lo = (t[0] as u32) | ((t[1] as u32) << 8) | ((t[2] as u32) << 16) | ((t[3] as u32) << 24);
            [lo, t[4] as u32]
        })
        .collect()
}

/// S2_E8P (code 7) の 256x8 大きさ表 -> [lo: m0..m3 as u8x4, hi: m4..m7 as u8x4]
pub fn build_e8p_lut(e8p: &[[u8; 8]]) -> Vec<[u32; 2]> {
    e8p.iter()
        .map(|r| {
            let lo = (r[0] as u32) | ((r[1] as u32) << 8) | ((r[2] as u32) << 16) | ((r[3] as u32) << 24);
            let hi = (r[4] as u32) | ((r[5] as u32) << 8) | ((r[6] as u32) << 16) | ((r[7] as u32) << 24);
            [lo, hi]
        })
        .collect()
}

/// 複数の S8_K 行列を縦結合し、q [padded_rows][cols] (i8) と
/// ビット完全一致の圧縮スケール sc ([nsb][padded_rows] f16 d の直後に [nsb][padded_rows] u8x4 u: 6 B/sb/row, 2.67x 省帯域!) に展開する。
/// interleave == 1 ならそのまま、2 なら前半/後半を交互 (gate/up)、4 なら 4 本を交互 (hc.up) に入れ替える
pub fn repack_s8(mats: &[&Mat], interleave: usize) -> (Vec<u8>, Vec<u8>, usize, usize, usize) {
    use rayon::prelude::*;
    let cols = match mats[0] {
        Mat::Sk { code: 8, cols, .. } => *cols,
        _ => panic!("S8_K ではない"),
    };
    assert!(cols.is_multiple_of(256));
    let logical_rows: usize = mats
        .iter()
        .map(|&m| match *m {
            Mat::Sk { code: 8, rows, cols: c, .. } => {
                assert_eq!(c, cols);
                rows
            }
            _ => panic!("S8_K ではない"),
        })
        .sum();
    let padded_rows = logical_rows.next_multiple_of(32);
    let nsb = cols / 256;
    let sbb = sb_bytes(8);
    let rb = nsb * sbb;

    // 各行の元データ参照テーブル
    let mut row_src: Vec<&[u8]> = Vec::with_capacity(logical_rows);
    for &m in mats {
        let Mat::Sk { rows, data, .. } = *m else { unreachable!() };
        for r in 0..rows {
            row_src.push(&data[r * rb..][..rb]);
        }
    }
    if interleave > 1 {
        assert!(logical_rows.is_multiple_of(interleave));
        let stride = logical_rows / interleave;
        let orig = row_src;
        row_src = (0..logical_rows).map(|i| orig[(i % interleave) * stride + (i / interleave)]).collect();
    }

    let mut q = vec![0u8; padded_rows * cols];
    let d_bytes = nsb * padded_rows * 2;
    let mut sc = vec![0u8; d_bytes + nsb * padded_rows * 4];
    let d_addr = sc.as_mut_ptr() as usize;
    let u_addr = d_addr + d_bytes;
    q.par_chunks_mut(cols).enumerate().take(logical_rows).for_each(|(r, qrow)| {
        let raw = row_src[r];
        let d_ptr = d_addr as *mut u16;
        let u_ptr = u_addr as *mut u32;
        for s in 0..nsb {
            let b = &raw[s * sbb..][..sbb];
            let d_bits = u16::from_le_bytes([b[0], b[1]]);
            let u4_bits = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            // SAFETY: 各スレッドは固有の r しか書かないためデータ競合しない
            unsafe {
                *d_ptr.add(s * padded_rows + r) = d_bits;
                *u_ptr.add(s * padded_rows + r) = u4_bits;
            }
            qrow[s * 256..][..256].copy_from_slice(&b[6..262]);
        }
    });
    (q, sc, logical_rows, padded_rows, cols)
}

/// 複数の S6_K 行列 (cols == 2048) を縦結合し、8 行ワープ・コアレスドタイル形式 (12672 B/tile, +0 B VRAM) にリパックする。
/// 各 8 行タイル:
/// - lo: [gi=0..31][lane=0..31] uint2 (8B) = 8192 B (1 warp = 256 B 連続!)
/// - hi: [gi=0..31][lane=0..31] u32   (4B) = 4096 B (1 warp = 128 B 連続!)
/// - u:  [gi=0..31][g=0..7]     u8    (1B) =  256 B
/// - d:  [sb=0..7][g=0..7]      f16   (2B) =  128 B
///
/// lane = g * 4 + q (g = 行 0..7, q = 16 列チャンク 0..3)。16 列は自然順バイト・ペア配置で PRMT+HSUB2 の 2 命令展開に対応。
pub fn repack_s6(mats: &[&Mat]) -> (Vec<u8>, usize, usize) {
    use rayon::prelude::*;
    const COLS: usize = 2048;
    const NSB: usize = COLS / 256;
    const NG: usize = COLS / 64;
    const TILE8: usize = NG * 32 * 8 + NG * 32 * 4 + NG * 8 + NSB * 8 * 2; // 12672 B
    let sbb = sb_bytes(6);
    let rb = NSB * sbb;
    let mut row_src: Vec<&[u8]> = vec![];
    for &m in mats {
        let Mat::Sk { code: 6, rows, cols, data } = *m else { panic!("S6_K ではない") };
        assert_eq!(cols, COLS);
        for r in 0..rows {
            row_src.push(&data[r * rb..][..rb]);
        }
    }
    let rows = row_src.len();
    assert!(rows.is_multiple_of(32));
    let ntiles = rows / 8;
    let mut out = vec![0u8; ntiles * TILE8];
    out.par_chunks_mut(TILE8).enumerate().for_each(|(t8, dst)| {
        let (lo_dst, rest) = dst.split_at_mut(NG * 32 * 8);
        let (hi_dst, rest) = rest.split_at_mut(NG * 32 * 4);
        let (u_dst, d_dst) = rest.split_at_mut(NG * 8);
        for g in 0..8 {
            let raw = row_src[t8 * 8 + g];
            for sb in 0..NSB {
                let b = &raw[sb * sbb..][..sbb];
                d_dst[(sb * 8 + g) * 2..][..2].copy_from_slice(&b[..2]);
                let p = &b[6..];
                for subg in 0..4 {
                    let gi = sb * 4 + subg;
                    u_dst[gi * 8 + g] = b[2 + subg];
                    for q in 0..4 {
                        let lane = g * 4 + q;
                        let col0 = subg * 64 + q * 16;
                        let mut lo4 = [0u8; 16];
                        let mut hi2 = [0u8; 16];
                        for j in 0..16 {
                            let idx = col0 + j;
                            lo4[j] = (p[idx >> 1] >> (4 * (idx & 1))) & 15;
                            hi2[j] = (p[128 + (idx >> 2)] >> (2 * (idx & 3))) & 3;
                        }
                        let lo_o = &mut lo_dst[(gi * 32 + lane) * 8..][..8];
                        let hi_o = &mut hi_dst[(gi * 32 + lane) * 4..][..4];
                        for k in 0..4 {
                            lo_o[k] = lo4[k] | (lo4[k + 4] << 4);
                            lo_o[4 + k] = lo4[8 + k] | (lo4[12 + k] << 4);
                            hi_o[k] = hi2[k] | (hi2[k + 4] << 2) | (hi2[k + 8] << 4) | (hi2[k + 12] << 6);
                        }
                    }
                }
            }
        }
    });
    (out, rows, COLS)
}

/// 複数の BF16 行列を縦結合する
pub fn repack_bf16(mats: &[&Mat]) -> (Vec<u8>, usize, usize) {
    let cols = match mats[0] {
        Mat::Bf16 { cols, .. } => *cols,
        _ => panic!("BF16 ではない"),
    };
    let mut rows = 0;
    let mut out = vec![];
    for &m in mats {
        let Mat::Bf16 { rows: r, cols: c, data } = *m else { panic!("BF16 ではない") };
        assert_eq!(c, cols);
        rows += r;
        out.extend_from_slice(data);
    }
    (out, rows, cols)
}

/// 1 つの expert 行列 (gu または dn) をコアレスド平面にリパックしたバイト数 (16B アライン済み)
pub fn exp_mat_bytes(code: u8, rows: usize, cols: usize) -> usize {
    let nsb = cols / 256;
    (rows * nsb * sb_bytes(code)).next_multiple_of(16)
}

/// 1 つの expert 行列 (code in {1, 3, 4, 7}) をコアレスド平面にリパックする。
/// interleave_gu が true のときは [gate 0..rows/2; up 0..rows/2] を [gate[0], up[0], gate[1], up[1], ...] に並べ替える。
fn repack_exp_mat(code: u8, raw: &[u8], rows: usize, cols: usize, interleave_gu: bool, out: &mut [u8]) {
    let nsb = cols / 256;
    let ng = cols / 64;
    let sbb = sb_bytes(code);
    let rb = nsb * sbb;
    let data_bytes = rows * nsb * (sbb - 6);
    let (data, sc) = out[..rows * nsb * sbb].split_at_mut(data_bytes);
    let (u_plane, d_plane) = sc.split_at_mut(ng * rows);

    let half = rows / 2;
    let row_slice = |r: usize| -> &[u8] {
        let src_r = if interleave_gu { (r & 1) * half + (r >> 1) } else { r };
        &raw[src_r * rb..][..rb]
    };

    match code {
        1 => {
            // p012: [nsb][3][rows] (uint4 = 16B), p3: [nsb][rows] (u32 = 4B)
            let (p012, p3) = data.split_at_mut(nsb * 3 * rows * 16);
            for r in 0..rows {
                let rr = row_slice(r);
                for s in 0..nsb {
                    let b = &rr[s * sbb..][..sbb];
                    d_plane[(s * rows + r) * 2..][..2].copy_from_slice(&b[..2]);
                    for g in 0..4 {
                        u_plane[(s * 4 + g) * rows + r] = b[2 + g];
                    }
                    let p = &b[6..58];
                    for c in 0..3 {
                        p012[((s * 3 + c) * rows + r) * 16..][..16].copy_from_slice(&p[c * 16..][..16]);
                    }
                    p3[(s * rows + r) * 4..][..4].copy_from_slice(&p[48..52]);
                }
            }
        }
        7 => {
            // p: [ng][rows] (uint4 = 16B, 8 pairs = 64 elems)
            for r in 0..rows {
                let rr = row_slice(r);
                for s in 0..nsb {
                    let b = &rr[s * sbb..][..sbb];
                    d_plane[(s * rows + r) * 2..][..2].copy_from_slice(&b[..2]);
                    let p = &b[6..70];
                    for g in 0..4 {
                        u_plane[(s * 4 + g) * rows + r] = b[2 + g];
                        data[((s * 4 + g) * rows + r) * 16..][..16].copy_from_slice(&p[g * 16..][..16]);
                    }
                }
            }
        }
        3 => {
            // lo: [ng][rows] (uint4 = 16B), hi: [ng][rows] (uint2 = 8B) — 自然順ビット配置
            let (lo_plane, hi_plane) = data.split_at_mut(ng * rows * 16);
            for r in 0..rows {
                let rr = row_slice(r);
                for s in 0..nsb {
                    let b = &rr[s * sbb..][..sbb];
                    d_plane[(s * rows + r) * 2..][..2].copy_from_slice(&b[..2]);
                    let p = &b[6..102];
                    for g in 0..4 {
                        u_plane[(s * 4 + g) * rows + r] = b[2 + g];
                        let lo_dst = &mut lo_plane[((s * 4 + g) * rows + r) * 16..][..16];
                        let hi_dst = &mut hi_plane[((s * 4 + g) * rows + r) * 8..][..8];
                        for blk in 0..4 {
                            // 16 要素 (q[0..15]) を自然順ビットに詰め直す
                            let mut q = [0u8; 16];
                            for (j, slot) in q.iter_mut().enumerate() {
                                let idx = g * 64 + blk * 16 + j;
                                let lo2 = (p[idx >> 2] >> (2 * (idx & 3))) & 3;
                                let hi1 = (p[64 + (idx >> 3)] >> (idx & 7)) & 1;
                                *slot = lo2 | (hi1 << 2);
                            }
                            let mut w = 0u32;
                            for k in 0..4 {
                                let byte = (q[k] & 3) | ((q[k + 4] & 3) << 2) | ((q[k + 8] & 3) << 4) | ((q[k + 12] & 3) << 6);
                                w |= (byte as u32) << (8 * k);
                            }
                            lo_dst[blk * 4..][..4].copy_from_slice(&w.to_le_bytes());
                            let mut h = 0u16;
                            for (j, &qv) in q.iter().enumerate() {
                                h |= (((qv >> 2) & 1) as u16) << j;
                            }
                            hi_dst[blk * 2..][..2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                }
            }
        }
        4 => {
            // lo: [ng][2][rows] (uint4 = 16B) — 8 要素 (u32) ごとに下位ニブル=0..3, 上位ニブル=4..7
            for r in 0..rows {
                let rr = row_slice(r);
                for s in 0..nsb {
                    let b = &rr[s * sbb..][..sbb];
                    d_plane[(s * rows + r) * 2..][..2].copy_from_slice(&b[..2]);
                    let p = &b[6..134];
                    for g in 0..4 {
                        u_plane[(s * 4 + g) * rows + r] = b[2 + g];
                        for half_g in 0..2 {
                            let dst = &mut data[(((s * 4 + g) * 2 + half_g) * rows + r) * 16..][..16];
                            for blk in 0..4 {
                                // 8 要素
                                let base = g * 64 + half_g * 32 + blk * 8;
                                let mut q = [0u8; 8];
                                for (j, slot) in q.iter_mut().enumerate() {
                                    let idx = base + j;
                                    *slot = (p[idx >> 1] >> (4 * (idx & 1))) & 15;
                                }
                                let mut w = 0u32;
                                for k in 0..4 {
                                    let byte = q[k] | (q[k + 4] << 4);
                                    w |= (byte as u32) << (8 * k);
                                }
                                dst[blk * 4..][..4].copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
        _ => panic!("未対応の expert 形式 {code}"),
    }
}

/// 1 層分 (256 experts) を呼び出し元バッファ (ピン留めメモリ等) へ直接並列リパックする。
pub fn repack_expert_layer_into(pack: &Pack, il: usize, buf: &mut [u8]) -> Vec<[u64; 4]> {
    use rayon::prelude::*;
    const NEXP: usize = 256;
    const FF: usize = 512;
    const D: usize = 2048;
    let exs = &pack.experts[il * NEXP..][..NEXP];
    let mut metas = Vec::with_capacity(NEXP);
    let mut offsets = Vec::with_capacity(NEXP);
    let mut at = 0usize;
    for ex in exs {
        let sxd_off = at;
        at += (2 * FF).next_multiple_of(16);
        let gu_off = at;
        let gu_len = exp_mat_bytes(ex.gu, 2 * FF, D);
        at += gu_len;
        let dn_off = at;
        let dn_len = exp_mat_bytes(ex.dn, D, FF);
        at += dn_len;
        metas.push([gu_off as u64, dn_off as u64, sxd_off as u64, (ex.gu as u64) | ((ex.dn as u64) << 32)]);
        offsets.push((sxd_off, gu_off, gu_len, dn_off, dn_len));
    }
    assert!(buf.len() >= at);
    let base = buf.as_mut_ptr() as usize;
    (0..NEXP).into_par_iter().for_each(|e| {
        let ex = &exs[e];
        let (sxd_off, gu_off, gu_len, dn_off, dn_len) = offsets[e];
        // SAFETY: expert ごとの範囲は互いに重ならず、buf の範囲内
        unsafe {
            let sxd_dst = std::slice::from_raw_parts_mut((base + sxd_off) as *mut u8, 2 * FF);
            sxd_dst.copy_from_slice(&ex.body[..2 * FF]);
            let gu_dst = std::slice::from_raw_parts_mut((base + gu_off) as *mut u8, gu_len);
            repack_exp_mat(ex.gu, &ex.body[2 * FF..], 2 * FF, D, true, gu_dst);
            let dn_dst = std::slice::from_raw_parts_mut((base + dn_off) as *mut u8, dn_len);
            repack_exp_mat(ex.dn, &ex.body[ex.dn_off..], D, FF, false, dn_dst);
        }
    });
    metas
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_its_own_inverse() {
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = x.clone();
        fwht128(&mut y);
        fwht128(&mut y);
        x.iter().zip(&y).for_each(|(a, b)| assert!((a - b).abs() < 1e-5));
    }

    #[test]
    fn e8p_codebook_starts_like_strata() {
        let t = e8p_codebook();
        assert_eq!(t[1], [2, 2, 0, 0, 0, 0, 0, 0]);
        assert_eq!(t[29], [1; 8]);
        assert_eq!(t[30], [4, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn repack_matches_reference_decode() {
        let e8p = e8p_codebook();
        let s15_lut = build_s15_lut();
        let e8p_lut = build_e8p_lut(&e8p);
        // 決定的な疑似乱数
        let mut seed = 123456789u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin()).collect();
        for code in [1u8, 3, 4, 7] {
            let sbb = sb_bytes(code);
            let rows = 4;
            let mut raw = vec![0u8; rows * sbb];
            for r in 0..rows {
                let b = &mut raw[r * sbb..][..sbb];
                b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
                for g in 0..4 {
                    b[2 + g] = 50 + (r * 30 + g * 17) as u8;
                }
                for slot in &mut b[6..sbb] {
                    let v = next_u8();
                    *slot = if code == 1 { v % 243 } else { v };
                }
            }
            let mut rep = vec![0u8; exp_mat_bytes(code, rows, 256)];
            repack_exp_mat(code, &raw, rows, 256, false, &mut rep);
            let data_bytes = rows * (sbb - 6);
            let (data, sc) = rep[..rows * sbb].split_at(data_bytes);
            let (u_plane, d_plane) = sc.split_at(4 * rows);
            for r in 0..rows {
                let expected = dot_row(code, &raw[r * sbb..][..sbb], &x, &e8p);
                let d = f16(u16::from_le_bytes([d_plane[2 * r], d_plane[2 * r + 1]]));
                let mut got = 0f32;
                let mut q = [0i8; 256];
                match code {
                    1 => {
                        let (p012, p3) = data.split_at(3 * rows * 16);
                        let mut p = [0u8; 52];
                        for c in 0..3 {
                            p[c * 16..][..16].copy_from_slice(&p012[(c * rows + r) * 16..][..16]);
                        }
                        p[48..52].copy_from_slice(&p3[r * 4..][..4]);
                        for i in 0..51 {
                            let [lo, hi] = s15_lut[p[i] as usize];
                            for k in 0..4 {
                                q[i * 5 + k] = ((lo >> (8 * k)) & 0xff) as u8 as i8;
                            }
                            q[i * 5 + 4] = (hi & 0xff) as u8 as i8;
                        }
                        q[255] = (s15_lut[p[51] as usize][0] & 0xff) as u8 as i8;
                    }
                    7 => {
                        let apply_sign4 = |mag: u32, s4: u32| -> u32 {
                            let nz = (mag.wrapping_add(0x7f7f_7f7f) & 0x8080_8080) >> 7;
                            let sm = ((s4.wrapping_mul(0x0020_4081)) & 0x0101_0101) & nz;
                            let mask = sm.wrapping_mul(0xff);
                            (mag ^ mask).wrapping_add(sm)
                        };
                        for g in 0..4 {
                            let chunk = &data[(g * rows + r) * 16..][..16];
                            for pr in 0..8 {
                                let (idx, sg) = (chunk[2 * pr] as usize, chunk[2 * pr + 1] as u32);
                                let [ml, mh] = e8p_lut[idx];
                                let wl = apply_sign4(ml, sg & 15);
                                let wh = apply_sign4(mh, (sg >> 4) & 15);
                                for k in 0..4 {
                                    q[g * 64 + pr * 8 + k] = ((wl >> (8 * k)) & 0xff) as u8 as i8;
                                    q[g * 64 + pr * 8 + 4 + k] = ((wh >> (8 * k)) & 0xff) as u8 as i8;
                                }
                            }
                        }
                    }
                    3 => {
                        let (lo_p, hi_p) = data.split_at(4 * rows * 16);
                        for g in 0..4 {
                            let lb = &lo_p[(g * rows + r) * 16..][..16];
                            let hb = &hi_p[(g * rows + r) * 8..][..8];
                            for blk in 0..4 {
                                let w = u32::from_le_bytes(lb[blk * 4..][..4].try_into().unwrap());
                                let h = u16::from_le_bytes(hb[blk * 2..][..2].try_into().unwrap()) as u32;
                                for n in 0..4 {
                                    let lo2 = (w >> (2 * n)) & 0x0303_0303;
                                    let b4 = (h >> (4 * n)) & 15;
                                    let hi1 = ((b4.wrapping_mul(0x0020_4081)) & 0x0101_0101) << 2;
                                    let v = lo2 | hi1;
                                    for k in 0..4 {
                                        q[g * 64 + blk * 16 + n * 4 + k] = ((v >> (8 * k)) & 0xff) as i8;
                                    }
                                }
                            }
                        }
                    }
                    4 => {
                        for g in 0..4 {
                            for hg in 0..2 {
                                let lb = &data[((g * 2 + hg) * rows + r) * 16..][..16];
                                for blk in 0..4 {
                                    let w = u32::from_le_bytes(lb[blk * 4..][..4].try_into().unwrap());
                                    let w0 = w & 0x0f0f_0f0f;
                                    let w1 = (w >> 4) & 0x0f0f_0f0f;
                                    for k in 0..4 {
                                        q[g * 64 + hg * 32 + blk * 8 + k] = ((w0 >> (8 * k)) & 0xff) as i8;
                                        q[g * 64 + hg * 32 + blk * 8 + 4 + k] = ((w1 >> (8 * k)) & 0xff) as i8;
                                    }
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                let half = match code {
                    3 => 3.5f32,
                    4 => 7.5f32,
                    _ => 0.0f32,
                };
                for g in 0..4 {
                    let eff = d * (u_plane[g * rows + r] as f32 / 255.0);
                    let mut t = 0f32;
                    for j in 0..64 {
                        t += (q[g * 64 + j] as f32 - half) * x[g * 64 + j];
                    }
                    got += eff * t;
                }
                assert!((got - expected).abs() < 1e-4, "code {code} row {r}: got {got} != expected {expected}");
            }
        }

        // S6_K 8 行コアレスドタイルリパックの完全一致テスト
        {
            const COLS: usize = 2048;
            const ROWS: usize = 32;
            let sbb = sb_bytes(6);
            let rb = (COLS / 256) * sbb;
            let mut raw = vec![0u8; ROWS * rb];
            for r in 0..ROWS {
                for s in 0..(COLS / 256) {
                    let b = &mut raw[r * rb + s * sbb..][..sbb];
                    b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                    for g in 0..4 {
                        b[2 + g] = 40 + ((r * 13 + s * 7 + g * 19) % 200) as u8;
                    }
                    for slot in &mut b[6..sbb] {
                        *slot = next_u8();
                    }
                }
            }
            let raw_static: &'static [u8] = Box::leak(raw.into_boxed_slice());
            let m = Mat::Sk { code: 6, rows: ROWS, cols: COLS, data: raw_static };
            let (rep, r_out, c_out) = repack_s6(&[&m]);
            assert_eq!((r_out, c_out), (ROWS, COLS));
            let x2: Vec<f32> = (0..COLS).map(|i| ((i as f32 * 0.13).cos()) * 0.5).collect();
            const TILE8: usize = 12672;
            for r in 0..ROWS {
                let expected = dot_row(6, &raw_static[r * rb..][..rb], &x2, &e8p);
                let t8 = r / 8;
                let g = r % 8;
                let tile = &rep[t8 * TILE8..][..TILE8];
                let lo_p = &tile[0..8192];
                let hi_p = &tile[8192..12288];
                let u_p = &tile[12288..12544];
                let d_p = &tile[12544..12672];
                let mut got = 0f32;
                for gi in 0..32 {
                    let d = f16(u16::from_le_bytes([d_p[((gi >> 2) * 8 + g) * 2], d_p[((gi >> 2) * 8 + g) * 2 + 1]]));
                    let sc = d * (u_p[gi * 8 + g] as f32) * (0.5 / 255.0);
                    for q in 0..4 {
                        let lane = g * 4 + q;
                        let lo = &lo_p[(gi * 32 + lane) * 8..][..8];
                        let hi = u32::from_le_bytes(hi_p[(gi * 32 + lane) * 4..][..4].try_into().unwrap());
                        let lox = u32::from_le_bytes(lo[0..4].try_into().unwrap());
                        let loy = u32::from_le_bytes(lo[4..8].try_into().unwrap());
                        let w = [
                            ((lox & 0x0f0f_0f0f) << 1) | ((hi & 0x0303_0303) << 5),
                            (((lox >> 4) & 0x0f0f_0f0f) << 1) | (((hi >> 2) & 0x0303_0303) << 5),
                            ((loy & 0x0f0f_0f0f) << 1) | (((hi >> 4) & 0x0303_0303) << 5),
                            (((loy >> 4) & 0x0f0f_0f0f) << 1) | (((hi >> 6) & 0x0303_0303) << 5),
                        ];
                        let mut acc = 0f32;
                        for j in 0..4 {
                            for k in 0..4 {
                                let v2 = ((w[j] >> (8 * k)) & 0xff) as f32 - 63.0;
                                acc += v2 * x2[gi * 64 + q * 16 + j * 4 + k];
                            }
                        }
                        got += acc * sc;
                    }
                }
                assert!((got - expected).abs() < 1e-3, "S6_K row {r}: got {got} != expected {expected}");
            }
        }
    }
}
