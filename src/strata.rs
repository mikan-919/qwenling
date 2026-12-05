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
    for (s, xs) in x.chunks_exact(256).enumerate() {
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
    for (s, o) in out.chunks_exact_mut(256).enumerate() {
        let eff = sb_decode(code, &row[s * sbb..][..sbb], e8p, &mut q);
        (0..256).for_each(|i| o[i] = q[i] * eff[i / 64]);
    }
}

/// 128 要素ごとの正規化 Walsh-Hadamard 変換 (Sylvester 順)。自分自身が逆変換
pub fn fwht128(x: &mut [f32]) {
    for v in x.chunks_exact_mut(128) {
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
        v.iter_mut().for_each(|a| *a *= 0.08838834764831845);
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
    pub sec4: &'static [u8], // expert の本体
}

impl Pack {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: 重みファイルは読み取り専用で、実行中に書き換えられない前提
        let map: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&file)? }));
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
            .chunks_exact(32)
            .map(|e| {
                let off = u64::from_le_bytes(e[8..16].try_into().unwrap()) as usize;
                let len = u32::from_le_bytes(e[16..20].try_into().unwrap()) as usize;
                let dn_off = u32::from_le_bytes(e[20..24].try_into().unwrap()) as usize;
                Expert { gu: e[2], dn: e[3], body: &s4[off..off + len], dn_off }
            })
            .collect();
        let e8p = match tensors.get("sq.e8p_tables") {
            Some(t) => t.data.chunks_exact(8).map(|c| c.try_into().unwrap()).collect(),
            None => e8p_codebook(),
        };
        Ok(Self { manifest, tensors, experts, e8p, sec4: s4 })
    }

    pub fn get(&self, name: &str) -> &Tensor {
        self.tensors.get(name).unwrap_or_else(|| panic!("{name} がない"))
    }

    /// F32 / BF16 / F16 のテンソルを f32 に広げる
    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let t = self.get(name);
        match t.fmt.as_str() {
            "F32" => t.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "BF16" => t.data.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            "F16" => t.data.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect(),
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
                        .chunks_exact(2)
                        .zip(x)
                        .map(|(c, x)| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) * x)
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
                .chunks_exact(2)
                .zip(out)
                .for_each(|(c, o)| *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)),
        }
    }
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
}
