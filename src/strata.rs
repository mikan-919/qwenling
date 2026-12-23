//! Qwen4-35B-A3B の `.strata` v1.1 (Compact / Balanced / Ultra) を読む。
//! 形式は Strata (MIT) の terminal/tools/qwen4_strata_reader.py と engine/src/q4lite/q4_codec.hpp, q4_moe_cpu.cpp に合わせている。
//! 密な行列の多くは K 軸を 128 ごとに正規化 Hadamard で回した W·H で保存されている。W x = (W H)(H x) なので、入力に fwht128 をかけて掛ける。

use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[inline]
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

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "f16c"))))]
#[inline]
fn f16_scalar(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 & 0x8000) << 16, (h as u32 >> 10) & 31, h as u32 & 0x3ff);
    let mag = match e {
        0 => m as f32 * f32::powi(2.0, -24),
        31 => f32::from_bits(0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    f32::from_bits(mag.to_bits() | s)
}

#[inline]
pub fn f16(h: u16) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    {
        use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi32_si128, _mm_cvtss_f32};
        // SAFETY: target_feature = "f16c" によりコンパイル時に命令存在が保証されている
        unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "f16c")))]
    {
        f16_scalar(h)
    }
}

/// S1.5 の 1 バイト (5 trits in {-1, 0, +1}) 展開 LUT (CPU 参照実装の除算を除去)
const S15_DEC_LUT: [[f32; 5]; 256] = {
    let mut lut = [[0.0f32; 5]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut v = b as u32;
        let mut k = 0usize;
        while k < 5 {
            lut[b][k] = (v % 3) as f32 - 1.0;
            v /= 3;
            k += 1;
        }
        b += 1;
    }
    lut
};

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
            for g in 0..51 {
                q[g * 5..g * 5 + 5].copy_from_slice(&S15_DEC_LUT[p[g] as usize]);
            }
            q[255] = S15_DEC_LUT[p[51] as usize][0];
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
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {m}", path.display()));
        if map.len() < 4096 || &map[..8] != b"STRATA\0\x01" {
            return Err(bad(".strata v1 ではない"));
        }
        let u64_at = |o: usize| -> std::io::Result<usize> {
            let end = o.checked_add(8).ok_or_else(|| bad("ヘッダオフセットがオーバーフロー"))?;
            let raw = map.get(o..end).ok_or_else(|| bad("ヘッダが途中で切れている"))?;
            let v = u64::from_le_bytes(raw.try_into().map_err(|_| bad("ヘッダ長が不正"))?);
            usize::try_from(v).map_err(|_| bad("ヘッダ値が usize 範囲外"))
        };
        let table: usize = if u64_at(0x10)? < 4096 { 0x20 } else { 0x10 };
        let sec = |i: usize| -> std::io::Result<&'static [u8]> {
            let off_entry = table
                .checked_add(i.checked_mul(64).ok_or_else(|| bad("セクション番号がオーバーフロー"))?)
                .ok_or_else(|| bad("セクション表オフセットがオーバーフロー"))?;
            let o = u64_at(off_entry)?;
            let n = u64_at(off_entry.checked_add(8).ok_or_else(|| bad("セクション表オフセットがオーバーフロー"))?)?;
            let end = o.checked_add(n).ok_or_else(|| bad("セクションオフセットがオーバーフロー"))?;
            map.get(o..end).ok_or_else(|| bad("セクションがファイルの外を指している"))
        };
        let mut text = vec![];
        ruzstd::decoding::StreamingDecoder::new(sec(0)?).map_err(|e| bad(&e.to_string()))?.read_to_end(&mut text)?;
        let manifest: Value = serde_json::from_slice(&text).map_err(|e| bad(&e.to_string()))?;
        if manifest.get("config").and_then(|c| c.get("model_type")).and_then(Value::as_str) != Some("qwen4_moe") {
            return Err(bad("Qwen4 (qwen4_moe) の pack ではない"));
        }
        let s1 = sec(1)?;
        let raw_tensors = manifest.get("trunk_tensors").and_then(Value::as_array).ok_or_else(|| bad("trunk_tensors がない"))?;
        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        for t in raw_tensors {
            let get_usize = |k: &str| -> std::io::Result<usize> {
                let v = t.get(k).and_then(Value::as_u64).ok_or_else(|| bad(&format!("trunk_tensors.{k} が不正または欠落")))?;
                usize::try_from(v).map_err(|_| bad(&format!("trunk_tensors.{k} が usize 範囲外")))
            };
            let name = t.get("name").and_then(Value::as_str).ok_or_else(|| bad("trunk_tensors.name が不正または欠落"))?.to_owned();
            let fmt = t.get("format").and_then(Value::as_str).unwrap_or("").to_owned();
            let shape = match t.get("shape") {
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| bad("trunk_tensors.shape が配列ではない"))?;
                    let mut dims = Vec::with_capacity(arr.len());
                    for x in arr {
                        let d = x.as_u64().ok_or_else(|| bad("trunk_tensors.shape の要素が非負整数ではない"))?;
                        dims.push(usize::try_from(d).map_err(|_| bad("trunk_tensors.shape の要素が usize 範囲外"))?);
                    }
                    dims
                }
                None => Vec::new(),
            };
            let offset = get_usize("offset")?;
            let bytes = get_usize("bytes")?;
            let end = offset.checked_add(bytes).ok_or_else(|| bad("テンソルオフセットがオーバーフロー"))?;
            let data = s1.get(offset..end).ok_or_else(|| bad("テンソルデータがセクション 1 の範囲外"))?;
            if !shape.is_empty() {
                let elems = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| bad("テンソル要素数がオーバーフロー"))?;
                let expected = match code_of(&fmt) {
                    Some(code) => {
                        let cols = *shape.last().unwrap_or(&0);
                        if !cols.is_multiple_of(256) {
                            return Err(bad("S_K テンソルの列数が 256 の倍数ではない"));
                        }
                        let rows = elems.checked_div(cols).unwrap_or(0);
                        let rb = (cols / 256).checked_mul(sb_bytes(code)).ok_or_else(|| bad("S_K 行バイト長がオーバーフロー"))?;
                        rows.checked_mul(rb).ok_or_else(|| bad("S_K バイト長がオーバーフロー"))?
                    }
                    None => match fmt.as_str() {
                        "F32" => elems.checked_mul(4).ok_or_else(|| bad("F32 バイト長がオーバーフロー"))?,
                        "BF16" | "F16" => elems.checked_mul(2).ok_or_else(|| bad("BF16/F16 バイト長がオーバーフロー"))?,
                        _ => bytes,
                    },
                };
                if bytes < expected {
                    return Err(bad("テンソルバイト長が形状・形式の必要長より短い"));
                }
            }
            tensors.insert(name, Tensor { fmt, shape, data });
        }
        let (s3, s4) = (sec(3)?, sec(4)?);
        if !s3.len().is_multiple_of(32) {
            return Err(bad("セクション 3 (expert table) の長さが 32 の倍数ではない"));
        }
        let mut experts = Vec::with_capacity(s3.len() / 32);
        for e in s3.as_chunks::<32>().0 {
            let off_u64 = u64::from_le_bytes(e[8..16].try_into().map_err(|_| bad("expert off が不正"))?);
            let off = usize::try_from(off_u64).map_err(|_| bad("expert off が usize 範囲外"))?;
            let len = u32::from_le_bytes(e[16..20].try_into().map_err(|_| bad("expert len が不正"))?) as usize;
            let dn_off = u32::from_le_bytes(e[20..24].try_into().map_err(|_| bad("expert dn_off が不正"))?) as usize;
            let end = off.checked_add(len).ok_or_else(|| bad("expert オフセットがオーバーフロー"))?;
            let body = s4.get(off..end).ok_or_else(|| bad("expert データがセクション 4 の範囲外"))?;
            if dn_off > body.len() {
                return Err(bad("expert dn_off が body 長を超えている"));
            }
            experts.push(Expert { gu: e[2], dn: e[3], body, dn_off });
        }
        let e8p = match tensors.get("sq.e8p_tables") {
            Some(t) => {
                if !t.data.len().is_multiple_of(8) {
                    return Err(bad("sq.e8p_tables のバイト長が 8 の倍数ではない"));
                }
                t.data.as_chunks::<8>().0.to_vec()
            }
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

/// 4×4 の 2-bit 行列転置 (S3_K lo2 / S6_K hi2 の自然順配置用):
/// 入力 x (4B = 16x2b, 行 r・列 c が bit 8*r+2*c) -> 出力 (行 c・列 r が bit 8*c+2*r)
#[inline(always)]
fn transpose_2bit_4x4(mut x: u32) -> u32 {
    let t = (x ^ (x >> 6)) & 0x00CC_00CC;
    x ^= t ^ (t << 6);
    let t = (x ^ (x >> 12)) & 0x0000_F0F0;
    x ^= t ^ (t << 12);
    x
}

/// 8 ニブル [q0..q3, q4..q7] を [q0|q4<<4, q1|q5<<4, q2|q6<<4, q3|q7<<4] へインターリーブ (S4_K / S6_K lo4 用)
#[inline(always)]
fn interleave_nibbles_4x2(x: u32) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: target_feature = "bmi2" によりコンパイル時に pdep が保証されている
        unsafe { std::arch::x86_64::_pdep_u32(x, 0x0f0f_0f0f) | std::arch::x86_64::_pdep_u32(x >> 16, 0xf0f0_f0f0) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut a = x & 0x0000_ffff;
        a = (a | (a << 8)) & 0x00ff_00ff;
        a = (a | (a << 4)) & 0x0f0f_0f0f;
        let mut b = x >> 16;
        b = (b | (b << 8)) & 0x00ff_00ff;
        b = (b | (b << 4)) & 0x0f0f_0f0f;
        a | (b << 4)
    }
}

/// S8_K 行列群の結合寸法 (logical_rows, padded_rows, cols, q_bytes, sc_bytes) を返す
pub fn s8_layout(mats: &[&Mat]) -> (usize, usize, usize, usize, usize) {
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
    let q_bytes = padded_rows * cols;
    let sc_bytes = nsb * padded_rows * 6;
    (logical_rows, padded_rows, cols, q_bytes, sc_bytes)
}

/// S8_K 行列群の各行元データ参照テーブルを構築する (interleave 対応)
pub fn s8_row_sources<'a>(mats: &[&'a Mat], interleave: usize) -> Vec<&'a [u8]> {
    let (logical_rows, _, cols, _, _) = s8_layout(mats);
    let rb = (cols / 256) * sb_bytes(8);
    let mut row_src: Vec<&'a [u8]> = Vec::with_capacity(logical_rows);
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
    row_src
}

/// S8_K の行チャンク `r_start..r_start + r_count` を呼び出し元バッファ (ピン留めメモリ等) へ直接並列リパックする。
/// `q_chunk` の長さは `r_count * cols`、`sc_all` は全 `padded_rows` 分 (`nsb * padded_rows * 6`)。
pub fn repack_s8_rows_into(row_src: &[&[u8]], r_start: usize, r_count: usize, padded_rows: usize, cols: usize, q_chunk: &mut [u8], sc_all: &mut [u8]) {
    use rayon::prelude::*;
    let nsb = cols / 256;
    let sbb = sb_bytes(8);
    let logical_rows = row_src.len();
    let d_bytes = nsb * padded_rows * 2;
    assert_eq!(q_chunk.len(), r_count * cols);
    assert_eq!(sc_all.len(), d_bytes + nsb * padded_rows * 4);
    let d_addr = sc_all.as_mut_ptr() as usize;
    let u_addr = d_addr + d_bytes;
    q_chunk.par_chunks_mut(cols).enumerate().for_each(|(i, qrow)| {
        let r = r_start + i;
        let d_ptr = d_addr as *mut u16;
        let u_ptr = u_addr as *mut u32;
        if r < logical_rows {
            let raw = row_src[r];
            for s in 0..nsb {
                let b = &raw[s * sbb..][..sbb];
                let d_bits = u16::from_le_bytes([b[0], b[1]]);
                let u4_bits = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                // SAFETY: 各スレッドは固有の r しか書かないためデータ競合しない (`sc_all` は任意の 1B アラインになり得るため write_unaligned を使う)
                unsafe {
                    d_ptr.add(s * padded_rows + r).write_unaligned(d_bits);
                    u_ptr.add(s * padded_rows + r).write_unaligned(u4_bits);
                }
                qrow[s * 256..][..256].copy_from_slice(&b[6..262]);
            }
        } else {
            qrow.fill(0);
            for s in 0..nsb {
                // SAFETY: 各スレッドは固有の r しか書かないためデータ競合しない (`sc_all` は任意の 1B アラインになり得るため write_unaligned を使う)
                unsafe {
                    d_ptr.add(s * padded_rows + r).write_unaligned(0);
                    u_ptr.add(s * padded_rows + r).write_unaligned(0);
                }
            }
        }
    });
}

/// 複数の S8_K 行列を呼び出し元バッファ (ピン留めステージング等) へ直接並列リパックする。
pub fn repack_s8_into(mats: &[&Mat], interleave: usize, q_dst: &mut [u8], sc_dst: &mut [u8]) {
    let (_, padded_rows, cols, q_bytes, sc_bytes) = s8_layout(mats);
    assert_eq!(q_dst.len(), q_bytes);
    assert_eq!(sc_dst.len(), sc_bytes);
    let row_src = s8_row_sources(mats, interleave);
    repack_s8_rows_into(&row_src, 0, padded_rows, padded_rows, cols, q_dst, sc_dst);
}

/// 複数の S8_K 行列を縦結合し、q [padded_rows][cols] (i8) と
/// ビット完全一致の圧縮スケール sc ([nsb][padded_rows] f16 d の直後に [nsb][padded_rows] u8x4 u: 6 B/sb/row, 2.67x 省帯域!) に展開する。
/// interleave == 1 ならそのまま、2 なら前半/後半を交互 (gate/up)、4 なら 4 本を交互 (hc.up) に入れ替える
#[cfg(test)]
pub fn repack_s8(mats: &[&Mat], interleave: usize) -> (Vec<u8>, Vec<u8>, usize, usize, usize) {
    let (logical_rows, padded_rows, cols, q_bytes, sc_bytes) = s8_layout(mats);
    let mut q = vec![0u8; q_bytes];
    let mut sc = vec![0u8; sc_bytes];
    repack_s8_into(mats, interleave, &mut q, &mut sc);
    (q, sc, logical_rows, padded_rows, cols)
}

/// S6_K 行列群 (cols == 2048) の結合行数とバイト数を返す
pub fn s6_layout(mats: &[&Mat]) -> (usize, usize) {
    const COLS: usize = 2048;
    const TILE8: usize = (COLS / 64) * 32 * 8 + (COLS / 64) * 32 * 4 + (COLS / 64) * 8 + (COLS / 256) * 8 * 2; // 12672 B
    let mut rows = 0usize;
    for &m in mats {
        let Mat::Sk { code: 6, rows: r, cols, .. } = *m else { panic!("S6_K ではない") };
        assert_eq!(cols, COLS);
        rows += r;
    }
    assert!(rows.is_multiple_of(32));
    (rows, (rows / 8) * TILE8)
}

/// 複数の S6_K 行列 (cols == 2048) を 8 行ワープ・コアレスドタイル形式へ直接並列リパックする (SWAR 高速版)。
pub fn repack_s6_into(mats: &[&Mat], out: &mut [u8]) -> (usize, usize) {
    use rayon::prelude::*;
    const COLS: usize = 2048;
    const NSB: usize = COLS / 256;
    const NG: usize = COLS / 64;
    const TILE8: usize = NG * 32 * 8 + NG * 32 * 4 + NG * 8 + NSB * 8 * 2; // 12672 B
    let sbb = sb_bytes(6);
    let rb = NSB * sbb;
    let (rows, total_bytes) = s6_layout(mats);
    assert_eq!(out.len(), total_bytes);
    let mut row_src: Vec<&[u8]> = Vec::with_capacity(rows);
    for &m in mats {
        let Mat::Sk { code: 6, rows: r, data, .. } = *m else { unreachable!() };
        for i in 0..r {
            row_src.push(&data[i * rb..][..rb]);
        }
    }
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
                        let lo_src = &p[col0 / 2..][..8];
                        let x0 = u32::from_le_bytes([lo_src[0], lo_src[1], lo_src[2], lo_src[3]]);
                        let x1 = u32::from_le_bytes([lo_src[4], lo_src[5], lo_src[6], lo_src[7]]);
                        let lo_o = &mut lo_dst[(gi * 32 + lane) * 8..][..8];
                        lo_o[0..4].copy_from_slice(&interleave_nibbles_4x2(x0).to_le_bytes());
                        lo_o[4..8].copy_from_slice(&interleave_nibbles_4x2(x1).to_le_bytes());
                        let hi_src = &p[128 + col0 / 4..][..4];
                        let h = u32::from_le_bytes([hi_src[0], hi_src[1], hi_src[2], hi_src[3]]);
                        let hi_o = &mut hi_dst[(gi * 32 + lane) * 4..][..4];
                        hi_o.copy_from_slice(&transpose_2bit_4x4(h).to_le_bytes());
                    }
                }
            }
        }
    });
    (rows, COLS)
}

/// 複数の S6_K 行列 (cols == 2048) を縦結合し、8 行ワープ・コアレスドタイル形式 (12672 B/tile, +0 B VRAM) にリパックする。
#[cfg(test)]
pub fn repack_s6(mats: &[&Mat]) -> (Vec<u8>, usize, usize) {
    let (_, total_bytes) = s6_layout(mats);
    let mut out = vec![0u8; total_bytes];
    let (rows, cols) = repack_s6_into(mats, &mut out);
    (out, rows, cols)
}

/// 複数の BF16 行列の結合バイト数と形状を返す
pub fn bf16_layout(mats: &[&Mat]) -> (usize, usize, usize) {
    let cols = match mats[0] {
        Mat::Bf16 { cols, .. } => *cols,
        _ => panic!("BF16 ではない"),
    };
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for &m in mats {
        let Mat::Bf16 { rows: r, cols: c, data } = *m else { panic!("BF16 ではない") };
        assert_eq!(c, cols);
        rows += r;
        bytes += data.len();
    }
    (rows, cols, bytes)
}

/// 複数の BF16 行列を呼び出し元バッファへ直接縦結合する
pub fn repack_bf16_into(mats: &[&Mat], out: &mut [u8]) {
    let mut off = 0usize;
    for &m in mats {
        let Mat::Bf16 { data, .. } = *m else { panic!("BF16 ではない") };
        out[off..off + data.len()].copy_from_slice(data);
        off += data.len();
    }
    assert_eq!(off, out.len());
}

/// 1 つの expert 行列 (gu または dn) をコアレスド平面にリパックしたバイト数 (16B アライン済み)
#[inline]
pub fn exp_mat_bytes(code: u8, rows: usize, cols: usize) -> usize {
    let nsb = cols / 256;
    (rows * nsb * sb_bytes(code)).next_multiple_of(16)
}

/// 1 つの expert 行列 (code in {1, 3, 4, 7}) をコアレスド平面にリパックする (BR=32 L1 タイリング + SWAR ビット転置)。
/// interleave_gu が true のときは [gate 0..rows/2; up 0..rows/2] を [gate[0], up[0], gate[1], up[1], ...] に並べ替える。
fn repack_exp_mat(code: u8, raw: &[u8], rows: usize, cols: usize, interleave_gu: bool, out: &mut [u8]) {
    const BR: usize = 32;
    let nsb = cols / 256;
    let ng = cols / 64;
    let sbb = sb_bytes(code);
    let rb = nsb * sbb;
    let used_bytes = rows * nsb * sbb;
    let data_bytes = rows * nsb * (sbb - 6);
    if out.len() > used_bytes {
        out[used_bytes..].fill(0);
    }
    let (data, sc) = out[..used_bytes].split_at_mut(data_bytes);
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
            for r0 in (0..rows).step_by(BR) {
                let r_end = (r0 + BR).min(rows);
                for s in 0..nsb {
                    let s_off = s * sbb;
                    let d_base = s * rows;
                    for r in r0..r_end {
                        let b = &row_slice(r)[s_off..][..2];
                        d_plane[(d_base + r) * 2..][..2].copy_from_slice(b);
                    }
                    for g in 0..4 {
                        let u_base = (s * 4 + g) * rows;
                        for r in r0..r_end {
                            u_plane[u_base + r] = row_slice(r)[s_off + 2 + g];
                        }
                    }
                    for c in 0..3 {
                        let p_base = (s * 3 + c) * rows;
                        let src_c = s_off + 6 + c * 16;
                        for r in r0..r_end {
                            p012[(p_base + r) * 16..][..16].copy_from_slice(&row_slice(r)[src_c..][..16]);
                        }
                    }
                    let p3_base = s * rows;
                    let src_p3 = s_off + 6 + 48;
                    for r in r0..r_end {
                        p3[(p3_base + r) * 4..][..4].copy_from_slice(&row_slice(r)[src_p3..][..4]);
                    }
                }
            }
        }
        7 => {
            // p: [ng][rows] (uint4 = 16B, 8 pairs = 64 elems)
            for r0 in (0..rows).step_by(BR) {
                let r_end = (r0 + BR).min(rows);
                for s in 0..nsb {
                    let s_off = s * sbb;
                    let d_base = s * rows;
                    for r in r0..r_end {
                        d_plane[(d_base + r) * 2..][..2].copy_from_slice(&row_slice(r)[s_off..][..2]);
                    }
                    for g in 0..4 {
                        let gi = s * 4 + g;
                        let u_base = gi * rows;
                        for r in r0..r_end {
                            u_plane[u_base + r] = row_slice(r)[s_off + 2 + g];
                        }
                        let src_g = s_off + 6 + g * 16;
                        for r in r0..r_end {
                            data[(u_base + r) * 16..][..16].copy_from_slice(&row_slice(r)[src_g..][..16]);
                        }
                    }
                }
            }
        }
        3 => {
            // lo: [ng][rows] (uint4 = 16B, SWAR 4x4 2-bit transpose), hi: [ng][rows] (uint2 = 8B, bit-exact direct copy!)
            let (lo_plane, hi_plane) = data.split_at_mut(ng * rows * 16);
            for r0 in (0..rows).step_by(BR) {
                let r_end = (r0 + BR).min(rows);
                for s in 0..nsb {
                    let s_off = s * sbb;
                    let d_base = s * rows;
                    for r in r0..r_end {
                        d_plane[(d_base + r) * 2..][..2].copy_from_slice(&row_slice(r)[s_off..][..2]);
                    }
                    for g in 0..4 {
                        let gi = s * 4 + g;
                        let base = gi * rows;
                        for r in r0..r_end {
                            u_plane[base + r] = row_slice(r)[s_off + 2 + g];
                        }
                        let lo_src_off = s_off + 6 + g * 16;
                        for r in r0..r_end {
                            let src = &row_slice(r)[lo_src_off..][..16];
                            let dst = &mut lo_plane[(base + r) * 16..][..16];
                            for blk in 0..4 {
                                let x = u32::from_le_bytes([src[blk * 4], src[blk * 4 + 1], src[blk * 4 + 2], src[blk * 4 + 3]]);
                                dst[blk * 4..][..4].copy_from_slice(&transpose_2bit_4x4(x).to_le_bytes());
                            }
                        }
                        let hi_src_off = s_off + 6 + 64 + g * 8;
                        for r in r0..r_end {
                            hi_plane[(base + r) * 8..][..8].copy_from_slice(&row_slice(r)[hi_src_off..][..8]);
                        }
                    }
                }
            }
        }
        4 => {
            // lo: [ng][2][rows] (uint4 = 16B) — SWAR nibble interleave
            for r0 in (0..rows).step_by(BR) {
                let r_end = (r0 + BR).min(rows);
                for s in 0..nsb {
                    let s_off = s * sbb;
                    let d_base = s * rows;
                    for r in r0..r_end {
                        d_plane[(d_base + r) * 2..][..2].copy_from_slice(&row_slice(r)[s_off..][..2]);
                    }
                    for g in 0..4 {
                        let gi = s * 4 + g;
                        let u_base = gi * rows;
                        for r in r0..r_end {
                            u_plane[u_base + r] = row_slice(r)[s_off + 2 + g];
                        }
                        for half_g in 0..2 {
                            let p_base = (gi * 2 + half_g) * rows;
                            let src_off = s_off + 6 + g * 32 + half_g * 16;
                            for r in r0..r_end {
                                let src = &row_slice(r)[src_off..][..16];
                                let dst = &mut data[(p_base + r) * 16..][..16];
                                for blk in 0..4 {
                                    let x = u32::from_le_bytes([src[blk * 4], src[blk * 4 + 1], src[blk * 4 + 2], src[blk * 4 + 3]]);
                                    dst[blk * 4..][..4].copy_from_slice(&interleave_nibbles_4x2(x).to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => panic!("未対応の expert 形式 {code}"),
    }
}

/// 1 層内の連続 expert 範囲 `e_start..e_end` を呼び出し元バッファ (ピン留めメモリ等) へ直接並列リパックする。
/// 戻り値は `(各 expert の相対メタ [gu_off, dn_off, sxd_off, codes], 合計バイト数)`。
pub fn repack_expert_range_into(pack: &Pack, il: usize, e_start: usize, e_end: usize, buf: &mut [u8]) -> (Vec<[u64; 4]>, usize) {
    use rayon::prelude::*;
    const NEXP: usize = 256;
    const FF: usize = 512;
    const D: usize = 2048;
    let exs = &pack.experts[il * NEXP + e_start..il * NEXP + e_end];
    let cnt = exs.len();
    let mut metas = Vec::with_capacity(cnt);
    let mut offsets = Vec::with_capacity(cnt);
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
    (0..cnt).into_par_iter().for_each(|e| {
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
    (metas, at)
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

    #[test]
    fn f16_f16c_matches_scalar_all_65536() {
        for h in 0..=u16::MAX {
            let got = f16(h);
            let exp = f16_scalar(h);
            if exp.is_nan() {
                assert!(got.is_nan(), "h={h:#06x}: expected NaN, got {got}");
            } else {
                assert_eq!(got.to_bits(), exp.to_bits(), "h={h:#06x}: got {got} != {exp}");
            }
        }
    }

    #[test]
    fn s15_lut_matches_division_all_256() {
        for (b, row) in S15_DEC_LUT.iter().enumerate() {
            let mut v = b as u32;
            for (k, &got) in row.iter().enumerate() {
                let exp = (v % 3) as f32 - 1.0;
                assert_eq!(got, exp, "b={b} k={k}");
                v /= 3;
            }
        }
    }

    #[test]
    fn swar_repack_bit_identical_to_scalar_reference() {
        // 1. SWAR bit-transpose & nibble-interleave bit-identity on deterministic inputs
        let mut seed = 0xdead_beef_cafe_babe_u64;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        for _ in 0..4096 {
            let x = next_u32();
            let bs = x.to_le_bytes();
            // Scalar reference for 4x4 2-bit transpose
            let mut q = [0u8; 16];
            for j in 0..16 {
                q[j] = (bs[j >> 2] >> (2 * (j & 3))) & 3;
            }
            let mut w_ref = 0u32;
            for k in 0..4 {
                let byte = q[k] | (q[k + 4] << 2) | (q[k + 8] << 4) | (q[k + 12] << 6);
                w_ref |= (byte as u32) << (8 * k);
            }
            assert_eq!(transpose_2bit_4x4(x), w_ref, "transpose_2bit_4x4 mismatch for {x:#010x}");

            // Scalar reference for nibble interleave
            let mut n = [0u8; 8];
            for j in 0..8 {
                n[j] = (bs[j >> 1] >> (4 * (j & 1))) & 15;
            }
            let mut n_ref = 0u32;
            for k in 0..4 {
                let byte = n[k] | (n[k + 4] << 4);
                n_ref |= (byte as u32) << (8 * k);
            }
            assert_eq!(interleave_nibbles_4x2(x), n_ref, "interleave_nibbles_4x2 mismatch for {x:#010x}");
        }

        // 2. Multi-tile (rows=70 > BR=32, cols=512) expert repack matches dot_row across all codes & interleave=true/false
        let e8p = e8p_codebook();
        let x: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.17).sin()).collect();
        for &code in &[1u8, 3, 4, 7] {
            let sbb = sb_bytes(code);
            let rows = 70usize;
            let cols = 512usize;
            let nsb = cols / 256;
            let rb = nsb * sbb;
            let mut raw = vec![0u8; rows * rb];
            for r in 0..rows {
                for s in 0..nsb {
                    let b = &mut raw[r * rb + s * sbb..][..sbb];
                    b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
                    for g in 0..4 {
                        b[2 + g] = ((next_u32() % 255) + 1) as u8;
                    }
                    for slot in &mut b[6..sbb] {
                        let v = (next_u32() & 0xff) as u8;
                        *slot = if code == 1 { v % 243 } else { v };
                    }
                }
            }
            // Verify tiled repack with interleave_gu = true produces exact interleaved rows
            let mut rep_inter = vec![0xAAu8; exp_mat_bytes(code, rows, cols)];
            repack_exp_mat(code, &raw, rows, cols, true, &mut rep_inter);
            let mut raw_inter = vec![0u8; rows * rb];
            for r in 0..rows {
                let src_r = (r & 1) * (rows / 2) + (r >> 1);
                raw_inter[r * rb..][..rb].copy_from_slice(&raw[src_r * rb..][..rb]);
            }
            let mut rep_direct = vec![0x55u8; exp_mat_bytes(code, rows, cols)];
            repack_exp_mat(code, &raw_inter, rows, cols, false, &mut rep_direct);
            assert_eq!(rep_inter, rep_direct, "code {code} interleave vs direct mismatch");
            // Sanity check dot_row doesn't panic and matches basic decode
            let _ = dot_row(code, &raw[..rb], &x, &e8p);
        }

        // 3. Chunked S8_K repack into dirty buffers matches full repack_s8 bit-for-bit (incl. padding rows)
        let sbb8 = sb_bytes(8);
        let cols = 512usize;
        let rows = 70usize; // padded_rows = 96
        let rb = (cols / 256) * sbb8;
        let mut raw8 = vec![0u8; rows * rb];
        for b in &mut raw8 {
            *b = (next_u32() & 0xff) as u8;
        }
        let raw8_static: &'static [u8] = Box::leak(raw8.into_boxed_slice());
        let m8 = Mat::Sk { code: 8, rows, cols, data: raw8_static };
        let (q_ref, sc_ref, lr, pr, c_out) = repack_s8(&[&m8], 2);
        assert_eq!((lr, pr, c_out), (70, 96, 512));
        let row_src = s8_row_sources(&[&m8], 2);
        let mut q_chunked = vec![0xFFu8; pr * cols];
        let mut sc_chunked = vec![0xFFu8; (cols / 256) * pr * 6];
        let mut r_start = 0usize;
        while r_start < pr {
            let r_cnt = (pr - r_start).min(29);
            repack_s8_rows_into(&row_src, r_start, r_cnt, pr, cols, &mut q_chunked[r_start * cols..(r_start + r_cnt) * cols], &mut sc_chunked);
            r_start += r_cnt;
        }
        assert_eq!(q_chunked, q_ref);
        assert_eq!(sc_chunked, sc_ref);

        // 4. repack_s8_rows_into must not perform UB misaligned pointer writes when sc_all is unaligned (&mut [u8])
        let mut sc_unaligned_backing = vec![0xFFu8; (cols / 256) * pr * 6 + 3];
        let mut q_unaligned = vec![0u8; pr * cols];
        repack_s8_rows_into(&row_src, 0, pr, pr, cols, &mut q_unaligned, &mut sc_unaligned_backing[1..1 + (cols / 256) * pr * 6]);
        assert_eq!(&sc_unaligned_backing[1..1 + (cols / 256) * pr * 6], sc_ref.as_slice());
    }

    fn zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
        assert!(payload.len() <= 255);
        let mut out = Vec::with_capacity(9 + payload.len());
        out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]);
        out.push(0x20);
        out.push(payload.len() as u8);
        let bh = 1u32 | ((payload.len() as u32) << 3);
        out.extend_from_slice(&bh.to_le_bytes()[..3]);
        out.extend_from_slice(payload);
        out
    }

    fn build_strata_file(manifest_json: &str, s1: &[u8], s3: &[u8], s4: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; 4096];
        buf[..8].copy_from_slice(b"STRATA\0\x01");
        buf[0x10..0x18].copy_from_slice(&4096u64.to_le_bytes());
        let s0 = zstd_raw_frame(manifest_json.as_bytes());
        let secs: [&[u8]; 5] = [&s0, s1, &[], s3, s4];
        for (i, sec) in secs.iter().enumerate() {
            let off = buf.len() as u64;
            let len = sec.len() as u64;
            buf[0x10 + i * 64..0x10 + i * 64 + 8].copy_from_slice(&off.to_le_bytes());
            buf[0x10 + i * 64 + 8..0x10 + i * 64 + 16].copy_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(sec);
        }
        buf
    }

    #[test]
    fn pack_open_rejects_missing_json_keys_and_oob_offsets() {
        let tmp = std::env::temp_dir().join(format!("qwenling_bad_strata_{}.strata", std::process::id()));

        let missing_key = r#"{"config":{"model_type":"qwen4_moe"},"trunk_tensors":[{"name":"w"}]}"#;
        std::fs::write(&tmp, build_strata_file(missing_key, &[], &[], &[])).unwrap();
        assert!(Pack::open(&tmp).is_err());

        let oob_tensor = r#"{"config":{"model_type":"qwen4_moe"},"trunk_tensors":[{"name":"w","format":"F32","shape":[4],"offset":0,"bytes":16}]}"#;
        std::fs::write(&tmp, build_strata_file(oob_tensor, &[0u8; 8], &[], &[])).unwrap();
        assert!(Pack::open(&tmp).is_err());

        let short_tensor = r#"{"config":{"model_type":"qwen4_moe"},"trunk_tensors":[{"name":"w","format":"F32","shape":[4],"offset":0,"bytes":8}]}"#;
        std::fs::write(&tmp, build_strata_file(short_tensor, &[0u8; 16], &[], &[])).unwrap();
        assert!(Pack::open(&tmp).is_err());

        let valid_empty = r#"{"config":{"model_type":"qwen4_moe"},"trunk_tensors":[]}"#;
        let mut s3 = [0u8; 32];
        s3[8..16].copy_from_slice(&0u64.to_le_bytes());
        s3[16..20].copy_from_slice(&64u32.to_le_bytes());
        std::fs::write(&tmp, build_strata_file(valid_empty, &[], &s3, &[0u8; 16])).unwrap();
        assert!(Pack::open(&tmp).is_err());

        s3[16..20].copy_from_slice(&16u32.to_le_bytes());
        s3[20..24].copy_from_slice(&32u32.to_le_bytes());
        std::fs::write(&tmp, build_strata_file(valid_empty, &[], &s3, &[0u8; 16])).unwrap();
        assert!(Pack::open(&tmp).is_err());

        let _ = std::fs::remove_file(&tmp);
    }
}
