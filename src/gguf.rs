//! PLE の n-gram 埋め込みの表 (Qwen4-35B-A3B-PLE-Q4.gguf / -Q8_0.gguf) を読む。必要な GGUF の部分だけ実装する。

use memmap2::{Advice, Mmap};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub struct GTensor {
    pub ty: u32,
    pub dims: Vec<usize>,
    pub data: &'static [u8],
}

pub struct Gguf {
    pub map: &'static Mmap,
    pub tensors: Vec<(String, GTensor)>,
}

impl Gguf {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: 読み取り専用で、実行中に書き換えられない前提
        let map: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&file)? }));
        let b: &'static [u8] = map;
        // n-gram の行は飛び飛びに読むので、先読みでページキャッシュを埋めない
        map.advise(Advice::Random)?;
        if &b[..4] != b"GGUF" {
            return Err(std::io::Error::other(format!("{}: GGUF ではない", path.display())));
        }
        let mut o = 8;
        let u32_ = |o: &mut usize| {
            let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };
        let u64_ = |o: &mut usize| {
            let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
            *o += 8;
            v
        };
        let str_ = |o: &mut usize| {
            let n = u64_(o) as usize;
            let s = String::from_utf8_lossy(&b[*o..*o + n]).into_owned();
            *o += n;
            s
        };
        fn skip(ty: u32, o: &mut usize, b: &[u8]) -> String {
            let sz = |t| match t {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                10..=12 => 8,
                _ => 0,
            };
            match ty {
                8 => {
                    let n = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap()) as usize;
                    let s = String::from_utf8_lossy(&b[*o + 8..*o + 8 + n]).into_owned();
                    *o += 8 + n;
                    s
                }
                9 => {
                    let et = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
                    let n = u64::from_le_bytes(b[*o + 4..*o + 12].try_into().unwrap()) as usize;
                    *o += 12;
                    for _ in 0..n {
                        skip(et, o, b);
                    }
                    format!("[{n} 個]")
                }
                t => {
                    let n = sz(t);
                    let mut v = [0u8; 8];
                    v[..n].copy_from_slice(&b[*o..*o + n]);
                    *o += n;
                    match t {
                        6 => f32::from_le_bytes(v[..4].try_into().unwrap()).to_string(),
                        12 => f64::from_le_bytes(v).to_string(),
                        _ => u64::from_le_bytes(v).to_string(),
                    }
                }
            }
        }
        let nt = u64_(&mut o) as usize;
        let nkv = u64_(&mut o) as usize;
        let mut kv = HashMap::new();
        for _ in 0..nkv {
            let k = str_(&mut o);
            let ty = u32_(&mut o);
            kv.insert(k, skip(ty, &mut o, b));
        }
        let mut infos = vec![];
        for _ in 0..nt {
            let name = str_(&mut o);
            let nd = u32_(&mut o) as usize;
            let dims: Vec<usize> = (0..nd).map(|_| u64_(&mut o) as usize).collect();
            let ty = u32_(&mut o);
            let off = u64_(&mut o) as usize;
            infos.push((name, dims, ty, off));
        }
        let align: usize = kv.get("general.alignment").and_then(|s| s.parse().ok()).unwrap_or(32);
        let base = o.div_ceil(align) * align;
        let tensors = infos
            .into_iter()
            .map(|(name, dims, ty, off)| {
                let n: usize = dims.iter().product();
                let bytes = n / block(ty).0 * block(ty).1;
                (name, GTensor { ty, dims, data: &b[base + off..][..bytes] })
            })
            .collect();
        Ok(Self { map, tensors })
    }
}

/// (1ブロックの要素数, バイト数)
fn block(ty: u32) -> (usize, usize) {
    match ty {
        0 => (1, 4),    // F32
        1 => (1, 2),    // F16
        30 => (1, 2),   // BF16
        2 => (32, 18),  // Q4_0
        8 => (32, 34),  // Q8_0
        12 => (256, 144), // Q4_K
        20 => (32, 18), // IQ4_NL
        _ => panic!("未対応の GGUF 型 {ty}"),
    }
}

const IQ4NL: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];

fn dequant(ty: u32, raw: &[u8], out: &mut [f32]) {
    let h = |i: usize| crate::strata::f16(u16::from_le_bytes([raw[i], raw[i + 1]]));
    match ty {
        0 => out.iter_mut().zip(raw.chunks_exact(4)).for_each(|(o, c)| *o = f32::from_le_bytes(c.try_into().unwrap())),
        1 => out.iter_mut().zip(raw.chunks_exact(2)).for_each(|(o, c)| *o = crate::strata::f16(u16::from_le_bytes([c[0], c[1]]))),
        30 => out.iter_mut().zip(raw.chunks_exact(2)).for_each(|(o, c)| *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)),
        2 | 20 => {
            for (bi, o) in out.chunks_exact_mut(32).enumerate() {
                let d = h(bi * 18);
                let q = &raw[bi * 18 + 2..][..16];
                for j in 0..16 {
                    let (lo, hi) = ((q[j] & 15) as usize, (q[j] >> 4) as usize);
                    (o[j], o[j + 16]) = if ty == 2 { (d * (lo as f32 - 8.0), d * (hi as f32 - 8.0)) } else { (d * IQ4NL[lo], d * IQ4NL[hi]) };
                }
            }
        }
        8 => {
            for (bi, o) in out.chunks_exact_mut(32).enumerate() {
                let d = h(bi * 34);
                o.iter_mut().zip(&raw[bi * 34 + 2..][..32]).for_each(|(o, q)| *o = d * (*q as i8) as f32);
            }
        }
        12 => {
            for (bi, o) in out.chunks_exact_mut(256).enumerate() {
                let r = &raw[bi * 144..][..144];
                let (d, dmin) = (h(bi * 144), h(bi * 144 + 2));
                let sc = &r[4..16];
                let sm = |j: usize| -> (f32, f32) {
                    if j < 4 {
                        ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
                    } else {
                        (((sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4)) as f32, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32)
                    }
                };
                let q = &r[16..];
                for c in 0..4 {
                    let (s1, m1) = sm(2 * c);
                    let (s2, m2) = sm(2 * c + 1);
                    for l in 0..32 {
                        o[c * 64 + l] = d * s1 * (q[c * 32 + l] & 15) as f32 - dmin * m1;
                        o[c * 64 + 32 + l] = d * s2 * (q[c * 32 + l] >> 4) as f32 - dmin * m2;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

/// n-gram 埋め込みの表。1つのテンソルか、行方向に分割した複数のテンソル (名前順) を1つの表として扱う
pub struct PleTable {
    parts: Vec<GTensor>, // 各 [rows, dim]
    map: &'static Mmap,
    pub dim: usize,
}

impl PleTable {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let g = Gguf::open(path)?;
        let mut parts: Vec<(String, GTensor)> = g.tensors.into_iter().filter(|(_, t)| t.dims.len() == 2).collect();
        if parts.is_empty() {
            return Err(std::io::Error::other(format!("{}: n-gram の表が見つからない", path.display())));
        }
        // 分割名の末尾の数字順に並べる
        parts.sort_by_key(|(n, _)| n.rsplit(|c: char| !c.is_ascii_digit()).find(|s| !s.is_empty()).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0));
        let dim = parts[0].1.dims[0];
        Ok(Self { map: g.map, parts: parts.into_iter().map(|(_, t)| t).collect(), dim })
    }

    /// 表全体を非同期にページキャッシュへ読み込む
    pub fn prefetch(&self) {
        self.map.advise(Advice::WillNeed).ok();
    }

    pub fn row(&self, mut r: usize, out: &mut [f32]) {
        for p in &self.parts {
            let rows = p.dims[1];
            if r < rows {
                let (be, bb) = block(p.ty);
                let rb = self.dim / be * bb;
                return dequant(p.ty, &p.data[r * rb..][..rb], out);
            }
            r -= rows;
        }
        panic!("PLE の行 {r} が表の外");
    }
}
