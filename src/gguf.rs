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
        Ok(Self { tensors })
    }
}

/// (1ブロックの要素数, バイト数)
fn block(ty: u32) -> (usize, usize) {
    match ty {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        30 => (1, 2),     // BF16
        2 => (32, 18),    // Q4_0
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        20 => (32, 18),   // IQ4_NL
        _ => panic!("未対応の GGUF 型 {ty}"),
    }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
const IQ4NL: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const IQ4NL_I8: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
fn dequant_iq4nl_scalar(raw: &[u8], out: &mut [f32]) {
    for (bi, o) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let d = crate::strata::f16(u16::from_le_bytes([raw[bi * 18], raw[bi * 18 + 1]]));
        let q = &raw[bi * 18 + 2..][..16];
        for j in 0..16 {
            let (lo, hi) = ((q[j] & 15) as usize, (q[j] >> 4) as usize);
            o[j] = d * IQ4NL[lo];
            o[j + 16] = d * IQ4NL[hi];
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn dequant_iq4nl_avx2(raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    // SAFETY: target_feature = "avx2" がコンパイル時に保証され、各チャンクは 18B 入力 / 32 f32 出力の境界内
    unsafe {
        let lut = _mm_loadu_si128(IQ4NL_I8.as_ptr().cast());
        let mask = _mm_set1_epi8(0x0f);
        for (bi, o) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let bp = raw.as_ptr().add(bi * 18);
            let d = crate::strata::f16(u16::from_le_bytes([*bp, *bp.add(1)]));
            let vd = _mm256_set1_ps(d);
            let q = _mm_loadu_si128(bp.add(2).cast());
            let lo_idx = _mm_and_si128(q, mask);
            let hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
            let lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
            let hi_i8 = _mm_shuffle_epi8(lut, hi_idx);
            let op = o.as_mut_ptr();
            _mm256_storeu_ps(op, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
            _mm256_storeu_ps(op.add(8), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_i8)))));
            _mm256_storeu_ps(op.add(16), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
            _mm256_storeu_ps(op.add(24), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_i8)))));
        }
    }
}

fn dequant(ty: u32, raw: &[u8], out: &mut [f32]) {
    let h = |i: usize| crate::strata::f16(u16::from_le_bytes([raw[i], raw[i + 1]]));
    match ty {
        0 => out.iter_mut().zip(raw.as_chunks::<4>().0).for_each(|(o, c)| *o = f32::from_le_bytes(*c)),
        1 => out.iter_mut().zip(raw.as_chunks::<2>().0).for_each(|(o, c)| *o = crate::strata::f16(u16::from_le_bytes(*c))),
        30 => out.iter_mut().zip(raw.as_chunks::<2>().0).for_each(|(o, c)| *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)),
        2 => {
            for (bi, o) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let d = h(bi * 18);
                let q = &raw[bi * 18 + 2..][..16];
                for j in 0..16 {
                    let (lo, hi) = ((q[j] & 15) as i32 - 8, (q[j] >> 4) as i32 - 8);
                    o[j] = d * lo as f32;
                    o[j + 16] = d * hi as f32;
                }
            }
        }
        20 => {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            dequant_iq4nl_avx2(raw, out);
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            dequant_iq4nl_scalar(raw, out);
        }
        8 => {
            for (bi, o) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let d = h(bi * 34);
                o.iter_mut().zip(&raw[bi * 34 + 2..][..32]).for_each(|(o, q)| *o = d * (*q as i8) as f32);
            }
        }
        12 => {
            for (bi, o) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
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
                    let (ds1, dm1) = (d * s1, dmin * m1);
                    let (ds2, dm2) = (d * s2, dmin * m2);
                    for l in 0..32 {
                        o[c * 64 + l] = ds1 * (q[c * 32 + l] & 15) as f32 - dm1;
                        o[c * 64 + 32 + l] = ds2 * (q[c * 32 + l] >> 4) as f32 - dm2;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

struct PlePart {
    data: &'static [u8],
    start_row: usize,
    end_row: usize,
    ty: u32,
    rb: usize,
}

/// n-gram 埋め込みの表。1つのテンソルか、行方向に分割した複数のテンソル (名前順) を1つの表として扱う
pub struct PleTable {
    parts: Vec<PlePart>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pidfd: i32,
}

impl PleTable {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let g = Gguf::open(path)?;
        let mut raw_parts: Vec<(String, GTensor)> = g.tensors.into_iter().filter(|(_, t)| t.dims.len() == 2).collect();
        if raw_parts.is_empty() {
            return Err(std::io::Error::other(format!("{}: n-gram の表が見つからない", path.display())));
        }
        // 分割名の末尾の数字順に並べる
        raw_parts.sort_by_key(|(n, _)| n.rsplit(|c: char| !c.is_ascii_digit()).find(|s| !s.is_empty()).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0));
        let dim = raw_parts[0].1.dims[0];
        let mut parts = Vec::with_capacity(raw_parts.len());
        let mut start_row = 0usize;
        for (_, t) in raw_parts {
            let (be, bb) = block(t.ty);
            let rb = dim / be * bb;
            let end_row = start_row + t.dims[1];
            parts.push(PlePart { data: t.data, start_row, end_row, ty: t.ty, rb });
            start_row = end_row;
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let pidfd = unsafe {
            unsafe extern "C" {
                fn syscall(num: i64, ...) -> i64;
            }
            // SYS_pidfd_open = 434 (x86_64)
            syscall(434, std::process::id() as i64, 0i64) as i32
        };
        Ok(Self {
            parts,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            pidfd,
        })
    }

    #[inline(always)]
    fn locate(&self, r: usize) -> Option<(&PlePart, usize)> {
        for p in &self.parts {
            if r < p.end_row {
                return Some((p, r - p.start_row));
            }
        }
        None
    }

    /// 複数行の PLE ページを 1 回の process_madvise(MADV_WILLNEED) システムコールで一括非同期先読みする。
    /// コールドキャッシュ時は NVMe 並列キュー (QD=128) で約 10 倍高速化し、ウォーム時は ~40 us で通過する。
    pub fn advise_rows(&self, rows: &[u64]) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if self.pidfd < 0 || rows.is_empty() {
                return;
            }
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct IoVec {
                base: *mut std::ffi::c_void,
                len: usize,
            }
            unsafe extern "C" {
                fn syscall(num: i64, ...) -> i64;
            }
            let mut iovs = [const { std::mem::MaybeUninit::<IoVec>::uninit() }; 1024];
            for chunk in rows.chunks(1024) {
                let mut n = 0usize;
                for &r0 in chunk {
                    if let Some((p, local)) = self.locate(r0 as usize) {
                        let ptr = p.data.as_ptr() as usize + local * p.rb;
                        let p0 = ptr & !4095;
                        let p1 = (ptr + p.rb + 4095) & !4095;
                        iovs[n].write(IoVec { base: p0 as *mut std::ffi::c_void, len: p1 - p0 });
                        n += 1;
                    }
                }
                if n > 0 {
                    // SYS_process_madvise = 440, MADV_WILLNEED = 3
                    unsafe {
                        syscall(440, self.pidfd as i64, iovs.as_ptr() as i64, n as i64, 3i64, 0i64);
                    }
                }
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = rows;
    }

    #[inline]
    pub fn prefetch_row(&self, r: usize) {
        #[cfg(target_arch = "x86_64")]
        if let Some((p, local)) = self.locate(r) {
            let ptr = unsafe { p.data.as_ptr().add(local * p.rb) }.cast::<i8>();
            unsafe {
                std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
                if p.rb > 128 {
                    std::arch::x86_64::_mm_prefetch(ptr.add(64), std::arch::x86_64::_MM_HINT_T0);
                }
                if p.rb > 1 {
                    std::arch::x86_64::_mm_prefetch(ptr.add(p.rb - 1), std::arch::x86_64::_MM_HINT_T0);
                }
            }
        }
    }

    #[inline]
    pub fn row(&self, r: usize, out: &mut [f32]) {
        if let Some((p, local)) = self.locate(r) {
            let off = local * p.rb;
            return dequant(p.ty, &p.data[off..off + p.rb], out);
        }
        panic!("PLE の行 {r} が表の外");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequant_iq4nl_simd_matches_scalar_bit_exact() {
        let mut seed = 0x1357_9bdf_2468_ace0_u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let n_blocks = 64usize;
        let mut raw = vec![0u8; n_blocks * 18];
        for bi in 0..n_blocks {
            // Valid normal/subnormal f16 scales (avoid NaN)
            let h: u16 = match bi {
                0 => 0x0000,
                1 => 0x3c00,
                2 => 0xbc00,
                3 => 0x0001,
                _ => ((next_u8() as u16) | (((next_u8() & 0x7b) as u16) << 8)) & !0x7c00 | (((bi as u16 % 30) + 1) << 10),
            };
            raw[bi * 18..bi * 18 + 2].copy_from_slice(&h.to_le_bytes());
            for j in 0..16 {
                raw[bi * 18 + 2 + j] = next_u8();
            }
        }
        let mut out_scalar = vec![0.0f32; n_blocks * 32];
        let mut out_fast = vec![0.0f32; n_blocks * 32];
        dequant_iq4nl_scalar(&raw, &mut out_scalar);
        dequant(20, &raw, &mut out_fast);
        for (i, (&a, &b)) in out_scalar.iter().zip(&out_fast).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "elem {i}: scalar={a} fast={b}");
        }
    }
}
