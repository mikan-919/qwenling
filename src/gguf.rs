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
        let map = unsafe { Mmap::map(&file)? };
        let b: &[u8] = &map;
        // n-gram の行は飛び飛びに読むので、先読みでページキャッシュを埋めない
        map.advise(Advice::Random)?;
        let err = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {msg}", path.display()));
        if b.len() < 24 || &b[..4] != b"GGUF" {
            return Err(err("GGUF ではない、またはヘッダが途中で切れている"));
        }
        let mut o = 8usize;
        let read_slice = |o: &mut usize, n: usize| -> std::io::Result<&[u8]> {
            let end = o.checked_add(n).ok_or_else(|| err("GGUF オフセットがオーバーフロー"))?;
            let s = b.get(*o..end).ok_or_else(|| err("GGUF が途中で切れている"))?;
            *o = end;
            Ok(s)
        };
        let u32_ = |o: &mut usize| -> std::io::Result<u32> { Ok(u32::from_le_bytes(read_slice(o, 4)?.try_into().unwrap())) };
        let u64_ = |o: &mut usize| -> std::io::Result<u64> { Ok(u64::from_le_bytes(read_slice(o, 8)?.try_into().unwrap())) };
        let str_ = |o: &mut usize| -> std::io::Result<String> {
            let n = usize::try_from(u64_(o)?).map_err(|_| err("文字列長が不正"))?;
            Ok(String::from_utf8_lossy(read_slice(o, n)?).into_owned())
        };
        const MAX_ARRAY_DEPTH: usize = 16;
        fn skip(ty: u32, o: &mut usize, b: &[u8], path: &Path, depth: usize) -> std::io::Result<String> {
            let err = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {msg}", path.display()));
            if depth > MAX_ARRAY_DEPTH {
                return Err(err("GGUF 配列メタデータのネストが深すぎる"));
            }
            let take = |o: &mut usize, n: usize| -> std::io::Result<&[u8]> {
                let end = o.checked_add(n).ok_or_else(|| err("GGUF オフセットがオーバーフロー"))?;
                let s = b.get(*o..end).ok_or_else(|| err("GGUF が途中で切れている"))?;
                *o = end;
                Ok(s)
            };
            let sz = |t| match t {
                0 | 1 | 7 => Some(1usize),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            };
            match ty {
                8 => {
                    let n_u64 = u64::from_le_bytes(take(o, 8)?.try_into().unwrap());
                    let n = usize::try_from(n_u64).map_err(|_| err("文字列長が不正"))?;
                    Ok(String::from_utf8_lossy(take(o, n)?).into_owned())
                }
                9 => {
                    let et = u32::from_le_bytes(take(o, 4)?.try_into().unwrap());
                    let n_u64 = u64::from_le_bytes(take(o, 8)?.try_into().unwrap());
                    let n = usize::try_from(n_u64).map_err(|_| err("配列長が不正"))?;
                    let min_elem = match et {
                        8 => 8usize,
                        9 => 12usize,
                        t => sz(t).ok_or_else(|| err(&format!("未対応の GGUF メタデータ型 {t}")))?,
                    };
                    let rem = b.len().saturating_sub(*o);
                    if n.checked_mul(min_elem).is_none_or(|need| need > rem) {
                        return Err(err("配列長がファイル残長を超えている"));
                    }
                    for _ in 0..n {
                        skip(et, o, b, path, depth + 1)?;
                    }
                    Ok(format!("[{n} 個]"))
                }
                t => {
                    let n = sz(t).ok_or_else(|| err(&format!("未対応の GGUF メタデータ型 {t}")))?;
                    let raw = take(o, n)?;
                    let mut v = [0u8; 8];
                    v[..n].copy_from_slice(raw);
                    Ok(match t {
                        6 => f32::from_le_bytes(v[..4].try_into().unwrap()).to_string(),
                        12 => f64::from_le_bytes(v).to_string(),
                        _ => u64::from_le_bytes(v).to_string(),
                    })
                }
            }
        }
        let nt = usize::try_from(u64_(&mut o)?).map_err(|_| err("テンソル数が不正"))?;
        let nkv = usize::try_from(u64_(&mut o)?).map_err(|_| err("KV 数が不正"))?;
        let mut kv = HashMap::new();
        for _ in 0..nkv {
            let k = str_(&mut o)?;
            let ty = u32_(&mut o)?;
            kv.insert(k, skip(ty, &mut o, b, path, 0)?);
        }
        let mut infos = Vec::with_capacity(nt.min(1024));
        for _ in 0..nt {
            let name = str_(&mut o)?;
            let nd = u32_(&mut o)? as usize;
            let mut dims = Vec::with_capacity(nd.min(16));
            for _ in 0..nd {
                dims.push(usize::try_from(u64_(&mut o)?).map_err(|_| err("次元長が不正"))?);
            }
            let ty = u32_(&mut o)?;
            let off = usize::try_from(u64_(&mut o)?).map_err(|_| err("テンソルオフセットが不正"))?;
            infos.push((name, dims, ty, off));
        }
        let align: usize = kv.get("general.alignment").and_then(|s| s.parse().ok()).unwrap_or(32);
        if align == 0 {
            return Err(err("general.alignment が 0"));
        }
        let base = o.checked_next_multiple_of(align).ok_or_else(|| err("アラインメントがオーバーフロー"))?;
        let mut ranges = Vec::with_capacity(infos.len());
        for (name, dims, ty, off) in infos {
            let n = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| err("テンソル要素数がオーバーフロー"))?;
            let (be, bb) = block(ty).ok_or_else(|| err(&format!("未対応の GGUF 型 {ty}")))?;
            if be == 0 || !n.is_multiple_of(be) {
                return Err(err("テンソル要素数がブロックサイズで割り切れない"));
            }
            let bytes = (n / be).checked_mul(bb).ok_or_else(|| err("テンソルバイト長がオーバーフロー"))?;
            let start = base.checked_add(off).ok_or_else(|| err("テンソル開始位置がオーバーフロー"))?;
            let end = start.checked_add(bytes).ok_or_else(|| err("テンソル終端位置がオーバーフロー"))?;
            if end > b.len() {
                return Err(err("テンソルデータがファイル範囲外"));
            }
            ranges.push((name, dims, ty, start, end));
        }
        let map: &'static Mmap = Box::leak(Box::new(map));
        let b_static: &'static [u8] = map;
        let tensors = ranges.into_iter().map(|(name, dims, ty, start, end)| (name, GTensor { ty, dims, data: &b_static[start..end] })).collect();
        Ok(Self { tensors })
    }
}

/// (1ブロックの要素数, バイト数)
fn block(ty: u32) -> Option<(usize, usize)> {
    match ty {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        30 => Some((1, 2)),     // BF16
        2 => Some((32, 18)),    // Q4_0
        8 => Some((32, 34)),    // Q8_0
        12 => Some((256, 144)), // Q4_K
        20 => Some((32, 18)),   // IQ4_NL
        _ => None,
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

/// 分割 PLE テンソル名から量子化サフィックスや `.weight` を除いてパート番号を抽出する。
fn ple_part_index(name: &str) -> usize {
    let mut s = name.strip_suffix(".weight").unwrap_or(name);
    let lower = s.to_ascii_lowercase();
    for suf in [
        "_iq4_nl", "_iq4_xs", "_q8_0", "_q6_k", "_q5_k_m", "_q5_k_s", "_q5_k", "_q5_1", "_q5_0", "_q4_k_m", "_q4_k_s", "_q4_k", "_q4_1", "_q4_0", "_q3_k",
        "_q2_k", "_bf16", "_f16", "_f32",
    ] {
        if lower.ends_with(suf) {
            s = &s[..s.len() - suf.len()];
            break;
        }
    }
    s.rsplit(|c: char| !c.is_ascii_digit()).find(|tok| !tok.is_empty()).and_then(|tok| tok.parse::<usize>().ok()).unwrap_or(0)
}

impl PleTable {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let invalid = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {msg}", path.display()));
        let g = Gguf::open(path)?;
        let mut raw_parts: Vec<(String, GTensor)> = g.tensors.into_iter().filter(|(_, t)| t.dims.len() == 2).collect();
        if raw_parts.is_empty() {
            return Err(invalid("n-gram の表が見つからない"));
        }
        // 分割名のパート番号順に並べる (_q8_0 等に含まれる数値は除外)
        raw_parts.sort_by(|(a, _), (b, _)| ple_part_index(a).cmp(&ple_part_index(b)).then_with(|| a.cmp(b)));
        let dim = raw_parts[0].1.dims[0];
        if dim == 0 {
            return Err(invalid("PLE の列次元 dim が 0"));
        }
        let mut parts = Vec::with_capacity(raw_parts.len());
        let mut start_row = 0usize;
        for (name, t) in raw_parts {
            if t.dims[0] != dim {
                return Err(invalid(&format!("PLE パート {name} の列次元 {} が先頭パートの {dim} と一致しない", t.dims[0])));
            }
            let (be, bb) = block(t.ty).ok_or_else(|| invalid(&format!("未対応の GGUF 型 {}", t.ty)))?;
            if be == 0 || !dim.is_multiple_of(be) {
                return Err(invalid(&format!("PLE パート {name} の列次元 {dim} が量子化ブロック要素数 {be} で割り切れない")));
            }
            let rb = (dim / be).checked_mul(bb).ok_or_else(|| invalid("PLE 行バイト長がオーバーフロー"))?;
            if rb == 0 {
                return Err(invalid(&format!("PLE パート {name} の行バイト長が 0")));
            }
            let rows = t.dims[1];
            let expected_bytes = rows.checked_mul(rb).ok_or_else(|| invalid("PLE パートバイト長がオーバーフロー"))?;
            if expected_bytes > t.data.len() {
                return Err(invalid(&format!("PLE パート {name} のデータが不足している ({} < {expected_bytes})", t.data.len())));
            }
            let end_row = start_row.checked_add(rows).ok_or_else(|| invalid("PLE 行数がオーバーフロー"))?;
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

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for PleTable {
    fn drop(&mut self) {
        if self.pidfd >= 0 {
            unsafe extern "C" {
                fn close(fd: i32) -> i32;
            }
            unsafe {
                let _ = close(self.pidfd);
            }
        }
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

    #[test]
    fn gguf_open_rejects_short_or_corrupt_files_without_panic() {
        let tmp = std::env::temp_dir().join(format!("qwenling_bad_gguf_{}.gguf", std::process::id()));
        // 1. 2-byte file (< 4 bytes magic) must return Err, not panic on &b[..4]
        std::fs::write(&tmp, b"GG").unwrap();
        assert!(Gguf::open(&tmp).is_err());

        // 2. Truncated header with valid magic (8 bytes, missing nt/nkv) must return Err, not panic
        std::fs::write(&tmp, b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(Gguf::open(&tmp).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf(kv_bytes: &[u8], nkv: u64, tensors: &[(&str, &[u64], u32, &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&nkv.to_le_bytes());
        buf.extend_from_slice(kv_bytes);
        let mut off = 0u64;
        for &(name, dims, ty, data) in tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            off += data.len() as u64;
        }
        let aligned = buf.len().next_multiple_of(32);
        buf.resize(aligned, 0);
        for &(_, _, _, data) in tensors {
            buf.extend_from_slice(data);
        }
        buf
    }

    #[test]
    fn gguf_open_rejects_unknown_tensor_type() {
        let tmp = std::env::temp_dir().join(format!("qwenling_unknown_ty_{}.gguf", std::process::id()));
        let bytes = build_gguf(&[], 0, &[("bad", &[4], 999, &[0u8; 16])]);
        std::fs::write(&tmp, &bytes).unwrap();
        let err = Gguf::open(&tmp).err().expect("unknown type must return Err");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn gguf_open_rejects_deeply_nested_array_metadata() {
        let tmp = std::env::temp_dir().join(format!("qwenling_deep_arr_{}.gguf", std::process::id()));
        let mut kv = Vec::new();
        write_gguf_str(&mut kv, "deep");
        for _ in 0..18 {
            kv.extend_from_slice(&9u32.to_le_bytes());
            kv.extend_from_slice(&9u32.to_le_bytes());
            kv.extend_from_slice(&1u64.to_le_bytes());
        }
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&0u32.to_le_bytes());
        kv.extend_from_slice(&0u64.to_le_bytes());
        let bytes = build_gguf(&kv, 1, &[]);
        std::fs::write(&tmp, &bytes).unwrap();
        let err = Gguf::open(&tmp).err().expect("deeply nested array must return Err");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn ple_open_rejects_q4k_dim_128_and_mismatched_dims() {
        let tmp = std::env::temp_dir().join(format!("qwenling_ple_q4k_{}.gguf", std::process::id()));
        let bytes = build_gguf(&[], 0, &[("ple.0", &[128, 2], 12, &[0u8; 144])]);
        std::fs::write(&tmp, &bytes).unwrap();
        let err = PleTable::open(&tmp).err().expect("Q4_K dim=128 must return Err");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        let bytes_mismatch = build_gguf(&[], 0, &[("ple.0", &[32, 2], 0, &[0u8; 256]), ("ple.1", &[64, 2], 0, &[0u8; 512])]);
        std::fs::write(&tmp, &bytes_mismatch).unwrap();
        let err = PleTable::open(&tmp).err().expect("mismatched 2D dims must return Err");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn ple_part_index_handles_quant_suffixes_and_sorts_correctly() {
        let mut names = vec!["ple_part_10_q8_0", "ple_part_2_q8_0", "ple_part_1_q4_0.weight", "ple_part_0_q8_0"];
        names.sort_by(|a, b| ple_part_index(a).cmp(&ple_part_index(b)).then_with(|| a.cmp(b)));
        assert_eq!(names, vec!["ple_part_0_q8_0", "ple_part_1_q4_0.weight", "ple_part_2_q8_0", "ple_part_10_q8_0"]);
        assert_eq!(ple_part_index("per_layer_token_embd.3.weight"), 3);
    }
}
