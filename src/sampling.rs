//! 確率サンプリング (temperature / top-k / top-p / min-p) と厳密な投機的デコード検証 (Speculative Sampling)。
//! Qwen4-35B-A3B の generation_config.json に合わせ、既定値は temperature=1.0, top_k=20, top_p=0.95。

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_K: usize = 20;
pub const DEFAULT_TOP_P: f32 = 0.95;
pub const DEFAULT_MIN_P: f32 = 0.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleConfig {
    /// <= 0.0 なら貪欲法 (argmax)。既定 1.0。
    pub temperature: f32,
    /// 0 なら無効。既定 20。
    pub top_k: usize,
    /// >= 1.0 なら無効。既定 0.95。
    pub top_p: f32,
    /// <= 0.0 なら無効。既定 0.0。
    pub min_p: f32,
    /// 固定シード (None なら実行ごとにランダム初期化)。
    pub seed: Option<u64>,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self { temperature: DEFAULT_TEMPERATURE, top_k: DEFAULT_TOP_K, top_p: DEFAULT_TOP_P, min_p: DEFAULT_MIN_P, seed: None }
    }
}

impl SampleConfig {
    #[cfg(test)]
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: None }
    }

    pub fn is_greedy(self) -> bool {
        !self.temperature.is_finite() || self.temperature <= 0.0 || !(1.0 / self.temperature).is_finite()
    }

    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("QWENLING_TEMP")
            && !v.trim().is_empty()
        {
            cfg.temperature = parse_temperature(&v).unwrap_or_else(|e| panic!("QWENLING_TEMP: {e}"));
        }
        if let Ok(v) = std::env::var("QWENLING_TOP_K")
            && !v.trim().is_empty()
        {
            cfg.top_k = parse_top_k(&v).unwrap_or_else(|e| panic!("QWENLING_TOP_K: {e}"));
        }
        if let Ok(v) = std::env::var("QWENLING_TOP_P")
            && !v.trim().is_empty()
        {
            cfg.top_p = parse_top_p(&v).unwrap_or_else(|e| panic!("QWENLING_TOP_P: {e}"));
        }
        if let Ok(v) = std::env::var("QWENLING_MIN_P")
            && !v.trim().is_empty()
        {
            cfg.min_p = parse_min_p(&v).unwrap_or_else(|e| panic!("QWENLING_MIN_P: {e}"));
        }
        if let Ok(v) = std::env::var("QWENLING_SEED")
            && !v.trim().is_empty()
        {
            cfg.seed = parse_seed(&v).unwrap_or_else(|e| panic!("QWENLING_SEED: {e}"));
        }
        cfg
    }

    pub fn summary(self) -> String {
        if self.is_greedy() {
            "greedy(t=0)".into()
        } else {
            let mut s = format!("t={:.2}", self.temperature);
            if self.top_k > 0 {
                s.push_str(&format!(",k={}", self.top_k));
            }
            if self.top_p < 1.0 {
                s.push_str(&format!(",p={:.2}", self.top_p));
            }
            if self.min_p > 0.0 {
                s.push_str(&format!(",min_p={:.2}", self.min_p));
            }
            if let Some(seed) = self.seed {
                s.push_str(&format!(",seed={seed}"));
            }
            s
        }
    }
}

pub fn parse_temperature(raw: &str) -> Result<f32, String> {
    let v: f32 = raw.trim().parse().map_err(|_| format!("不正な temperature: {raw}"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!("temperature は 0 以上の有限値で指定してください (指定値: {raw})"));
    }
    Ok(v)
}

pub fn parse_top_k(raw: &str) -> Result<usize, String> {
    raw.trim().parse::<usize>().map_err(|_| format!("top_k は 0 以上の整数で指定してください (指定値: {raw})"))
}

pub fn parse_top_p(raw: &str) -> Result<f32, String> {
    let v: f32 = raw.trim().parse().map_err(|_| format!("不正な top_p: {raw}"))?;
    if !v.is_finite() || v <= 0.0 || v > 1.0 {
        return Err(format!("top_p は (0, 1] の範囲で指定してください (指定値: {raw})"));
    }
    Ok(v)
}

pub fn parse_min_p(raw: &str) -> Result<f32, String> {
    let v: f32 = raw.trim().parse().map_err(|_| format!("不正な min_p: {raw}"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!("min_p は [0, 1] の範囲で指定してください (指定値: {raw})"));
    }
    Ok(v)
}

pub fn parse_seed(raw: &str) -> Result<Option<u64>, String> {
    let s = raw.trim();
    if matches!(s, "random" | "none" | "auto") {
        return Ok(None);
    }
    s.parse::<u64>().map(Some).map_err(|_| format!("seed は 0 以上の整数または random で指定してください (指定値: {raw})"))
}

/// SplitMix64 ベースの再現可能な擬似乱数生成器 (GPU の gpu_sample_cands と同一のハッシュ式を共有)
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

static RNG_SALT: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub fn u64_to_unit_f32(v: u64) -> f32 {
    ((v >> 40) as f32) * (1.0 / 16_777_216.0)
}

impl Rng {
    pub fn new(seed: Option<u64>) -> Self {
        let s = match seed {
            Some(s) => s,
            None => {
                let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
                let salt = RNG_SALT.fetch_add(1, Ordering::Relaxed);
                let pid = std::process::id() as u64;
                splitmix64(nanos ^ pid.rotate_left(17) ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            }
        };
        Self { state: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        u64_to_unit_f32(self.next_u64())
    }
}

/// 候補 `(token_id, logit)` 群 (可変スクラッチ) から `SampleConfig` に従う正規化確率分布を `out` にゼロアロケーションで構築する。
/// `top_k > 0` のときは `select_nth_unstable_by` で上位 k 個のみ抽出・ソートし、重複 ID が含まれた場合のみ全ソートへフォールバックする。
pub fn build_probs_from_cands_into(cands: &mut Vec<(u32, f32)>, out: &mut Vec<(u32, f32)>, cfg: SampleConfig) {
    assert!(!cands.is_empty());
    let fallback_id = cands[0].0;
    cands.retain(|&(_, v)| v.is_finite());
    out.clear();
    if cands.is_empty() {
        out.push((fallback_id, 1.0));
        return;
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if cfg.is_greedy() {
        let best = *cands.iter().min_by(|a, b| cmp(a, b)).unwrap();
        out.push((best.0, 1.0));
        return;
    }
    let limit = if cfg.top_k > 0 { cfg.top_k.min(cands.len()) } else { cands.len() };
    // 高速パス: top_k < cands.len() かつ上位 k 件に重複 ID がなければ全ソートを回避 (O(N + k log k))
    let used_fast = if cfg.top_k > 0 && limit < cands.len() {
        cands.select_nth_unstable_by(limit - 1, cmp);
        cands[..limit].sort_unstable_by(cmp);
        let has_dup = (1..limit).any(|i| cands[..i].iter().any(|&(id, _)| id == cands[i].0));
        if !has_dup {
            out.extend_from_slice(&cands[..limit]);
            true
        } else {
            false
        }
    } else {
        false
    };
    if !used_fast {
        cands.sort_unstable_by(cmp);
        for &(id, v) in cands.iter() {
            if !out.iter().any(|&(eid, _)| eid == id) {
                out.push((id, v));
                if out.len() >= limit {
                    break;
                }
            }
        }
    }

    let inv_t = 1.0 / cfg.temperature;
    let max_l = out[0].1;
    let mut sum = 0.0f64;
    for (_, v) in out.iter_mut() {
        let scaled = (*v - max_l) * inv_t;
        let w = if scaled < -104.0 { 0.0 } else { scaled.exp() };
        *v = w;
        sum += w as f64;
    }
    let inv_sum = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    for (_, p) in out.iter_mut() {
        *p *= inv_sum;
    }
    // min_p フィルタ (先頭 1 語は必ず保持)
    if cfg.min_p > 0.0 {
        let thresh = out[0].1 * cfg.min_p;
        let keep = out.iter().position(|&(_, p)| p < thresh).unwrap_or(out.len()).max(1);
        out.truncate(keep);
    }
    // top_p (nucleus) フィルタ (累積確率が初めて top_p 以上になるトークンまで保持)
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = out.len();
        for (i, &(_, p)) in out.iter().enumerate() {
            cum += p as f64;
            if cum >= cfg.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        out.truncate(keep.max(1));
    }
    // 再正規化
    let final_sum: f64 = out.iter().map(|&(_, p)| p as f64).sum();
    if final_sum > 0.0 {
        let inv = (1.0 / final_sum) as f32;
        for (_, p) in out.iter_mut() {
            *p *= inv;
        }
    } else {
        out.truncate(1);
        out[0].1 = 1.0;
    }
}

/// 候補 `(token_id, logit)` 群から `SampleConfig` に従う正規化確率分布 `Vec<(token_id, prob)>` (確率降順) を構築する。
#[cfg(test)]
pub fn build_probs_from_cands(cands: &[(u32, f32)], cfg: SampleConfig) -> Vec<(u32, f32)> {
    let mut scratch = cands.to_vec();
    let mut out = Vec::with_capacity(if cfg.top_k > 0 { cfg.top_k.min(cands.len()) } else { cands.len() });
    build_probs_from_cands_into(&mut scratch, &mut out, cfg);
    out
}

/// 全語彙 logits `&[f32]` から厳密に `SampleConfig` の確率分布を `out` へ構築する (`scratch` を再利用)。
pub fn build_probs_full_into(logits: &[f32], scratch: &mut Vec<(u32, f32)>, out: &mut Vec<(u32, f32)>, cfg: SampleConfig) {
    assert!(!logits.is_empty());
    out.clear();
    if cfg.is_greedy() {
        let best_i =
            logits.iter().enumerate().filter(|(_, v)| v.is_finite()).max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia))).map_or(0, |(i, _)| i);
        out.push((best_i as u32, 1.0));
        return;
    }
    // top_k > 0 なら全語彙から厳密上位 top_k 個を O(V) で抽出すれば十分
    if cfg.top_k > 0 && cfg.top_k < logits.len() {
        scratch.clear();
        scratch.reserve(logits.len().saturating_sub(scratch.capacity()));
        scratch.extend(logits.iter().enumerate().map(|(i, &v)| (i as u32, v)));
        build_probs_from_cands_into(scratch, out, cfg);
        return;
    }
    // top_k == 0 (全語彙): まず全語彙で max と分配関数 Z を厳密計算する
    let inv_t = 1.0 / cfg.temperature;
    let max_l = logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() {
        out.push((0, 1.0));
        return;
    }
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let scaled = (v - max_l) * inv_t;
            // IEEE-754 f32 では (-103.97208).exp() == 0.0 (非正規化数含め完全一致)
            if scaled >= -104.0 {
                let w = scaled.exp();
                if w > 0.0 {
                    sum += w as f64;
                    out.push((i as u32, w));
                }
            }
        }
    }
    if out.is_empty() || sum <= 0.0 {
        out.clear();
        out.push((0, 1.0));
        return;
    }
    let inv_sum = (1.0 / sum) as f32;
    for (_, p) in out.iter_mut() {
        *p *= inv_sum;
    }
    // min_p による事前刈り込み (ソート対象を劇的に削減)
    if cfg.min_p > 0.0 {
        let max_p = out.iter().map(|&(_, p)| p).fold(0.0f32, f32::max);
        let thresh = max_p * cfg.min_p;
        out.retain(|&(_, p)| p >= thresh);
        if out.is_empty() {
            out.push((0, 1.0));
            return;
        }
    }
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = out.len();
        for (i, &(_, p)) in out.iter().enumerate() {
            cum += p as f64;
            if cum >= cfg.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        out.truncate(keep.max(1));
    }
    let final_sum: f64 = out.iter().map(|&(_, p)| p as f64).sum();
    if final_sum > 0.0 {
        let inv = (1.0 / final_sum) as f32;
        for (_, p) in out.iter_mut() {
            *p *= inv;
        }
    } else {
        out.truncate(1);
        out[0].1 = 1.0;
    }
}

/// 全語彙 logits `&[f32]` から厳密に `SampleConfig` の確率分布 `Vec<(token_id, prob)>` を構築する。
pub fn build_probs_full(logits: &[f32], cfg: SampleConfig) -> Vec<(u32, f32)> {
    let mut scratch = Vec::new();
    let mut out = Vec::new();
    build_probs_full_into(logits, &mut scratch, &mut out, cfg);
    out
}

/// 正規化確率分布 `[(token_id, prob)]` から 1 トークンをサンプリングする。
pub fn sample_from_probs(probs: &[(u32, f32)], rng: &mut Rng) -> u32 {
    debug_assert!(!probs.is_empty());
    if probs.len() == 1 {
        return probs[0].0;
    }
    let u = rng.next_f32() as f64;
    let mut cum = 0.0f64;
    for &(id, p) in probs {
        cum += p as f64;
        if u < cum {
            return id;
        }
    }
    probs[probs.len() - 1].0
}

pub fn sample_from_logits(logits: &[f32], cfg: SampleConfig, rng: &mut Rng) -> u32 {
    let probs = build_probs_full(logits, cfg);
    sample_from_probs(&probs, rng)
}

/// OpenAI API 拡張サンプリング指定 (`presence_penalty` / `frequency_penalty` / `logit_bias` / `logprobs`)。
/// いずれも無効 (`Default`) の場合は既存の 576 候補 Coarse-to-Fine / Greedy argmax 高速パスをそのまま使用する。
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplingExtras<'a> {
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: &'a [(u32, f32)],
    pub top_logprobs: Option<usize>,
}

impl<'a> SamplingExtras<'a> {
    #[inline]
    pub fn has_penalties(self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    #[inline]
    pub fn has_logit_mods(self) -> bool {
        self.has_penalties() || !self.logit_bias.is_empty()
    }

    #[inline]
    pub fn needs_exact_logits(self) -> bool {
        self.has_logit_mods() || self.top_logprobs.is_some()
    }
}

/// 1 トークン位置の修飾後 full-vocab `log_softmax` 対数確率と上位候補 (トークナイザ非依存の ID + logprob)。
#[derive(Clone, Debug, PartialEq)]
pub struct RawTokenLogprob {
    pub token_id: u32,
    pub logprob: f64,
    pub top_candidates: Vec<(u32, f64)>,
}

/// 生成済みトークン出現回数 `counts` + 投機的検証中の追加プレフィックス `extra_prefix` に応じた反復ペナルティと
/// `logit_bias` を有限ロジットへ in-place 適用する (`-inf` 等にマスクされた非有限ロジットは変更しない)。
pub fn apply_logit_mods_with_extra(logits: &mut [f32], extras: SamplingExtras<'_>, counts: &HashMap<u32, u32>, extra_prefix: &[u32]) {
    if extras.has_penalties() {
        for (&id, &cnt) in counts {
            if cnt > 0
                && let Some(l) = logits.get_mut(id as usize)
                && l.is_finite()
            {
                *l -= (cnt as f32) * extras.frequency_penalty + extras.presence_penalty;
            }
        }
        for (idx, &id) in extra_prefix.iter().enumerate() {
            if let Some(l) = logits.get_mut(id as usize)
                && l.is_finite()
            {
                let first_occurrence = counts.get(&id).copied().unwrap_or(0) == 0 && !extra_prefix[..idx].contains(&id);
                *l -= extras.frequency_penalty + if first_occurrence { extras.presence_penalty } else { 0.0 };
            }
        }
    }
    for &(id, bias) in extras.logit_bias {
        if let Some(l) = logits.get_mut(id as usize)
            && l.is_finite()
        {
            *l += bias;
        }
    }
}

/// 修飾後の全語彙 logits から `f64` 精度で厳密な `log_softmax` を計算し、選択トークンと上位 `top_k` 個の対数確率を返す。
pub fn compute_raw_logprob(logits: &[f32], chosen_id: u32, top_k: usize) -> RawTokenLogprob {
    let max_l = logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let log_z = if max_l.is_finite() {
        let max_d = max_l as f64;
        let sum_exp: f64 = logits.iter().map(|&x| if x.is_finite() { (x as f64 - max_d).exp() } else { 0.0 }).sum();
        max_d + sum_exp.ln()
    } else {
        f64::NAN
    };
    let lp_of = |id: u32| -> f64 {
        let v = logits.get(id as usize).copied().unwrap_or(f32::NEG_INFINITY);
        if v.is_finite() && log_z.is_finite() {
            let lp = (v as f64) - log_z;
            if lp.is_finite() { lp } else { -9999.0 }
        } else {
            -9999.0
        }
    };
    let k = top_k.min(logits.len());
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let logit_better = |ia: u32, a: f32, ib: u32, b: f32| -> std::cmp::Ordering {
        match (a.is_finite(), b.is_finite()) {
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (true, true) => a.total_cmp(&b).then_with(|| ib.cmp(&ia)),
            (false, false) => ib.cmp(&ia),
        }
    };
    if k > 0 {
        for (i, &x) in logits.iter().enumerate() {
            let id = i as u32;
            if best.len() == k {
                let (last_id, last_x) = best[k - 1];
                if !logit_better(id, x, last_id, last_x).is_gt() {
                    continue;
                }
            }
            let pos = best.iter().position(|&(bid, bx)| logit_better(id, x, bid, bx).is_gt()).unwrap_or(best.len());
            best.insert(pos, (id, x));
            if best.len() > k {
                best.pop();
            }
        }
    }
    let top_candidates = best.into_iter().map(|(id, _)| (id, lp_of(id))).collect();
    RawTokenLogprob { token_id: chosen_id, logprob: lp_of(chosen_id), top_candidates }
}

#[inline]
fn prob_of(dist: &[(u32, f32)], tok: u32) -> f32 {
    dist.iter().find_map(|&(id, p)| (id == tok).then_some(p)).unwrap_or(0.0)
}

/// 遅延評価・ゼロアロケーション版 Speculative Rejection Sampling (スロット採択フック付き)。
/// `fill_target_dist(j, p_buf)` 直後にそのスロットの確定トークン `chosen` が決まった時点で `on_chosen(j, chosen)` を呼ぶため、
/// 呼び出し側は現在ピン留めバッファ上にあるスロット `j` の修飾済み logits から追加 D2H なしで `RawTokenLogprob` を算出できる。
#[allow(clippy::too_many_arguments)]
pub fn verify_speculative_lazy_with_hook(
    drafts: &[u32],
    mut fill_draft_dist: impl FnMut(usize, &mut Vec<(u32, f32)>),
    mut fill_target_dist: impl FnMut(usize, &mut Vec<(u32, f32)>),
    q_buf: &mut Vec<(u32, f32)>,
    p_buf: &mut Vec<(u32, f32)>,
    res_buf: &mut Vec<(u32, f32)>,
    rng: &mut Rng,
    mut on_chosen: impl FnMut(usize, u32),
) -> (Vec<u32>, usize) {
    let gamma = drafts.len();
    let mut accepted = Vec::with_capacity(gamma + 1);

    for (j, &d) in drafts.iter().enumerate() {
        fill_target_dist(j, p_buf);
        fill_draft_dist(j, q_buf);
        let p_d = prob_of(p_buf, d);
        let q_d = prob_of(q_buf, d);
        let accept = if p_d <= 0.0 {
            false
        } else if p_d >= q_d {
            true
        } else {
            (rng.next_f32() as f64) * (q_d as f64) < (p_d as f64)
        };
        if accept {
            accepted.push(d);
            on_chosen(j, d);
        } else {
            // 残差分布 p'(x) = norm(max(0, p(x) - q(x))) から 1 トークン再サンプリング
            res_buf.clear();
            let mut sum = 0.0f64;
            if p_buf.len() > 32 && q_buf.len() > 8 {
                q_buf.sort_unstable_by_key(|&(id, _)| id);
                for &(id, p_x) in p_buf.iter() {
                    let q_x = q_buf.binary_search_by_key(&id, |&(qid, _)| qid).map(|idx| q_buf[idx].1).unwrap_or(0.0);
                    let diff = p_x - q_x;
                    if diff > 0.0 {
                        res_buf.push((id, diff));
                        sum += diff as f64;
                    }
                }
            } else {
                for &(id, p_x) in p_buf.iter() {
                    let q_x = prob_of(q_buf, id);
                    let diff = p_x - q_x;
                    if diff > 0.0 {
                        res_buf.push((id, diff));
                        sum += diff as f64;
                    }
                }
            }
            let next_tok = if sum > 1e-12 {
                let inv = (1.0 / sum) as f32;
                for (_, w) in res_buf.iter_mut() {
                    *w *= inv;
                }
                sample_from_probs(res_buf, rng)
            } else {
                sample_from_probs(p_buf, rng)
            };
            accepted.push(next_tok);
            on_chosen(j, next_tok);
            return (accepted, j + 1);
        }
    }

    // 全草稿トークンが採択されたので、末尾のボーナス 1 トークンをターゲット分布からサンプリング
    fill_target_dist(gamma, p_buf);
    let bonus = sample_from_probs(p_buf, rng);
    accepted.push(bonus);
    on_chosen(gamma, bonus);
    (accepted, gamma + 1)
}

/// 遅延評価・ゼロアロケーション版 Speculative Rejection Sampling。
/// 各スロット j のターゲット分布 `p_buf` と草稿分布 `q_buf` を必要になった時点で初めて計算するため、
/// 途中棄却時に後続スロット (`j+1..=gamma`) の分布計算・D2H 転送を完全にスキップする。
#[cfg(test)]
pub fn verify_speculative_lazy(
    drafts: &[u32],
    fill_draft_dist: impl FnMut(usize, &mut Vec<(u32, f32)>),
    fill_target_dist: impl FnMut(usize, &mut Vec<(u32, f32)>),
    q_buf: &mut Vec<(u32, f32)>,
    p_buf: &mut Vec<(u32, f32)>,
    res_buf: &mut Vec<(u32, f32)>,
    rng: &mut Rng,
) -> (Vec<u32>, usize) {
    verify_speculative_lazy_with_hook(drafts, fill_draft_dist, fill_target_dist, q_buf, p_buf, res_buf, rng, |_, _| {})
}

/// 厳密 Speculative Rejection Sampling (Leviathan et al. 2023 / Chen et al. 2023)。
/// 草稿 7 語 `drafts` と草稿分布 `draft_dists[0..7]`、ターゲット分布 `target_dists[0..8]` から
/// ターゲット単体サンプリングと数学的に完全一致する分布で `(accepted_tokens, keep)` を返す。
/// - `keep` (1..=8): KV/GDN へ確定すべきトークン数 (`anchor` + 採択された草稿数)
/// - `accepted_tokens` (長さ `keep`): 今回出力する新規トークン列
#[cfg(test)]
pub fn verify_speculative(drafts: &[u32], draft_dists: &[Vec<(u32, f32)>], target_dists: &[Vec<(u32, f32)>], rng: &mut Rng) -> (Vec<u32>, usize) {
    debug_assert_eq!(draft_dists.len(), drafts.len());
    debug_assert_eq!(target_dists.len(), drafts.len() + 1);
    let (mut q_buf, mut p_buf, mut res_buf) = (Vec::new(), Vec::new(), Vec::new());
    verify_speculative_lazy(
        drafts,
        |j, dst| {
            dst.clear();
            dst.extend_from_slice(&draft_dists[j]);
        },
        |j, dst| {
            dst.clear();
            dst.extend_from_slice(&target_dists[j]);
        },
        &mut q_buf,
        &mut p_buf,
        &mut res_buf,
        rng,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_matches_argmax_and_breaks_ties_by_lowest_id() {
        let logits = [1.0f32, 3.5, 3.5, 2.0];
        let mut rng = Rng::new(Some(1));
        assert_eq!(sample_from_logits(&logits, SampleConfig::greedy(), &mut rng), 1);
    }

    #[test]
    fn top_k_top_p_min_p_filter_correctly() {
        // softmax @ T=1: exp(0)=1, exp(-1)=0.3679, exp(-2)=0.1353, exp(-5)=0.0067
        let cands = [(10u32, 5.0f32), (20, 4.0), (30, 3.0), (40, 0.0)];
        let p_k2 = build_probs_from_cands(&cands, SampleConfig { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, seed: None });
        assert_eq!(p_k2.len(), 2);
        assert_eq!(p_k2[0].0, 10);
        assert_eq!(p_k2[1].0, 20);
        assert!((p_k2.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);

        // min_p = 0.2 -> 0.3679/1.0 = 0.368 >= 0.2 は残るが、0.135 < 0.2 は落ちる
        let p_minp = build_probs_from_cands(&cands, SampleConfig { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.2, seed: None });
        assert_eq!(p_minp.iter().map(|x| x.0).collect::<Vec<_>>(), vec![10, 20]);

        // top_p = 0.7 -> 先頭が 1/(1+0.3679+0.1353+0.0067) = 0.662 < 0.7、2番目足して 0.906 >= 0.7 -> 2個残る
        let p_topp = build_probs_from_cands(&cands, SampleConfig { temperature: 1.0, top_k: 0, top_p: 0.7, min_p: 0.0, seed: None });
        assert_eq!(p_topp.iter().map(|x| x.0).collect::<Vec<_>>(), vec![10, 20]);
    }

    #[test]
    fn speculative_rejection_sampling_is_mathematically_unbiased() {
        // ターゲット分布 p = [0.50, 0.30, 0.15, 0.05] に対し、意図的に大きくズレた草稿分布 q = [0.10, 0.60, 0.25, 0.05] で
        // 1 ステップ Speculative Rejection Sampling を 10 万回実行し、経験分布が p に厳密収束することを確認する!
        let p = vec![(0u32, 0.50f32), (1, 0.30), (2, 0.15), (3, 0.05)];
        let q = vec![(0u32, 0.10f32), (1, 0.60), (2, 0.25), (3, 0.05)];
        let mut rng = Rng::new(Some(20261206));
        let mut counts = [0usize; 4];
        let trials = 100_000usize;
        let target_dists = vec![p.clone(), p.clone()];
        let draft_dists = vec![q.clone()];
        for _ in 0..trials {
            let d = sample_from_probs(&q, &mut rng);
            let (acc, _keep) = verify_speculative(&[d], &draft_dists, &target_dists, &mut rng);
            counts[acc[0] as usize] += 1;
        }
        for (i, &expected) in [0.50f64, 0.30, 0.15, 0.05].iter().enumerate() {
            let empirical = counts[i] as f64 / trials as f64;
            assert!((empirical - expected).abs() < 0.006, "token {i}: empirical={empirical:.4} vs expected={expected:.4}");
        }
    }

    #[test]
    fn partial_select_cands_handles_duplicates_and_underflow_exact() {
        assert_eq!((-104.0f32).exp(), 0.0f32);
        // Unique top-k fast path vs full sort
        let mut cands: Vec<(u32, f32)> = (0..576u32).map(|i| (i * 7 + 3, ((i as f32) * 0.37).sin() * 10.0)).collect();
        let cfg = SampleConfig { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: None };
        let got = build_probs_from_cands(&cands, cfg);
        assert!(got.len() <= 20 && !got.is_empty());
        assert!((got.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);

        // Adversarial duplicate ID in top-k must trigger fallback and still return 3 unique IDs
        let dup_cands = [(10u32, 9.0f32), (10, 8.5), (20, 8.0), (30, 7.0), (40, 1.0), (50, -200.0)];
        let got_dup = build_probs_from_cands(&dup_cands, SampleConfig { temperature: 1.0, top_k: 3, top_p: 1.0, min_p: 0.0, seed: None });
        assert_eq!(got_dup.iter().map(|x| x.0).collect::<Vec<_>>(), vec![10, 20, 30]);

        // Underflow skip in build_probs_full (top_k=0) is exact
        cands.clear();
        let logits = vec![10.0f32, 9.0, -500.0, -100.0, -94.0, f32::NEG_INFINITY];
        let full = build_probs_full(&logits, SampleConfig { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: None });
        assert_eq!(full[0].0, 0);
        assert_eq!(full[1].0, 1);
        assert!(!full.iter().any(|&(id, _)| id == 2 || id == 5));
    }

    #[test]
    fn lazy_speculative_skips_unneeded_slots_and_matches_eager() {
        let p0 = vec![(0u32, 1.0f32)];
        let p1 = vec![(1u32, 0.9f32), (2, 0.1)];
        let q0 = vec![(0u32, 1.0f32)];
        let q1 = vec![(3u32, 1.0f32)]; // guaranteed rejection at j=1 (p_d = 0)
        let drafts = [0u32, 3, 4, 5, 6, 7, 8];
        let target_dists = vec![p0, p1.clone(), p1.clone(), p1.clone(), p1.clone(), p1.clone(), p1.clone(), p1];
        let draft_dists = vec![q0, q1.clone(), q1.clone(), q1.clone(), q1.clone(), q1.clone(), q1];

        let mut rng_eager = Rng::new(Some(999));
        let eager = verify_speculative(&drafts, &draft_dists, &target_dists, &mut rng_eager);

        let mut rng_lazy = Rng::new(Some(999));
        let mut target_evals = 0usize;
        let mut draft_evals = 0usize;
        let (mut qb, mut pb, mut rb) = (Vec::new(), Vec::new(), Vec::new());
        let lazy = verify_speculative_lazy(
            &drafts,
            |j, dst| {
                draft_evals += 1;
                dst.clear();
                dst.extend_from_slice(&draft_dists[j]);
            },
            |j, dst| {
                target_evals += 1;
                dst.clear();
                dst.extend_from_slice(&target_dists[j]);
            },
            &mut qb,
            &mut pb,
            &mut rb,
            &mut rng_lazy,
        );
        assert_eq!(lazy, eager);
        assert_eq!(lazy.1, 2); // slot 0 accepted, slot 1 rejected -> keep = 2
        assert_eq!(target_evals, 2); // slots 2..=7 NEVER evaluated!
        assert_eq!(draft_evals, 2);
        assert_eq!(rng_lazy.next_u64(), rng_eager.next_u64());
    }

    #[test]
    fn logit_mods_apply_presence_once_frequency_linearly_and_preserve_non_finite() {
        let mut logits = vec![10.0f32, 10.0, 10.0, 10.0, f32::NEG_INFINITY];
        let mut counts = HashMap::new();
        counts.insert(0u32, 2); // base count = 2
        counts.insert(4u32, 3); // masked -inf token must stay -inf
        let bias = [(1u32, -100.0f32), (2u32, 5.5f32), (4u32, 50.0f32)];
        let extras = SamplingExtras { presence_penalty: 1.5, frequency_penalty: 0.5, logit_bias: &bias, top_logprobs: None };
        // extra_prefix has token 0 once (total count = 3, presence applied ONCE!) and token 3 twice (total count = 2, presence applied ONCE!)
        apply_logit_mods_with_extra(&mut logits, extras, &counts, &[0, 3, 3]);
        // token 0: 10.0 - (3 * 0.5 + 1.5) = 7.0
        assert!((logits[0] - 7.0).abs() < 1e-6);
        // token 1: 10.0 + (-100.0) = -90.0
        assert!((logits[1] - (-90.0)).abs() < 1e-6);
        // token 2: 10.0 + 5.5 = 15.5
        assert!((logits[2] - 15.5).abs() < 1e-6);
        // token 3: 10.0 - (2 * 0.5 + 1.5) = 7.5
        assert!((logits[3] - 7.5).abs() < 1e-6);
        // token 4: stays -inf
        assert!(logits[4].is_infinite() && logits[4].is_sign_negative());
    }

    #[test]
    fn compute_raw_logprob_exact_log_softmax_and_tie_break() {
        let logits = [2.0f32, 4.0, 4.0, 1.0, f32::NEG_INFINITY];
        let lp = compute_raw_logprob(&logits, 3, 3);
        assert_eq!(lp.token_id, 3);
        assert_eq!(lp.top_candidates.len(), 3);
        // Tie between id=1 and id=2 at 4.0 broken by lowest token ID first
        assert_eq!(lp.top_candidates[0].0, 1);
        assert_eq!(lp.top_candidates[1].0, 2);
        assert_eq!(lp.top_candidates[2].0, 0);
        // Sum of exp(logprob) over all finite tokens == 1.0
        let all = compute_raw_logprob(&logits, 4, 5);
        assert_eq!(all.logprob, -9999.0);
        let prob_sum: f64 = (0..4).map(|id| compute_raw_logprob(&logits, id, 0).logprob.exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn greedy_and_subnormal_temperature_and_logprobs_ignore_non_finite_logits() {
        // 1. Greedy argmax in build_probs_full must ignore NaN and +inf logits (matching build_probs_from_cands)
        let logits_nan = [f32::NAN, f32::INFINITY, 2.5, 5.0, 5.0];
        let p_greedy = build_probs_full(&logits_nan, SampleConfig::greedy());
        assert_eq!(p_greedy, vec![(3, 1.0)]);

        // 2. Subnormal positive temperature where 1.0 / T overflows to +inf must NOT collapse to token 0
        let logits_normal = [-1.0f32, 0.5, 4.25, 1.0];
        let subnormal_cfg = SampleConfig { temperature: 1e-40, top_k: 0, top_p: 1.0, min_p: 0.0, seed: Some(1) };
        let p_sub_full = build_probs_full(&logits_normal, subnormal_cfg);
        assert_eq!(p_sub_full, vec![(2, 1.0)]);
        let cands: Vec<(u32, f32)> = logits_normal.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        let p_sub_cands = build_probs_from_cands(&cands, subnormal_cfg);
        assert_eq!(p_sub_cands, vec![(2, 1.0)]);

        // 3. compute_raw_logprob top_k must never let NaN / +inf displace finite top candidates
        let logits_lp = [f32::NAN, f32::INFINITY, 10.0, 9.0, 8.0];
        let lp = compute_raw_logprob(&logits_lp, 2, 2);
        let top_ids: Vec<u32> = lp.top_candidates.iter().map(|&(id, _)| id).collect();
        assert_eq!(top_ids, vec![2, 3]);
        assert!(lp.top_candidates.iter().all(|&(_, v)| v.is_finite() && v > -100.0));
    }
}
