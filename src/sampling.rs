//! 確率サンプリング (temperature / top-k / top-p / min-p) と厳密な投機的デコード検証 (Speculative Sampling)。
//! Qwen4-35B-A3B の generation_config.json に合わせ、既定値は temperature=1.0, top_k=20, top_p=0.95。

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
        self.temperature <= 0.0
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

/// 候補 `(token_id, logit)` 群から `SampleConfig` に従う正規化確率分布 `Vec<(token_id, prob)>` (確率降順) を構築する。
pub fn build_probs_from_cands(cands: &[(u32, f32)], cfg: SampleConfig) -> Vec<(u32, f32)> {
    assert!(!cands.is_empty());
    let mut items: Vec<(u32, f32)> = cands.iter().copied().filter(|&(_, v)| v.is_finite()).collect();
    if items.is_empty() {
        return vec![(cands[0].0, 1.0)];
    }
    // logit 降順、同点時は token_id 昇順
    items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // 重複 ID があれば先頭 (最大 logit) のみ残す (必要な上位 limit 個に達したら早期打ち切り)
    let limit = if cfg.is_greedy() {
        1
    } else if cfg.top_k > 0 {
        cfg.top_k.min(items.len())
    } else {
        items.len()
    };
    let mut dedup: Vec<(u32, f32)> = Vec::with_capacity(limit);
    for (id, v) in items {
        if !dedup.iter().any(|&(eid, _)| eid == id) {
            dedup.push((id, v));
            if dedup.len() >= limit {
                break;
            }
        }
    }
    if cfg.is_greedy() {
        return vec![(dedup[0].0, 1.0)];
    }
    let inv_t = 1.0 / cfg.temperature;
    let max_l = dedup[0].1;
    let mut sum = 0.0f64;
    for (_, v) in &mut dedup {
        let w = ((*v - max_l) * inv_t).exp();
        *v = w;
        sum += w as f64;
    }
    let inv_sum = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    for (_, p) in &mut dedup {
        *p *= inv_sum;
    }
    // min_p フィルタ (先頭 1 語は必ず保持)
    if cfg.min_p > 0.0 {
        let thresh = dedup[0].1 * cfg.min_p;
        let keep = dedup.iter().position(|&(_, p)| p < thresh).unwrap_or(dedup.len()).max(1);
        dedup.truncate(keep);
    }
    // top_p (nucleus) フィルタ (累積確率が初めて top_p 以上になるトークンまで保持)
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = dedup.len();
        for (i, &(_, p)) in dedup.iter().enumerate() {
            cum += p as f64;
            if cum >= cfg.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        dedup.truncate(keep.max(1));
    }
    // 再正規化
    let final_sum: f64 = dedup.iter().map(|&(_, p)| p as f64).sum();
    if final_sum > 0.0 {
        let inv = (1.0 / final_sum) as f32;
        for (_, p) in &mut dedup {
            *p *= inv;
        }
    } else {
        dedup.truncate(1);
        dedup[0].1 = 1.0;
    }
    dedup
}

/// 全語彙 logits `&[f32]` から厳密に `SampleConfig` の確率分布 `Vec<(token_id, prob)>` を構築する。
pub fn build_probs_full(logits: &[f32], cfg: SampleConfig) -> Vec<(u32, f32)> {
    assert!(!logits.is_empty());
    if cfg.is_greedy() {
        let (best_i, _) = logits.iter().enumerate().max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia))).unwrap();
        return vec![(best_i as u32, 1.0)];
    }
    // top_k > 0 なら全語彙から厳密上位 top_k 個を O(V) で抽出すれば十分
    if cfg.top_k > 0 && cfg.top_k < logits.len() {
        let mut pairs: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        pairs.select_nth_unstable_by(cfg.top_k - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(cfg.top_k);
        return build_probs_from_cands(&pairs, cfg);
    }
    // top_k == 0 (全語彙): まず全語彙で max と分配関数 Z を厳密計算する
    let inv_t = 1.0 / cfg.temperature;
    let max_l = logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() {
        return vec![(0, 1.0)];
    }
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let w = if v.is_finite() { ((v - max_l) * inv_t).exp() } else { 0.0 };
        sum += w as f64;
        if w > 0.0 {
            probs.push((i as u32, w));
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return vec![(0, 1.0)];
    }
    let inv_sum = (1.0 / sum) as f32;
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }
    // min_p による事前刈り込み (ソート対象を劇的に削減)
    let max_p = probs.iter().map(|&(_, p)| p).fold(0.0f32, f32::max);
    if cfg.min_p > 0.0 {
        let thresh = max_p * cfg.min_p;
        probs.retain(|&(_, p)| p >= thresh);
    }
    probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p as f64;
            if cum >= cfg.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep.max(1));
    }
    let final_sum: f64 = probs.iter().map(|&(_, p)| p as f64).sum();
    if final_sum > 0.0 {
        let inv = (1.0 / final_sum) as f32;
        for (_, p) in &mut probs {
            *p *= inv;
        }
    } else {
        probs.truncate(1);
        probs[0].1 = 1.0;
    }
    probs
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

#[inline]
fn prob_of(dist: &[(u32, f32)], tok: u32) -> f32 {
    dist.iter().find_map(|&(id, p)| (id == tok).then_some(p)).unwrap_or(0.0)
}

/// 厳密 Speculative Rejection Sampling (Leviathan et al. 2023 / Chen et al. 2023)。
/// 草稿 7 語 `drafts` と草稿分布 `draft_dists[0..7]`、ターゲット分布 `target_dists[0..8]` から
/// ターゲット単体サンプリングと数学的に完全一致する分布で `(accepted_tokens, keep)` を返す。
/// - `keep` (1..=8): KV/GDN へ確定すべきトークン数 (`anchor` + 採択された草稿数)
/// - `accepted_tokens` (長さ `keep`): 今回出力する新規トークン列
pub fn verify_speculative(drafts: &[u32], draft_dists: &[Vec<(u32, f32)>], target_dists: &[Vec<(u32, f32)>], rng: &mut Rng) -> (Vec<u32>, usize) {
    let gamma = drafts.len();
    debug_assert_eq!(draft_dists.len(), gamma);
    debug_assert_eq!(target_dists.len(), gamma + 1);
    let mut accepted = Vec::with_capacity(gamma + 1);

    for j in 0..gamma {
        let d = drafts[j];
        let p_d = prob_of(&target_dists[j], d);
        let q_d = prob_of(&draft_dists[j], d);
        let accept = if p_d <= 0.0 {
            false
        } else if p_d >= q_d {
            true
        } else {
            (rng.next_f32() as f64) * (q_d as f64) < (p_d as f64)
        };
        if accept {
            accepted.push(d);
        } else {
            // 残差分布 p'(x) = norm(max(0, p(x) - q(x))) から 1 トークン再サンプリング
            let mut res: Vec<(u32, f32)> = Vec::with_capacity(target_dists[j].len());
            let mut sum = 0.0f64;
            if target_dists[j].len() > 32 && draft_dists[j].len() > 8 {
                let mut q_sorted = draft_dists[j].clone();
                q_sorted.sort_unstable_by_key(|&(id, _)| id);
                for &(id, p_x) in &target_dists[j] {
                    let q_x = q_sorted.binary_search_by_key(&id, |&(qid, _)| qid).map(|idx| q_sorted[idx].1).unwrap_or(0.0);
                    let diff = p_x - q_x;
                    if diff > 0.0 {
                        res.push((id, diff));
                        sum += diff as f64;
                    }
                }
            } else {
                for &(id, p_x) in &target_dists[j] {
                    let q_x = prob_of(&draft_dists[j], id);
                    let diff = p_x - q_x;
                    if diff > 0.0 {
                        res.push((id, diff));
                        sum += diff as f64;
                    }
                }
            }
            let next_tok = if sum > 1e-12 {
                let inv = (1.0 / sum) as f32;
                for (_, w) in &mut res {
                    *w *= inv;
                }
                sample_from_probs(&res, rng)
            } else {
                sample_from_probs(&target_dists[j], rng)
            };
            accepted.push(next_tok);
            return (accepted, j + 1);
        }
    }

    // 全草稿トークンが採択されたので、末尾のボーナス 1 トークンをターゲット分布からサンプリング
    let bonus = sample_from_probs(&target_dists[gamma], rng);
    accepted.push(bonus);
    (accepted, gamma + 1)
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
}
