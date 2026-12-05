//! qwenling: Qwen4-35B-A3B を動かす。貪欲法で1つの質問に答える。既定は GPU で、QWENLING_CPU=1 なら CPU の参照実装を使う。
//!
//!   qwenling <重みのディレクトリ> <質問> [reasoning_effort: xhigh|high|low|off] [最大トークン数]
//!
//! ディレクトリには *.strata (Compact など)、*PLE*.gguf、tokenizer.json を置く。
//! QWENLING_DFLY=<DFly2 の model.safetensors> を付けると、DFly2 の草稿で投機的デコードをする (GPU のみ)。

mod gguf;
mod gpu;
mod model;
mod strata;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

fn find(dir: &Path, pred: impl Fn(&str) -> bool) -> std::path::PathBuf {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(&pred))
        .unwrap_or_else(|| panic!("{} に必要なファイルがない", dir.display()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("使い方: qwenling <重みのディレクトリ> <質問> [xhigh|high|low|off] [最大トークン数]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let effort = args.get(3).map(String::as_str).unwrap_or("low");
    let max_new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);

    let t0 = Instant::now();
    let pack = strata::Pack::open(&find(dir, |n| n.ends_with(".strata") && !n.contains("MTP") && !n.contains("Vision"))).unwrap();
    let ple = gguf::PleTable::open(&find(dir, |n| n.contains("PLE") && n.ends_with(".gguf"))).unwrap();
    let w = model::Weights::load(pack, ple);
    // fwd(toks) は toks を順に進め、logits [toks.len()][VOCAB] を返す
    // step(t) は直前に決まった語 t を入れ、次に決まる語の列を返す (投機的デコードなら複数)
    type Fwd = Box<dyn FnMut(&[u32]) -> Vec<f32>>;
    type Step = Box<dyn FnMut(u32) -> Vec<u32>>;
    let (mut fwd, mut step, g): (Fwd, Step, Option<Rc<RefCell<gpu::Gpu>>>) = if std::env::var_os("QWENLING_CPU").is_some() {
        let w: &'static model::Weights = Box::leak(Box::new(w));
        let st = Rc::new(RefCell::new(model::State::new()));
        let st2 = st.clone();
        (
            Box::new(move |ts: &[u32]| ts.iter().flat_map(|&t| w.forward(&mut st.borrow_mut(), t)).collect()),
            Box::new(move |t| vec![argmax(&w.forward(&mut st2.borrow_mut(), t))]),
            None,
        )
    } else {
        let mut g = gpu::Gpu::new(w);
        if let Some(p) = std::env::var_os("QWENLING_DFLY") {
            g.load_dfly(Path::new(&p));
        }
        eprintln!("VRAM に {:.2} GB 載せた", g.vram as f64 / 1e9);
        let g = Rc::new(RefCell::new(g));
        let (g1, g2) = (g.clone(), g.clone());
        (
            Box::new(move |ts: &[u32]| g1.borrow_mut().forward(ts)),
            Box::new(move |t| {
                let mut g = g2.borrow_mut();
                if !g.has_dfly() || g.pos + gpu::NB > model::MAX_CTX {
                    return vec![argmax(&g.forward(&[t]))];
                }
                // 7 語を草稿し、[t, 草稿] を本体で検証する。一致した草稿と、外れた位置の本体の語が決まる
                let toks: Vec<u32> = std::iter::once(t).chain(g.draft(t)).collect();
                g.run(&toks);
                let am = g.argmax(gpu::NB);
                let keep = 1 + (0..gpu::NB - 1).take_while(|&j| am[j] == toks[j + 1]).count();
                g.commit(keep);
                g.rounds += 1;
                toks[1..keep].iter().copied().chain([am[keep - 1]]).collect()
            }),
            Some(g),
        )
    };
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    eprintln!("読み込み {:.1} 秒", t0.elapsed().as_secs_f32());

    let think_end = if effort == "off" { "</think>" } else { "" };
    let prompt = format!(
        "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>{think_end}",
        args[2]
    );
    let ids = tok.encode(prompt, false).unwrap().get_ids().to_vec();
    let stops = [tok.token_to_id("<|im_end|>").unwrap(), model::EOS];
    if let Ok(v) = std::env::var("QWENLING_IDS") {
        // 比較用: プロンプトのトークン列を Strata の --jobs の1行として書いて終わる
        let csv: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        let line = format!("{{\"id\":\"{v}\",\"full_ids\":[{}],\"cont_offset\":0,\"rows\":{}}}\n", csv.join(","), ids.len() - 1);
        std::fs::write(format!("{v}.jsonl"), line).unwrap();
        return;
    }
    if let Ok(path) = std::env::var("QWENLING_TF") {
        return compare_tf(&mut fwd, &ids, &path);
    }

    let t1 = Instant::now();
    let mut logits = vec![];
    for c in ids.chunks(gpu::NB) {
        logits = fwd(c);
    }
    let mut queue = VecDeque::from([argmax(&logits[logits.len() - model::VOCAB..])]);
    let prefill = t1.elapsed();
    let t2 = Instant::now();
    let (mut out, mut printed, mut n) = (vec![], 0, 0);
    while n < max_new {
        let next = queue.pop_front().unwrap();
        if stops.contains(&next) {
            break;
        }
        out.push(next);
        n += 1;
        // 途中で切れた UTF-8 を出さないよう、全体を復号して差分を出す
        let text = tok.decode(&out, false).unwrap();
        if !text.ends_with('\u{FFFD}') {
            print!("{}", &text[printed..]);
            std::io::stdout().flush().ok();
            printed = text.len();
        }
        if queue.is_empty() {
            queue.extend(step(next));
        }
    }
    println!();
    eprintln!(
        "prompt {} トークン ({:.2} tok/s)、生成 {n} トークン ({:.2} tok/s)",
        ids.len(),
        ids.len() as f32 / prefill.as_secs_f32(),
        n as f32 / t2.elapsed().as_secs_f32()
    );
    if let Some(g) = g {
        let g = g.borrow();
        if g.rounds > 0 {
            eprintln!("DFly2: 検証 {} 回、1回あたり {:.2} トークン", g.rounds, n as f32 / g.rounds as f32);
        }
        if let Some(p) = &g.prof {
            let mut v: Vec<_> = p.borrow().iter().map(|(k, v)| (k.clone(), *v)).collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("{:?}", v.iter().take(8).map(|(k, v)| format!("{k} {:.1}ms", v * 1e3)).collect::<Vec<_>>());
        }
    }
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

/// Strata の --jobs が書いた <id>.tf.bin (int32 rows, int32 K, ids[rows,K], logits[rows,K], lse[rows]) と、教師強制の logits を比べる。
/// 各位置で、Strata の上位 K 語の log 確率の差と、1位の一致を数える
fn compare_tf(fwd: &mut dyn FnMut(&[u32]) -> Vec<f32>, ids: &[u32], path: &str) {
    let b = std::fs::read(path).unwrap();
    let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (rows, k) = (i32_at(0) as usize, i32_at(4) as usize);
    let (oi, ol, os) = (8, 8 + rows * k * 4, 8 + 2 * rows * k * 4);
    let (mut same, mut kl_sum, mut nll_s, mut nll_m, mut n_nll) = (0, 0f64, 0f64, 0f64, 0usize);
    let all: Vec<f32> = ids[..rows].chunks(gpu::NB).flat_map(|c| fwd(c)).collect();
    for r in 0..rows {
        let lg = &all[r * model::VOCAB..][..model::VOCAB];
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + lg.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        let top_s = i32_at(oi + r * k * 4) as usize;
        let top_m = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        same += (top_s == top_m) as usize;
        // KL(Strata || qwenling) を Strata の上位 K 語で近似する
        let lse_s = f32_at(os + r * 4);
        let mut kl = 0f64;
        for j in 0..k {
            let id = i32_at(oi + (r * k + j) * 4) as usize;
            let ls = (f32_at(ol + (r * k + j) * 4) - lse_s) as f64;
            let lm = (lg[id] - lse) as f64;
            kl += ls.exp() * (ls - lm);
        }
        kl_sum += kl;
        // 次の正解トークン (プロンプトの続き) の NLL
        let next = ids[r + 1] as usize;
        // Strata は上位 K 語しか残さないので、正解がそこに入る位置だけで比べる
        if let Some(j) = (0..k).find(|&j| i32_at(oi + (r * k + j) * 4) as usize == next) {
            nll_s -= (f32_at(ol + (r * k + j) * 4) - lse_s) as f64;
            nll_m -= (lg[next] - lse) as f64;
            n_nll += 1;
        }
        println!("{r:4} top1 strata {top_s:6} qwenling {top_m:6} KL {kl:.4}");
    }
    println!("rows {rows}: top1 一致 {same}/{rows}, 平均 KL {:.4}, NLL ({n_nll} 位置) strata {:.4} qwenling {:.4}", kl_sum / rows as f64, nll_s / n_nll as f64, nll_m / n_nll as f64);
}
