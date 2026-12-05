//! qwenling: Qwen4-35B-A3B を動かす。今は CPU の参照実装で、貪欲法で1つの質問に答える。
//!
//!   qwenling <重みのディレクトリ> <質問> [reasoning_effort: xhigh|high|low|off] [最大トークン数]
//!
//! ディレクトリには *.strata (Compact など)、*PLE*.gguf、tokenizer.json を置く。

mod gguf;
mod model;
mod strata;

use std::io::Write;
use std::path::Path;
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
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    eprintln!("読み込み {:.1} 秒", t0.elapsed().as_secs_f32());

    let think_end = if effort == "off" { "</think>" } else { "" };
    let prompt = format!(
        "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>{think_end}",
        args[2]
    );
    let ids = tok.encode(prompt, false).unwrap().get_ids().to_vec();
    let stops = [tok.token_to_id("<|im_end|>").unwrap(), model::EOS];

    let mut st = model::State::new();
    let t1 = Instant::now();
    let mut logits = vec![];
    for &id in &ids {
        logits = w.forward(&mut st, id);
    }
    let prefill = t1.elapsed();
    let t2 = Instant::now();
    let (mut out, mut printed, mut n) = (vec![], 0, 0);
    while n < max_new {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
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
        logits = w.forward(&mut st, next);
    }
    println!();
    eprintln!(
        "prompt {} トークン ({:.2} tok/s)、生成 {n} トークン ({:.2} tok/s)",
        ids.len(),
        ids.len() as f32 / prefill.as_secs_f32(),
        n as f32 / t2.elapsed().as_secs_f32()
    );
}
