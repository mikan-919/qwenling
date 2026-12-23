//! qwenling: Qwen4-35B-A3B を動かす。確率サンプリング（既定 temperature=1.0, top_k=20, top_p=0.95; --temp 0 で貪欲法）で質問に答える (単発 / 対話 / OpenAI 互換 HTTP サーバー)。
//! 既定は GPU (RTX 5060 Ti sm_120 最適化) で、QWENLING_CPU=1 なら CPU の参照実装を使う。
//!
//! 単発モード:
//!   qwenling <重みのディレクトリ> [オプション] <質問> [xhigh|high|low|off] [最大トークン数]
//!
//! 対話モード:
//!   qwenling <重みのディレクトリ> [オプション]
//!   qwenling <重みのディレクトリ> [オプション] --chat|-i [xhigh|high|low|off] [最大トークン数]
//!
//! サーバーモード (OpenAI 互換 HTTP API):
//!   qwenling <重みのディレクトリ> [オプション] --serve|-s [host:port|port] [xhigh|high|low|off] [最大トークン数]
//!
//! オプション:
//!   --ctx <N|64k|128k|256k|1m>  最大コンテキスト長 (既定 65536)
//!   --temp <F> / --greedy       temperature (既定 1.0, 0 以下で貪欲法)
//!   --top-k <N>                 top-k (既定 20, 0 で無効)
//!   --top-p <F>                 top-p / nucleus (既定 0.95, 1.0 で無効)
//!   --min-p <F>                 min-p (既定 0.0, 0 で無効)
//!   --seed <N|random>           乱数シード (既定 random)
//!
//! ディレクトリには *.strata (Compact など)、*PLE*.gguf、tokenizer.json を置く。
//! QWENLING_DFLY=<DFly2 の model.safetensors> を付けると、DFly2 の草稿で投機的デコードをする (GPU のみ)。

mod gguf;
mod gpu;
mod model;
mod sampling;
mod server;
mod strata;

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn find(dir: &Path, pred: impl Fn(&str) -> bool) -> std::path::PathBuf {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(&pred))
        .unwrap_or_else(|| panic!("{} に必要なファイルがない", dir.display()))
}

pub(crate) fn valid_effort(e: &str) -> bool {
    matches!(e, "xhigh" | "high" | "low" | "off")
}

fn normalize_bind(s: &str) -> String {
    if s.starts_with(':') {
        format!("127.0.0.1{s}")
    } else if s.parse::<u16>().is_ok() {
        format!("127.0.0.1:{s}")
    } else {
        s.to_string()
    }
}

fn print_usage() {
    eprintln!("使い方:");
    eprintln!("  単発:     qwenling <重みのディレクトリ> [オプション] <質問> [xhigh|high|low|off] [最大トークン数]");
    eprintln!("  対話:     qwenling <重みのディレクトリ> [オプション] [--chat|-i] [xhigh|high|low|off] [最大トークン数]");
    eprintln!("  サーバー: qwenling <重みのディレクトリ> [オプション] --serve|-s [host:port|port] [xhigh|high|low|off] [最大トークン数]");
    eprintln!("  オプション:");
    eprintln!("    --ctx <N|64k|128k|256k|1m|16m> 最大コンテキスト長 (既定 {}, MES-KV 時は既定 1048576)", model::DEFAULT_MAX_CTX);
    eprintln!("    --kv <auto|bf16|q8|mes>       KV 方式 (mes で O(1) 定数メモリ MES-KV)");
    eprintln!("    --mes <mes_kv.safetensors>    MES-KV サイドカー重みパス (省略時は <dir>/mes_kv.safetensors を自動検出)");
    eprintln!("    --mes-cap <N|8k|16k|32k|48k>  MES-KV バンク容量スロット数 (既定 4096, 再学習不要で長文 NIAH 容量を拡張)");
    eprintln!("    --mes-tau <F>                 MES-KV コサイン類似度統合閾値 (既定 0.96)");
    eprintln!("    --train-mes                   10 層 QSA -> O(1) MES-KV カスケード蒸留を実行");
    eprintln!("    --bench-mes                   5 軸非劣化 + DFly2 + O(1) VRAM 対照ベンチマーク & HF パッケージ出力");
    eprintln!("    --temp <F> / --greedy         temperature (既定 {:.1}, 0 で貪欲法)", sampling::DEFAULT_TEMPERATURE);
    eprintln!("    --top-k <N>                   top-k (既定 {}, 0 で無効)", sampling::DEFAULT_TOP_K);
    eprintln!("    --top-p <F>                   top-p (既定 {:.2}, 1.0 で無効)", sampling::DEFAULT_TOP_P);
    eprintln!("    --min-p <F>                   min-p (既定 {:.1}, 0 で無効)", sampling::DEFAULT_MIN_P);
    eprintln!("    --seed <N|random>             乱数シード (既定 random)");
    eprintln!("    -h, --help                    このヘルプを表示");
    eprintln!(
        "  環境変数: QWENLING_CTX, QWENLING_KV=<auto|bf16|q8|bf16-host|q8-host|mes>, QWENLING_MES, QWENLING_MES_CAP, QWENLING_MES_TAU, QWENLING_TEMP, QWENLING_TOP_K, QWENLING_TOP_P, QWENLING_MIN_P, QWENLING_SEED"
    );
}

fn print_chat_help() {
    eprintln!("コマンド一覧:");
    eprintln!("  /clear, /reset                会話履歴と KV/GDN 状態をリセット");
    eprintln!("  /effort <xhigh|high|low|off>  推論モードを変更 (履歴をリセット)");
    eprintln!("  /max <N>                      1 ターンあたりの最大生成トークン数を変更");
    eprintln!("  /temp <F> / /greedy           temperature を変更 (0 で貪欲法)");
    eprintln!("  /topk <N>                     top-k を変更 (0 で無効)");
    eprintln!("  /topp <F>                     top-p を変更 (1.0 で無効)");
    eprintln!("  /minp <F>                     min-p を変更 (0 で無効)");
    eprintln!("  /seed <N|random>              乱数シードを変更");
    eprintln!("  /system [テキスト]            システムプロンプトを設定/解除 (履歴をリセット)");
    eprintln!("  /stats                        現在のコンテキスト使用量と設定を表示");
    eprintln!("  /help                         このヘルプを表示");
    eprintln!("  /exit, /quit, Ctrl-D          終了");
    eprintln!("入力ヒント: 行末に \\ で改行継続、単独行 \"\"\" で複数行ブロック入力");
}

#[derive(Default)]
struct MesCliOpts {
    kv: Option<String>,
    mes_path: Option<std::path::PathBuf>,
    mes_cap: Option<usize>,
    mes_tau: Option<f32>,
    train_mes: bool,
    bench_mes: bool,
    steps: Option<usize>,
    lr: Option<f32>,
    train_data: Option<std::path::PathBuf>,
    val_data: Option<std::path::PathBuf>,
    out_mes: Option<std::path::PathBuf>,
    hf_out: Option<std::path::PathBuf>,
}

struct CliFlags {
    help: bool,
    ctx: Option<usize>,
    sample: sampling::SampleConfig,
    mes: MesCliOpts,
}

fn extract_flags_with_base(args: &[String], base_sample: sampling::SampleConfig) -> Result<(Vec<String>, CliFlags), String> {
    let mut rest = Vec::with_capacity(args.len());
    let mut flags = CliFlags { help: false, ctx: None, sample: base_sample, mes: MesCliOpts::default() };
    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let a = args[i].as_str();
        if i > 0 && !end_opts {
            if a == "--" {
                end_opts = true;
                i += 1;
                continue;
            }
            if matches!(a, "-h" | "--help") {
                flags.help = true;
                i += 1;
                continue;
            }
            if a == "--greedy" {
                flags.sample.temperature = 0.0;
                i += 1;
                continue;
            }
            if a == "--train-mes" {
                flags.mes.train_mes = true;
                i += 1;
                continue;
            }
            if a == "--bench-mes" {
                flags.mes.bench_mes = true;
                i += 1;
                continue;
            }
            let (opt, inline_val) = match a.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (a, None),
            };
            let take_val = |name: &str, idx: usize| -> Result<(&str, usize), String> {
                if let Some(v) = inline_val {
                    Ok((v, 1))
                } else if let Some(v) = args.get(idx + 1) {
                    Ok((v.as_str(), 2))
                } else {
                    Err(format!("{name} には値を指定してください"))
                }
            };
            match opt {
                "--ctx" => {
                    let (v, step) = take_val("--ctx", i)?;
                    flags.ctx = Some(model::parse_ctx_len(v).map_err(|e| format!("--ctx: {e}"))?);
                    i += step;
                    continue;
                }
                "--kv" => {
                    let (v, step) = take_val("--kv", i)?;
                    gpu::validate_kv_spec(Some(v)).map_err(|e| format!("--kv: {e}"))?;
                    flags.mes.kv = Some(v.to_string());
                    i += step;
                    continue;
                }
                "--mes" => {
                    let (v, step) = take_val("--mes", i)?;
                    flags.mes.mes_path = Some(std::path::PathBuf::from(v));
                    i += step;
                    continue;
                }
                "--mes-cap" => {
                    let (v, step) = take_val("--mes-cap", i)?;
                    flags.mes.mes_cap = Some(gpu::parse_mes_cap(v).map_err(|e| format!("--mes-cap: {e}"))?);
                    i += step;
                    continue;
                }
                "--mes-tau" => {
                    let (v, step) = take_val("--mes-tau", i)?;
                    let tv: f32 = v.parse().map_err(|_| format!("--mes-tau: 不正な数値 {v}"))?;
                    if !tv.is_finite() || !(0.01..=2.0).contains(&tv) {
                        return Err(format!("--mes-tau: 0.01..=2.0 の範囲で指定してください (指定値: {tv})"));
                    }
                    flags.mes.mes_tau = Some(tv);
                    i += step;
                    continue;
                }
                "--steps" => {
                    let (v, step) = take_val("--steps", i)?;
                    flags.mes.steps = Some(v.parse().map_err(|_| format!("--steps: 不正な整数 {v}"))?);
                    i += step;
                    continue;
                }
                "--lr" => {
                    let (v, step) = take_val("--lr", i)?;
                    let lv: f32 = v.parse().map_err(|_| format!("--lr: 不正な数値 {v}"))?;
                    if !lv.is_finite() || lv <= 0.0 {
                        return Err(format!("--lr: 正の有限数を指定してください (指定値: {v})"));
                    }
                    flags.mes.lr = Some(lv);
                    i += step;
                    continue;
                }
                "--train-data" => {
                    let (v, step) = take_val("--train-data", i)?;
                    flags.mes.train_data = Some(std::path::PathBuf::from(v));
                    i += step;
                    continue;
                }
                "--val-data" => {
                    let (v, step) = take_val("--val-data", i)?;
                    flags.mes.val_data = Some(std::path::PathBuf::from(v));
                    i += step;
                    continue;
                }
                "--out-mes" => {
                    let (v, step) = take_val("--out-mes", i)?;
                    flags.mes.out_mes = Some(std::path::PathBuf::from(v));
                    i += step;
                    continue;
                }
                "--hf-out" => {
                    let (v, step) = take_val("--hf-out", i)?;
                    flags.mes.hf_out = Some(std::path::PathBuf::from(v));
                    i += step;
                    continue;
                }
                "--temp" | "--temperature" => {
                    let (v, step) = take_val(opt, i)?;
                    flags.sample.temperature = sampling::parse_temperature(v).map_err(|e| format!("{opt}: {e}"))?;
                    i += step;
                    continue;
                }
                "--top-k" | "--topk" => {
                    let (v, step) = take_val(opt, i)?;
                    flags.sample.top_k = sampling::parse_top_k(v).map_err(|e| format!("{opt}: {e}"))?;
                    i += step;
                    continue;
                }
                "--top-p" | "--topp" => {
                    let (v, step) = take_val(opt, i)?;
                    flags.sample.top_p = sampling::parse_top_p(v).map_err(|e| format!("{opt}: {e}"))?;
                    i += step;
                    continue;
                }
                "--min-p" | "--minp" => {
                    let (v, step) = take_val(opt, i)?;
                    flags.sample.min_p = sampling::parse_min_p(v).map_err(|e| format!("{opt}: {e}"))?;
                    i += step;
                    continue;
                }
                "--seed" => {
                    let (v, step) = take_val("--seed", i)?;
                    flags.sample.seed = sampling::parse_seed(v).map_err(|e| format!("--seed: {e}"))?;
                    i += step;
                    continue;
                }
                _ => {
                    if a.starts_with('-') && a != "-" && !matches!(a, "-i" | "--interactive" | "--chat" | "-s" | "--serve" | "--server") {
                        return Err(format!("不明なオプション: {a}"));
                    }
                }
            }
        }
        rest.push(args[i].clone());
        i += 1;
    }
    Ok((rest, flags))
}

/// コマンドライン引数から任意の場所の `--ctx` やサンプリングオプションを抽出し、残りの位置引数を返す
fn extract_flags(args: &[String]) -> (Vec<String>, CliFlags) {
    extract_flags_with_base(args, sampling::SampleConfig::from_env()).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    })
}

enum Mode {
    OneShot { prompt: String, effort: String, max_new: usize },
    Chat { effort: String, max_new: usize },
    Serve { bind: String, effort: String, max_new: usize },
}

fn try_parse_args(args: &[String]) -> Result<Mode, String> {
    if args.len() < 2 {
        return Err("重みのディレクトリを指定してください".into());
    }
    if args.len() == 2 {
        return Ok(Mode::Chat { effort: "low".into(), max_new: 512 });
    }
    if matches!(args[2].as_str(), "-i" | "--interactive" | "--chat") {
        if args.len() > 5 {
            return Err(format!("余分な引数: {}", args[5]));
        }
        let effort = args.get(3).map(String::as_str).unwrap_or("low");
        if !valid_effort(effort) {
            return Err(format!("不正な reasoning_effort: {effort} (xhigh|high|low|off を指定してください)"));
        }
        let max_new = match args.get(4) {
            Some(s) => {
                let v = s.parse::<usize>().map_err(|_| format!("不正な最大トークン数: {s} (1 以上の整数を指定してください)"))?;
                if v == 0 {
                    return Err("最大トークン数は 1 以上を指定してください".into());
                }
                v
            }
            None => 512usize,
        };
        return Ok(Mode::Chat { effort: effort.into(), max_new });
    }
    if matches!(args[2].as_str(), "-s" | "--serve" | "--server") {
        let (bind, eff_idx) = match args.get(3).map(String::as_str) {
            Some(s) if !valid_effort(s) => (normalize_bind(s), 4),
            _ => ("127.0.0.1:8080".into(), 3),
        };
        if args.len() > eff_idx + 2 {
            return Err(format!("余分な引数: {}", args[eff_idx + 2]));
        }
        let effort = args.get(eff_idx).map(String::as_str).unwrap_or("low");
        if !valid_effort(effort) {
            return Err(format!("不正な reasoning_effort: {effort} (xhigh|high|low|off を指定してください)"));
        }
        let max_new = match args.get(eff_idx + 1) {
            Some(s) => {
                let v = s.parse::<usize>().map_err(|_| format!("不正な最大トークン数: {s} (1 以上の整数を指定してください)"))?;
                if v == 0 {
                    return Err("最大トークン数は 1 以上を指定してください".into());
                }
                v
            }
            None => 512usize,
        };
        return Ok(Mode::Serve { bind, effort: effort.into(), max_new });
    }
    if args.len() > 5 {
        return Err(format!("余分な引数: {}", args[5]));
    }
    let effort = args.get(3).map(String::as_str).unwrap_or("low");
    if !valid_effort(effort) {
        return Err(format!("不正な reasoning_effort: {effort} (xhigh|high|low|off を指定してください)"));
    }
    let max_new = match args.get(4) {
        Some(s) => s.parse::<usize>().map_err(|_| format!("不正な最大トークン数: {s} (0 以上の整数を指定してください)"))?,
        None => 256usize,
    };
    Ok(Mode::OneShot { prompt: args[2].clone(), effort: effort.into(), max_new })
}

fn parse_args(args: &[String]) -> Mode {
    if args.len() < 2 {
        print_usage();
        std::process::exit(2);
    }
    try_parse_args(args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    })
}

/// ByteLevel トークナイザ向け O(1) 増分デコーダ (未確定 UTF-8 末尾の数バイトのみ保持し、毎トークンの O(N²) 全再デコードと
/// リテラル U+FFFD / 不正バイト列でのストリーム停滞を排除する)。
pub(crate) struct IncrementalDecoder<'a> {
    tok: &'a tokenizers::Tokenizer,
    byte_level: bool,
    pending_bytes: Vec<u8>,
    pending_ids: Vec<u32>,
}

impl<'a> IncrementalDecoder<'a> {
    pub(crate) fn new(tok: &'a tokenizers::Tokenizer) -> Self {
        let byte_level = matches!(tok.get_decoder(), Some(tokenizers::DecoderWrapper::ByteLevel(_)));
        Self { tok, byte_level, pending_bytes: Vec::with_capacity(16), pending_ids: Vec::with_capacity(8) }
    }

    fn drain_utf8_ready(&mut self, out: &mut String) {
        let mut consumed = 0usize;
        while consumed < self.pending_bytes.len() {
            match std::str::from_utf8(&self.pending_bytes[consumed..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    consumed = self.pending_bytes.len();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        // SAFETY: std::str::from_utf8 confirmed [consumed..consumed + valid_len] is valid UTF-8.
                        let s = unsafe { std::str::from_utf8_unchecked(&self.pending_bytes[consumed..consumed + valid_len]) };
                        out.push_str(s);
                        consumed += valid_len;
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        consumed += err_len;
                    } else {
                        break;
                    }
                }
            }
        }
        if consumed > 0 {
            self.pending_bytes.drain(..consumed);
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, id: u32) -> Option<String> {
        if self.byte_level {
            let mut out = String::new();
            let is_added = self.tok.get_added_tokens_decoder().contains_key(&id);
            let mapped = if !is_added && let Some(piece) = self.tok.id_to_token(id) {
                let start_len = self.pending_bytes.len();
                let mut ok = true;
                for ch in piece.chars() {
                    if let Some(&b) = server::GPT2_CHAR_TO_BYTE.get(&ch) {
                        self.pending_bytes.push(b);
                    } else {
                        self.pending_bytes.truncate(start_len);
                        ok = false;
                        break;
                    }
                }
                ok
            } else {
                false
            };
            if mapped {
                self.drain_utf8_ready(&mut out);
            } else {
                if !self.pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
                    self.pending_bytes.clear();
                }
                out.push_str(&self.tok.decode(&[id], false).unwrap_or_default());
            }
            return if out.is_empty() { None } else { Some(out) };
        }
        if self.tok.id_to_token(id).is_none() {
            if self.pending_ids.is_empty() {
                return None;
            }
            let text = self.tok.decode(&self.pending_ids, false).unwrap_or_default();
            self.pending_ids.clear();
            return if text.is_empty() { None } else { Some(text) };
        }
        self.pending_ids.push(id);
        let text = self.tok.decode(&self.pending_ids, false).unwrap_or_default();
        if !text.ends_with('\u{FFFD}') {
            self.pending_ids.clear();
            if text.is_empty() { None } else { Some(text) }
        } else {
            None
        }
    }

    pub(crate) fn finish(&mut self) -> Option<String> {
        if self.byte_level {
            if self.pending_bytes.is_empty() {
                return None;
            }
            let text = String::from_utf8_lossy(&self.pending_bytes).into_owned();
            self.pending_bytes.clear();
            return if text.is_empty() { None } else { Some(text) };
        }
        if self.pending_ids.is_empty() {
            return None;
        }
        let text = self.tok.decode(&self.pending_ids, false).unwrap_or_default();
        self.pending_ids.clear();
        if text.is_empty() { None } else { Some(text) }
    }
}

/// トークン列を UTF-8 境界を守りながら O(1) でストリーム出力する。TTY 対話時は <think> 内を薄字表示する。
struct StreamPrinter<'a> {
    dec: IncrementalDecoder<'a>,
    count: usize,
    dim_think: bool,
    dim_active: bool,
    in_think: bool,
    closed_think: bool,
    think_tail: String,
}

impl<'a> StreamPrinter<'a> {
    fn new(tok: &'a tokenizers::Tokenizer, effort: &str, dim_think: bool) -> Self {
        let in_think = effort != "off";
        Self { dec: IncrementalDecoder::new(tok), count: 0, dim_think, dim_active: false, in_think, closed_think: !in_think, think_tail: String::new() }
    }

    fn push(&mut self, id: u32) {
        if self.dim_think && self.in_think && !self.dim_active {
            print!("\x1b[2m");
            self.dim_active = true;
        }
        self.count += 1;
        if let Some(chunk) = self.dec.push(id) {
            self.write_chunk(&chunk);
        }
    }

    fn write_chunk(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if self.in_think {
            const CLOSE: &str = "</think>";
            // 分割された `</think>` も確実に検出するため、直近末尾と結合して確認する
            let prev_len = self.think_tail.len();
            self.think_tail.push_str(chunk);
            if let Some(pos) = self.think_tail.find(CLOSE) {
                let end = pos + CLOSE.len();
                let before_in_chunk = &self.think_tail[prev_len..end.max(prev_len)];
                let after = &self.think_tail[end.max(prev_len)..];
                if self.dim_active {
                    print!("{before_in_chunk}\x1b[0m{after}");
                    self.dim_active = false;
                } else {
                    print!("{chunk}");
                }
                self.in_think = false;
                self.closed_think = true;
                self.think_tail.clear();
            } else {
                print!("{chunk}");
                // 次チャンクとの境界判定用に末尾 CLOSE.len()-1 バイトだけ残す
                let keep = CLOSE.len() - 1;
                if self.think_tail.len() > keep {
                    let mut cut = self.think_tail.len() - keep;
                    while cut < self.think_tail.len() && !self.think_tail.is_char_boundary(cut) {
                        cut += 1;
                    }
                    self.think_tail.drain(..cut);
                }
            }
        } else {
            print!("{chunk}");
        }
        io::stdout().flush().ok();
    }

    fn finish(mut self) -> (usize, bool) {
        if let Some(rest) = self.dec.finish() {
            self.write_chunk(&rest);
        }
        if self.dim_active {
            print!("\x1b[0m");
        }
        println!();
        io::stdout().flush().ok();
        (self.count, self.closed_think)
    }
}

#[inline]
fn toks_per_sec(toks: usize, dur: Duration) -> f64 {
    let s = dur.as_secs_f64();
    if toks == 0 || s <= 0.0 { 0.0 } else { toks as f64 / s }
}

struct TurnStats {
    prefill_toks: usize,
    prefill_dur: Duration,
    gen_toks: usize,
    gen_dur: Duration,
    turn_rounds: usize,
    unfed: Vec<u32>,
    closed_think: bool,
    hit_ctx_limit: bool,
}

fn build_turn_ids(
    tok: &tokenizers::Tokenizer,
    is_first: bool,
    unfed: &[u32],
    prev_unclosed_think: bool,
    effort: &str,
    system_prompt: Option<&str>,
    user_msg: &str,
) -> Vec<u32> {
    let think_end = if effort == "off" { "</think>" } else { "" };
    let text = if is_first {
        let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
        if let Some(sys) = system_prompt {
            s.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
        }
        s.push_str(&format!("<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>{think_end}"));
        s
    } else {
        let close = if prev_unclosed_think { "</think>" } else { "" };
        format!("{close}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>{think_end}")
    };
    let mut ids = Vec::with_capacity(unfed.len() + text.len() / 2 + 16);
    ids.extend_from_slice(unfed);
    ids.extend_from_slice(tok.encode(text.as_str(), false).unwrap().get_ids());
    ids
}

pub(crate) struct GenResult {
    pub(crate) prefill_toks: usize,
    pub(crate) prefill_dur: Duration,
    pub(crate) gen_toks: usize,
    pub(crate) gen_dur: Duration,
    pub(crate) turn_rounds: usize,
    pub(crate) committed: Vec<u32>,
    pub(crate) unfed: Vec<u32>,
    pub(crate) hit_stop_tok: bool,
    pub(crate) hit_ctx_limit: bool,
}

pub(crate) struct GenOpts<'a> {
    pub(crate) stops: &'a [u32; 2],
    pub(crate) max_new: usize,
    pub(crate) sample: sampling::SampleConfig,
    pub(crate) extras: sampling::SamplingExtras<'a>,
    /// No-DFly2 単発ステップで `on_token` (デコード/出力) を次トークンの GPU 計算とオーバーラップする (カスタム stop 文字列未使用時)
    pub(crate) overlap_single: bool,
}

struct TurnOpts<'a> {
    tok: &'a tokenizers::Tokenizer,
    stops: &'a [u32; 2],
    effort: &'a str,
    max_new: usize,
    sample: sampling::SampleConfig,
    dim_think: bool,
}

/// GPU で 1 ターン分の Prefill + 生成 (確率サンプリング / 貪欲法) を実行する (単発/対話/サーバー・DFly2 有無すべて共通)。
/// on_prefill は Prefill 直後 (最初の生成トークンが KV/GDN へ確定される前) に呼ばれ、サーバーのチェックポイント保存に使える。
/// on_token が false を返すと即座に生成を中断する (stop 文字列一致やクライアント切断時)。
/// ターン終了時、実際に KV/GDN へ確定された全トークンを committed に厳密記録する。
fn generate_gpu(
    g: &mut gpu::Gpu,
    ids: &[u32],
    opts: GenOpts<'_>,
    rng: &mut sampling::Rng,
    mut on_prefill: impl FnMut(&gpu::Gpu),
    mut on_token: impl FnMut(u32, Option<sampling::RawTokenLogprob>) -> bool,
) -> GenResult {
    let GenOpts { stops, max_new, sample, extras, overlap_single } = opts;
    let overlap_single = overlap_single && !extras.needs_exact_logits();
    let has_penalties = extras.has_penalties();
    let mut gen_counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let start_pos = g.pos;
    let mut committed = Vec::with_capacity(ids.len() + max_new);
    let t1 = Instant::now();
    let (first, first_lp) = g.prefill_prompt(ids, sample, extras, &gen_counts, rng);
    let prefill_dur = t1.elapsed();
    committed.extend_from_slice(ids);
    on_prefill(g);

    let t2 = Instant::now();
    let mut n = 0usize;
    let mut turn_rounds = 0usize;
    let mut unfed = Vec::new();
    let mut hit_stop_tok = false;
    let mut hit_ctx_limit = false;

    if max_new == 0 {
        // 何も生成しない
    } else if stops.contains(&first) {
        hit_stop_tok = true;
    } else if !g.has_dfly() {
        let mut next = first;
        let mut next_lp = first_lp;
        loop {
            n += 1;
            if has_penalties {
                *gen_counts.entry(next).or_insert(0) += 1;
            }
            if overlap_single && n < max_new && g.pos < g.max_ctx {
                // GPU の次ステップを先に非同期起動し、その 7 ms の裏で CPU のトークンデコード・出力を重ねる!
                committed.push(next);
                let pending = g.start_step_single(next, sample);
                let keep_going = on_token(next, None);
                let after = g.finish_step_single(pending, sample, rng);
                if !keep_going {
                    break;
                }
                if stops.contains(&after) {
                    hit_stop_tok = true;
                    break;
                }
                next = after;
                continue;
            }
            if !on_token(next, next_lp.take()) || n >= max_new {
                unfed.push(next);
                break;
            }
            if g.pos >= g.max_ctx {
                unfed.push(next);
                hit_ctx_limit = true;
                break;
            }
            committed.push(next);
            (next, next_lp) = g.step_single_with_extras(next, sample, extras, &gen_counts, rng);
            if stops.contains(&next) {
                hit_stop_tok = true;
                break;
            }
        }
    } else {
        let mut anchor = first;
        if has_penalties {
            *gen_counts.entry(anchor).or_insert(0) += 1;
        }
        let mut draft_running = false;
        if max_new > 1 && g.pos + gpu::NB <= g.max_ctx {
            // 初回の草稿を GPU で非同期起動しながら、最初の 1 トークンを表示する
            g.start_draft_only(anchor, sample, rng);
            draft_running = true;
        }
        n += 1;
        if !on_token(anchor, first_lp) || n >= max_new {
            unfed.push(anchor);
        } else {
            loop {
                if draft_running {
                    let (toks, accepted, mut accepted_lps, keep) = if sample.is_greedy() && !extras.needs_exact_logits() {
                        let drafts = g.wait_draft();
                        draft_running = false;
                        let mut toks = [0u32; gpu::NB];
                        toks[0] = anchor;
                        toks[1..].copy_from_slice(&drafts);
                        let am = g.verify_step(&toks);
                        let keep = 1 + (0..gpu::NB - 1).take_while(|&j| am[j] == toks[j + 1]).count();
                        let accepted: Vec<u32> = toks[1..keep].iter().copied().chain([am[keep - 1]]).collect();
                        (toks, accepted, Vec::new(), keep)
                    } else {
                        let drafts = g.wait_draft();
                        draft_running = false;
                        let mut toks = [0u32; gpu::NB];
                        toks[0] = anchor;
                        toks[1..].copy_from_slice(&drafts);
                        let (accepted, lps, keep) = g.verify_and_sample_speculative(&toks, sample, extras, &gen_counts, rng);
                        (toks, accepted, lps, keep)
                    };
                    let mut lps_iter = (!accepted_lps.is_empty()).then(|| {
                        accepted_lps.truncate(keep);
                        accepted_lps.into_iter()
                    });

                    let mut emit_cnt = 0usize;
                    let mut hit_stop = false;
                    for &tk in &accepted {
                        if stops.contains(&tk) {
                            hit_stop = true;
                            break;
                        }
                        emit_cnt += 1;
                        if n + emit_cnt >= max_new {
                            break;
                        }
                    }

                    if hit_stop {
                        // anchor + accepted[0..emit_cnt] のみ厳密に確定 (stop 以降を確定させない!)
                        let commit_slice = &toks[..1 + emit_cnt];
                        g.commit_only(commit_slice);
                        committed.extend_from_slice(commit_slice);
                        turn_rounds += 1;
                        for &tk in &accepted[..emit_cnt] {
                            n += 1;
                            if has_penalties {
                                *gen_counts.entry(tk).or_insert(0) += 1;
                            }
                            let lp = lps_iter.as_mut().and_then(Iterator::next);
                            if !on_token(tk, lp) {
                                break;
                            }
                        }
                        hit_stop_tok = true;
                        break;
                    } else if n + emit_cnt >= max_new {
                        if emit_cnt < keep {
                            let commit_slice = &toks[..1 + emit_cnt];
                            g.commit_only(commit_slice);
                            committed.extend_from_slice(commit_slice);
                        } else {
                            let commit_slice = &toks[..keep];
                            g.commit_only(commit_slice);
                            committed.extend_from_slice(commit_slice);
                            unfed.push(accepted[keep - 1]);
                        }
                        turn_rounds += 1;
                        for &tk in &accepted[..emit_cnt] {
                            n += 1;
                            if has_penalties {
                                *gen_counts.entry(tk).or_insert(0) += 1;
                            }
                            let lp = lps_iter.as_mut().and_then(Iterator::next);
                            if !on_token(tk, lp) {
                                break;
                            }
                        }
                        break;
                    } else {
                        let next_anchor = accepted[keep - 1];
                        let commit_slice = &toks[..keep];
                        if g.pos + keep + gpu::NB <= g.max_ctx {
                            // commit + 次の草稿を 1 本の CUDA Graph で即座に非同期起動し、その裏で CPU が出力を行う！
                            g.start_commit_and_draft(commit_slice, next_anchor, sample, rng);
                            draft_running = true;
                        } else {
                            g.commit_only(commit_slice);
                        }
                        committed.extend_from_slice(commit_slice);
                        turn_rounds += 1;
                        let mut aborted = false;
                        for &tk in &accepted {
                            n += 1;
                            if has_penalties {
                                *gen_counts.entry(tk).or_insert(0) += 1;
                            }
                            let lp = lps_iter.as_mut().and_then(Iterator::next);
                            if !on_token(tk, lp) {
                                aborted = true;
                                break;
                            }
                        }
                        anchor = next_anchor;
                        if aborted {
                            unfed.push(anchor);
                            break;
                        }
                        if !draft_running && g.pos >= g.max_ctx {
                            unfed.push(anchor);
                            hit_ctx_limit = true;
                            break;
                        }
                    }
                } else {
                    if g.pos >= g.max_ctx {
                        unfed.push(anchor);
                        hit_ctx_limit = true;
                        break;
                    }
                    committed.push(anchor);
                    let (next, next_lp) = g.step_single_with_extras(anchor, sample, extras, &gen_counts, rng);
                    if stops.contains(&next) {
                        hit_stop_tok = true;
                        break;
                    }
                    n += 1;
                    anchor = next;
                    if has_penalties {
                        *gen_counts.entry(anchor).or_insert(0) += 1;
                    }
                    if !on_token(next, next_lp) || n >= max_new {
                        unfed.push(anchor);
                        break;
                    }
                }
            }
        }
        if draft_running {
            let _ = g.wait_draft();
        }
    }

    debug_assert_eq!(g.pos, start_pos + committed.len());
    let gen_dur = t2.elapsed();
    GenResult { prefill_toks: ids.len(), prefill_dur, gen_toks: n, gen_dur, turn_rounds, committed, unfed, hit_stop_tok, hit_ctx_limit }
}

fn generate_cpu(
    w: &model::Weights,
    st: &mut model::State,
    ids: &[u32],
    opts: GenOpts<'_>,
    rng: &mut sampling::Rng,
    mut on_token: impl FnMut(u32, Option<sampling::RawTokenLogprob>) -> bool,
) -> GenResult {
    let GenOpts { stops, max_new, sample, extras, .. } = opts;
    let has_penalties = extras.has_penalties();
    let mut gen_counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let start_pos = st.pos;
    let mut committed = Vec::with_capacity(ids.len() + max_new);
    let t1 = Instant::now();
    let mut logits = vec![];
    for &t in ids {
        logits = w.forward(st, t);
        committed.push(t);
    }
    if extras.has_logit_mods() {
        sampling::apply_logit_mods_with_extra(&mut logits, extras, &gen_counts, &[]);
    }
    let first = sampling::sample_from_logits(&logits, sample, rng);
    let first_lp = extras.top_logprobs.map(|k| sampling::compute_raw_logprob(&logits, first, k));
    let prefill_dur = t1.elapsed();

    let t2 = Instant::now();
    let mut n = 0usize;
    let mut unfed = Vec::new();
    let mut hit_stop_tok = false;
    let mut hit_ctx_limit = false;
    if max_new == 0 {
        // 何も生成しない
    } else if stops.contains(&first) {
        hit_stop_tok = true;
    } else {
        let mut next = first;
        let mut next_lp = first_lp;
        loop {
            n += 1;
            if has_penalties {
                *gen_counts.entry(next).or_insert(0) += 1;
            }
            if !on_token(next, next_lp.take()) || n >= max_new {
                unfed.push(next);
                break;
            }
            if st.pos >= st.max_ctx {
                unfed.push(next);
                hit_ctx_limit = true;
                break;
            }
            committed.push(next);
            let mut step_logits = w.forward(st, next);
            if extras.has_logit_mods() {
                sampling::apply_logit_mods_with_extra(&mut step_logits, extras, &gen_counts, &[]);
            }
            next = sampling::sample_from_logits(&step_logits, sample, rng);
            next_lp = extras.top_logprobs.map(|k| sampling::compute_raw_logprob(&step_logits, next, k));
            if stops.contains(&next) {
                hit_stop_tok = true;
                break;
            }
        }
    }
    debug_assert_eq!(st.pos, start_pos + committed.len());
    let gen_dur = t2.elapsed();
    GenResult { prefill_toks: ids.len(), prefill_dur, gen_toks: n, gen_dur, turn_rounds: 0, committed, unfed, hit_stop_tok, hit_ctx_limit }
}

/// 対話モード用入力リーダ (行末 \ による改行継続と """ 複数行ブロックに対応)
/// 戻り値の bool は """ ブロック入力かどうか (ブロック内は /コマンド として解釈しない)。
fn read_user_input(reader: &mut impl BufRead, is_tty: bool) -> io::Result<Option<(String, bool)>> {
    let mut buf = String::new();
    let mut first_line = true;
    let mut in_block = false;
    loop {
        if is_tty {
            if first_line {
                eprint!("\x1b[1;36m>\x1b[0m ");
            } else {
                eprint!("\x1b[2m...\x1b[0m ");
            }
            io::stderr().flush().ok();
        }
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return if buf.is_empty() { Ok(None) } else { Ok(Some((buf, in_block))) };
        }
        let trimmed_nl = line.trim_end_matches(['\r', '\n']);
        if first_line && trimmed_nl.trim() == "\"\"\"" {
            in_block = true;
            first_line = false;
            continue;
        }
        if in_block {
            if trimmed_nl.trim() == "\"\"\"" {
                return Ok(Some((buf, true)));
            }
            if !buf.is_empty() {
                buf.push('\n');
            }
            buf.push_str(trimmed_nl);
            continue;
        }
        if let Some(prefix) = trimmed_nl.strip_suffix('\\') {
            if !first_line {
                buf.push('\n');
            }
            buf.push_str(prefix);
            first_line = false;
            continue;
        }
        if !first_line {
            buf.push('\n');
        }
        buf.push_str(trimmed_nl);
        return Ok(Some((buf, false)));
    }
}

pub(crate) enum Engine {
    Gpu(Box<gpu::Gpu>),
    Cpu(Box<model::Weights>, model::State),
}

impl Engine {
    pub(crate) fn pos(&self) -> usize {
        match self {
            Engine::Gpu(g) => g.pos,
            Engine::Cpu(_, st) => st.pos,
        }
    }
    pub(crate) fn max_ctx(&self) -> usize {
        match self {
            Engine::Gpu(g) => g.max_ctx,
            Engine::Cpu(_, st) => st.max_ctx,
        }
    }
    pub(crate) fn kv_label(&self) -> &'static str {
        match self {
            Engine::Gpu(g) => g.kv_mode.label(),
            Engine::Cpu(_, _) => "f32",
        }
    }
    pub(crate) fn reset(&mut self) {
        match self {
            Engine::Gpu(g) => g.reset(),
            Engine::Cpu(_, st) => *st = model::State::new_with_ctx(st.max_ctx),
        }
    }
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Engine::Gpu(g) if g.has_dfly() => "GPU+DFly2",
            Engine::Gpu(_) => "GPU",
            Engine::Cpu(_, _) => "CPU",
        }
    }
    pub(crate) fn generate_with_hook(
        &mut self,
        ids: &[u32],
        opts: GenOpts<'_>,
        rng: &mut sampling::Rng,
        on_prefill: impl FnMut(&gpu::Gpu),
        on_token: impl FnMut(u32, Option<sampling::RawTokenLogprob>) -> bool,
    ) -> GenResult {
        match self {
            Engine::Gpu(g) => generate_gpu(g, ids, opts, rng, on_prefill, on_token),
            Engine::Cpu(w, st) => generate_cpu(w, st, ids, opts, rng, on_token),
        }
    }
    fn run_turn(&mut self, ids: &[u32], opts: &TurnOpts<'_>, rng: &mut sampling::Rng) -> TurnStats {
        let mut printer = StreamPrinter::new(opts.tok, opts.effort, opts.dim_think);
        let res = self.generate_with_hook(
            ids,
            GenOpts { stops: opts.stops, max_new: opts.max_new, sample: opts.sample, extras: sampling::SamplingExtras::default(), overlap_single: true },
            rng,
            |_| {},
            |tk, _| {
                printer.push(tk);
                true
            },
        );
        let (gen_toks, closed_think) = printer.finish();
        debug_assert_eq!(gen_toks, res.gen_toks);
        TurnStats {
            prefill_toks: res.prefill_toks,
            prefill_dur: res.prefill_dur,
            gen_toks,
            gen_dur: res.gen_dur,
            turn_rounds: res.turn_rounds,
            unfed: res.unfed,
            closed_think,
            hit_ctx_limit: res.hit_ctx_limit,
        }
    }
}

fn run_chat(mut eng: Engine, tok: &tokenizers::Tokenizer, stops: &[u32; 2], mut effort: String, mut max_new: usize, mut sample: sampling::SampleConfig) {
    let stdin_tty = io::stdin().is_terminal();
    let stdout_tty = io::stdout().is_terminal();
    let mut system_prompt: Option<String> = None;
    let mut is_first = true;
    let mut unfed: Vec<u32> = Vec::new();
    let mut prev_unclosed_think = false;
    let mut rng = sampling::Rng::new(sample.seed);

    let max_ctx = eng.max_ctx();
    eprintln!(
        "対話モード開始 ({}, kv={}, sample={}, effort={effort}, max_new={max_new}, max_ctx={max_ctx}) — /help でコマンド一覧、/exit または Ctrl-D で終了",
        eng.label(),
        eng.kv_label(),
        sample.summary(),
    );

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        let (input, is_block) = match read_user_input(&mut reader, stdin_tty) {
            Ok(Some(v)) => v,
            Ok(None) => break,
            Err(e) => {
                eprintln!("入力エラー: {e}");
                break;
            }
        };
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !is_block && let Some(cmd_line) = trimmed.strip_prefix('/') {
            let mut parts = cmd_line.splitn(2, char::is_whitespace);
            let cmd = parts.next().unwrap_or("");
            let rest = parts.next().map(str::trim).unwrap_or("");
            match cmd {
                "exit" | "quit" | "q" => break,
                "help" | "h" => print_chat_help(),
                "clear" | "reset" => {
                    eng.reset();
                    is_first = true;
                    unfed.clear();
                    prev_unclosed_think = false;
                    eprintln!("[履歴をリセットしました (ctx 0/{max_ctx})]");
                }
                "effort" => {
                    if valid_effort(rest) {
                        effort = rest.to_string();
                        eng.reset();
                        is_first = true;
                        unfed.clear();
                        prev_unclosed_think = false;
                        eprintln!("[effort={effort} に変更し、履歴をリセットしました]");
                    } else {
                        eprintln!("使い方: /effort <xhigh|high|low|off> (現在: {effort})");
                    }
                }
                "max" => {
                    if let Ok(v) = rest.parse::<usize>()
                        && v >= 1
                    {
                        max_new = v;
                        eprintln!("[max_new={max_new} に変更しました]");
                    } else {
                        eprintln!("使い方: /max <1以上の整数> (現在: {max_new})");
                    }
                }
                "greedy" => {
                    sample.temperature = 0.0;
                    eprintln!("[サンプリングを {} に変更しました]", sample.summary());
                }
                "temp" | "temperature" => {
                    if rest.is_empty() {
                        eprintln!("現在: temperature={} ({})", sample.temperature, sample.summary());
                    } else {
                        match sampling::parse_temperature(rest) {
                            Ok(v) => {
                                sample.temperature = v;
                                eprintln!("[サンプリングを {} に変更しました]", sample.summary());
                            }
                            Err(e) => eprintln!("{e}"),
                        }
                    }
                }
                "topk" | "top_k" | "top-k" => {
                    if rest.is_empty() {
                        eprintln!("現在: top_k={} ({})", sample.top_k, sample.summary());
                    } else {
                        match sampling::parse_top_k(rest) {
                            Ok(v) => {
                                sample.top_k = v;
                                eprintln!("[サンプリングを {} に変更しました]", sample.summary());
                            }
                            Err(e) => eprintln!("{e}"),
                        }
                    }
                }
                "topp" | "top_p" | "top-p" => {
                    if rest.is_empty() {
                        eprintln!("現在: top_p={} ({})", sample.top_p, sample.summary());
                    } else {
                        match sampling::parse_top_p(rest) {
                            Ok(v) => {
                                sample.top_p = v;
                                eprintln!("[サンプリングを {} に変更しました]", sample.summary());
                            }
                            Err(e) => eprintln!("{e}"),
                        }
                    }
                }
                "minp" | "min_p" | "min-p" => {
                    if rest.is_empty() {
                        eprintln!("現在: min_p={} ({})", sample.min_p, sample.summary());
                    } else {
                        match sampling::parse_min_p(rest) {
                            Ok(v) => {
                                sample.min_p = v;
                                eprintln!("[サンプリングを {} に変更しました]", sample.summary());
                            }
                            Err(e) => eprintln!("{e}"),
                        }
                    }
                }
                "seed" => {
                    if rest.is_empty() {
                        eprintln!("現在: seed={}", sample.seed.map(|s| s.to_string()).unwrap_or_else(|| "random".into()));
                    } else {
                        match sampling::parse_seed(rest) {
                            Ok(s) => {
                                sample.seed = s;
                                rng = sampling::Rng::new(sample.seed);
                                eprintln!("[サンプリングを {} に変更しました]", sample.summary());
                            }
                            Err(e) => eprintln!("{e}"),
                        }
                    }
                }
                "system" => {
                    if rest.is_empty() {
                        system_prompt = None;
                        eprintln!("[システムプロンプトを解除し、履歴をリセットしました]");
                    } else {
                        system_prompt = Some(rest.to_string());
                        eprintln!("[システムプロンプトを設定し、履歴をリセットしました]");
                    }
                    eng.reset();
                    is_first = true;
                    unfed.clear();
                    prev_unclosed_think = false;
                }
                "stats" => {
                    eprintln!(
                        "[{} (kv={}) | sample={} | ctx {}/{max_ctx} | effort={effort} | max_new={max_new} | system={}]",
                        eng.label(),
                        eng.kv_label(),
                        sample.summary(),
                        (eng.pos() + unfed.len()).min(max_ctx),
                        system_prompt.as_deref().unwrap_or("(なし)")
                    );
                }
                _ => eprintln!("不明なコマンド: /{cmd} (/help で一覧を表示)"),
            }
            continue;
        }

        let ids = build_turn_ids(tok, is_first, &unfed, prev_unclosed_think, &effort, system_prompt.as_deref(), &input);
        if eng.pos() + ids.len() > max_ctx {
            eprintln!(
                "[コンテキスト上限 {max_ctx} を超えます (現在 {} + 入力 {} = {})。/clear で履歴をリセットしてください]",
                eng.pos(),
                ids.len(),
                eng.pos() + ids.len()
            );
            continue;
        }

        let stats = eng.run_turn(&ids, &TurnOpts { tok, stops, effort: &effort, max_new, sample, dim_think: stdout_tty }, &mut rng);
        is_first = false;
        unfed = stats.unfed;
        prev_unclosed_think = effort != "off" && !stats.closed_think;

        let pf_tps = toks_per_sec(stats.prefill_toks, stats.prefill_dur);
        let gen_tps = toks_per_sec(stats.gen_toks, stats.gen_dur);
        let dfly_info = if stats.turn_rounds > 0 { format!(", τ={:.2}", stats.gen_toks as f64 / stats.turn_rounds as f64) } else { String::new() };
        eprintln!(
            "[prefill {} tok ({:.0} tok/s) | gen {} tok ({:.1} tok/s{dfly_info}) | ctx {}/{max_ctx}]",
            stats.prefill_toks,
            pf_tps,
            stats.gen_toks,
            gen_tps,
            (eng.pos() + unfed.len()).min(max_ctx),
        );
        if stats.hit_ctx_limit {
            eprintln!("[コンテキスト上限 ({max_ctx}) に達しました。続けるには /clear を実行してください]");
        }
    }
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    let (args, flags) = extract_flags(&raw_args);
    if flags.help {
        print_usage();
        std::process::exit(0);
    }
    gpu::set_mes_runtime_overrides(flags.mes.mes_cap, flags.mes.mes_tau);
    let special_mes_mode = flags.mes.train_mes || flags.mes.bench_mes;
    if special_mes_mode && args.len() < 2 {
        print_usage();
        std::process::exit(2);
    }
    let mode = if special_mes_mode { Mode::Chat { effort: "low".into(), max_new: 512 } } else { parse_args(&args) };
    let dir = Path::new(&args[1]);

    let want_mes = match gpu::should_use_mes_kv(flags.mes.kv.as_deref(), flags.mes.mes_path.is_some()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let max_ctx = model::resolve_max_ctx_for(flags.ctx, want_mes);
    let sample = flags.sample;

    let t0 = Instant::now();
    let tok_path = dir.join("tokenizer.json");
    let tok_handle = std::thread::spawn(move || tokenizers::Tokenizer::from_file(tok_path).unwrap());
    let pack = strata::Pack::open(&find(dir, |n| n.ends_with(".strata") && !n.contains("MTP") && !n.contains("Vision"))).unwrap();
    let ple = gguf::PleTable::open(&find(dir, |n| n.contains("PLE") && n.ends_with(".gguf"))).unwrap();
    let w = model::Weights::load(pack, ple);

    if flags.mes.train_mes {
        let tok = tok_handle.join().unwrap();
        let cfg =
            gpu::mes_kv::TrainMesConfig {
                steps: flags.mes.steps.unwrap_or(60),
                lr_muon: flags.mes.lr.unwrap_or(3.0e-4),
                lr_adam: flags.mes.lr.unwrap_or(3.0e-4) * 5.0,
                train_data: flags.mes.train_data.unwrap_or_else(|| {
                    std::path::PathBuf::from("/home/nixos/ghq/github.com/mikan-919/galois/data/flagship/galois02_high_density_mix_train.utf8")
                }),
                val_data: flags.mes.val_data.unwrap_or_else(|| {
                    std::path::PathBuf::from("/home/nixos/ghq/github.com/mikan-919/galois/data/flagship/galois02_high_density_mix_val.utf8")
                }),
                out_mes: flags.mes.out_mes.unwrap_or_else(|| dir.join("mes_kv.safetensors")),
            };
        gpu::mes_kv::run_train_mes(w, &tok, &cfg);
        return;
    }

    if flags.mes.bench_mes {
        let tok = tok_handle.join().unwrap();
        let stops = [tok.token_to_id("<|im_end|>").unwrap(), model::EOS];
        let mes_path =
            flags.mes.mes_path.or_else(|| std::env::var_os("QWENLING_MES").map(std::path::PathBuf::from)).unwrap_or_else(|| dir.join("mes_kv.safetensors"));
        let val_data = flags
            .mes
            .val_data
            .unwrap_or_else(|| std::path::PathBuf::from("/home/nixos/ghq/github.com/mikan-919/galois/data/flagship/galois02_high_density_mix_val.utf8"));
        let hf_out = flags.mes.hf_out.unwrap_or_else(|| std::path::PathBuf::from("/tmp/qwen4_35b_a3b_meskv_hf"));
        gpu::mes_kv::run_bench_mes(w, &tok, &stops, dir, &mes_path, &val_data, &hf_out);
        return;
    }

    if let Ok(v) = std::env::var("QWENLING_IDS") {
        let Mode::OneShot { prompt, effort, .. } = mode else {
            panic!("QWENLING_IDS は単発モード専用");
        };
        let tok = tok_handle.join().unwrap();
        let ids = build_turn_ids(&tok, true, &[], false, &effort, None, &prompt);
        let csv: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        let line = format!("{{\"id\":\"{v}\",\"full_ids\":[{}],\"cont_offset\":0,\"rows\":{}}}\n", csv.join(","), ids.len().saturating_sub(1));
        std::fs::write(format!("{v}.jsonl"), line).unwrap();
        return;
    }

    let cpu_mode = std::env::var_os("QWENLING_CPU").is_some();
    let mut eng = if cpu_mode {
        Engine::Cpu(Box::new(w), model::State::new_with_ctx(max_ctx))
    } else {
        let resolved_mes_path = if want_mes {
            flags.mes.mes_path.clone().or_else(|| std::env::var_os("QWENLING_MES").map(std::path::PathBuf::from)).or_else(|| {
                let cand = dir.join("mes_kv.safetensors");
                cand.exists().then_some(cand)
            })
        } else {
            None
        };
        let mes_adapter = resolved_mes_path.as_ref().map(|p| {
            let ad = gpu::mes_kv::MesKvAdapter::load_safetensors(p).unwrap_or_else(|e| panic!("MES-KV アダプタ ({}) の読み込みに失敗: {e}", p.display()));
            eprintln!("MES-KV アダプタを読み込んだ: {}", p.display());
            ad
        });
        if want_mes && mes_adapter.is_none() {
            eprintln!("MES-KV アダプタ未指定のため Stage-0 (ゼロ初期化 Union-LSE) で起動します");
        }
        let mut g = gpu::Gpu::new_with_opts(w, max_ctx, flags.mes.kv.as_deref(), mes_adapter.as_ref(), None);
        if let Some(p) = std::env::var_os("QWENLING_DFLY") {
            g.load_dfly(Path::new(&p));
        }
        eprintln!("VRAM に {:.2} GB 載せた (max_ctx={}, kv={})", g.vram as f64 / 1e9, g.max_ctx, g.kv_mode.label());
        Engine::Gpu(Box::new(g))
    };
    let tok = tok_handle.join().unwrap();
    let stops = [tok.token_to_id("<|im_end|>").unwrap(), model::EOS];
    eprintln!("読み込み {:.2} 秒", t0.elapsed().as_secs_f32());

    match mode {
        Mode::Chat { effort, max_new } => {
            run_chat(eng, &tok, &stops, effort, max_new, sample);
        }
        Mode::Serve { bind, effort, max_new } => {
            server::run_server(eng, Arc::new(tok), &stops, &bind, effort, max_new, sample);
        }
        Mode::OneShot { prompt, effort, max_new } => {
            let ids = build_turn_ids(&tok, true, &[], false, &effort, None, &prompt);
            if ids.len() > eng.max_ctx() {
                eprintln!("プロンプト長 ({}) が最大コンテキスト長 ({}) を超えています (--ctx や QWENLING_CTX で拡張してください)", ids.len(), eng.max_ctx());
                std::process::exit(1);
            }
            if let Ok(path) = std::env::var("QWENLING_TF") {
                match &mut eng {
                    Engine::Cpu(w, st) => return compare_tf(&mut |ts| ts.iter().flat_map(|&t| w.forward(st, t)).collect(), &ids, &path),
                    Engine::Gpu(g) => return compare_tf(&mut |ts| g.forward(ts), &ids, &path),
                }
            }
            let mut rng = sampling::Rng::new(sample.seed);
            let stats = eng.run_turn(&ids, &TurnOpts { tok: &tok, stops: &stops, effort: &effort, max_new, sample, dim_think: false }, &mut rng);
            eprintln!(
                "prompt {} トークン ({:.2} tok/s)、生成 {} トークン ({:.2} tok/s) [{}]",
                stats.prefill_toks,
                toks_per_sec(stats.prefill_toks, stats.prefill_dur),
                stats.gen_toks,
                toks_per_sec(stats.gen_toks, stats.gen_dur),
                sample.summary()
            );
            if let Engine::Gpu(g) = &eng {
                if g.rounds > 0 {
                    eprintln!(
                        "DFly2: 検証 {} 回、1回あたり {:.2} トークン (総 {:.2} ms/round)",
                        g.rounds,
                        stats.gen_toks as f32 / g.rounds as f32,
                        stats.gen_dur.as_secs_f64() * 1e3 / g.rounds as f64
                    );
                    if g.verify_ns > 0 {
                        eprintln!(
                            "  内訳: verify {:.2} ms + commit+draft {:.2} ms / round",
                            g.verify_ns as f64 / 1e6 / g.rounds as f64,
                            g.commit_draft_ns as f64 / 1e6 / g.rounds as f64
                        );
                    }
                }
                if let Some(p) = &g.prof {
                    let mut v: Vec<_> = p.borrow().iter().map(|(k, v)| (k.clone(), *v)).collect();
                    v.sort_by(|a, b| b.1.total_cmp(&a.1));
                    eprintln!("{:?}", v.iter().take(8).map(|(k, v)| format!("{k} {:.1}ms", v * 1e3)).collect::<Vec<_>>());
                }
                g.print_stamps();
            }
        }
    }
}

/// Strata の --jobs が書いた <id>.tf.bin と教師強制の logits を比べる
fn compare_tf(fwd: &mut dyn FnMut(&[u32]) -> Vec<f32>, ids: &[u32], path: &str) {
    let b = std::fs::read(path).unwrap();
    let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (rows, k) = (i32_at(0) as usize, i32_at(4) as usize);
    let (oi, ol, os) = (8, 8 + rows * k * 4, 8 + 2 * rows * k * 4);
    let eval_rows = rows.min(ids.len());
    let (mut same, mut kl_sum, mut nll_s, mut nll_m, mut n_nll) = (0, 0f64, 0f64, 0f64, 0usize);
    let all: Vec<f32> = ids[..eval_rows].chunks(gpu::NB).flat_map(fwd).collect();
    for r in 0..eval_rows {
        let lg = &all[r * model::VOCAB..][..model::VOCAB];
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + lg.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        let top_s = i32_at(oi + r * k * 4) as usize;
        let top_m = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        same += (top_s == top_m) as usize;
        let lse_s = f32_at(os + r * 4);
        let mut kl = 0f64;
        for j in 0..k {
            let id = i32_at(oi + (r * k + j) * 4) as usize;
            let ls = (f32_at(ol + (r * k + j) * 4) - lse_s) as f64;
            let lm = (lg[id] - lse) as f64;
            kl += ls.exp() * (ls - lm);
        }
        kl_sum += kl;
        if r + 1 < ids.len() {
            let next = ids[r + 1] as usize;
            if let Some(j) = (0..k).find(|&j| i32_at(oi + (r * k + j) * 4) as usize == next) {
                nll_s -= (f32_at(ol + (r * k + j) * 4) - lse_s) as f64;
                nll_m -= (lg[next] - lse) as f64;
                n_nll += 1;
            }
        }
        println!("{r:4} top1 strata {top_s:6} qwenling {top_m:6} KL {kl:.4}");
    }
    let avg_kl = if eval_rows > 0 { kl_sum / eval_rows as f64 } else { 0.0 };
    let avg_nll_s = if n_nll > 0 { nll_s / n_nll as f64 } else { 0.0 };
    let avg_nll_m = if n_nll > 0 { nll_m / n_nll as f64 } else { 0.0 };
    println!("rows {eval_rows}: top1 一致 {same}/{eval_rows}, 平均 KL {avg_kl:.4}, NLL ({n_nll} 位置) strata {avg_nll_s:.4} qwenling {avg_nll_m:.4}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_user_input_multiline_and_eof() {
        let data = "hello\nline1\\\nline2\n\"\"\"\n/not-a-cmd\nsecond\n\"\"\"\n";
        let mut cursor = io::Cursor::new(data.as_bytes());
        assert_eq!(read_user_input(&mut cursor, false).unwrap(), Some(("hello".into(), false)));
        assert_eq!(read_user_input(&mut cursor, false).unwrap(), Some(("line1\nline2".into(), false)));
        assert_eq!(read_user_input(&mut cursor, false).unwrap(), Some(("/not-a-cmd\nsecond".into(), true)));
        assert_eq!(read_user_input(&mut cursor, false).unwrap(), None);
    }

    #[test]
    fn extract_flags_parses_sampling_and_ctx() {
        let raw: Vec<String> = [
            "qwenling",
            "models/compact",
            "--ctx",
            "128k",
            "--temp=0.7",
            "--top-k",
            "40",
            "--top-p=0.9",
            "--min-p",
            "0.05",
            "--seed",
            "1234",
            "hello",
            "off",
            "64",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let (rest, flags) = extract_flags_with_base(&raw, sampling::SampleConfig::default()).unwrap();
        assert_eq!(rest, vec!["qwenling", "models/compact", "hello", "off", "64"]);
        assert_eq!(flags.ctx, Some(131072));
        assert!((flags.sample.temperature - 0.7).abs() < 1e-6);
        assert_eq!(flags.sample.top_k, 40);
        assert!((flags.sample.top_p - 0.9).abs() < 1e-6);
        assert!((flags.sample.min_p - 0.05).abs() < 1e-6);
        assert_eq!(flags.sample.seed, Some(1234));

        let greedy_raw: Vec<String> = ["qwenling", "models/compact", "--greedy", "--chat"].into_iter().map(String::from).collect();
        let (g_rest, g_flags) = extract_flags_with_base(&greedy_raw, sampling::SampleConfig::default()).unwrap();
        assert_eq!(g_rest, vec!["qwenling", "models/compact", "--chat"]);
        assert!(g_flags.sample.is_greedy());
    }

    #[test]
    fn incremental_turn_ids_match_full_template() {
        let path = Path::new("models/compact/tokenizer.json");
        if !path.exists() {
            return;
        }
        let tok = tokenizers::Tokenizer::from_file(path).unwrap();
        let t0 = build_turn_ids(&tok, true, &[], false, "low", Some("短く答えて"), "こんにちは");
        let assistant_reply = tok.encode("考える</think>こんにちは！", false).unwrap();
        let reply_ids = assistant_reply.get_ids();
        let (&last, fed) = reply_ids.split_last().unwrap();
        let t1 = build_turn_ids(&tok, false, &[last], false, "low", Some("短く答えて"), "次は？");

        let mut inc = Vec::new();
        inc.extend_from_slice(&t0);
        inc.extend_from_slice(fed);
        inc.extend_from_slice(&t1);

        let full_text = concat!(
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n",
            "<|im_start|>system\n短く答えて<|im_end|>\n",
            "<|im_start|>user\nこんにちは<|im_end|>\n",
            "<|im_start|>assistant\n<think>考える</think>こんにちは！<|im_end|>\n",
            "<|im_start|>user\n次は？<|im_end|>\n",
            "<|im_start|>assistant\n<think>",
        );
        let full = tok.encode(full_text, false).unwrap();
        assert_eq!(inc.as_slice(), full.get_ids());

        // 思考途中で切れた場合も </think> が自動で閉じられて連結一致する
        let partial = tok.encode("思考中", false).unwrap();
        let t1_closed = build_turn_ids(&tok, false, &[], true, "low", None, "続けて");
        let t0_nosys = build_turn_ids(&tok, true, &[], false, "low", None, "質問");
        let mut inc2 = Vec::new();
        inc2.extend_from_slice(&t0_nosys);
        inc2.extend_from_slice(partial.get_ids());
        inc2.extend_from_slice(&t1_closed);
        let full2 = tok
            .encode(
                concat!(
                    "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n",
                    "<|im_start|>user\n質問<|im_end|>\n",
                    "<|im_start|>assistant\n<think>思考中</think><|im_end|>\n",
                    "<|im_start|>user\n続けて<|im_end|>\n",
                    "<|im_start|>assistant\n<think>",
                ),
                false,
            )
            .unwrap();
        assert_eq!(inc2.as_slice(), full2.get_ids());
    }

    #[test]
    fn incremental_decoder_matches_full_decode_multibyte_and_emoji() {
        // 1. In-memory ByteLevel BPE tokenizer (runs even without models/compact)
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTok;
        // Build byte-level alphabet (exact GPT-2 / Qwen ByteLevel mapping)
        let mut bs: Vec<u8> = (b'!'..=b'~').chain(0xa1u8..=0xacu8).chain(0xaeu8..=0xffu8).collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let vocab: tokenizers::models::bpe::Vocab = cs.iter().enumerate().map(|(i, &c)| (char::from_u32(c).unwrap().to_string(), i as u32)).collect();
        let bpe = BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut tok = tokenizers::Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevelPreTok::new(false, false, false)));
        tok.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));

        let sample = "Hello Rust! 日本語の思考</think>答えは🦀🚀🎉と42です\n";
        let enc = tok.encode(sample, false).unwrap();
        let ids = enc.get_ids();
        assert!(ids.len() > 20);
        let mut dec = IncrementalDecoder::new(&tok);
        let mut out = String::new();
        for &id in ids {
            if let Some(chunk) = dec.push(id) {
                assert!(!chunk.contains('\u{FFFD}'));
                out.push_str(&chunk);
            }
        }
        if let Some(rest) = dec.finish() {
            out.push_str(&rest);
        }
        assert_eq!(out, tok.decode(ids, false).unwrap());
        assert_eq!(out, sample);

        // Literal U+FFFD and invalid UTF-8 bytes must stream immediately without stalling or corrupting following emoji
        let fffd_ids = tok.encode("\u{FFFD}\u{FFFD}\u{FFFD}🦀", false).unwrap();
        let mut dec_fffd = IncrementalDecoder::new(&tok);
        let mut emitted_during_push = Vec::new();
        for &id in fffd_ids.get_ids() {
            if let Some(chunk) = dec_fffd.push(id) {
                emitted_during_push.push(chunk);
            }
        }
        assert!(dec_fffd.finish().is_none(), "complete UTF-8 sequence must have flushed during push");
        assert_eq!(emitted_during_push.concat(), "\u{FFFD}\u{FFFD}\u{FFFD}🦀");
        assert!(
            emitted_during_push.iter().take(3).all(|c| c == "\u{FFFD}"),
            "each literal U+FFFD must stream immediately instead of buffering: {emitted_during_push:?}"
        );

        // 2. Also verify on real models/compact/tokenizer.json if available
        for path in [Path::new("models/compact/tokenizer.json"), Path::new("/home/nixos/ghq/github.com/mikan-919/qwenling/models/compact/tokenizer.json")] {
            if path.exists() {
                let real = tokenizers::Tokenizer::from_file(path).unwrap();
                let enc = real.encode("<think>日本語と🦀絵文字のテスト</think>Rust でクイックソートを書いて！", false).unwrap();
                let ids = enc.get_ids();
                let mut dec = IncrementalDecoder::new(&real);
                let mut out = String::new();
                for &id in ids {
                    if let Some(c) = dec.push(id) {
                        out.push_str(&c);
                    }
                }
                if let Some(rest) = dec.finish() {
                    out.push_str(&rest);
                }
                assert_eq!(out, real.decode(ids, false).unwrap());
                break;
            }
        }
    }

    #[test]
    fn extract_mes_cap_and_tau_flags_parse_suffixes_and_bounds() {
        assert_eq!(gpu::parse_mes_cap("4096").unwrap(), 4096);
        assert_eq!(gpu::parse_mes_cap("8k").unwrap(), 8192);
        assert_eq!(gpu::parse_mes_cap("16K").unwrap(), 16384);
        assert_eq!(gpu::parse_mes_cap("32k").unwrap(), 32768);
        assert_eq!(gpu::parse_mes_cap("48k").unwrap(), 49152);
        assert_eq!(gpu::parse_mes_cap("64k").unwrap(), 65536);
        assert!(gpu::parse_mes_cap("32").is_err());
        assert!(gpu::parse_mes_cap("128k").is_err());

        let raw: Vec<String> =
            ["qwenling", "models/compact", "--kv", "mes", "--mes-cap", "16k", "--mes-tau=0.95", "--serve"].into_iter().map(String::from).collect();
        let (rest, flags) = extract_flags_with_base(&raw, sampling::SampleConfig::default()).unwrap();
        assert_eq!(rest, vec!["qwenling", "models/compact", "--serve"]);
        assert_eq!(flags.mes.kv.as_deref(), Some("mes"));
        assert_eq!(flags.mes.mes_cap, Some(16384));
        assert_eq!(flags.mes.mes_tau, Some(0.95));
    }

    #[test]
    fn extract_flags_help_unknown_and_double_dash() {
        let vec_s = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        for argv in [&["qwenling", "models/compact", "--help"][..], &["qwenling", "--train-mes", "--help"][..], &["qwenling", "--bench-mes", "-h"][..]] {
            let (_, flags) = extract_flags_with_base(&vec_s(argv), sampling::SampleConfig::default()).unwrap();
            assert!(flags.help, "expected help=true for {argv:?}");
        }

        let (rest, flags) = extract_flags_with_base(&vec_s(&["qwenling", "models/compact", "--", "--help"]), sampling::SampleConfig::default()).unwrap();
        assert!(!flags.help);
        assert_eq!(rest, vec!["qwenling", "models/compact", "--help"]);

        let (rest, _) = extract_flags_with_base(&vec_s(&["qwenling", "models/compact", "--", "--unknown"]), sampling::SampleConfig::default()).unwrap();
        assert_eq!(rest, vec!["qwenling", "models/compact", "--unknown"]);

        for bad in [
            &["qwenling", "models/compact", "--foo"][..],
            &["qwenling", "models/compact", "--max-tokens", "10"][..],
            &["qwenling", "models/compact", "--foo=bar"][..],
        ] {
            let err = extract_flags_with_base(&vec_s(bad), sampling::SampleConfig::default()).err().expect("unknown flag must fail");
            assert!(err.contains("不明なオプション"), "unexpected err: {err}");
        }

        assert!(extract_flags_with_base(&vec_s(&["qwenling", "models/compact", "--kv", "bogus"]), sampling::SampleConfig::default()).is_err());
        assert!(extract_flags_with_base(&vec_s(&["qwenling", "models/compact", "--kv", "auto"]), sampling::SampleConfig::default()).is_ok());
    }

    #[test]
    fn extract_flags_rejects_invalid_lr_and_mes_tau() {
        let vec_s = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad_lr in ["0", "-1e-4", "NaN", "inf", "-inf"] {
            assert!(
                extract_flags_with_base(&vec_s(&["qwenling", "models/compact", "--lr", bad_lr]), sampling::SampleConfig::default()).is_err(),
                "lr={bad_lr} must be rejected"
            );
        }
        let (_, flags) = extract_flags_with_base(&vec_s(&["qwenling", "models/compact", "--lr", "3e-4"]), sampling::SampleConfig::default()).unwrap();
        assert_eq!(flags.mes.lr, Some(3e-4));

        for bad_tau in ["NaN", "inf", "-inf", "0.0", "2.5"] {
            assert!(
                extract_flags_with_base(&vec_s(&["qwenling", "models/compact", "--mes-tau", bad_tau]), sampling::SampleConfig::default()).is_err(),
                "mes-tau={bad_tau} must be rejected"
            );
        }
    }

    #[test]
    fn try_parse_args_validates_max_new_and_extra_args() {
        let vec_s = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        assert!(try_parse_args(&vec_s(&["qwenling", "m", "hi", "low", "abc"])).is_err());
        assert!(try_parse_args(&vec_s(&["qwenling", "m", "hi", "low", "16", "extra"])).is_err());
        assert!(matches!(try_parse_args(&vec_s(&["qwenling", "m", "hi", "low", "0"])), Ok(Mode::OneShot { max_new: 0, .. })));

        assert!(try_parse_args(&vec_s(&["qwenling", "m", "--chat", "low", "0"])).is_err());
        assert!(try_parse_args(&vec_s(&["qwenling", "m", "--chat", "low", "abc"])).is_err());
        assert!(try_parse_args(&vec_s(&["qwenling", "m", "--chat", "low", "16", "extra"])).is_err());

        assert!(try_parse_args(&vec_s(&["qwenling", "m", "--serve", "8080", "low", "0"])).is_err());
        assert!(try_parse_args(&vec_s(&["qwenling", "m", "--serve", "8080", "low", "abc"])).is_err());
        assert!(try_parse_args(&vec_s(&["qwenling", "m", "--serve", "8080", "low", "16", "extra"])).is_err());
    }

    #[test]
    fn toks_per_sec_handles_zero_safely() {
        assert_eq!(toks_per_sec(0, Duration::ZERO), 0.0);
        assert_eq!(toks_per_sec(10, Duration::ZERO), 0.0);
        assert_eq!(toks_per_sec(0, Duration::from_secs(1)), 0.0);
        assert!((toks_per_sec(10, Duration::from_secs(2)) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn incremental_decoder_non_byte_level_handles_padding_id_without_panic() {
        use tokenizers::models::bpe::BPE;
        let vocab: tokenizers::models::bpe::Vocab = [("hello".to_string(), 0u32), ("world".to_string(), 1u32)].into_iter().collect();
        let bpe = BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let tok = tokenizers::Tokenizer::new(bpe);
        let mut dec = IncrementalDecoder::new(&tok);
        assert!(!dec.byte_level);
        assert_eq!(dec.push(0), Some("hello".into()));
        assert_eq!(dec.push(248100), None);
        assert_eq!(dec.push(1), Some("world".into()));
        assert_eq!(dec.finish(), None);
    }
}
