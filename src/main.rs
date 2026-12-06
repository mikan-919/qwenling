//! qwenling: Qwen4-35B-A3B を動かす。貪欲法で質問に答える (単発 / 対話 / OpenAI 互換 HTTP サーバー)。
//! 既定は GPU (RTX 5060 Ti sm_120 最適化) で、QWENLING_CPU=1 なら CPU の参照実装を使う。
//!
//! 単発モード:
//!   qwenling <重みのディレクトリ> <質問> [xhigh|high|low|off] [最大トークン数]
//!
//! 対話モード:
//!   qwenling <重みのディレクトリ>
//!   qwenling <重みのディレクトリ> --chat|-i [xhigh|high|low|off] [最大トークン数]
//!
//! サーバーモード (OpenAI 互換 HTTP API):
//!   qwenling <重みのディレクトリ> --serve|-s [host:port|port] [xhigh|high|low|off] [最大トークン数]
//!
//! ディレクトリには *.strata (Compact など)、*PLE*.gguf、tokenizer.json を置く。
//! QWENLING_DFLY=<DFly2 の model.safetensors> を付けると、DFly2 の草稿で投機的デコードをする (GPU のみ)。

mod gguf;
mod gpu;
mod model;
mod server;
mod strata;

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::Path;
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
    eprintln!("  単発:     qwenling <重みのディレクトリ> <質問> [xhigh|high|low|off] [最大トークン数]");
    eprintln!("  対話:     qwenling <重みのディレクトリ> [--chat|-i] [xhigh|high|low|off] [最大トークン数]");
    eprintln!("  サーバー: qwenling <重みのディレクトリ> --serve|-s [host:port|port] [xhigh|high|low|off] [最大トークン数]");
}

fn print_chat_help() {
    eprintln!("コマンド一覧:");
    eprintln!("  /clear, /reset          会話履歴と KV/GDN 状態をリセット");
    eprintln!("  /effort <xhigh|high|low|off>  推論モードを変更 (履歴をリセット)");
    eprintln!("  /max <N>                1 ターンあたりの最大生成トークン数を変更");
    eprintln!("  /system [テキスト]      システムプロンプトを設定/解除 (履歴をリセット)");
    eprintln!("  /stats                  現在のコンテキスト使用量と設定を表示");
    eprintln!("  /help                   このヘルプを表示");
    eprintln!("  /exit, /quit, Ctrl-D    終了");
    eprintln!("入力ヒント: 行末に \\ で改行継続、単独行 \"\"\" で複数行ブロック入力");
}

enum Mode {
    OneShot { prompt: String, effort: String, max_new: usize },
    Chat { effort: String, max_new: usize },
    Serve { bind: String, effort: String, max_new: usize },
}

fn parse_args(args: &[String]) -> Mode {
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help") {
        print_usage();
        std::process::exit(if args.len() < 2 { 2 } else { 0 });
    }
    if args.len() == 2 {
        return Mode::Chat { effort: "low".into(), max_new: 512 };
    }
    if matches!(args[2].as_str(), "-i" | "--interactive" | "--chat") {
        let effort = args.get(3).map(String::as_str).unwrap_or("low");
        if !valid_effort(effort) {
            eprintln!("不正な reasoning_effort: {effort} (xhigh|high|low|off を指定してください)");
            std::process::exit(2);
        }
        let max_new = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(512usize).max(1);
        return Mode::Chat { effort: effort.into(), max_new };
    }
    if matches!(args[2].as_str(), "-s" | "--serve" | "--server") {
        let (bind, eff_idx) = match args.get(3).map(String::as_str) {
            Some(s) if !valid_effort(s) => (normalize_bind(s), 4),
            _ => ("127.0.0.1:8080".into(), 3),
        };
        let effort = args.get(eff_idx).map(String::as_str).unwrap_or("low");
        if !valid_effort(effort) {
            eprintln!("不正な reasoning_effort: {effort} (xhigh|high|low|off を指定してください)");
            std::process::exit(2);
        }
        let max_new = args.get(eff_idx + 1).and_then(|s| s.parse().ok()).unwrap_or(512usize).max(1);
        return Mode::Serve { bind, effort: effort.into(), max_new };
    }
    let effort = args.get(3).map(String::as_str).unwrap_or("low");
    if !valid_effort(effort) {
        eprintln!("不正な reasoning_effort: {effort} (xhigh|high|low|off を指定してください)");
        std::process::exit(2);
    }
    let max_new = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(256usize);
    Mode::OneShot { prompt: args[2].clone(), effort: effort.into(), max_new }
}

/// トークン列を UTF-8 境界を守りながらストリーム出力する。TTY 対話時は <think> 内を薄字表示する。
struct StreamPrinter<'a> {
    tok: &'a tokenizers::Tokenizer,
    out: Vec<u32>,
    printed: usize,
    dim_think: bool,
    dim_active: bool,
    in_think: bool,
    closed_think: bool,
}

impl<'a> StreamPrinter<'a> {
    fn new(tok: &'a tokenizers::Tokenizer, effort: &str, dim_think: bool) -> Self {
        let in_think = effort != "off";
        Self { tok, out: Vec::new(), printed: 0, dim_think, dim_active: false, in_think, closed_think: !in_think }
    }

    fn push(&mut self, id: u32) {
        if self.dim_think && self.in_think && !self.dim_active {
            print!("\x1b[2m");
            self.dim_active = true;
        }
        self.out.push(id);
        let text = self.tok.decode(&self.out, false).unwrap();
        if !text.ends_with('\u{FFFD}') {
            self.write_chunk(&text[self.printed..]);
            self.printed = text.len();
        }
    }

    fn write_chunk(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if self.in_think {
            if let Some(pos) = chunk.find("</think>") {
                let end = pos + "</think>".len();
                if self.dim_active {
                    print!("{}\x1b[0m{}", &chunk[..end], &chunk[end..]);
                    self.dim_active = false;
                } else {
                    print!("{chunk}");
                }
                self.in_think = false;
                self.closed_think = true;
            } else {
                print!("{chunk}");
            }
        } else {
            print!("{chunk}");
        }
        io::stdout().flush().ok();
    }

    fn finish(mut self) -> (usize, bool) {
        if !self.out.is_empty() {
            let text = self.tok.decode(&self.out, false).unwrap();
            if self.printed < text.len() {
                self.write_chunk(&text[self.printed..]);
            }
        }
        if self.dim_active {
            print!("\x1b[0m");
        }
        println!();
        io::stdout().flush().ok();
        (self.out.len(), self.closed_think)
    }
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

struct TurnOpts<'a> {
    tok: &'a tokenizers::Tokenizer,
    stops: &'a [u32; 2],
    effort: &'a str,
    max_new: usize,
    dim_think: bool,
}

/// GPU で 1 ターン分の Prefill + 貪欲生成を実行する (単発/対話/サーバー・DFly2 有無すべて共通)。
/// on_token が false を返すと即座に生成を中断する (stop 文字列一致やクライアント切断時)。
/// ターン終了時、実際に KV/GDN へ確定された全トークンを committed に厳密記録する。
fn generate_gpu(g: &mut gpu::Gpu, ids: &[u32], stops: &[u32; 2], max_new: usize, mut on_token: impl FnMut(u32) -> bool) -> GenResult {
    let start_pos = g.pos;
    let mut committed = Vec::with_capacity(ids.len() + max_new);
    let t1 = Instant::now();
    let first = g.prefill_prompt(ids);
    let prefill_dur = t1.elapsed();
    committed.extend_from_slice(ids);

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
        loop {
            n += 1;
            if !on_token(next) || n >= max_new {
                unfed.push(next);
                break;
            }
            if g.pos >= model::MAX_CTX {
                unfed.push(next);
                hit_ctx_limit = true;
                break;
            }
            committed.push(next);
            next = g.step_single(next);
            if stops.contains(&next) {
                hit_stop_tok = true;
                break;
            }
        }
    } else {
        let mut anchor = first;
        let mut draft_running = false;
        if max_new > 1 && g.pos + gpu::NB <= model::MAX_CTX {
            // 初回の草稿を GPU で非同期起動しながら、最初の 1 トークンを表示する
            g.start_draft_only(anchor);
            draft_running = true;
        }
        n += 1;
        if !on_token(anchor) || n >= max_new {
            unfed.push(anchor);
        } else {
            loop {
                if draft_running {
                    let drafts = g.wait_draft();
                    draft_running = false;
                    let mut toks = [0u32; gpu::NB];
                    toks[0] = anchor;
                    toks[1..].copy_from_slice(&drafts);
                    let am = g.verify_step(&toks);
                    let keep = 1 + (0..gpu::NB - 1).take_while(|&j| am[j] == toks[j + 1]).count();
                    let accepted: Vec<u32> = toks[1..keep].iter().copied().chain([am[keep - 1]]).collect();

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
                            if !on_token(tk) {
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
                            if !on_token(tk) {
                                break;
                            }
                        }
                        break;
                    } else {
                        let next_anchor = accepted[keep - 1];
                        let commit_slice = &toks[..keep];
                        if g.pos + keep + gpu::NB <= model::MAX_CTX {
                            // commit + 次の草稿を 1 本の CUDA Graph で即座に非同期起動し、その裏で CPU が出力を行う！
                            g.start_commit_and_draft(commit_slice, next_anchor);
                            draft_running = true;
                        } else {
                            g.commit_only(commit_slice);
                        }
                        committed.extend_from_slice(commit_slice);
                        turn_rounds += 1;
                        let mut aborted = false;
                        for &tk in &accepted {
                            n += 1;
                            if !on_token(tk) {
                                aborted = true;
                                break;
                            }
                        }
                        anchor = next_anchor;
                        if aborted {
                            unfed.push(anchor);
                            break;
                        }
                        if !draft_running && g.pos >= model::MAX_CTX {
                            unfed.push(anchor);
                            hit_ctx_limit = true;
                            break;
                        }
                    }
                } else {
                    if g.pos >= model::MAX_CTX {
                        unfed.push(anchor);
                        hit_ctx_limit = true;
                        break;
                    }
                    committed.push(anchor);
                    let next = g.step_single(anchor);
                    if stops.contains(&next) {
                        hit_stop_tok = true;
                        break;
                    }
                    n += 1;
                    anchor = next;
                    if !on_token(next) || n >= max_new {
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

fn generate_cpu(w: &model::Weights, st: &mut model::State, ids: &[u32], stops: &[u32; 2], max_new: usize, mut on_token: impl FnMut(u32) -> bool) -> GenResult {
    let start_pos = st.pos;
    let mut committed = Vec::with_capacity(ids.len() + max_new);
    let t1 = Instant::now();
    let mut logits = vec![];
    for &t in ids {
        logits = w.forward(st, t);
        committed.push(t);
    }
    let first = argmax(&logits);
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
        loop {
            n += 1;
            if !on_token(next) || n >= max_new {
                unfed.push(next);
                break;
            }
            if st.pos >= model::MAX_CTX {
                unfed.push(next);
                hit_ctx_limit = true;
                break;
            }
            committed.push(next);
            next = argmax(&w.forward(st, next));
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
    pub(crate) fn reset(&mut self) {
        match self {
            Engine::Gpu(g) => g.reset(),
            Engine::Cpu(_, st) => *st = model::State::new(),
        }
    }
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Engine::Gpu(g) if g.has_dfly() => "GPU+DFly2",
            Engine::Gpu(_) => "GPU",
            Engine::Cpu(_, _) => "CPU",
        }
    }
    pub(crate) fn generate(&mut self, ids: &[u32], stops: &[u32; 2], max_new: usize, on_token: impl FnMut(u32) -> bool) -> GenResult {
        match self {
            Engine::Gpu(g) => generate_gpu(g, ids, stops, max_new, on_token),
            Engine::Cpu(w, st) => generate_cpu(w, st, ids, stops, max_new, on_token),
        }
    }
    fn run_turn(&mut self, ids: &[u32], opts: &TurnOpts<'_>) -> TurnStats {
        let mut printer = StreamPrinter::new(opts.tok, opts.effort, opts.dim_think);
        let res = self.generate(ids, opts.stops, opts.max_new, |tk| {
            printer.push(tk);
            true
        });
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

fn run_chat(mut eng: Engine, tok: &tokenizers::Tokenizer, stops: &[u32; 2], mut effort: String, mut max_new: usize) {
    let stdin_tty = io::stdin().is_terminal();
    let stdout_tty = io::stdout().is_terminal();
    let mut system_prompt: Option<String> = None;
    let mut is_first = true;
    let mut unfed: Vec<u32> = Vec::new();
    let mut prev_unclosed_think = false;

    eprintln!(
        "対話モード開始 ({}, effort={effort}, max_new={max_new}, max_ctx={}) — /help でコマンド一覧、/exit または Ctrl-D で終了",
        eng.label(),
        model::MAX_CTX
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
                    eprintln!("[履歴をリセットしました (ctx 0/{})]", model::MAX_CTX);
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
                        "[{} | ctx {}/{} | effort={effort} | max_new={max_new} | system={}]",
                        eng.label(),
                        (eng.pos() + unfed.len()).min(model::MAX_CTX),
                        model::MAX_CTX,
                        system_prompt.as_deref().unwrap_or("(なし)")
                    );
                }
                _ => eprintln!("不明なコマンド: /{cmd} (/help で一覧を表示)"),
            }
            continue;
        }

        let ids = build_turn_ids(tok, is_first, &unfed, prev_unclosed_think, &effort, system_prompt.as_deref(), &input);
        if eng.pos() + ids.len() > model::MAX_CTX {
            eprintln!(
                "[コンテキスト上限 {} を超えます (現在 {} + 入力 {} = {})。/clear で履歴をリセットしてください]",
                model::MAX_CTX,
                eng.pos(),
                ids.len(),
                eng.pos() + ids.len()
            );
            continue;
        }

        let stats = eng.run_turn(&ids, &TurnOpts { tok, stops, effort: &effort, max_new, dim_think: stdout_tty });
        is_first = false;
        unfed = stats.unfed;
        prev_unclosed_think = effort != "off" && !stats.closed_think;

        let pf_tps = stats.prefill_toks as f64 / stats.prefill_dur.as_secs_f64().max(1e-9);
        let gen_tps = stats.gen_toks as f64 / stats.gen_dur.as_secs_f64().max(1e-9);
        let dfly_info = if stats.turn_rounds > 0 { format!(", τ={:.2}", stats.gen_toks as f64 / stats.turn_rounds as f64) } else { String::new() };
        eprintln!(
            "[prefill {} tok ({:.0} tok/s) | gen {} tok ({:.1} tok/s{dfly_info}) | ctx {}/{}]",
            stats.prefill_toks,
            pf_tps,
            stats.gen_toks,
            gen_tps,
            (eng.pos() + unfed.len()).min(model::MAX_CTX),
            model::MAX_CTX
        );
        if stats.hit_ctx_limit {
            eprintln!("[コンテキスト上限 ({}) に達しました。続けるには /clear を実行してください]", model::MAX_CTX);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = parse_args(&args);
    let dir = Path::new(&args[1]);

    let t0 = Instant::now();
    let tok_path = dir.join("tokenizer.json");
    let tok_handle = std::thread::spawn(move || tokenizers::Tokenizer::from_file(tok_path).unwrap());
    let pack = strata::Pack::open(&find(dir, |n| n.ends_with(".strata") && !n.contains("MTP") && !n.contains("Vision"))).unwrap();
    let ple = gguf::PleTable::open(&find(dir, |n| n.contains("PLE") && n.ends_with(".gguf"))).unwrap();
    let w = model::Weights::load(pack, ple);

    if let Ok(v) = std::env::var("QWENLING_IDS") {
        let Mode::OneShot { prompt, effort, .. } = mode else {
            panic!("QWENLING_IDS は単発モード専用");
        };
        let tok = tok_handle.join().unwrap();
        let ids = build_turn_ids(&tok, true, &[], false, &effort, None, &prompt);
        let csv: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        let line = format!("{{\"id\":\"{v}\",\"full_ids\":[{}],\"cont_offset\":0,\"rows\":{}}}\n", csv.join(","), ids.len() - 1);
        std::fs::write(format!("{v}.jsonl"), line).unwrap();
        return;
    }

    let cpu_mode = std::env::var_os("QWENLING_CPU").is_some();
    let mut eng = if cpu_mode {
        Engine::Cpu(Box::new(w), model::State::new())
    } else {
        let mut g = gpu::Gpu::new(w);
        if let Some(p) = std::env::var_os("QWENLING_DFLY") {
            g.load_dfly(Path::new(&p));
        }
        eprintln!("VRAM に {:.2} GB 載せた", g.vram as f64 / 1e9);
        Engine::Gpu(Box::new(g))
    };
    let tok = tok_handle.join().unwrap();
    let stops = [tok.token_to_id("<|im_end|>").unwrap(), model::EOS];
    eprintln!("読み込み {:.2} 秒", t0.elapsed().as_secs_f32());

    match mode {
        Mode::Chat { effort, max_new } => {
            run_chat(eng, &tok, &stops, effort, max_new);
        }
        Mode::Serve { bind, effort, max_new } => {
            server::run_server(eng, &tok, &stops, &bind, effort, max_new);
        }
        Mode::OneShot { prompt, effort, max_new } => {
            let ids = build_turn_ids(&tok, true, &[], false, &effort, None, &prompt);
            if let Ok(path) = std::env::var("QWENLING_TF") {
                match &mut eng {
                    Engine::Cpu(w, st) => return compare_tf(&mut |ts| ts.iter().flat_map(|&t| w.forward(st, t)).collect(), &ids, &path),
                    Engine::Gpu(g) => return compare_tf(&mut |ts| g.forward(ts), &ids, &path),
                }
            }
            let stats = eng.run_turn(&ids, &TurnOpts { tok: &tok, stops: &stops, effort: &effort, max_new, dim_think: false });
            eprintln!(
                "prompt {} トークン ({:.2} tok/s)、生成 {} トークン ({:.2} tok/s)",
                stats.prefill_toks,
                stats.prefill_toks as f32 / stats.prefill_dur.as_secs_f32(),
                stats.gen_toks,
                stats.gen_toks as f32 / stats.gen_dur.as_secs_f32()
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

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

/// Strata の --jobs が書いた <id>.tf.bin と教師強制の logits を比べる
fn compare_tf(fwd: &mut dyn FnMut(&[u32]) -> Vec<f32>, ids: &[u32], path: &str) {
    let b = std::fs::read(path).unwrap();
    let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (rows, k) = (i32_at(0) as usize, i32_at(4) as usize);
    let (oi, ol, os) = (8, 8 + rows * k * 4, 8 + 2 * rows * k * 4);
    let (mut same, mut kl_sum, mut nll_s, mut nll_m, mut n_nll) = (0, 0f64, 0f64, 0f64, 0usize);
    let all: Vec<f32> = ids[..rows].chunks(gpu::NB).flat_map(fwd).collect();
    for r in 0..rows {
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
        let next = ids[r + 1] as usize;
        if let Some(j) = (0..k).find(|&j| i32_at(oi + (r * k + j) * 4) as usize == next) {
            nll_s -= (f32_at(ol + (r * k + j) * 4) - lse_s) as f64;
            nll_m -= (lg[next] - lse) as f64;
            n_nll += 1;
        }
        println!("{r:4} top1 strata {top_s:6} qwenling {top_m:6} KL {kl:.4}");
    }
    println!(
        "rows {rows}: top1 一致 {same}/{rows}, 平均 KL {:.4}, NLL ({n_nll} 位置) strata {:.4} qwenling {:.4}",
        kl_sum / rows as f64,
        nll_s / n_nll as f64,
        nll_m / n_nll as f64
    );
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
}
