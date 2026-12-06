//! OpenAI 互換 HTTP API サーバーモード (外部クレート追加なし・std::net + serde_json のみ)。
//!
//! 対応エンドポイント:
//!   GET  /health               稼働確認・エンジン情報
//!   GET  /v1/models            モデル一覧
//!   POST /v1/chat/completions  OpenAI 互換チャット補完 (stream: true の SSE / reasoning_content / stop 対応)
//!   POST /v1/completions       テキスト補完 (stream: true の SSE / stop 対応)
//!
//! 連続ターンでプロンプト先頭が直前の KV/GDN 状態と一致する場合は自動的に増分 Prefill のみ実行し、
//! 再計算を省く (不一致時のみ Gpu::reset() で即時リセット)。

use crate::sampling::{Rng, SampleConfig};
use crate::{Engine, GenOpts, valid_effort};
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DEFAULT_MODEL_ID: &str = "qwen4-35b-a3b";
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(30);

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

#[derive(Debug)]
enum ParseHttpErr {
    Closed,
    BadRequest(&'static str),
    PayloadTooLarge,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, ParseHttpErr> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|_| ParseHttpErr::Closed)?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|_| ParseHttpErr::Closed)?;
    if n == 0 {
        return Err(ParseHttpErr::Closed);
    }
    let mut header_bytes = n;
    let mut parts = req_line.trim_end_matches(['\r', '\n']).split_whitespace();
    let method = parts.next().ok_or(ParseHttpErr::BadRequest("空のリクエスト行"))?.to_ascii_uppercase();
    let raw_target = parts.next().ok_or(ParseHttpErr::BadRequest("パスがありません"))?;
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut expect_continue = false;

    loop {
        let mut line = String::new();
        let m = reader.read_line(&mut line).map_err(|_| ParseHttpErr::Closed)?;
        if m == 0 {
            return Err(ParseHttpErr::BadRequest("ヘッダが途中で切れました"));
        }
        header_bytes += m;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(ParseHttpErr::BadRequest("ヘッダが大きすぎます"));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                let len = val.parse::<usize>().map_err(|_| ParseHttpErr::BadRequest("不正な Content-Length"))?;
                if len > MAX_BODY_BYTES {
                    return Err(ParseHttpErr::PayloadTooLarge);
                }
                content_length = Some(len);
            } else if key.eq_ignore_ascii_case("transfer-encoding") && val.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if key.eq_ignore_ascii_case("expect") && val.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        }
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let body = if chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).map_err(|_| ParseHttpErr::BadRequest("ボディの読み込みに失敗しました"))?;
        buf
    } else {
        Vec::new()
    };

    Ok(HttpRequest { method, path, body })
}

fn read_chunked_body(reader: &mut impl BufRead) -> Result<Vec<u8>, ParseHttpErr> {
    let mut out = Vec::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|_| ParseHttpErr::BadRequest("チャンクサイズを読めません"))?;
        if n == 0 {
            return Err(ParseHttpErr::BadRequest("チャンクが途中で切れました"));
        }
        let size_str = line.trim().split(';').next().unwrap_or("");
        let size = usize::from_str_radix(size_str, 16).map_err(|_| ParseHttpErr::BadRequest("不正なチャンクサイズ"))?;
        if size == 0 {
            // トレーラ行を読み飛ばす
            loop {
                let mut tr = String::new();
                if reader.read_line(&mut tr).unwrap_or(0) == 0 || tr.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            return Ok(out);
        }
        if out.len() + size > MAX_BODY_BYTES {
            return Err(ParseHttpErr::PayloadTooLarge);
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ParseHttpErr::BadRequest("チャンク本体を読めません"))?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| ParseHttpErr::BadRequest("チャンク終端の CRLF がありません"))?;
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn send_cors_preflight(stream: &mut TcpStream) {
    let resp = concat!(
        "HTTP/1.1 204 No Content\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
        "Content-Length: 0\r\n",
        "Connection: close\r\n\r\n"
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn send_json(stream: &mut TcpStream, code: u16, status: &str, body: &Value) {
    let payload = serde_json::to_vec(body).unwrap();
    let header = format!(
        "HTTP/1.1 {code} {status}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&payload);
    let _ = stream.flush();
}

fn send_error(stream: &mut TcpStream, code: u16, status: &str, err_type: &str, message: &str) {
    send_json(
        stream,
        code,
        status,
        &json!({
            "error": {
                "message": message,
                "type": err_type,
                "param": Value::Null,
                "code": Value::Null,
            }
        }),
    );
}

fn start_sse(stream: &mut TcpStream) -> io::Result<()> {
    let _ = stream.set_nodelay(true);
    let header = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream; charset=utf-8\r\n",
        "Cache-Control: no-cache\r\n",
        "X-Accel-Buffering: no\r\n",
        "Transfer-Encoding: chunked\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
        "Connection: close\r\n\r\n"
    );
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_http_chunk(stream: &mut TcpStream, data: &[u8]) -> io::Result<()> {
    write!(stream, "{:x}\r\n", data.len())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn send_sse_json(stream: &mut TcpStream, payload: &Value) -> io::Result<()> {
    let mut frame = Vec::with_capacity(256);
    frame.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut frame, payload).map_err(io::Error::other)?;
    frame.extend_from_slice(b"\n\n");
    write_http_chunk(stream, &frame)
}

fn finish_sse(stream: &mut TcpStream) -> io::Result<()> {
    write_http_chunk(stream, b"data: [DONE]\n\n")?;
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

fn extract_effort(body: &Value, default_effort: &str) -> Result<String, String> {
    let kw = body.get("chat_template_kwargs");
    let raw_effort = body.get("reasoning_effort").or_else(|| kw.and_then(|k| k.get("reasoning_effort"))).filter(|v| !v.is_null());
    let explicit_effort = match raw_effort {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| "reasoning_effort は文字列で指定してください".to_string())?;
            if !valid_effort(s) {
                return Err(format!("不正な reasoning_effort: {s} (xhigh|high|low|off を指定してください)"));
            }
            Some(s)
        }
    };

    let raw_think = body.get("enable_thinking").or_else(|| kw.and_then(|k| k.get("enable_thinking"))).filter(|v| !v.is_null());
    let enable_thinking = match raw_think {
        None => None,
        Some(v) => Some(v.as_bool().ok_or_else(|| "enable_thinking は真偽値で指定してください".to_string())?),
    };

    match (enable_thinking, explicit_effort) {
        (Some(false), Some(e)) if e != "off" => Err(format!("enable_thinking=false と reasoning_effort={e} は同時に指定できません")),
        (Some(true), Some("off")) => Err("enable_thinking=true と reasoning_effort=off は同時に指定できません".into()),
        (Some(false), _) => Ok("off".into()),
        (Some(true), None) => Ok(if default_effort == "off" { "low" } else { default_effort }.into()),
        (_, Some(e)) => Ok(e.into()),
        (None, None) => Ok(default_effort.into()),
    }
}

fn extract_max_tokens(body: &Value, default_max: usize, max_ctx: usize) -> Result<usize, String> {
    let raw = body.get("max_completion_tokens").or_else(|| body.get("max_tokens"));
    match raw {
        None | Some(Value::Null) => Ok(default_max.min(max_ctx)),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| "max_tokens は 0 以上の整数で指定してください".to_string())?;
            Ok((n as usize).min(max_ctx))
        }
    }
}

fn extract_sampling(body: &Value, default_sample: SampleConfig) -> Result<SampleConfig, String> {
    let mut cfg = default_sample;
    if let Some(v) = body.get("temperature").filter(|v| !v.is_null()) {
        let f = v.as_f64().ok_or_else(|| "temperature は 0 以上の数値で指定してください".to_string())? as f32;
        if !f.is_finite() || f < 0.0 {
            return Err("temperature は 0 以上の有限値で指定してください".into());
        }
        cfg.temperature = f;
    }
    if let Some(v) = body.get("top_k").filter(|v| !v.is_null()) {
        let k = v.as_u64().ok_or_else(|| "top_k は 0 以上の整数で指定してください".to_string())?;
        cfg.top_k = k as usize;
    }
    if let Some(v) = body.get("top_p").filter(|v| !v.is_null()) {
        let p = v.as_f64().ok_or_else(|| "top_p は (0, 1] の数値で指定してください".to_string())? as f32;
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err("top_p は (0, 1] の範囲で指定してください".into());
        }
        cfg.top_p = p;
    }
    if let Some(v) = body.get("min_p").filter(|v| !v.is_null()) {
        let p = v.as_f64().ok_or_else(|| "min_p は [0, 1] の数値で指定してください".to_string())? as f32;
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err("min_p は [0, 1] の範囲で指定してください".into());
        }
        cfg.min_p = p;
    }
    if let Some(v) = body.get("seed").filter(|v| !v.is_null()) {
        let s = v.as_u64().ok_or_else(|| "seed は 0 以上の整数で指定してください".to_string())?;
        cfg.seed = Some(s);
    }
    Ok(cfg)
}

fn extract_stop_seqs(body: &Value) -> Result<Vec<String>, String> {
    match body.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(if s.is_empty() { Vec::new() } else { vec![s.clone()] }),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| "stop の各要素は文字列で指定してください".to_string())?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        _ => Err("stop は文字列または文字列配列で指定してください".into()),
    }
}

fn extract_text_content(val: Option<&Value>) -> Result<String, String> {
    match val {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if p.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        out.push_str(t);
                    }
                } else {
                    return Err("content 配列は type=\"text\" のみ対応しています".into());
                }
            }
            Ok(out)
        }
        _ => Err("content は文字列またはパート配列で指定してください".into()),
    }
}

/// OpenAI messages 配列を Qwen4 のチャットテンプレート (chat_template.jinja 準拠) に変換する。
fn render_chat_messages(messages: &[Value], effort: &str) -> Result<String, String> {
    if messages.is_empty() {
        return Err("messages は 1 件以上必要です".into());
    }
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).ok_or_else(|| "各 message に role が必要です".to_string())?;
        let content = extract_text_content(msg.get("content"))?;
        match role {
            "system" | "developer" => {
                s.push_str(&format!("<|im_start|>system\n{content}<|im_end|>\n"));
            }
            "user" => {
                s.push_str(&format!("<|im_start|>user\n{content}<|im_end|>\n"));
            }
            "assistant" => {
                let mut reasoning = extract_text_content(msg.get("reasoning_content").or_else(|| msg.get("reasoning")))?;
                let mut body = content;
                if reasoning.is_empty()
                    && let Some(rest) = body.strip_prefix("<think>")
                    && let Some(end) = rest.find("</think>")
                {
                    reasoning = rest[..end].to_string();
                    body = rest[end + "</think>".len()..].to_string();
                }
                s.push_str(&format!("<|im_start|>assistant\n<think>{reasoning}</think>{body}<|im_end|>\n"));
            }
            "tool" => {
                s.push_str(&format!("<|im_start|>tool\n{content}\n<|im_end|>\n"));
            }
            other => return Err(format!("未対応の role: {other}")),
        }
    }
    let think_end = if effort == "off" { "</think>" } else { "" };
    s.push_str(&format!("<|im_start|>assistant\n<think>{think_end}"));
    Ok(s)
}

#[derive(Clone, Copy)]
enum EndpointKind {
    Chat,
    Completion,
}

struct InferenceRequest {
    kind: EndpointKind,
    model_id: String,
    prompt_text: String,
    effort: String,
    max_tokens: usize,
    sample: SampleConfig,
    stream: bool,
    include_usage: bool,
    stop_seqs: Vec<String>,
}

struct Job {
    req: InferenceRequest,
    stream: TcpStream,
}

fn parse_chat_request(body: &[u8], default_effort: &str, default_max: usize, max_ctx: usize, default_sample: SampleConfig) -> Result<InferenceRequest, String> {
    let v: Value = serde_json::from_slice(body).map_err(|e| format!("JSON パースエラー: {e}"))?;
    let model_id = v.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(DEFAULT_MODEL_ID).to_string();
    let messages = v.get("messages").and_then(Value::as_array).ok_or_else(|| "messages 配列が必要です".to_string())?;
    let effort = extract_effort(&v, default_effort)?;
    let max_tokens = extract_max_tokens(&v, default_max, max_ctx)?;
    let sample = extract_sampling(&v, default_sample)?;
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let stop_seqs = extract_stop_seqs(&v)?;
    let prompt_text = render_chat_messages(messages, &effort)?;
    Ok(InferenceRequest { kind: EndpointKind::Chat, model_id, prompt_text, effort, max_tokens, sample, stream, include_usage, stop_seqs })
}

fn parse_completion_request(body: &[u8], default_max: usize, max_ctx: usize, default_sample: SampleConfig) -> Result<InferenceRequest, String> {
    let v: Value = serde_json::from_slice(body).map_err(|e| format!("JSON パースエラー: {e}"))?;
    let model_id = v.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(DEFAULT_MODEL_ID).to_string();
    let prompt_text = match v.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) if arr.len() == 1 && arr[0].is_string() => arr[0].as_str().unwrap().to_string(),
        _ => return Err("prompt は文字列で指定してください".into()),
    };
    if prompt_text.is_empty() {
        return Err("prompt は空にできません".into());
    }
    let max_tokens = extract_max_tokens(&v, default_max, max_ctx)?;
    let sample = extract_sampling(&v, default_sample)?;
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let stop_seqs = extract_stop_seqs(&v)?;
    Ok(InferenceRequest { kind: EndpointKind::Completion, model_id, prompt_text, effort: "off".into(), max_tokens, sample, stream, include_usage, stop_seqs })
}

/// 文字列 s の末尾にある needle の最長接頭辞長 (bytes) を返す (分割された `</think>` の検出用)。
fn partial_suffix_match(s: &str, needle: &str) -> usize {
    let sb = s.as_bytes();
    let nb = needle.as_bytes();
    let max_k = sb.len().min(nb.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if sb[sb.len() - k..] == nb[..k] {
            return k;
        }
    }
    0
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// 生成トークン列を UTF-8 境界・`</think>` 分離・カスタム stop 文字列を守りながら処理する。
struct TokenEmitter<'a, F> {
    tok: &'a tokenizers::Tokenizer,
    ids: Vec<u32>,
    decoded_len: usize,
    in_think: bool,
    think_buf: String,
    think_sent: usize,
    content_buf: String,
    content_sent: usize,
    stop_seqs: &'a [String],
    max_stop_len: usize,
    stopped_by_seq: bool,
    aborted: bool,
    on_delta: F,
}

impl<'a, F: FnMut(bool, &str) -> bool> TokenEmitter<'a, F> {
    fn new(tok: &'a tokenizers::Tokenizer, in_think: bool, stop_seqs: &'a [String], on_delta: F) -> Self {
        let max_stop_len = stop_seqs.iter().map(String::len).max().unwrap_or(0);
        Self {
            tok,
            ids: Vec::new(),
            decoded_len: 0,
            in_think,
            think_buf: String::new(),
            think_sent: 0,
            content_buf: String::new(),
            content_sent: 0,
            stop_seqs,
            max_stop_len,
            stopped_by_seq: false,
            aborted: false,
            on_delta,
        }
    }

    fn push(&mut self, id: u32) -> bool {
        self.ids.push(id);
        let text = self.tok.decode(&self.ids, false).unwrap();
        if text.ends_with('\u{FFFD}') {
            return true;
        }
        let delta = &text[self.decoded_len..];
        self.decoded_len = text.len();
        self.push_text(delta)
    }

    fn push_text(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        if self.in_think {
            self.think_buf.push_str(delta);
            const CLOSE: &str = "</think>";
            let search_from = floor_char_boundary(&self.think_buf, self.think_sent.saturating_sub(CLOSE.len()));
            if let Some(rel) = self.think_buf[search_from..].find(CLOSE) {
                let close_pos = search_from + rel;
                if close_pos > self.think_sent {
                    let tail = self.think_buf[self.think_sent..close_pos].to_string();
                    self.think_sent = close_pos;
                    if !(self.on_delta)(true, &tail) {
                        self.aborted = true;
                        return false;
                    }
                }
                self.in_think = false;
                let after = self.think_buf[close_pos + CLOSE.len()..].to_string();
                self.think_buf.truncate(close_pos);
                return self.push_content(&after);
            }
            let hold = partial_suffix_match(&self.think_buf, CLOSE);
            let safe_end = floor_char_boundary(&self.think_buf, self.think_buf.len().saturating_sub(hold));
            if safe_end > self.think_sent {
                let piece = self.think_buf[self.think_sent..safe_end].to_string();
                self.think_sent = safe_end;
                if !(self.on_delta)(true, &piece) {
                    self.aborted = true;
                    return false;
                }
            }
            true
        } else {
            self.push_content(delta)
        }
    }

    fn push_content(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        self.content_buf.push_str(delta);
        if self.stop_seqs.is_empty() {
            let piece = self.content_buf[self.content_sent..].to_string();
            self.content_sent = self.content_buf.len();
            if !(self.on_delta)(false, &piece) {
                self.aborted = true;
                return false;
            }
            return true;
        }
        let search_from = floor_char_boundary(&self.content_buf, self.content_sent.saturating_sub(self.max_stop_len));
        let mut earliest: Option<usize> = None;
        for seq in self.stop_seqs {
            if let Some(rel) = self.content_buf[search_from..].find(seq.as_str()) {
                let pos = search_from + rel;
                earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
            }
        }
        if let Some(hit) = earliest {
            if hit > self.content_sent {
                let piece = self.content_buf[self.content_sent..hit].to_string();
                self.content_sent = hit;
                if !(self.on_delta)(false, &piece) {
                    self.aborted = true;
                }
            }
            self.content_buf.truncate(hit);
            self.stopped_by_seq = true;
            return false;
        }
        let safe_end = floor_char_boundary(&self.content_buf, self.content_buf.len().saturating_sub(self.max_stop_len - 1));
        if safe_end > self.content_sent {
            let piece = self.content_buf[self.content_sent..safe_end].to_string();
            self.content_sent = safe_end;
            if !(self.on_delta)(false, &piece) {
                self.aborted = true;
                return false;
            }
        }
        true
    }

    fn finish(mut self) -> (String, String, bool, bool) {
        if !self.aborted && !self.stopped_by_seq && !self.ids.is_empty() {
            let text = self.tok.decode(&self.ids, false).unwrap();
            if self.decoded_len < text.len() {
                let tail = text[self.decoded_len..].to_string();
                self.decoded_len = text.len();
                let _ = self.push_text(&tail);
            }
        }
        if !self.aborted && !self.stopped_by_seq {
            if self.in_think && self.think_sent < self.think_buf.len() {
                let rest = self.think_buf[self.think_sent..].to_string();
                self.think_sent = self.think_buf.len();
                if !(self.on_delta)(true, &rest) {
                    self.aborted = true;
                }
            } else if !self.in_think && self.content_sent < self.content_buf.len() {
                let rest = self.content_buf[self.content_sent..].to_string();
                self.content_sent = self.content_buf.len();
                if !(self.on_delta)(false, &rest) {
                    self.aborted = true;
                }
            }
        }
        (self.think_buf, self.content_buf, self.stopped_by_seq, self.aborted)
    }
}

struct ServerState<'a> {
    eng: Engine,
    tok: &'a tokenizers::Tokenizer,
    stops: &'a [u32; 2],
    cached_ids: Vec<u32>,
    req_seq: AtomicU64,
}

impl<'a> ServerState<'a> {
    fn handle_job(&mut self, job: Job) {
        let Job { req, mut stream } = job;
        let prompt_ids = self.tok.encode(req.prompt_text.as_str(), false).unwrap().get_ids().to_vec();
        if prompt_ids.is_empty() {
            send_error(&mut stream, 400, "Bad Request", "invalid_request_error", "プロンプトが空です");
            return;
        }
        let max_ctx = self.eng.max_ctx();
        if prompt_ids.len() > max_ctx {
            send_error(
                &mut stream,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!("プロンプト長 ({}) が最大コンテキスト長 ({max_ctx}) を超えています", prompt_ids.len()),
            );
            return;
        }

        // 先頭が直前の KV/GDN 状態と一致すれば増分 Prefill のみ実行し、そうでなければ即時リセット
        let (cache_hit, feed_ids): (usize, &[u32]) =
            if !self.cached_ids.is_empty() && prompt_ids.len() > self.cached_ids.len() && prompt_ids.starts_with(&self.cached_ids) {
                (self.cached_ids.len(), &prompt_ids[self.cached_ids.len()..])
            } else {
                if !self.cached_ids.is_empty() || self.eng.pos() > 0 {
                    self.eng.reset();
                    self.cached_ids.clear();
                }
                (0, &prompt_ids)
            };

        let seq = self.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let created = unix_timestamp();
        let req_id = match req.kind {
            EndpointKind::Chat => format!("chatcmpl-{seq}"),
            EndpointKind::Completion => format!("cmpl-{seq}"),
        };
        let in_think = matches!(req.kind, EndpointKind::Chat) && req.effort != "off";

        if req.stream {
            if start_sse(&mut stream).is_err() {
                return;
            }
            if matches!(req.kind, EndpointKind::Chat) {
                let first_chunk = json!({
                    "id": &req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": &req.model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null}]
                });
                if send_sse_json(&mut stream, &first_chunk).is_err() {
                    return;
                }
            }
        }

        let model_id = req.model_id.clone();
        let kind = req.kind;
        let streaming = req.stream;
        let req_id_cb = req_id.clone();
        let mut emitter = TokenEmitter::new(self.tok, in_think, &req.stop_seqs, |is_reasoning, piece| {
            if !streaming || piece.is_empty() {
                return true;
            }
            let chunk = match kind {
                EndpointKind::Chat => {
                    let delta = if is_reasoning { json!({"reasoning_content": piece}) } else { json!({"content": piece}) };
                    json!({
                        "id": &req_id_cb,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": &model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
                    })
                }
                EndpointKind::Completion => json!({
                    "id": &req_id_cb,
                    "object": "text_completion",
                    "created": created,
                    "model": &model_id,
                    "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}]
                }),
            };
            send_sse_json(&mut stream, &chunk).is_ok()
        });

        let mut rng = Rng::new(req.sample.seed);
        let res = self.eng.generate(feed_ids, GenOpts { stops: self.stops, max_new: req.max_tokens, sample: req.sample }, &mut rng, |tk| emitter.push(tk));
        self.cached_ids.extend_from_slice(&res.committed);
        debug_assert_eq!(self.cached_ids.len(), self.eng.pos());

        let (reasoning, content, stopped_by_seq, aborted) = emitter.finish();
        let finish_reason = if stopped_by_seq || res.hit_stop_tok {
            "stop"
        } else if res.gen_toks >= req.max_tokens || res.hit_ctx_limit {
            "length"
        } else {
            "stop"
        };

        let prompt_tokens = prompt_ids.len();
        let completion_tokens = res.gen_toks;
        let usage = json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        });

        if req.stream {
            if !aborted {
                let end_chunk = match req.kind {
                    EndpointKind::Chat => json!({
                        "id": &req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": &req.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
                    }),
                    EndpointKind::Completion => json!({
                        "id": &req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": &req.model_id,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}]
                    }),
                };
                if send_sse_json(&mut stream, &end_chunk).is_ok() {
                    if req.include_usage {
                        let obj = match req.kind {
                            EndpointKind::Chat => "chat.completion.chunk",
                            EndpointKind::Completion => "text_completion",
                        };
                        let _ = send_sse_json(
                            &mut stream,
                            &json!({
                                "id": &req_id,
                                "object": obj,
                                "created": created,
                                "model": &req.model_id,
                                "choices": [],
                                "usage": usage
                            }),
                        );
                    }
                    let _ = finish_sse(&mut stream);
                }
            }
        } else {
            let resp = match req.kind {
                EndpointKind::Chat => {
                    let mut msg = json!({"role": "assistant", "content": content});
                    if !reasoning.is_empty() {
                        msg["reasoning_content"] = Value::String(reasoning);
                    }
                    json!({
                        "id": &req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": &req.model_id,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": usage
                    })
                }
                EndpointKind::Completion => json!({
                    "id": &req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": &req.model_id,
                    "choices": [{"index": 0, "text": content, "finish_reason": finish_reason}],
                    "usage": usage
                }),
            };
            send_json(&mut stream, 200, "OK", &resp);
        }

        let pf_tps = res.prefill_toks as f64 / res.prefill_dur.as_secs_f64().max(1e-9);
        let gen_tps = res.gen_toks as f64 / res.gen_dur.as_secs_f64().max(1e-9);
        let dfly = if res.turn_rounds > 0 { format!(", τ={:.2}", res.gen_toks as f64 / res.turn_rounds as f64) } else { String::new() };
        let path = match req.kind {
            EndpointKind::Chat => "/v1/chat/completions",
            EndpointKind::Completion => "/v1/completions",
        };
        let cache_str = if cache_hit > 0 { format!("hit({cache_hit})") } else { "miss".into() };
        eprintln!(
            "POST {path} stream={} sample={} cache={cache_str} prefill={} tok ({pf_tps:.0} tok/s) gen={} tok ({gen_tps:.1} tok/s{dfly}) finish={finish_reason} ctx={}/{max_ctx}",
            req.stream,
            req.sample.summary(),
            res.prefill_toks,
            res.gen_toks,
            self.eng.pos(),
        );
    }
}

pub(crate) fn run_server(
    eng: Engine,
    tok: &tokenizers::Tokenizer,
    stops: &[u32; 2],
    bind: &str,
    default_effort: String,
    default_max_new: usize,
    default_sample: SampleConfig,
) {
    let listener = TcpListener::bind(bind).unwrap_or_else(|e| panic!("{bind} で待受できません: {e}"));
    let actual_addr = listener.local_addr().map(|a| a.to_string()).unwrap_or_else(|_| bind.to_string());
    let engine_label = eng.label();
    let kv_label = eng.kv_label();
    let max_ctx = eng.max_ctx();

    eprintln!(
        "サーバー起動: http://{actual_addr} ({engine_label}, kv={kv_label}, sample={}, effort={default_effort}, max_new={default_max_new}, max_ctx={max_ctx})",
        default_sample.summary()
    );
    eprintln!("  GET  /health");
    eprintln!("  GET  /v1/models");
    eprintln!("  POST /v1/chat/completions");
    eprintln!("  POST /v1/completions");

    let (tx, rx) = mpsc::channel::<Job>();
    let started_at = unix_timestamp();

    // 接続受付・HTTP 解析・軽量 GET は別スレッドで即応し、推論ジョブのみ CUDA スレッド (main) へ直列投入する
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut stream) = conn else { continue };
            let tx = tx.clone();
            let effort = default_effort.clone();
            std::thread::spawn(move || {
                let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
                let req = match read_http_request(&mut stream) {
                    Ok(r) => r,
                    Err(ParseHttpErr::Closed) => return,
                    Err(ParseHttpErr::BadRequest(msg)) => {
                        send_error(&mut stream, 400, "Bad Request", "invalid_request_error", msg);
                        return;
                    }
                    Err(ParseHttpErr::PayloadTooLarge) => {
                        send_error(&mut stream, 413, "Payload Too Large", "invalid_request_error", "リクエストボディが大きすぎます");
                        return;
                    }
                };
                if req.method == "OPTIONS" {
                    send_cors_preflight(&mut stream);
                    return;
                }
                match (req.method.as_str(), req.path.as_str()) {
                    ("GET", "/health" | "/") => {
                        let round6 = |x: f32| ((x as f64) * 1e6).round() / 1e6;
                        send_json(
                            &mut stream,
                            200,
                            "OK",
                            &json!({
                                "status": "ok",
                                "engine": engine_label,
                                "kv_cache": kv_label,
                                "model": DEFAULT_MODEL_ID,
                                "max_ctx": max_ctx,
                                "sampling": {
                                    "temperature": round6(default_sample.temperature),
                                    "top_k": default_sample.top_k,
                                    "top_p": round6(default_sample.top_p),
                                    "min_p": round6(default_sample.min_p)
                                }
                            }),
                        );
                    }
                    ("GET", "/v1/models") => {
                        send_json(
                            &mut stream,
                            200,
                            "OK",
                            &json!({
                                "object": "list",
                                "data": [{
                                    "id": DEFAULT_MODEL_ID,
                                    "object": "model",
                                    "created": started_at,
                                    "owned_by": "qwenling"
                                }]
                            }),
                        );
                    }
                    ("POST", "/v1/chat/completions") => match parse_chat_request(&req.body, &effort, default_max_new, max_ctx, default_sample) {
                        Ok(parsed) => {
                            let _ = stream.set_read_timeout(None);
                            let _ = tx.send(Job { req: parsed, stream });
                        }
                        Err(msg) => send_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg),
                    },
                    ("POST", "/v1/completions") => match parse_completion_request(&req.body, default_max_new, max_ctx, default_sample) {
                        Ok(parsed) => {
                            let _ = stream.set_read_timeout(None);
                            let _ = tx.send(Job { req: parsed, stream });
                        }
                        Err(msg) => send_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg),
                    },
                    (_, "/health" | "/" | "/v1/models" | "/v1/chat/completions" | "/v1/completions") => {
                        send_error(&mut stream, 405, "Method Not Allowed", "invalid_request_error", "許可されていない HTTP メソッドです");
                    }
                    _ => {
                        send_error(&mut stream, 404, "Not Found", "invalid_request_error", "エンドポイントが見つかりません");
                    }
                }
            });
        }
    });

    let mut state = ServerState { eng, tok, stops, cached_ids: Vec::new(), req_seq: AtomicU64::new(0) };
    for job in rx {
        state.handle_job(job);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn render_chat_messages_matches_qwen4_template() {
        let msgs = vec![
            json!({"role": "developer", "content": "簡潔に答えて"}),
            json!({"role": "user", "content": "1+1?"}),
            json!({"role": "assistant", "reasoning_content": "1+1=2", "content": "2です"}),
            json!({"role": "user", "content": [{"type": "text", "text": "次は？"}]}),
        ];
        let rendered = render_chat_messages(&msgs, "low").unwrap();
        let expected = concat!(
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n",
            "<|im_start|>system\n簡潔に答えて<|im_end|>\n",
            "<|im_start|>user\n1+1?<|im_end|>\n",
            "<|im_start|>assistant\n<think>1+1=2</think>2です<|im_end|>\n",
            "<|im_start|>user\n次は？<|im_end|>\n",
            "<|im_start|>assistant\n<think>",
        );
        assert_eq!(rendered, expected);

        let msgs_off = vec![json!({"role": "user", "content": "hi"})];
        let rendered_off = render_chat_messages(&msgs_off, "off").unwrap();
        assert!(rendered_off.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn extract_effort_handles_enable_thinking_and_conflicts() {
        assert_eq!(extract_effort(&json!({}), "low").unwrap(), "low");
        assert_eq!(extract_effort(&json!({"reasoning_effort": "high"}), "low").unwrap(), "high");
        assert_eq!(extract_effort(&json!({"enable_thinking": false}), "low").unwrap(), "off");
        assert_eq!(extract_effort(&json!({"chat_template_kwargs": {"enable_thinking": false}}), "low").unwrap(), "off");
        assert_eq!(extract_effort(&json!({"enable_thinking": true}), "off").unwrap(), "low");
        assert!(extract_effort(&json!({"enable_thinking": false, "reasoning_effort": "low"}), "low").is_err());
        assert!(extract_effort(&json!({"enable_thinking": true, "reasoning_effort": "off"}), "low").is_err());
    }

    #[test]
    fn extract_sampling_defaults_overrides_and_validation() {
        let def = SampleConfig::default();
        assert_eq!(extract_sampling(&json!({}), def).unwrap(), def);
        assert_eq!(def.temperature, 1.0);
        assert_eq!(def.top_k, 20);
        assert!((def.top_p - 0.95).abs() < 1e-6);

        let custom = extract_sampling(&json!({"temperature": 0.7, "top_k": 40, "top_p": 0.9, "min_p": 0.05, "seed": 42}), def).unwrap();
        assert!((custom.temperature - 0.7).abs() < 1e-6);
        assert_eq!(custom.top_k, 40);
        assert!((custom.top_p - 0.9).abs() < 1e-6);
        assert!((custom.min_p - 0.05).abs() < 1e-6);
        assert_eq!(custom.seed, Some(42));

        let greedy = extract_sampling(&json!({"temperature": 0}), def).unwrap();
        assert!(greedy.is_greedy());

        assert!(extract_sampling(&json!({"temperature": -0.1}), def).is_err());
        assert!(extract_sampling(&json!({"top_p": 0.0}), def).is_err());
        assert!(extract_sampling(&json!({"top_p": 1.5}), def).is_err());
        assert!(extract_sampling(&json!({"min_p": -0.1}), def).is_err());
        assert!(extract_sampling(&json!({"top_k": -1}), def).is_err());
        assert!(extract_sampling(&json!({"seed": "abc"}), def).is_err());
    }

    #[test]
    fn read_chunked_body_decodes_cleanly() {
        let raw = b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
        let mut cursor = io::Cursor::new(&raw[..]);
        let decoded = read_chunked_body(&mut cursor).unwrap();
        assert_eq!(decoded, b"Wikipedia");
    }

    #[test]
    fn token_emitter_splits_think_and_stops_without_leak() {
        let path = Path::new("models/compact/tokenizer.json");
        if !path.exists() {
            return;
        }
        let tok = tokenizers::Tokenizer::from_file(path).unwrap();
        let stops = vec!["END".to_string()];
        let mut streamed_r = String::new();
        let mut streamed_c = String::new();
        let mut emitter = TokenEmitter::new(&tok, true, &stops, |is_r, piece| {
            if is_r {
                streamed_r.push_str(piece);
            } else {
                streamed_c.push_str(piece);
            }
            true
        });
        let ids = tok.encode("思考中</think>答えは42ですEND残り", false).unwrap();
        for &id in ids.get_ids() {
            if !emitter.push(id) {
                break;
            }
        }
        let (r, c, stopped, aborted) = emitter.finish();
        assert!(stopped);
        assert!(!aborted);
        assert_eq!(r, "思考中");
        assert_eq!(c, "答えは42です");
        assert_eq!(streamed_r, "思考中");
        assert_eq!(streamed_c, "答えは42です");
    }

    #[test]
    fn token_emitter_handles_split_think_tag_across_chunks() {
        let path = Path::new("models/compact/tokenizer.json");
        if !path.exists() {
            return;
        }
        let tok = tokenizers::Tokenizer::from_file(path).unwrap();
        let mut streamed_r = String::new();
        let mut streamed_c = String::new();
        let mut emitter = TokenEmitter::new(&tok, true, &[], |is_r, piece| {
            if is_r {
                streamed_r.push_str(piece);
            } else {
                streamed_c.push_str(piece);
            }
            true
        });
        assert!(emitter.push_text("日本語の思考</thi"));
        assert!(emitter.push_text("nk>最終回答です"));
        let (r, c, stopped, aborted) = emitter.finish();
        assert!(!stopped && !aborted);
        assert_eq!(r, "日本語の思考");
        assert_eq!(c, "最終回答です");
        assert_eq!(streamed_r, "日本語の思考");
        assert_eq!(streamed_c, "最終回答です");
    }

    #[test]
    fn http_roundtrip_expect_continue_and_sse_framing() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = std::thread::spawn(move || {
            // 1) Expect: 100-continue + JSON POST
            let (mut s1, _) = listener.accept().unwrap();
            let req = read_http_request(&mut s1).unwrap();
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/v1/chat/completions");
            assert_eq!(req.body, b"{\"hello\":1}");
            start_sse(&mut s1).unwrap();
            send_sse_json(&mut s1, &json!({"delta": {"content": "テスト"}})).unwrap();
            finish_sse(&mut s1).unwrap();
        });

        let mut cli = TcpStream::connect(addr).unwrap();
        cli.write_all(b"POST /v1/chat/completions?foo=bar HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 11\r\n\r\n{\"hello\":1}")
            .unwrap();
        cli.flush().unwrap();
        let mut resp = String::new();
        cli.read_to_string(&mut resp).unwrap();
        srv.join().unwrap();

        assert!(resp.starts_with("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\n"));
        assert!(resp.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
        assert!(resp.contains("Transfer-Encoding: chunked\r\n"));
        assert!(resp.contains("data: {\"delta\":{\"content\":\"テスト\"}}\n\n"));
        assert!(resp.contains("data: [DONE]\n\n"));
        assert!(resp.ends_with("0\r\n\r\n"));
    }
}
