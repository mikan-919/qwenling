//! OpenAI 互換 HTTP API サーバーモード (外部クレート追加なし・std::net + serde_json のみ)。
//!
//! 対応エンドポイント:
//!   GET  /                     ブラウザ用 Web チャット UI (単一ファイル内蔵)
//!   GET  /health               稼働確認・エンジン情報
//!   GET  /v1/models            モデル一覧
//!   POST /v1/chat/completions  OpenAI 互換チャット補完 (SSE / reasoning_content / tools / n / stop / penalties / logit_bias / response_format / logprobs 対応)
//!   POST /v1/completions       テキスト補完 (SSE / n / stop / penalties / logit_bias / response_format / logprobs 対応)
//!
//! 連続ターンでプロンプト先頭が直前の KV/GDN 状態と一致する場合は自動的に増分 Prefill のみ実行し、
//! 再計算を省く (不一致時のみ Gpu::reset() で即時リセット)。

use crate::gpu::StateCheckpoint;
use crate::sampling::{RawTokenLogprob, Rng, SampleConfig, SamplingExtras};
use crate::{Engine, GenOpts, IncrementalDecoder, valid_effort};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DEFAULT_MODEL_ID: &str = "qwen4-35b-a3b";
const CHAT_HTML: &str = include_str!("chat.html");
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_CONCURRENT_CONNS: usize = 128;
/// ホスト RAM 上に保持する最大プレフィックス・チェックポイント数 (最大 3 x 63.1 MiB = 189 MiB、VRAM 0 B)
const MAX_CHECKPOINTS: usize = 3;
/// プロンプト末尾チェックポイントを作成する最小トークン数
const MIN_PROMPT_CKPT_TOKS: usize = 64;
/// 共有システムプロンプト境界で先行チェックポイントを作成する最小トークン数
const MIN_SYS_CKPT_TOKS: usize = 512;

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

fn read_line_limited(
    reader: &mut impl BufRead,
    out: &mut String,
    max_bytes: usize,
    io_err: ParseHttpErr,
    too_long_msg: &'static str,
) -> Result<usize, ParseHttpErr> {
    out.clear();
    let mut raw = Vec::new();
    loop {
        let avail = reader.fill_buf().map_err(|_| match io_err {
            ParseHttpErr::Closed => ParseHttpErr::Closed,
            ParseHttpErr::BadRequest(m) => ParseHttpErr::BadRequest(m),
            ParseHttpErr::PayloadTooLarge => ParseHttpErr::PayloadTooLarge,
        })?;
        if avail.is_empty() {
            break;
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if take > max_bytes.saturating_sub(raw.len()) {
                return Err(ParseHttpErr::BadRequest(too_long_msg));
            }
            raw.extend_from_slice(&avail[..take]);
            reader.consume(take);
            break;
        }
        let len = avail.len();
        if len > max_bytes.saturating_sub(raw.len()) {
            return Err(ParseHttpErr::BadRequest(too_long_msg));
        }
        raw.extend_from_slice(avail);
        reader.consume(len);
    }
    let n = raw.len();
    *out = String::from_utf8(raw).map_err(|_| ParseHttpErr::BadRequest("UTF-8 として不正な行です"))?;
    Ok(n)
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, ParseHttpErr> {
    let mut reader = BufReader::new(&mut *stream);
    let mut line = String::with_capacity(256);
    let n = read_line_limited(&mut reader, &mut line, MAX_HEADER_BYTES, ParseHttpErr::Closed, "ヘッダが大きすぎます")?;
    if n == 0 {
        return Err(ParseHttpErr::Closed);
    }
    let mut header_bytes = n;
    let mut parts = line.trim_end_matches(['\r', '\n']).split_whitespace();
    let method = parts.next().ok_or(ParseHttpErr::BadRequest("空のリクエスト行"))?.to_ascii_uppercase();
    let raw_target = parts.next().ok_or(ParseHttpErr::BadRequest("パスがありません"))?;
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

    let mut content_length: Option<usize> = None;
    let mut saw_transfer_encoding = false;
    let mut chunked = false;
    let mut expect_continue = false;

    loop {
        let rem = MAX_HEADER_BYTES.saturating_sub(header_bytes);
        let m = read_line_limited(&mut reader, &mut line, rem, ParseHttpErr::Closed, "ヘッダが大きすぎます")?;
        if m == 0 {
            return Err(ParseHttpErr::BadRequest("ヘッダが途中で切れました"));
        }
        header_bytes += m;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ParseHttpErr::BadRequest("不正な Content-Length"));
                }
                let len = val.parse::<usize>().map_err(|_| ParseHttpErr::PayloadTooLarge)?;
                if len > MAX_BODY_BYTES {
                    return Err(ParseHttpErr::PayloadTooLarge);
                }
                if let Some(prev) = content_length
                    && prev != len
                {
                    return Err(ParseHttpErr::BadRequest("重複した Content-Length が一致しません"));
                }
                content_length = Some(len);
            } else if key.eq_ignore_ascii_case("transfer-encoding") {
                if saw_transfer_encoding {
                    return Err(ParseHttpErr::BadRequest("複数の Transfer-Encoding ヘッダは許可されていません"));
                }
                saw_transfer_encoding = true;
                if val.eq_ignore_ascii_case("chunked") {
                    chunked = true;
                } else {
                    return Err(ParseHttpErr::BadRequest("未対応の Transfer-Encoding です"));
                }
            } else if key.eq_ignore_ascii_case("expect") && val.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        }
    }

    if saw_transfer_encoding && content_length.is_some() {
        return Err(ParseHttpErr::BadRequest("Transfer-Encoding と Content-Length の同時指定は許可されていません"));
    }

    if expect_continue {
        let _ = reader.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = reader.get_mut().flush();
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
    let mut line = String::new();
    loop {
        let n =
            read_line_limited(reader, &mut line, MAX_HEADER_BYTES, ParseHttpErr::BadRequest("チャンクサイズを読めません"), "チャンクサイズ行が大きすぎます")?;
        if n == 0 {
            return Err(ParseHttpErr::BadRequest("チャンクが途中で切れました"));
        }
        let size_str = line.split(';').next().unwrap_or("").trim();
        if size_str.is_empty() || !size_str.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ParseHttpErr::BadRequest("不正なチャンクサイズ"));
        }
        let size = usize::from_str_radix(size_str, 16).map_err(|_| ParseHttpErr::PayloadTooLarge)?;
        if size == 0 {
            // トレーラ行と終端空行を読み飛ばす (上限付き)
            let mut trailer_bytes = 0usize;
            loop {
                let mut tr = String::new();
                let rem = MAX_HEADER_BYTES.saturating_sub(trailer_bytes);
                let tn = read_line_limited(reader, &mut tr, rem, ParseHttpErr::BadRequest("チャンクトレーラを読めません"), "チャンクトレーラが大きすぎます")?;
                if tn == 0 {
                    return Err(ParseHttpErr::BadRequest("チャンク終端がありません"));
                }
                trailer_bytes += tn;
                if tr == "\r\n" || tr == "\n" {
                    break;
                }
            }
            return Ok(out);
        }
        if size > MAX_BODY_BYTES.saturating_sub(out.len()) {
            return Err(ParseHttpErr::PayloadTooLarge);
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ParseHttpErr::BadRequest("チャンク本体を読めません"))?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| ParseHttpErr::BadRequest("チャンク終端の CRLF がありません"))?;
        if crlf != *b"\r\n" {
            return Err(ParseHttpErr::BadRequest("チャンク終端が CRLF ではありません"));
        }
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

fn send_html(stream: &mut TcpStream, html: &str) {
    let payload = html.as_bytes();
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(payload);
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

fn write_http_chunk_into(buf: &mut Vec<u8>, stream: &mut impl Write, data: &[u8]) -> io::Result<()> {
    buf.clear();
    let _ = write!(buf, "{:x}\r\n", data.len());
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\r\n");
    stream.write_all(buf)
}

fn write_http_chunk(stream: &mut impl Write, data: &[u8]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(data.len() + 16);
    write_http_chunk_into(&mut buf, stream, data)
}

fn send_sse_json(stream: &mut impl Write, payload: &Value) -> io::Result<()> {
    let mut frame = Vec::with_capacity(256);
    frame.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut frame, payload).map_err(io::Error::other)?;
    frame.extend_from_slice(b"\n\n");
    write_http_chunk(stream, &frame)
}

/// トークンごとの `serde_json::Value` 構築と 3 回分割 `write` を排除するゼロアロケーション単一 write SSE ライタ。
struct SseDeltaWriter {
    prefix_content: String,
    prefix_reasoning: String,
    suffix: &'static [u8],
    payload_buf: Vec<u8>,
    chunk_buf: Vec<u8>,
}

impl SseDeltaWriter {
    fn new(kind: EndpointKind, req_id: &str, created: u64, model_id: &str) -> Self {
        let id_j = serde_json::to_string(req_id).unwrap();
        let model_j = serde_json::to_string(model_id).unwrap();
        let (prefix_content, prefix_reasoning, suffix): (String, String, &'static [u8]) = match kind {
            EndpointKind::Chat => (
                format!(
                    "data: {{\"id\":{id_j},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_j},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":"
                ),
                format!(
                    "data: {{\"id\":{id_j},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_j},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":"
                ),
                b"},\"finish_reason\":null}]}\n\n",
            ),
            EndpointKind::Completion => (
                format!("data: {{\"id\":{id_j},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_j},\"choices\":[{{\"index\":0,\"text\":"),
                String::new(),
                b",\"finish_reason\":null}]}\n\n",
            ),
        };
        Self { prefix_content, prefix_reasoning, suffix, payload_buf: Vec::with_capacity(384), chunk_buf: Vec::with_capacity(416) }
    }

    fn write_delta(&mut self, stream: &mut impl Write, is_reasoning: bool, piece: &str) -> io::Result<()> {
        let prefix = if is_reasoning { &self.prefix_reasoning } else { &self.prefix_content };
        self.payload_buf.clear();
        self.payload_buf.extend_from_slice(prefix.as_bytes());
        serde_json::to_writer(&mut self.payload_buf, piece).map_err(io::Error::other)?;
        self.payload_buf.extend_from_slice(self.suffix);
        write_http_chunk_into(&mut self.chunk_buf, stream, &self.payload_buf)
    }
}

fn finish_sse(stream: &mut impl Write) -> io::Result<()> {
    stream.write_all(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")?;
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

const MAX_TOP_LOGPROBS: u64 = 20;
const MAX_PENALTY: f64 = 2.0;
const MAX_LOGIT_BIAS: f64 = 100.0;
const MAX_N: u64 = 128;

fn extract_n(body: &Value) -> Result<usize, String> {
    match body.get("n") {
        None | Some(Value::Null) => Ok(1),
        Some(v) => {
            let n = v.as_u64().filter(|&n| (1..=MAX_N).contains(&n)).ok_or_else(|| format!("n は 1〜{MAX_N} の整数で指定してください"))?;
            Ok(n as usize)
        }
    }
}

fn derive_seed(base_seed: u64, choice_idx: usize) -> u64 {
    if choice_idx == 0 { base_seed } else { crate::sampling::splitmix64(base_seed.wrapping_add((choice_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolParamType {
    StringOnly,
    NullableString,
    JsonOrString,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedTool {
    pub(crate) name: String,
    canonical_json: String,
    param_types: HashMap<String, ToolParamType>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedToolCall {
    pub(crate) name: String,
    pub(crate) arguments_json: String,
}

fn classify_param_schema(prop: &Value) -> ToolParamType {
    match prop.get("type") {
        Some(Value::String(t)) if t == "string" => ToolParamType::StringOnly,
        Some(Value::Array(arr)) => {
            let mut has_str = false;
            let mut has_null = false;
            let mut has_other = false;
            for item in arr {
                match item.as_str() {
                    Some("string") => has_str = true,
                    Some("null") => has_null = true,
                    _ => has_other = true,
                }
            }
            if has_str && !has_other { if has_null { ToolParamType::NullableString } else { ToolParamType::StringOnly } } else { ToolParamType::JsonOrString }
        }
        _ => ToolParamType::JsonOrString,
    }
}

pub(crate) fn extract_tools(body: &Value) -> Result<Vec<NormalizedTool>, String> {
    let Some(raw_tools) = body.get("tools") else {
        return Ok(Vec::new());
    };
    if raw_tools.is_null() {
        return Ok(Vec::new());
    }
    let arr = raw_tools.as_array().ok_or_else(|| "tools は配列で指定してください".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object().ok_or_else(|| "tools の各要素はオブジェクトで指定してください".to_string())?;
        if let Some(t) = obj.get("type").and_then(Value::as_str)
            && t != "function"
        {
            return Err(format!("未対応の tool type: {t} (type=\"function\" のみ対応しています)"));
        }
        let fn_val = obj.get("function").unwrap_or(item);
        let fn_obj = fn_val.as_object().ok_or_else(|| "tool.function はオブジェクトで指定してください".to_string())?;
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "各 tool.function に空でない name が必要です".to_string())?
            .to_string();
        let mut param_types = HashMap::new();
        if let Some(props) = fn_obj.get("parameters").and_then(|p| p.get("properties")).and_then(Value::as_object) {
            for (k, v) in props {
                param_types.insert(k.clone(), classify_param_schema(v));
            }
        }
        let canonical = json!({
            "type": "function",
            "function": fn_val,
        });
        let canonical_json = serde_json::to_string(&canonical).map_err(|e| format!("tool シリアライズ失敗: {e}"))?;
        out.push(NormalizedTool { name, canonical_json, param_types });
    }
    Ok(out)
}

pub(crate) fn extract_tool_choice(body: &Value, tools: &[NormalizedTool]) -> Result<ToolChoice, String> {
    match body.get("tool_choice") {
        None | Some(Value::Null) => Ok(if tools.is_empty() { ToolChoice::None } else { ToolChoice::Auto }),
        Some(Value::String(s)) => match s.as_str() {
            "none" => Ok(ToolChoice::None),
            "auto" => {
                if tools.is_empty() {
                    return Err("tool_choice=\"auto\" を使うには tools を指定してください".into());
                }
                Ok(ToolChoice::Auto)
            }
            "required" => {
                if tools.is_empty() {
                    return Err("tool_choice=\"required\" を使うには tools を指定してください".into());
                }
                Ok(ToolChoice::Required)
            }
            other => Err(format!("不正な tool_choice: {other} (none|auto|required または関数指定オブジェクトを指定してください)")),
        },
        Some(Value::Object(map)) => {
            if let Some(t) = map.get("type").and_then(Value::as_str)
                && t != "function"
            {
                return Err(format!("未対応の tool_choice.type: {t}"));
            }
            let name = map
                .get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| map.get("name"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "tool_choice に関数名 function.name がありません".to_string())?;
            if !tools.iter().any(|t| t.name == name) {
                return Err(format!("tool_choice で指定された関数 {name} が tools に存在しません"));
            }
            Ok(ToolChoice::Named(name.to_string()))
        }
        _ => Err("tool_choice は文字列またはオブジェクトで指定してください".into()),
    }
}

/// Qwen4 chat_template.jinja の `render_tools` マクロ完全準拠のシステムプロンプト追記ブロックを生成する。
fn render_qwen4_tools_block(tools: &[NormalizedTool], choice: &ToolChoice) -> String {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return String::new();
    }
    let mut s = String::from(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        if let ToolChoice::Named(target) = choice
            && &t.name != target
        {
            continue;
        }
        s.push_str(&t.canonical_json);
        s.push('\n');
    }
    s.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    match choice {
        ToolChoice::Required => {
            s.push_str("\n\nYou must call at least one function from <tools></tools> using <tool_call>...</tool_call>.");
        }
        ToolChoice::Named(name) => {
            s.push_str(&format!("\n\nYou must call the function `{name}` using `<tool_call>\\n<function={name}>...`."));
        }
        ToolChoice::Auto | ToolChoice::None => {}
    }
    s
}

/// 外部依存 (`indexmap` 等) なしでキー順序・数値リテラル表記を保持する RFC 8259 準拠 JSON 表現。
#[derive(Clone, Debug, PartialEq)]
enum OrderedJson {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    fn parse(input: &str) -> Result<Self, String> {
        let mut p = OrderedJsonParser { s: input.as_bytes(), i: 0 };
        p.skip_ws();
        let v = p.parse_value(0)?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err("末尾に余分な文字があります".into());
        }
        Ok(v)
    }

    fn from_serde(v: &Value) -> Self {
        match v {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => Self::Number(n.to_string()),
            Value::String(s) => Self::String(s.clone()),
            Value::Array(arr) => Self::Array(arr.iter().map(Self::from_serde).collect()),
            Value::Object(map) => Self::Object(map.iter().map(|(k, v)| (k.clone(), Self::from_serde(v))).collect()),
        }
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(n) => out.push_str(n),
            Self::String(s) => out.push_str(&serde_json::to_string(s).unwrap()),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap());
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }

    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }
}

struct OrderedJsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> OrderedJsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn expect(&mut self, b: u8) -> Result<(), String> {
        if self.peek() == Some(b) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("期待文字 '{}' がありません", b as char))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<OrderedJson, String> {
        if depth > 128 {
            return Err("JSON のネストが深すぎます".into());
        }
        self.skip_ws();
        match self.peek().ok_or_else(|| "予期しない EOF".to_string())? {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(OrderedJson::String),
            b't' => self.consume_lit(b"true", OrderedJson::Bool(true)),
            b'f' => self.consume_lit(b"false", OrderedJson::Bool(false)),
            b'n' => self.consume_lit(b"null", OrderedJson::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(OrderedJson::Number),
            other => Err(format!("不正な JSON トークン: 0x{other:02x}")),
        }
    }

    fn consume_lit(&mut self, lit: &[u8], val: OrderedJson) -> Result<OrderedJson, String> {
        if self.s[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(val)
        } else {
            Err("不正な JSON リテラルです".into())
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let start = self.i;
        self.expect(b'"')?;
        while self.i < self.s.len() {
            match self.s[self.i] {
                b'\\' => {
                    self.i += 2;
                    if self.i > self.s.len() {
                        return Err("文字列エスケープが途中で切れました".into());
                    }
                }
                b'"' => {
                    self.i += 1;
                    let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "不正な UTF-8 文字列".to_string())?;
                    return serde_json::from_str::<String>(raw).map_err(|e| format!("不正な JSON 文字列: {e}"));
                }
                _ => self.i += 1,
            }
        }
        Err("JSON 文字列が閉じられていません".into())
    }

    fn parse_number(&mut self) -> Result<String, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.i += 1;
                }
            }
            _ => return Err("不正な JSON 数値".into()),
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            let frac_start = self.i;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == frac_start {
                return Err("小数点以下に桁がありません".into());
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            let exp_start = self.i;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == exp_start {
                return Err("指数部に桁がありません".into());
            }
        }
        std::str::from_utf8(&self.s[start..self.i]).map(str::to_string).map_err(|_| "不正な UTF-8 数値".into())
    }

    fn parse_array(&mut self, depth: usize) -> Result<OrderedJson, String> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(OrderedJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(OrderedJson::Array(items));
                }
                _ => return Err("配列に ',' または ']' が必要です".into()),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<OrderedJson, String> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(OrderedJson::Object(entries));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            self.expect(b':')?;
            let v = self.parse_value(depth)?;
            entries.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(OrderedJson::Object(entries));
                }
                _ => return Err("オブジェクトに ',' または '}' が必要です".into()),
            }
        }
    }
}

/// Qwen4 chat_template.jinja の `render_tool_calls` マクロ準拠で履歴 assistant.tool_calls を XML 形式に変換する。
fn render_assistant_tool_calls(raw_calls: Option<&Value>) -> Result<String, String> {
    let Some(val) = raw_calls else {
        return Ok(String::new());
    };
    if val.is_null() {
        return Ok(String::new());
    }
    let arr = val.as_array().ok_or_else(|| "assistant.tool_calls は配列で指定してください".to_string())?;
    let mut out = String::new();
    for (idx, tc) in arr.iter().enumerate() {
        let obj = tc.as_object().ok_or_else(|| "tool_calls の各要素はオブジェクトで指定してください".to_string())?;
        let (name, args_val) = if let Some(f) = obj.get("function").and_then(Value::as_object) {
            (f.get("name").and_then(Value::as_str).unwrap_or(""), f.get("arguments"))
        } else {
            (obj.get("name").and_then(Value::as_str).unwrap_or(""), obj.get("arguments"))
        };
        if name.is_empty() {
            return Err("assistant.tool_calls に関数名 name がありません".into());
        }
        let ordered_args = match args_val {
            None | Some(Value::Null) => None,
            Some(Value::Object(_)) => match OrderedJson::from_serde(args_val.unwrap()) {
                OrderedJson::Object(entries) => Some(entries),
                _ => None,
            },
            Some(Value::String(s)) if s.trim().is_empty() => None,
            Some(Value::String(s)) => match OrderedJson::parse(s).map_err(|e| format!("tool_calls({name}).arguments が有効な JSON ではありません: {e}"))?
            {
                OrderedJson::Object(entries) => Some(entries),
                _ => return Err(format!("tool_calls({name}).arguments は JSON オブジェクトである必要があります")),
            },
            _ => return Err(format!("tool_calls({name}).arguments は JSON オブジェクトまたは JSON 文字列で指定してください")),
        };
        if idx > 0 {
            out.push('\n');
        }
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        if let Some(entries) = ordered_args {
            for (k, v) in entries {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    OrderedJson::String(sv) => out.push_str(&sv),
                    other => out.push_str(&other.to_json_string()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(out)
}

/// Qwen4 chat_template.jinja 準拠: 連続する `role == "tool"` メッセージ群の `tool_call_id` がすべて直前 assistant.tool_calls に解決できる場合、呼び出し順に整列する。
fn reorder_tool_messages(messages: &[Value]) -> Vec<&Value> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < messages.len() {
        let role = messages[i].get("role").and_then(Value::as_str);
        if role != Some("tool") {
            if role == Some("assistant") {
                call_ids.clear();
                if let Some(arr) = messages[i].get("tool_calls").and_then(Value::as_array) {
                    for c in arr {
                        if let Some(id) = c.get("id").and_then(Value::as_str) {
                            call_ids.push(id);
                        }
                    }
                }
            }
            ordered.push(&messages[i]);
            i += 1;
            continue;
        }
        let run_start = i;
        while i < messages.len() && messages[i].get("role").and_then(Value::as_str) == Some("tool") {
            i += 1;
        }
        let run = &messages[run_start..i];
        let mut resolved: Vec<(usize, &Value)> = Vec::with_capacity(run.len());
        let mut all_ok = !call_ids.is_empty();
        if all_ok {
            for m in run {
                let text_ok = extract_text_content(m.get("content")).is_ok();
                let pos = m.get("tool_call_id").and_then(Value::as_str).and_then(|cid| call_ids.iter().position(|&k| k == cid));
                match (text_ok, pos) {
                    (true, Some(p)) => resolved.push((p, m)),
                    _ => {
                        all_ok = false;
                        break;
                    }
                }
            }
        }
        if all_ok {
            resolved.sort_by_key(|&(p, _)| p);
            for (_, m) in resolved {
                ordered.push(m);
            }
        } else {
            for m in run {
                ordered.push(m);
            }
        }
    }
    ordered
}

fn tool_name_allowed(fn_name: &str, tools: &[NormalizedTool], tool_choice: Option<&ToolChoice>) -> bool {
    if !tools.iter().any(|t| t.name == fn_name) {
        return false;
    }
    if let Some(ToolChoice::Named(expected)) = tool_choice {
        return fn_name == expected;
    }
    true
}

/// `<tool_call>...</tool_call>` 内部の文字列から Qwen4 `<function=...><parameter=...>...</parameter></function>` (または JSON フォールバック) をパースする。
pub(crate) fn parse_qwen4_tool_call(inner: &str, tools: &[NormalizedTool]) -> Option<ParsedToolCall> {
    parse_qwen4_tool_call_inner(inner, tools, None, false)
}

fn parse_qwen4_tool_call_inner(inner: &str, tools: &[NormalizedTool], tool_choice: Option<&ToolChoice>, require_close_fn: bool) -> Option<ParsedToolCall> {
    let trimmed = inner.trim();
    if let Some(after_fn) = trimmed.strip_prefix("<function=") {
        let fn_gt = after_fn.find('>')?;
        let fn_name = after_fn[..fn_gt].trim();
        if fn_name.is_empty() || !tool_name_allowed(fn_name, tools, tool_choice) {
            return None;
        }
        let rest = &after_fn[fn_gt + 1..];
        let body = match rest.rfind("</function>") {
            Some(idx) => {
                if !rest[idx + "</function>".len()..].trim().is_empty() {
                    return None;
                }
                &rest[..idx]
            }
            None if require_close_fn => return None,
            None => rest,
        };
        let spec = tools.iter().find(|t| t.name == fn_name);
        let mut args_entries: Vec<(String, OrderedJson)> = Vec::new();
        let mut p = 0usize;
        while let Some(rel_open) = body[p..].find("<parameter=") {
            if !body[p..p + rel_open].trim().is_empty() {
                return None;
            }
            let param_start = p + rel_open + "<parameter=".len();
            let rel_gt = body[param_start..].find('>')?;
            let param_name = body[param_start..param_start + rel_gt].trim();
            if param_name.is_empty() {
                return None;
            }
            let val_start = param_start + rel_gt + 1;
            let mut search = val_start;
            let val_end = loop {
                let rel_close = body[search..].find("</parameter>")?;
                let cand = search + rel_close;
                let after = body[cand + "</parameter>".len()..].trim_start();
                if after.is_empty() || after.starts_with("<parameter=") || after.starts_with("</function>") {
                    break cand;
                }
                search = cand + "</parameter>".len();
            };
            let raw_slice = &body[val_start..val_end];
            let s1 = raw_slice.strip_prefix("\r\n").or_else(|| raw_slice.strip_prefix('\n')).unwrap_or(raw_slice);
            let val_str = s1.strip_suffix("\r\n").or_else(|| s1.strip_suffix('\n')).unwrap_or(s1);
            let ptype = spec.and_then(|t| t.param_types.get(param_name)).copied().unwrap_or(ToolParamType::JsonOrString);
            let ordered_val = match ptype {
                ToolParamType::StringOnly => OrderedJson::String(val_str.to_string()),
                ToolParamType::NullableString => {
                    if val_str.trim() == "null" {
                        OrderedJson::Null
                    } else {
                        OrderedJson::String(val_str.to_string())
                    }
                }
                ToolParamType::JsonOrString => OrderedJson::parse(val_str.trim()).unwrap_or_else(|_| OrderedJson::String(val_str.to_string())),
            };
            if let Some((_, existing)) = args_entries.iter_mut().find(|(k, _)| k == param_name) {
                *existing = ordered_val;
            } else {
                args_entries.push((param_name.to_string(), ordered_val));
            }
            p = val_end + "</parameter>".len();
        }
        if !body[p..].trim().is_empty() {
            return None;
        }
        let arguments_json = OrderedJson::Object(args_entries).to_json_string();
        return Some(ParsedToolCall { name: fn_name.to_string(), arguments_json });
    }
    // JSON フォールバック: {"name": "...", "arguments": {...}}
    let v = OrderedJson::parse(trimmed).ok()?;
    let OrderedJson::Object(entries) = v else {
        return None;
    };
    let find_key = |k: &str| entries.iter().find(|(ek, _)| ek == k).map(|(_, ev)| ev);
    let fn_name = match find_key("name") {
        Some(OrderedJson::String(s)) if !s.is_empty() => s.as_str(),
        _ => return None,
    };
    if !tool_name_allowed(fn_name, tools, tool_choice) {
        return None;
    }
    let arguments_json = match find_key("arguments").or_else(|| find_key("parameters")) {
        None | Some(OrderedJson::Null) => "{}".to_string(),
        Some(obj @ OrderedJson::Object(_)) => obj.to_json_string(),
        Some(OrderedJson::String(s)) => {
            if !matches!(OrderedJson::parse(s), Ok(OrderedJson::Object(_))) {
                return None;
            }
            s.clone()
        }
        _ => return None,
    };
    Some(ParsedToolCall { name: fn_name.to_string(), arguments_json })
}

enum StreamEvent<'a> {
    Reasoning(&'a str),
    Content(&'a str),
    ToolCall(ParsedToolCall),
}

/// `tools` 有効時に `</think>` 後の出力から `<tool_call>...</tool_call>` をストリーミング分離する。
struct ToolStreamParser<'a> {
    tools_active: bool,
    tools: &'a [NormalizedTool],
    tool_choice: Option<&'a ToolChoice>,
    buf: String,
    pos: usize,
    in_tool_block: bool,
    emitted_content: bool,
    emitted_tool: bool,
    held_lps: Vec<TokenLogprob>,
}

impl<'a> ToolStreamParser<'a> {
    #[cfg(test)]
    fn new(tools_active: bool, tools: &'a [NormalizedTool]) -> Self {
        Self::new_with_choice(tools_active, tools, None)
    }

    fn new_with_choice(tools_active: bool, tools: &'a [NormalizedTool], tool_choice: Option<&'a ToolChoice>) -> Self {
        Self {
            tools_active,
            tools,
            tool_choice,
            buf: String::new(),
            pos: 0,
            in_tool_block: false,
            emitted_content: false,
            emitted_tool: false,
            held_lps: Vec::new(),
        }
    }

    fn push(&mut self, is_reasoning: bool, piece: &str, lps: &[TokenLogprob], mut on_event: impl FnMut(StreamEvent<'_>, &[TokenLogprob]) -> bool) -> bool {
        if is_reasoning {
            return on_event(StreamEvent::Reasoning(piece), lps);
        }
        if !self.tools_active {
            return on_event(StreamEvent::Content(piece), lps);
        }
        self.buf.push_str(piece);
        self.held_lps.extend_from_slice(lps);
        const OPEN: &str = "<tool_call>";
        const CLOSE: &str = "</tool_call>";
        loop {
            if !self.in_tool_block {
                let rem = &self.buf[self.pos..];
                if let Some(rel) = rem.find(OPEN) {
                    let hit = self.pos + rel;
                    let before = &self.buf[self.pos..hit];
                    let trimmed_before = if let Some(s) = before.strip_suffix("\r\n") {
                        s
                    } else if let Some(s) = before.strip_suffix('\n') {
                        s
                    } else {
                        before
                    };
                    if !trimmed_before.is_empty() && !(trimmed_before.trim().is_empty() && (!self.emitted_content || self.emitted_tool)) {
                        self.emitted_content = true;
                        let batch = std::mem::take(&mut self.held_lps);
                        if !on_event(StreamEvent::Content(trimmed_before), &batch) {
                            return false;
                        }
                    }
                    self.pos = hit + OPEN.len();
                    self.in_tool_block = true;
                    continue;
                }
                // まだ本文もツールも出ていない先頭の改行空白は、次トークンが `<tool_call>` か確定するまで最大 4 バイト保留
                if (!self.emitted_content || self.emitted_tool) && rem.trim().is_empty() && rem.len() <= 4 {
                    return true;
                }
                let mut hold = partial_suffix_match(rem, OPEN);
                // チャンク境界に依存せず `<tool_call>` 直前の単一改行 (\n / \r\n) を剥がせるよう末尾を保留する
                let before_tag = &rem[..rem.len().saturating_sub(hold)];
                if before_tag.ends_with("\r\n") {
                    hold += 2;
                } else if before_tag.ends_with('\n') || before_tag.ends_with('\r') {
                    hold += 1;
                }
                let safe_end = floor_char_boundary(&self.buf, self.buf.len().saturating_sub(hold));
                if safe_end > self.pos {
                    let chunk = &self.buf[self.pos..safe_end];
                    if (!self.emitted_content || self.emitted_tool) && chunk.trim().is_empty() && chunk.len() <= 4 {
                        return true;
                    }
                    self.pos = safe_end;
                    self.emitted_content = true;
                    let batch = std::mem::take(&mut self.held_lps);
                    if !on_event(StreamEvent::Content(chunk), &batch) {
                        return false;
                    }
                }
                return true;
            } else {
                let rem = &self.buf[self.pos..];
                let Some(rel) = rem.find(CLOSE) else {
                    return true;
                };
                let end = self.pos + rel;
                let inner = self.buf[self.pos..end].to_string();
                self.pos = end + CLOSE.len();
                self.in_tool_block = false;
                let batch = std::mem::take(&mut self.held_lps);
                if let Some(tc) = parse_qwen4_tool_call_inner(&inner, self.tools, self.tool_choice, false) {
                    self.emitted_tool = true;
                    if !on_event(StreamEvent::ToolCall(tc), &batch) {
                        return false;
                    }
                } else {
                    let raw = format!("<tool_call>{inner}</tool_call>");
                    self.emitted_content = true;
                    if !on_event(StreamEvent::Content(&raw), &batch) {
                        return false;
                    }
                }
            }
        }
    }

    fn finish(&mut self, mut on_event: impl FnMut(StreamEvent<'_>, &[TokenLogprob]) -> bool) -> bool {
        if !self.tools_active {
            return true;
        }
        if self.pos >= self.buf.len() {
            let batch = std::mem::take(&mut self.held_lps);
            if self.in_tool_block {
                self.in_tool_block = false;
                self.emitted_content = true;
                return on_event(StreamEvent::Content("<tool_call>"), &batch);
            }
            if !batch.is_empty() {
                return on_event(StreamEvent::Content(""), &batch);
            }
            return true;
        }
        let rem = self.buf[self.pos..].to_string();
        self.pos = self.buf.len();
        let batch = std::mem::take(&mut self.held_lps);
        if self.in_tool_block {
            self.in_tool_block = false;
            if let Some(tc) = parse_qwen4_tool_call_inner(&rem, self.tools, self.tool_choice, true) {
                self.emitted_tool = true;
                on_event(StreamEvent::ToolCall(tc), &batch)
            } else {
                let raw = format!("<tool_call>{rem}");
                self.emitted_content = true;
                on_event(StreamEvent::Content(&raw), &batch)
            }
        } else if !(self.emitted_tool && rem.trim().is_empty()) {
            on_event(StreamEvent::Content(&rem), &batch)
        } else if !batch.is_empty() {
            on_event(StreamEvent::Content(""), &batch)
        } else {
            true
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct JsonSchemaSpec {
    name: String,
    description: Option<String>,
    strict: bool,
    schema: Value,
    compact_schema: String,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema(Arc<JsonSchemaSpec>),
}

impl ResponseFormat {
    fn requires_validation(&self) -> bool {
        matches!(self, Self::JsonObject | Self::JsonSchema(_))
    }

    pub(crate) fn validate_output(&self, text: &str) -> Result<(), String> {
        match self {
            Self::Text => Ok(()),
            Self::JsonObject => validate_json_object(text),
            Self::JsonSchema(spec) => validate_json_schema(text, spec),
        }
    }
}

const VALID_JSON_TYPES: [&str; 7] = ["object", "array", "string", "number", "integer", "boolean", "null"];
const MAX_SCHEMA_REF_HOPS: usize = 32;
const MAX_SCHEMA_VAL_DEPTH: usize = 128;

fn resolve_json_pointer<'a>(root: &'a Value, reference: &str) -> Result<&'a Value, String> {
    if reference == "#" {
        return Ok(root);
    }
    let Some(ptr) = reference.strip_prefix("#/") else {
        return Err(format!("未対応の $ref 形式です (ローカル参照 #/... のみ対応): {reference}"));
    };
    let mut cur = root;
    for raw_seg in ptr.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = match cur {
            Value::Object(map) => map.get(&seg).ok_or_else(|| format!("$ref の参照先が見つかりません: {reference}"))?,
            Value::Array(arr) => {
                let idx: usize = seg.parse().map_err(|_| format!("$ref の配列インデックスが不正です: {reference}"))?;
                arr.get(idx).ok_or_else(|| format!("$ref の配列参照先が範囲外です: {reference}"))?
            }
            _ => return Err(format!("$ref の参照先を辿れません: {reference}")),
        };
    }
    Ok(cur)
}

fn validate_schema_node(node: &Value, root: &Value, depth: usize) -> Result<(), String> {
    if depth > MAX_SCHEMA_VAL_DEPTH {
        return Err("json_schema のネストが深すぎます".into());
    }
    match node {
        Value::Bool(_) => Ok(()),
        Value::Object(map) => {
            const SUPPORTED_KEYS: &[&str] = &[
                "$ref",
                "$defs",
                "definitions",
                "$schema",
                "$id",
                "$comment",
                "title",
                "description",
                "default",
                "examples",
                "type",
                "const",
                "enum",
                "properties",
                "required",
                "additionalProperties",
                "minProperties",
                "maxProperties",
                "items",
                "prefixItems",
                "additionalItems",
                "minItems",
                "maxItems",
                "uniqueItems",
                "minLength",
                "maxLength",
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "multipleOf",
                "allOf",
                "anyOf",
                "oneOf",
                "not",
            ];
            for k in map.keys() {
                if !SUPPORTED_KEYS.contains(&k.as_str()) {
                    return Err(format!("未対応の json_schema キーワードです: {k}"));
                }
            }
            for ukey in ["minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"] {
                if let Some(uv) = map.get(ukey) {
                    let raw = uv.to_string();
                    if uv.as_u64().is_none() || raw.contains(['.', 'e', 'E', '-']) {
                        return Err(format!("json_schema の {ukey} は 0 以上の整数で指定してください"));
                    }
                }
            }
            for nkey in ["minimum", "maximum"] {
                if let Some(nv) = map.get(nkey)
                    && !nv.is_number()
                {
                    return Err(format!("json_schema の {nkey} は数値で指定してください"));
                }
            }
            for exkey in ["exclusiveMinimum", "exclusiveMaximum"] {
                if let Some(ev) = map.get(exkey)
                    && !ev.is_number()
                    && !ev.is_boolean()
                {
                    return Err(format!("json_schema の {exkey} は数値または真偽値で指定してください"));
                }
            }
            if let Some(r) = map.get("$ref") {
                let ref_str = r.as_str().ok_or_else(|| "json_schema の $ref は文字列で指定してください".to_string())?;
                let _ = resolve_json_pointer(root, ref_str)?;
            }
            if let Some(t) = map.get("type") {
                match t {
                    Value::String(s) => {
                        if !VALID_JSON_TYPES.contains(&s.as_str()) {
                            return Err(format!("json_schema の不正な type: {s}"));
                        }
                    }
                    Value::Array(arr) => {
                        if arr.is_empty() {
                            return Err("json_schema の type 配列は空にできません".into());
                        }
                        for item in arr {
                            let s = item.as_str().ok_or_else(|| "json_schema の type 配列要素は文字列で指定してください".to_string())?;
                            if !VALID_JSON_TYPES.contains(&s) {
                                return Err(format!("json_schema の不正な type: {s}"));
                            }
                        }
                    }
                    _ => return Err("json_schema の type は文字列または文字列配列で指定してください".into()),
                }
            }
            if let Some(req) = map.get("required") {
                let arr = req.as_array().ok_or_else(|| "json_schema の required は文字列配列で指定してください".to_string())?;
                for item in arr {
                    if !item.is_string() {
                        return Err("json_schema の required の各要素は文字列で指定してください".into());
                    }
                }
            }
            if let Some(en) = map.get("enum") {
                let arr = en.as_array().ok_or_else(|| "json_schema の enum は配列で指定してください".to_string())?;
                if arr.is_empty() {
                    return Err("json_schema の enum は 1 件以上の要素が必要です".into());
                }
            }
            if let Some(props) = map.get("properties") {
                let pmap = props.as_object().ok_or_else(|| "json_schema の properties はオブジェクトで指定してください".to_string())?;
                for sub in pmap.values() {
                    validate_schema_node(sub, root, depth + 1)?;
                }
            }
            if let Some(ap) = map.get("additionalProperties") {
                validate_schema_node(ap, root, depth + 1)?;
            }
            if let Some(items) = map.get("items") {
                match items {
                    Value::Array(arr) => {
                        for sub in arr {
                            validate_schema_node(sub, root, depth + 1)?;
                        }
                    }
                    other => validate_schema_node(other, root, depth + 1)?,
                }
            }
            if let Some(ai) = map.get("additionalItems") {
                validate_schema_node(ai, root, depth + 1)?;
            }
            if let Some(mult) = map.get("multipleOf") {
                let m = mult.as_f64().ok_or_else(|| "json_schema の multipleOf は正の数値で指定してください".to_string())?;
                if !m.is_finite() || m <= 0.0 {
                    return Err("json_schema の multipleOf は 0 より大きい数値で指定してください".into());
                }
            }
            if let Some(pitems) = map.get("prefixItems") {
                let arr = pitems.as_array().ok_or_else(|| "json_schema の prefixItems は配列で指定してください".to_string())?;
                for sub in arr {
                    validate_schema_node(sub, root, depth + 1)?;
                }
            }
            for comb in ["allOf", "anyOf", "oneOf"] {
                if let Some(c) = map.get(comb) {
                    let arr = c.as_array().ok_or_else(|| format!("json_schema の {comb} は配列で指定してください"))?;
                    if arr.is_empty() {
                        return Err(format!("json_schema の {comb} は空にできません"));
                    }
                    for sub in arr {
                        validate_schema_node(sub, root, depth + 1)?;
                    }
                }
            }
            if let Some(not_s) = map.get("not") {
                validate_schema_node(not_s, root, depth + 1)?;
            }
            for defs_key in ["$defs", "definitions"] {
                if let Some(defs) = map.get(defs_key) {
                    let dmap = defs.as_object().ok_or_else(|| format!("json_schema の {defs_key} はオブジェクトで指定してください"))?;
                    for sub in dmap.values() {
                        validate_schema_node(sub, root, depth + 1)?;
                    }
                }
            }
            Ok(())
        }
        _ => Err("json_schema.schema はオブジェクトまたは真偽値で指定してください".into()),
    }
}

pub(crate) fn extract_response_format(body: &Value) -> Result<ResponseFormat, String> {
    match body.get("response_format") {
        None | Some(Value::Null) => Ok(ResponseFormat::Text),
        Some(Value::Object(map)) => match map.get("type").and_then(Value::as_str) {
            Some("text") => Ok(ResponseFormat::Text),
            Some("json_object") => Ok(ResponseFormat::JsonObject),
            Some("json_schema") => {
                let js = map
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .ok_or_else(|| "response_format.type=\"json_schema\" には json_schema オブジェクトが必要です".to_string())?;
                let name = js
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "response_format.json_schema.name に空でない文字列を指定してください".to_string())?
                    .to_string();
                let description = match js.get("description") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
                    Some(Value::String(_)) => None,
                    _ => return Err("response_format.json_schema.description は文字列で指定してください".into()),
                };
                let strict = match js.get("strict") {
                    None | Some(Value::Null) => false,
                    Some(Value::Bool(b)) => *b,
                    _ => return Err("response_format.json_schema.strict は真偽値で指定してください".into()),
                };
                let schema = js.get("schema").filter(|v| !v.is_null()).ok_or_else(|| "response_format.json_schema.schema が必要です".to_string())?.clone();
                validate_schema_node(&schema, &schema, 0)?;
                let compact_schema = serde_json::to_string(&schema).map_err(|e| format!("json_schema のシリアライズに失敗しました: {e}"))?;
                Ok(ResponseFormat::JsonSchema(Arc::new(JsonSchemaSpec { name, description, strict, schema, compact_schema })))
            }
            Some(other) => Err(format!("未対応の response_format.type: {other} (text / json_object / json_schema を指定してください)")),
            None => Err("response_format に type がありません".into()),
        },
        _ => Err("response_format はオブジェクトで指定してください".into()),
    }
}

fn json_number_cmp(a: &serde_json::Number, b: &serde_json::Number) -> Option<std::cmp::Ordering> {
    if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
        return Some(ia.cmp(&ib));
    }
    if let (Some(ua), Some(ub)) = (a.as_u64(), b.as_u64()) {
        return Some(ua.cmp(&ub));
    }
    if let (Some(ia), Some(ub)) = (a.as_i64(), b.as_u64()) {
        return Some(if ia < 0 { std::cmp::Ordering::Less } else { (ia as u64).cmp(&ub) });
    }
    if let (Some(ua), Some(ib)) = (a.as_u64(), b.as_i64()) {
        return Some(if ib < 0 { std::cmp::Ordering::Greater } else { ua.cmp(&(ib as u64)) });
    }
    let cmp_i64_f64 = |i: i64, f: f64| -> Option<std::cmp::Ordering> {
        if !f.is_finite() {
            return None;
        }
        if f < (i64::MIN as f64) {
            Some(std::cmp::Ordering::Greater)
        } else if f >= 9_223_372_036_854_775_808.0_f64 {
            Some(std::cmp::Ordering::Less)
        } else {
            let fi = f.trunc() as i64;
            Some(match i.cmp(&fi) {
                std::cmp::Ordering::Equal => {
                    let frac = f.fract();
                    if frac > 0.0 {
                        std::cmp::Ordering::Less
                    } else if frac < 0.0 {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                }
                ord => ord,
            })
        }
    };
    let cmp_u64_f64 = |u: u64, f: f64| -> Option<std::cmp::Ordering> {
        if !f.is_finite() {
            return None;
        }
        if f < 0.0 {
            Some(std::cmp::Ordering::Greater)
        } else if f >= 18_446_744_073_709_551_616.0_f64 {
            Some(std::cmp::Ordering::Less)
        } else {
            let fu = f.trunc() as u64;
            Some(match u.cmp(&fu) {
                std::cmp::Ordering::Equal => {
                    if f.fract() > 0.0 {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Equal
                    }
                }
                ord => ord,
            })
        }
    };
    if let (Some(ia), Some(fb)) = (a.as_i64(), b.as_f64()) {
        return cmp_i64_f64(ia, fb);
    }
    if let (Some(ua), Some(fb)) = (a.as_u64(), b.as_f64()) {
        return cmp_u64_f64(ua, fb);
    }
    if let (Some(fa), Some(ib)) = (a.as_f64(), b.as_i64()) {
        return cmp_i64_f64(ib, fa).map(std::cmp::Ordering::reverse);
    }
    if let (Some(fa), Some(ub)) = (a.as_f64(), b.as_u64()) {
        return cmp_u64_f64(ub, fa).map(std::cmp::Ordering::reverse);
    }
    a.as_f64()?.partial_cmp(&b.as_f64()?)
}

fn json_schema_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => json_number_cmp(na, nb) == Some(std::cmp::Ordering::Equal),
        (Value::Array(aa), Value::Array(ab)) => aa.len() == ab.len() && aa.iter().zip(ab).all(|(x, y)| json_schema_eq(x, y)),
        (Value::Object(ma), Value::Object(mb)) => ma.len() == mb.len() && ma.iter().all(|(k, v)| mb.get(k).is_some_and(|bv| json_schema_eq(v, bv))),
        _ => a == b,
    }
}

fn parse_abs_decimal_digits(s: &str) -> Option<(Vec<u8>, i64)> {
    let s = s.strip_prefix('-').or_else(|| s.strip_prefix('+')).unwrap_or(s);
    let (coeff, exp_part) = match s.find(['e', 'E']) {
        Some(i) => (&s[..i], s[i + 1..].parse::<i64>().ok()?),
        None => (s, 0i64),
    };
    let (int_part, frac_part) = match coeff.split_once('.') {
        Some((a, b)) => (a, b),
        None => (coeff, ""),
    };
    if !int_part.bytes().all(|b| b.is_ascii_digit()) || !frac_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut digits = Vec::with_capacity(int_part.len() + frac_part.len());
    for b in int_part.bytes().chain(frac_part.bytes()) {
        digits.push(b - b'0');
    }
    let start = digits.iter().position(|&d| d != 0);
    let Some(first_nz) = start else {
        return Some((Vec::new(), 0));
    };
    let mut sig = digits[first_nz..].to_vec();
    let mut tz = 0i64;
    while sig.last() == Some(&0) {
        sig.pop();
        tz += 1;
    }
    let exp10 = exp_part.checked_sub(frac_part.len() as i64)?.checked_add(tz)?;
    Some((sig, exp10))
}

fn decimal_div_small(digits: &mut Vec<u8>, divisor: u8) -> bool {
    let mut rem = 0u16;
    for d in digits.iter() {
        rem = (rem * 10 + *d as u16) % divisor as u16;
    }
    if rem != 0 {
        return false;
    }
    let mut carry = 0u16;
    for d in digits.iter_mut() {
        let cur = carry * 10 + *d as u16;
        *d = (cur / divisor as u16) as u8;
        carry = cur % divisor as u16;
    }
    while digits.first() == Some(&0) {
        digits.remove(0);
    }
    true
}

fn decimal_cmp(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}

fn decimal_sub_in_place(a: &mut Vec<u8>, b: &[u8]) {
    let mut borrow = 0i16;
    let mut ia = a.len();
    let mut ib = b.len();
    while ia > 0 {
        ia -= 1;
        let bd = if ib > 0 {
            ib -= 1;
            b[ib] as i16
        } else {
            0
        };
        let mut diff = a[ia] as i16 - bd - borrow;
        if diff < 0 {
            diff += 10;
            borrow = 1;
        } else {
            borrow = 0;
        }
        a[ia] = diff as u8;
    }
    if let Some(nz) = a.iter().position(|&d| d != 0) {
        a.drain(..nz);
    } else {
        a.clear();
    }
}

fn decimal_is_multiple_of_big(num: Vec<u8>, num_exp: i64, mut div: Vec<u8>, div_exp: i64) -> bool {
    if div.is_empty() {
        return false;
    }
    if num.is_empty() {
        return true;
    }
    let Some(de) = num_exp.checked_sub(div_exp) else {
        return false;
    };
    if de < 0 {
        return false;
    }
    let mut twos = de;
    while twos > 0 && decimal_div_small(&mut div, 2) {
        twos -= 1;
    }
    let mut fives = de;
    while fives > 0 && decimal_div_small(&mut div, 5) {
        fives -= 1;
    }
    if div.len() == 1 && div[0] == 1 {
        return true;
    }
    let mut rem: Vec<u8> = Vec::with_capacity(div.len() + 1);
    for d in num {
        if !(rem.is_empty() && d == 0) {
            rem.push(d);
        }
        while decimal_cmp(&rem, &div) != std::cmp::Ordering::Less {
            decimal_sub_in_place(&mut rem, &div);
        }
    }
    rem.is_empty()
}

fn json_is_multiple_of_str(num_str: &str, mult: &serde_json::Number) -> bool {
    let Some(mf) = mult.as_f64() else {
        return false;
    };
    if !mf.is_finite() || mf <= 0.0 {
        return false;
    }
    let (Some((mx, ex)), Some((mm, em))) = (parse_abs_decimal_digits(num_str), parse_abs_decimal_digits(&mult.to_string())) else {
        return false;
    };
    decimal_is_multiple_of_big(mx, ex, mm, em)
}

fn matches_json_type(val: &Value, raw: Option<&OrderedJson>, ty: &str) -> bool {
    match ty {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "string" => val.is_string(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        "number" => val.is_number(),
        "integer" => {
            if let Some(OrderedJson::Number(s)) = raw {
                return parse_abs_decimal_digits(s).is_some_and(|(sig, exp10)| sig.is_empty() || exp10 >= 0);
            }
            val.is_i64() || val.is_u64() || val.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        _ => false,
    }
}

fn check_value_against_schema(
    val: &Value,
    raw: Option<&OrderedJson>,
    schema: &Value,
    root: &Value,
    path: &str,
    val_depth: usize,
    ref_hops: usize,
) -> Result<(), String> {
    if val_depth > MAX_SCHEMA_VAL_DEPTH {
        return Err(format!("{path}: JSON の階層が深すぎます"));
    }
    if ref_hops > MAX_SCHEMA_REF_HOPS {
        return Err(format!("{path}: JSON Schema の $ref 参照が循環しています"));
    }
    match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => return Err(format!("{path}: スキーマ false により許可されていません")),
        Value::Object(_) => {}
        _ => return Err(format!("{path}: 不正なスキーマ定義です")),
    }
    let map = schema.as_object().unwrap();

    if let Some(ref_str) = map.get("$ref").and_then(Value::as_str) {
        let target = resolve_json_pointer(root, ref_str)?;
        check_value_against_schema(val, raw, target, root, path, val_depth, ref_hops + 1)?;
    }

    if let Some(t) = map.get("type") {
        let ok = match t {
            Value::String(s) => matches_json_type(val, raw, s),
            Value::Array(arr) => arr.iter().filter_map(Value::as_str).any(|s| matches_json_type(val, raw, s)),
            _ => false,
        };
        if !ok {
            return Err(format!("{path}: 型がスキーマ ({t}) と一致しません"));
        }
    }

    if let Some(expected) = map.get("const")
        && !json_schema_eq(val, expected)
    {
        return Err(format!("{path}: const 値 ({expected}) と一致しません"));
    }

    if let Some(arr) = map.get("enum").and_then(Value::as_array)
        && !arr.iter().any(|item| json_schema_eq(item, val))
    {
        return Err(format!("{path}: enum の許可値に含まれていません"));
    }

    if let Some(all_of) = map.get("allOf").and_then(Value::as_array) {
        for sub in all_of {
            check_value_against_schema(val, raw, sub, root, path, val_depth, ref_hops + 1)?;
        }
    }
    if let Some(any_of) = map.get("anyOf").and_then(Value::as_array)
        && !any_of.iter().any(|sub| check_value_against_schema(val, raw, sub, root, path, val_depth, ref_hops + 1).is_ok())
    {
        return Err(format!("{path}: anyOf のいずれの条件も満たしません"));
    }
    if let Some(one_of) = map.get("oneOf").and_then(Value::as_array) {
        let matched = one_of.iter().filter(|sub| check_value_against_schema(val, raw, sub, root, path, val_depth, ref_hops + 1).is_ok()).count();
        if matched != 1 {
            return Err(format!("{path}: oneOf の一致数が 1 ではありません (一致: {matched})"));
        }
    }
    if let Some(not_s) = map.get("not")
        && check_value_against_schema(val, raw, not_s, root, path, val_depth, ref_hops + 1).is_ok()
    {
        return Err(format!("{path}: not 条件に違反しています"));
    }

    match val {
        Value::Object(obj) => {
            if let Some(min_p) = map.get("minProperties").and_then(Value::as_u64)
                && (obj.len() as u64) < min_p
            {
                return Err(format!("{path}: プロパティ数 ({}) が minProperties ({min_p}) 未満です", obj.len()));
            }
            if let Some(max_p) = map.get("maxProperties").and_then(Value::as_u64)
                && (obj.len() as u64) > max_p
            {
                return Err(format!("{path}: プロパティ数 ({}) が maxProperties ({max_p}) を超えています", obj.len()));
            }
            if let Some(req) = map.get("required").and_then(Value::as_array) {
                for r in req.iter().filter_map(Value::as_str) {
                    if !obj.contains_key(r) {
                        return Err(format!("{path}: 必須プロパティ `{r}` がありません"));
                    }
                }
            }
            let props = map.get("properties").and_then(Value::as_object);
            let add_props = map.get("additionalProperties");
            let raw_entries = match raw {
                Some(OrderedJson::Object(entries)) => Some(entries.as_slice()),
                _ => None,
            };
            for (k, v) in obj {
                let child_path = format!("{path}.{k}");
                let child_raw = raw_entries.and_then(|es| es.iter().rev().find(|(ek, _)| ek == k).map(|(_, ev)| ev));
                if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                    check_value_against_schema(v, child_raw, prop_schema, root, &child_path, val_depth + 1, 0)?;
                } else if let Some(ap) = add_props {
                    if ap == &Value::Bool(false) {
                        return Err(format!("{path}: 未定義の追加プロパティ `{k}` は許可されていません"));
                    }
                    check_value_against_schema(v, child_raw, ap, root, &child_path, val_depth + 1, 0)?;
                }
            }
        }
        Value::Array(arr) => {
            if let Some(min_i) = map.get("minItems").and_then(Value::as_u64)
                && (arr.len() as u64) < min_i
            {
                return Err(format!("{path}: 要素数 ({}) が minItems ({min_i}) 未満です", arr.len()));
            }
            if let Some(max_i) = map.get("maxItems").and_then(Value::as_u64)
                && (arr.len() as u64) > max_i
            {
                return Err(format!("{path}: 要素数 ({}) が maxItems ({max_i}) を超えています", arr.len()));
            }
            if map.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
                for i in 0..arr.len() {
                    if arr[i + 1..].iter().any(|x| json_schema_eq(x, &arr[i])) {
                        return Err(format!("{path}: uniqueItems 違反 (インデックス {i} が重複しています)"));
                    }
                }
            }
            let raw_items = match raw {
                Some(OrderedJson::Array(items)) => Some(items.as_slice()),
                _ => None,
            };
            if let Some(prefix) = map.get("prefixItems").and_then(Value::as_array) {
                for (i, item) in arr.iter().enumerate() {
                    let item_path = format!("{path}[{i}]");
                    let item_raw = raw_items.and_then(|xs| xs.get(i));
                    if let Some(sub) = prefix.get(i) {
                        check_value_against_schema(item, item_raw, sub, root, &item_path, val_depth + 1, 0)?;
                    } else if let Some(rest_schema) = map.get("items") {
                        if rest_schema == &Value::Bool(false) {
                            return Err(format!("{item_path}: prefixItems を超える要素は許可されていません"));
                        }
                        check_value_against_schema(item, item_raw, rest_schema, root, &item_path, val_depth + 1, 0)?;
                    }
                }
            } else if let Some(items) = map.get("items") {
                match items {
                    Value::Array(tuple_schemas) => {
                        let add_items = map.get("additionalItems");
                        for (i, item) in arr.iter().enumerate() {
                            let item_path = format!("{path}[{i}]");
                            let item_raw = raw_items.and_then(|xs| xs.get(i));
                            if let Some(sub) = tuple_schemas.get(i) {
                                check_value_against_schema(item, item_raw, sub, root, &item_path, val_depth + 1, 0)?;
                            } else if let Some(ai) = add_items {
                                if ai == &Value::Bool(false) {
                                    return Err(format!("{item_path}: タプル長を超える要素は許可されていません"));
                                }
                                check_value_against_schema(item, item_raw, ai, root, &item_path, val_depth + 1, 0)?;
                            }
                        }
                    }
                    sub => {
                        for (i, item) in arr.iter().enumerate() {
                            let item_raw = raw_items.and_then(|xs| xs.get(i));
                            check_value_against_schema(item, item_raw, sub, root, &format!("{path}[{i}]"), val_depth + 1, 0)?;
                        }
                    }
                }
            }
        }
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min_l) = map.get("minLength").and_then(Value::as_u64)
                && char_len < min_l
            {
                return Err(format!("{path}: 文字数 ({char_len}) が minLength ({min_l}) 未満です"));
            }
            if let Some(max_l) = map.get("maxLength").and_then(Value::as_u64)
                && char_len > max_l
            {
                return Err(format!("{path}: 文字数 ({char_len}) が maxLength ({max_l}) を超えています"));
            }
        }
        Value::Number(num) => {
            let excl_min_bool = map.get("exclusiveMinimum").and_then(Value::as_bool) == Some(true);
            let excl_max_bool = map.get("exclusiveMaximum").and_then(Value::as_bool) == Some(true);
            if let Some(Value::Number(min_n)) = map.get("minimum")
                && let Some(ord) = json_number_cmp(num, min_n)
            {
                if excl_min_bool {
                    if !ord.is_gt() {
                        return Err(format!("{path}: 値 ({num}) は {min_n} より大きい必要があります"));
                    }
                } else if ord.is_lt() {
                    return Err(format!("{path}: 値 ({num}) が minimum ({min_n}) 未満です"));
                }
            }
            if let Some(Value::Number(excl_min)) = map.get("exclusiveMinimum")
                && json_number_cmp(num, excl_min).is_some_and(|ord| !ord.is_gt())
            {
                return Err(format!("{path}: 値 ({num}) は exclusiveMinimum ({excl_min}) より大きい必要があります"));
            }
            if let Some(Value::Number(max_n)) = map.get("maximum")
                && let Some(ord) = json_number_cmp(num, max_n)
            {
                if excl_max_bool {
                    if !ord.is_lt() {
                        return Err(format!("{path}: 値 ({num}) は {max_n} 未満である必要があります"));
                    }
                } else if ord.is_gt() {
                    return Err(format!("{path}: 値 ({num}) が maximum ({max_n}) を超えています"));
                }
            }
            if let Some(Value::Number(excl_max)) = map.get("exclusiveMaximum")
                && json_number_cmp(num, excl_max).is_some_and(|ord| !ord.is_lt())
            {
                return Err(format!("{path}: 値 ({num}) は exclusiveMaximum ({excl_max}) 未満である必要があります"));
            }
            let num_cow;
            let num_str = match raw {
                Some(OrderedJson::Number(s)) => s.as_str(),
                _ => {
                    num_cow = num.to_string();
                    num_cow.as_str()
                }
            };
            if let Some(Value::Number(mult)) = map.get("multipleOf")
                && !json_is_multiple_of_str(num_str, mult)
            {
                return Err(format!("{path}: 値 ({num_str}) が multipleOf ({mult}) の倍数ではありません"));
            }
        }
        Value::Bool(_) | Value::Null => {}
    }
    Ok(())
}

fn validate_json_object(text: &str) -> Result<(), String> {
    match serde_json::from_str::<Value>(text.trim()) {
        Ok(Value::Object(_)) => Ok(()),
        Ok(_) => Err("response_format=json_object が指定されましたが、出力が JSON オブジェクトではありません".into()),
        Err(e) => Err(format!("response_format=json_object が指定されましたが、出力が有効な JSON ではありません: {e}")),
    }
}

fn validate_json_schema(text: &str, spec: &JsonSchemaSpec) -> Result<(), String> {
    let trimmed = text.trim();
    let val: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("response_format=json_schema ({}) が指定されましたが、出力が有効な JSON ではありません: {e}", spec.name))?;
    let raw = OrderedJson::parse(trimmed).ok();
    check_value_against_schema(&val, raw.as_ref(), &spec.schema, &spec.schema, "$", 0, 0)
        .map_err(|e| format!("response_format=json_schema ({}) のスキーマ検証に失敗しました: {e}", spec.name))
}

fn render_qwen4_json_schema_block(response_format: &ResponseFormat) -> String {
    let ResponseFormat::JsonSchema(spec) = response_format else {
        return String::new();
    };
    let mut s = format!("\n\n# Response Format\n\nOutput only valid JSON conforming strictly to the `{}` JSON Schema", spec.name);
    if let Some(desc) = &spec.description {
        s.push_str(&format!(" ({desc})"));
    }
    s.push_str(". Do not wrap the JSON in markdown code fences or add surrounding text.\n<json_schema>\n");
    s.push_str(&spec.compact_schema);
    s.push_str("\n</json_schema>");
    s
}

fn extract_penalty(body: &Value, name: &str) -> Result<f32, String> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(0.0),
        Some(v) => {
            let x = v
                .as_f64()
                .filter(|x| x.is_finite() && (-MAX_PENALTY..=MAX_PENALTY).contains(x))
                .ok_or_else(|| format!("{name} は -{MAX_PENALTY:.1}〜{MAX_PENALTY:.1} の数値で指定してください"))?;
            Ok(x as f32)
        }
    }
}

fn extract_logit_bias(body: &Value) -> Result<Vec<(u32, f32)>, String> {
    match body.get("logit_bias") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Object(map)) => {
            let mut out = Vec::with_capacity(map.len());
            for (k, val) in map {
                let id: u32 = k.parse().map_err(|_| format!("logit_bias のトークン ID {k} は 0〜{} の整数で指定してください", crate::model::VOCAB - 1))?;
                if (id as usize) >= crate::model::VOCAB {
                    return Err(format!("logit_bias のトークン ID {id} が語彙数 ({}) を超えています", crate::model::VOCAB));
                }
                let bias = val
                    .as_f64()
                    .filter(|x| x.is_finite() && (-MAX_LOGIT_BIAS..=MAX_LOGIT_BIAS).contains(x))
                    .ok_or_else(|| format!("logit_bias[{k}] は -{MAX_LOGIT_BIAS:.1}〜{MAX_LOGIT_BIAS:.1} の数値で指定してください"))?
                    as f32;
                if bias != 0.0 {
                    out.push((id, bias));
                }
            }
            out.sort_unstable_by_key(|&(id, _)| id);
            Ok(out)
        }
        _ => Err("logit_bias はオブジェクトで指定してください".into()),
    }
}

fn extract_chat_logprobs(body: &Value) -> Result<Option<usize>, String> {
    let logprobs = match body.get("logprobs") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        _ => return Err("logprobs は真偽値で指定してください".into()),
    };
    let top_k = match body.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let k = v.as_u64().filter(|&k| k <= MAX_TOP_LOGPROBS).ok_or_else(|| format!("top_logprobs は 0〜{MAX_TOP_LOGPROBS} の整数で指定してください"))?;
            if !logprobs {
                return Err("top_logprobs を使うには logprobs: true を指定してください".into());
            }
            Some(k as usize)
        }
    };
    Ok(logprobs.then(|| top_k.unwrap_or(0)))
}

fn extract_completion_logprobs(body: &Value) -> Result<Option<usize>, String> {
    let opt_top = match body.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(v) => {
            Some(v.as_u64().filter(|&k| k <= MAX_TOP_LOGPROBS).ok_or_else(|| format!("top_logprobs は 0〜{MAX_TOP_LOGPROBS} の整数で指定してください"))?
                as usize)
        }
    };
    match body.get("logprobs") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => {
            if opt_top.is_some() {
                return Err("top_logprobs を使うには logprobs を有効にしてください".into());
            }
            Ok(None)
        }
        Some(Value::Bool(true)) => Ok(Some(opt_top.unwrap_or(0))),
        Some(v) => {
            let k = v
                .as_u64()
                .filter(|&k| k <= MAX_TOP_LOGPROBS)
                .ok_or_else(|| format!("logprobs は 0〜{MAX_TOP_LOGPROBS} の整数または真偽値で指定してください"))? as usize;
            Ok(Some(opt_top.unwrap_or(k)))
        }
    }
}

/// GPT-2 ByteLevel BPE の文字 → 元バイト逆引き表
pub(crate) static GPT2_CHAR_TO_BYTE: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
    let mut map = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u8..=255 {
        let direct = (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
        let ch = if direct {
            char::from(b)
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        map.insert(ch, b);
    }
    map
});

fn decode_token_repr(tok: &tokenizers::Tokenizer, id: u32) -> (String, Option<Vec<u8>>) {
    if id >= crate::model::EOS {
        let s = tok.id_to_token(id).unwrap_or_else(|| format!("<|{id}|>"));
        return (s, None);
    }
    if let Some(piece) = tok.id_to_token(id) {
        let mut raw = Vec::with_capacity(piece.len());
        let mut all_mapped = true;
        for ch in piece.chars() {
            if let Some(&b) = GPT2_CHAR_TO_BYTE.get(&ch) {
                raw.push(b);
            } else {
                all_mapped = false;
                break;
            }
        }
        if all_mapped {
            let text = match std::str::from_utf8(&raw) {
                Ok(s) => s.to_string(),
                Err(_) => raw.iter().map(|b| format!("\\x{b:02x}")).collect(),
            };
            return (text, Some(raw));
        }
    }
    let s = tok.decode(&[id], false).unwrap_or_default();
    let bytes = s.as_bytes().to_vec();
    (s, Some(bytes))
}

#[derive(Clone, Debug, PartialEq)]
struct TokenCandidate {
    id: u32,
    token: String,
    bytes: Option<Vec<u8>>,
    logprob: f64,
}

impl TokenCandidate {
    fn from_id(tok: &tokenizers::Tokenizer, id: u32, logprob: f64) -> Self {
        let (token, bytes) = decode_token_repr(tok, id);
        Self { id, token, bytes, logprob }
    }

    fn to_json(&self) -> Value {
        json!({
            "token": self.token,
            "logprob": self.logprob,
            "bytes": self.bytes,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct TokenLogprob {
    chosen: TokenCandidate,
    top: Vec<TokenCandidate>,
}

impl TokenLogprob {
    fn from_raw(tok: &tokenizers::Tokenizer, raw: RawTokenLogprob) -> Self {
        let chosen = TokenCandidate::from_id(tok, raw.token_id, raw.logprob);
        let top = raw.top_candidates.into_iter().map(|(id, lp)| TokenCandidate::from_id(tok, id, lp)).collect();
        Self { chosen, top }
    }

    fn to_json(&self) -> Value {
        let top: Vec<Value> = self.top.iter().map(TokenCandidate::to_json).collect();
        json!({
            "token": self.chosen.token,
            "logprob": self.chosen.logprob,
            "bytes": self.chosen.bytes,
            "top_logprobs": top,
        })
    }
}

fn format_chat_choice_logprobs(content: &[TokenLogprob], reasoning: &[TokenLogprob]) -> Value {
    let mut obj = json!({
        "content": content.iter().map(TokenLogprob::to_json).collect::<Vec<_>>(),
    });
    if !reasoning.is_empty() {
        obj["reasoning_content"] = json!(reasoning.iter().map(TokenLogprob::to_json).collect::<Vec<_>>());
    }
    obj
}

fn format_chat_stream_logprobs(is_reasoning: bool, lps: &[TokenLogprob]) -> Value {
    if is_reasoning {
        json!({
            "content": Value::Null,
            "reasoning_content": lps.iter().map(TokenLogprob::to_json).collect::<Vec<_>>(),
        })
    } else {
        json!({
            "content": lps.iter().map(TokenLogprob::to_json).collect::<Vec<_>>(),
        })
    }
}

fn format_completion_logprobs(lps: &[TokenLogprob], text_offset: &mut usize) -> Value {
    let mut tokens = Vec::with_capacity(lps.len());
    let mut token_logprobs = Vec::with_capacity(lps.len());
    let mut top_logprobs = Vec::with_capacity(lps.len());
    let mut offsets = Vec::with_capacity(lps.len());
    for lp in lps {
        offsets.push(*text_offset);
        *text_offset += lp.chosen.token.chars().count();
        tokens.push(lp.chosen.token.clone());
        token_logprobs.push(lp.chosen.logprob);
        let mut map = serde_json::Map::with_capacity(lp.top.len().max(1));
        if lp.top.is_empty() {
            map.insert(lp.chosen.token.clone(), json!(lp.chosen.logprob));
        } else {
            for c in &lp.top {
                map.entry(c.token.clone()).or_insert_with(|| json!(c.logprob));
            }
        }
        top_logprobs.push(Value::Object(map));
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": offsets,
    })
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
/// 戻り値は `(レンダリング済み全文, 先頭 system/developer ブロック終端のバイト位置)`。
pub(crate) fn render_chat_messages_with_sys_end(
    messages: &[Value],
    effort: &str,
    tools: &[NormalizedTool],
    tool_choice: &ToolChoice,
    response_format: &ResponseFormat,
) -> Result<(String, usize), String> {
    if messages.is_empty() {
        return Err("messages は 1 件以上必要です".into());
    }
    let tools_block = render_qwen4_tools_block(tools, tool_choice);
    let schema_block = render_qwen4_json_schema_block(response_format);
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.{tools_block}{schema_block}<|im_end|>\n");
    let mut sys_end = s.len();
    let mut in_leading_sys = true;
    let ordered = reorder_tool_messages(messages);
    for msg in ordered {
        let role = msg.get("role").and_then(Value::as_str).ok_or_else(|| "各 message に role が必要です".to_string())?;
        let content = extract_text_content(msg.get("content"))?;
        match role {
            "system" | "developer" => {
                s.push_str(&format!("<|im_start|>system\n{content}<|im_end|>\n"));
                if in_leading_sys {
                    sys_end = s.len();
                }
            }
            "user" => {
                in_leading_sys = false;
                s.push_str(&format!("<|im_start|>user\n{content}<|im_end|>\n"));
            }
            "assistant" => {
                in_leading_sys = false;
                let mut reasoning = extract_text_content(msg.get("reasoning_content").or_else(|| msg.get("reasoning")))?;
                let mut body = content;
                if reasoning.is_empty()
                    && let Some(rest) = body.strip_prefix("<think>")
                    && let Some(end) = rest.find("</think>")
                {
                    reasoning = rest[..end].to_string();
                    body = rest[end + "</think>".len()..].to_string();
                }
                let rendered_calls = render_assistant_tool_calls(msg.get("tool_calls"))?;
                let sep = if rendered_calls.is_empty() || body.ends_with('\n') { "" } else { "\n" };
                s.push_str(&format!("<|im_start|>assistant\n<think>{reasoning}</think>{body}{sep}{rendered_calls}<|im_end|>\n"));
            }
            "tool" => {
                in_leading_sys = false;
                s.push_str(&format!("<|im_start|>tool\n{content}\n<|im_end|>\n"));
            }
            other => return Err(format!("未対応の role: {other}")),
        }
    }
    let think_end = if effort == "off" { "</think>" } else { "" };
    s.push_str(&format!("<|im_start|>assistant\n<think>{think_end}"));
    Ok((s, sys_end))
}

#[cfg(test)]
fn render_chat_messages(messages: &[Value], effort: &str) -> Result<String, String> {
    render_chat_messages_with_sys_end(messages, effort, &[], &ToolChoice::None, &ResponseFormat::Text).map(|(s, _)| s)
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
    sys_prefix_bytes: usize,
    effort: String,
    n: usize,
    max_tokens: usize,
    sample: SampleConfig,
    presence_penalty: f32,
    frequency_penalty: f32,
    logit_bias: Vec<(u32, f32)>,
    response_format: ResponseFormat,
    top_logprobs: Option<usize>,
    tools: Vec<NormalizedTool>,
    tool_choice: ToolChoice,
    stream: bool,
    include_usage: bool,
    stop_seqs: Vec<String>,
}

struct Job {
    req: InferenceRequest,
    prompt_ids: Vec<u32>,
    sys_prefix_len: usize,
    stream: TcpStream,
}

fn parse_chat_request(body: &[u8], default_effort: &str, default_max: usize, max_ctx: usize, default_sample: SampleConfig) -> Result<InferenceRequest, String> {
    let v: Value = serde_json::from_slice(body).map_err(|e| format!("JSON パースエラー: {e}"))?;
    let model_id = v.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(DEFAULT_MODEL_ID).to_string();
    let messages = v.get("messages").and_then(Value::as_array).ok_or_else(|| "messages 配列が必要です".to_string())?;
    let effort = extract_effort(&v, default_effort)?;
    let n = extract_n(&v)?;
    let max_tokens = extract_max_tokens(&v, default_max, max_ctx)?;
    let sample = extract_sampling(&v, default_sample)?;
    let presence_penalty = extract_penalty(&v, "presence_penalty")?;
    let frequency_penalty = extract_penalty(&v, "frequency_penalty")?;
    let logit_bias = extract_logit_bias(&v)?;
    let response_format = extract_response_format(&v)?;
    let top_logprobs = extract_chat_logprobs(&v)?;
    let tools = extract_tools(&v)?;
    let tool_choice = extract_tool_choice(&v, &tools)?;
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let stop_seqs = extract_stop_seqs(&v)?;
    let (prompt_text, sys_prefix_bytes) = render_chat_messages_with_sys_end(messages, &effort, &tools, &tool_choice, &response_format)?;
    Ok(InferenceRequest {
        kind: EndpointKind::Chat,
        model_id,
        prompt_text,
        sys_prefix_bytes,
        effort,
        n,
        max_tokens,
        sample,
        presence_penalty,
        frequency_penalty,
        logit_bias,
        response_format,
        top_logprobs,
        tools,
        tool_choice,
        stream,
        include_usage,
        stop_seqs,
    })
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
    let n = extract_n(&v)?;
    let max_tokens = extract_max_tokens(&v, default_max, max_ctx)?;
    let sample = extract_sampling(&v, default_sample)?;
    let presence_penalty = extract_penalty(&v, "presence_penalty")?;
    let frequency_penalty = extract_penalty(&v, "frequency_penalty")?;
    let logit_bias = extract_logit_bias(&v)?;
    let response_format = extract_response_format(&v)?;
    let top_logprobs = extract_completion_logprobs(&v)?;
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let stop_seqs = extract_stop_seqs(&v)?;
    Ok(InferenceRequest {
        kind: EndpointKind::Completion,
        model_id,
        prompt_text,
        sys_prefix_bytes: 0,
        effort: "off".into(),
        n,
        max_tokens,
        sample,
        presence_penalty,
        frequency_penalty,
        logit_bias,
        response_format,
        top_logprobs,
        tools: Vec::new(),
        tool_choice: ToolChoice::None,
        stream,
        include_usage,
        stop_seqs,
    })
}

/// HTTP ワーカースレッド上でトークナイズ + 長さ検証 + system プレフィックス境界解決を行う (GPU スレッドをブロックしない!)
fn tokenize_job(tok: &tokenizers::Tokenizer, req: InferenceRequest, max_ctx: usize, stream: TcpStream) -> Result<Job, (TcpStream, String)> {
    let prompt_ids = tok.encode(req.prompt_text.as_str(), false).unwrap().get_ids().to_vec();
    if prompt_ids.is_empty() {
        return Err((stream, "プロンプトが空です".into()));
    }
    if prompt_ids.len() > max_ctx {
        return Err((stream, format!("プロンプト長 ({}) が最大コンテキスト長 ({max_ctx}) を超えています", prompt_ids.len())));
    }
    // 先頭 system ブロックが十分長い場合のみ厳密なトークン境界を確認
    let sys_prefix_len = if req.sys_prefix_bytes >= MIN_SYS_CKPT_TOKS * 2 && req.sys_prefix_bytes < req.prompt_text.len() {
        let sys_ids = tok.encode(&req.prompt_text[..req.sys_prefix_bytes], false).unwrap();
        let s = sys_ids.get_ids();
        if s.len() >= MIN_SYS_CKPT_TOKS && prompt_ids.len() > s.len() && prompt_ids.starts_with(s) { s.len() } else { 0 }
    } else {
        0
    };
    Ok(Job { req, prompt_ids, sys_prefix_len, stream })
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

struct EmitterOutput {
    reasoning: String,
    content: String,
    reasoning_lps: Vec<TokenLogprob>,
    content_lps: Vec<TokenLogprob>,
    stopped_by_seq: bool,
    aborted: bool,
}

struct EmitterState<'a> {
    tok: &'a tokenizers::Tokenizer,
    dec: IncrementalDecoder<'a>,
    in_think: bool,
    think_buf: String,
    think_sent: usize,
    content_buf: String,
    content_sent: usize,
    stop_seqs: &'a [String],
    max_stop_len: usize,
    tools_active: bool,
    pending_lps: Vec<TokenLogprob>,
    held_think_lps: Vec<(usize, usize, TokenLogprob)>,
    held_content_lps: Vec<(usize, TokenLogprob)>,
    reasoning_lps: Vec<TokenLogprob>,
    content_lps: Vec<TokenLogprob>,
    stopped_by_seq: bool,
    aborted: bool,
}

/// 生成トークン列を O(1) 増分デコード・UTF-8 境界・`</think>` 分離・カスタム stop 文字列・トークン別 logprobs を守りながら送出する。
struct TokenEmitter<'a, F> {
    st: EmitterState<'a>,
    on_delta: F,
}

impl<'a, F: FnMut(bool, &str, &[TokenLogprob]) -> bool> TokenEmitter<'a, F> {
    #[cfg(test)]
    fn new(tok: &'a tokenizers::Tokenizer, in_think: bool, stop_seqs: &'a [String], on_delta: F) -> Self {
        Self::new_with_tools(tok, in_think, stop_seqs, false, on_delta)
    }

    fn new_with_tools(tok: &'a tokenizers::Tokenizer, in_think: bool, stop_seqs: &'a [String], tools_active: bool, on_delta: F) -> Self {
        let max_stop_len = stop_seqs.iter().map(String::len).max().unwrap_or(0);
        Self {
            st: EmitterState {
                tok,
                dec: IncrementalDecoder::new(tok),
                in_think,
                think_buf: String::new(),
                think_sent: 0,
                content_buf: String::new(),
                content_sent: 0,
                stop_seqs,
                max_stop_len,
                tools_active,
                pending_lps: Vec::new(),
                held_think_lps: Vec::new(),
                held_content_lps: Vec::new(),
                reasoning_lps: Vec::new(),
                content_lps: Vec::new(),
                stopped_by_seq: false,
                aborted: false,
            },
            on_delta,
        }
    }

    fn push_with_lp(&mut self, id: u32, raw_lp: Option<RawTokenLogprob>) -> bool {
        if let Some(raw) = raw_lp {
            self.st.pending_lps.push(TokenLogprob::from_raw(self.st.tok, raw));
        }
        let Some(delta) = self.st.dec.push(id) else {
            return true;
        };
        let batch = std::mem::take(&mut self.st.pending_lps);
        self.push_text_with_lps(&delta, batch)
    }

    #[cfg(test)]
    fn push(&mut self, id: u32) -> bool {
        self.push_with_lp(id, None)
    }

    #[cfg(test)]
    fn push_text(&mut self, delta: &str) -> bool {
        self.push_text_with_lps(delta, Vec::new())
    }

    fn push_text_with_lps(&mut self, delta: &str, batch_lps: Vec<TokenLogprob>) -> bool {
        if delta.is_empty() && batch_lps.is_empty() {
            return true;
        }
        if delta.is_empty() {
            if self.st.in_think {
                let pos = self.st.think_buf.len();
                for lp in batch_lps {
                    self.st.held_think_lps.push((pos, pos, lp));
                }
                return true;
            }
            return self.push_content_with_lps("", batch_lps);
        }
        if self.st.in_think {
            let start = self.st.think_buf.len();
            self.st.think_buf.push_str(delta);
            let end = self.st.think_buf.len();
            for lp in batch_lps {
                self.st.held_think_lps.push((start, end, lp));
            }
            const CLOSE: &str = "</think>";
            let search_from = floor_char_boundary(&self.st.think_buf, self.st.think_sent.saturating_sub(CLOSE.len()));
            if let Some(rel) = self.st.think_buf[search_from..].find(CLOSE) {
                let close_pos = search_from + rel;
                let close_end = close_pos + CLOSE.len();
                let mut pre_lps = Vec::new();
                let mut post_lps = Vec::new();
                for (s, e, lp) in std::mem::take(&mut self.st.held_think_lps) {
                    if s < close_pos {
                        pre_lps.push(lp);
                    } else if e > close_end {
                        post_lps.push(lp);
                    }
                }
                if close_pos > self.st.think_sent || !pre_lps.is_empty() {
                    let tail = &self.st.think_buf[self.st.think_sent..close_pos];
                    self.st.think_sent = close_pos;
                    self.st.reasoning_lps.extend(pre_lps.iter().cloned());
                    if (!tail.is_empty() || !pre_lps.is_empty()) && !(self.on_delta)(true, tail, &pre_lps) {
                        self.st.aborted = true;
                        return false;
                    }
                }
                self.st.in_think = false;
                let after = self.st.think_buf[close_end..].to_string();
                self.st.think_buf.truncate(close_pos);
                return self.push_content_with_lps(&after, post_lps);
            }
            let hold = partial_suffix_match(&self.st.think_buf, CLOSE);
            let safe_end = floor_char_boundary(&self.st.think_buf, self.st.think_buf.len().saturating_sub(hold));
            if safe_end > self.st.think_sent {
                let split = self.st.held_think_lps.partition_point(|&(s, _, _)| s < safe_end);
                let emit_lps: Vec<TokenLogprob> = self.st.held_think_lps.drain(..split).map(|(_, _, lp)| lp).collect();
                self.st.reasoning_lps.extend(emit_lps.iter().cloned());
                let piece = &self.st.think_buf[self.st.think_sent..safe_end];
                self.st.think_sent = safe_end;
                if !(self.on_delta)(true, piece, &emit_lps) {
                    self.st.aborted = true;
                    return false;
                }
            }
            true
        } else {
            self.push_content_with_lps(delta, batch_lps)
        }
    }

    fn is_inside_tool_call(buf: &str, pos: usize) -> bool {
        let prefix = &buf[..pos];
        match prefix.rfind("<tool_call>") {
            None => false,
            Some(open_idx) => prefix[open_idx + "<tool_call>".len()..].rfind("</tool_call>").is_none(),
        }
    }

    fn push_content_with_lps(&mut self, delta: &str, batch_lps: Vec<TokenLogprob>) -> bool {
        if delta.is_empty() && batch_lps.is_empty() {
            return true;
        }
        let start = self.st.content_buf.len();
        self.st.content_buf.push_str(delta);
        if self.st.stop_seqs.is_empty() {
            self.st.content_lps.extend(batch_lps.iter().cloned());
            let piece = &self.st.content_buf[self.st.content_sent..];
            self.st.content_sent = self.st.content_buf.len();
            if !(self.on_delta)(false, piece, &batch_lps) {
                self.st.aborted = true;
                return false;
            }
            return true;
        }
        for lp in batch_lps {
            self.st.held_content_lps.push((start, lp));
        }
        let search_from = floor_char_boundary(&self.st.content_buf, self.st.content_sent.saturating_sub(self.st.max_stop_len));
        let mut earliest: Option<usize> = None;
        for seq in self.st.stop_seqs {
            let mut from = search_from;
            while let Some(rel) = self.st.content_buf[from..].find(seq.as_str()) {
                let pos = from + rel;
                if self.st.tools_active && Self::is_inside_tool_call(&self.st.content_buf, pos) {
                    from = pos + seq.len().max(1);
                    continue;
                }
                earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
                break;
            }
        }
        if let Some(hit) = earliest {
            let split = self.st.held_content_lps.partition_point(|&(s, _)| s < hit);
            let emit_lps: Vec<TokenLogprob> = self.st.held_content_lps.drain(..split).map(|(_, lp)| lp).collect();
            self.st.held_content_lps.clear();
            self.st.content_lps.extend(emit_lps.iter().cloned());
            if hit > self.st.content_sent || !emit_lps.is_empty() {
                let piece = &self.st.content_buf[self.st.content_sent..hit];
                self.st.content_sent = hit;
                if (!piece.is_empty() || !emit_lps.is_empty()) && !(self.on_delta)(false, piece, &emit_lps) {
                    self.st.aborted = true;
                }
            }
            self.st.content_buf.truncate(hit);
            self.st.stopped_by_seq = true;
            return false;
        }
        let safe_end = floor_char_boundary(&self.st.content_buf, self.st.content_buf.len().saturating_sub(self.st.max_stop_len - 1));
        if safe_end > self.st.content_sent {
            let split = self.st.held_content_lps.partition_point(|&(s, _)| s < safe_end);
            let emit_lps: Vec<TokenLogprob> = self.st.held_content_lps.drain(..split).map(|(_, lp)| lp).collect();
            self.st.content_lps.extend(emit_lps.iter().cloned());
            let piece = &self.st.content_buf[self.st.content_sent..safe_end];
            self.st.content_sent = safe_end;
            if !(self.on_delta)(false, piece, &emit_lps) {
                self.st.aborted = true;
                return false;
            }
        }
        true
    }

    fn finish_output(mut self) -> EmitterOutput {
        if !self.st.aborted && !self.st.stopped_by_seq {
            let pending = std::mem::take(&mut self.st.pending_lps);
            match self.st.dec.finish() {
                Some(tail) => {
                    let _ = self.push_text_with_lps(&tail, pending);
                }
                None if !pending.is_empty() => {
                    let _ = self.push_text_with_lps("", pending);
                }
                None => {}
            }
        }
        if !self.st.aborted && !self.st.stopped_by_seq {
            if self.st.in_think && (self.st.think_sent < self.st.think_buf.len() || !self.st.held_think_lps.is_empty()) {
                let emit_lps: Vec<TokenLogprob> = self.st.held_think_lps.drain(..).map(|(_, _, lp)| lp).collect();
                self.st.reasoning_lps.extend(emit_lps.iter().cloned());
                let rest = &self.st.think_buf[self.st.think_sent..];
                self.st.think_sent = self.st.think_buf.len();
                if (!rest.is_empty() || !emit_lps.is_empty()) && !(self.on_delta)(true, rest, &emit_lps) {
                    self.st.aborted = true;
                }
            } else if !self.st.in_think && (self.st.content_sent < self.st.content_buf.len() || !self.st.held_content_lps.is_empty()) {
                let emit_lps: Vec<TokenLogprob> = self.st.held_content_lps.drain(..).map(|(_, lp)| lp).collect();
                self.st.content_lps.extend(emit_lps.iter().cloned());
                let rest = &self.st.content_buf[self.st.content_sent..];
                self.st.content_sent = self.st.content_buf.len();
                if (!rest.is_empty() || !emit_lps.is_empty()) && !(self.on_delta)(false, rest, &emit_lps) {
                    self.st.aborted = true;
                }
            }
        }
        EmitterOutput {
            reasoning: self.st.think_buf,
            content: self.st.content_buf,
            reasoning_lps: self.st.reasoning_lps,
            content_lps: self.st.content_lps,
            stopped_by_seq: self.st.stopped_by_seq,
            aborted: self.st.aborted,
        }
    }

    #[cfg(test)]
    fn finish(self) -> (String, String, bool, bool) {
        let out = self.finish_output();
        (out.reasoning, out.content, out.stopped_by_seq, out.aborted)
    }
}

/// プレフィックスキャッシュ選択結果 (ライブ末尾ヒット / ホストRAMチェックポイント復元 / フルリセット)
#[derive(Debug, PartialEq, Eq)]
enum PrefixAction {
    LiveTail(usize),
    RestoreCheckpoint { idx: usize, pos: usize },
    FullReset,
}

fn select_prefix_action(prompt_ids: &[u32], cached_ids: &[u32], ckpt_ids: &[&[u32]]) -> PrefixAction {
    if !cached_ids.is_empty() && prompt_ids.len() > cached_ids.len() && prompt_ids.starts_with(cached_ids) {
        return PrefixAction::LiveTail(cached_ids.len());
    }
    let mut best: Option<(usize, usize)> = None;
    for (idx, &cid) in ckpt_ids.iter().enumerate() {
        if !cid.is_empty() && prompt_ids.len() > cid.len() && prompt_ids.starts_with(cid) && best.is_none_or(|(_, bp)| cid.len() > bp) {
            best = Some((idx, cid.len()));
        }
    }
    match best {
        Some((idx, pos)) => PrefixAction::RestoreCheckpoint { idx, pos },
        None => PrefixAction::FullReset,
    }
}

struct ServerState {
    eng: Engine,
    tok: Arc<tokenizers::Tokenizer>,
    stops: [u32; 2],
    cached_ids: Vec<u32>,
    /// 現在の KV キャッシュ (`cached_ids`) に単調包含されるプレフィックス・チェックポイント列 (VRAM 0 B)
    checkpoints: Vec<StateCheckpoint>,
    /// 解放済み 63.1 MiB ピン留めバッファの再利用プール (再 alloc/free を回避)
    ckpt_pool: Vec<StateCheckpoint>,
    req_seq: AtomicU64,
}

impl ServerState {
    fn recycle_checkpoints_after(&mut self, keep_len: usize) {
        while self.checkpoints.len() > keep_len {
            let c = self.checkpoints.pop().unwrap();
            if self.ckpt_pool.len() < MAX_CHECKPOINTS {
                self.ckpt_pool.push(c);
            }
        }
    }

    fn handle_job(&mut self, job: Job) {
        let Job { req, prompt_ids, sys_prefix_len, mut stream } = job;
        let max_ctx = self.eng.max_ctx();

        // 1) ライブ KV 末尾ヒット / 63.1 MiB ホスト RAM チェックポイント復元 / フルリセットを判定
        let action = {
            let ckpt_refs: Vec<&[u32]> = self.checkpoints.iter().map(|c| c.ids.as_slice()).collect();
            select_prefix_action(&prompt_ids, &self.cached_ids, &ckpt_refs)
        };
        let (mut cache_hit, mut cache_kind) = match action {
            PrefixAction::LiveTail(hit) => (hit, "live"),
            PrefixAction::RestoreCheckpoint { idx, pos } => {
                if let Engine::Gpu(g) = &mut self.eng {
                    g.restore_checkpoint(&self.checkpoints[idx]);
                }
                self.cached_ids.truncate(pos);
                self.recycle_checkpoints_after(idx + 1);
                (pos, "ckpt")
            }
            PrefixAction::FullReset => {
                if !self.cached_ids.is_empty() || self.eng.pos() > 0 {
                    self.eng.reset();
                    self.cached_ids.clear();
                }
                self.recycle_checkpoints_after(0);
                (0, "miss")
            }
        };

        // 2) フルミスかつ大きな共有システムプロンプト (>=512 tok) がある場合、システム境界で先行チェックポイントを作成する
        if cache_hit == 0 && sys_prefix_len >= MIN_SYS_CKPT_TOKS && sys_prefix_len + 32 <= prompt_ids.len() && matches!(self.eng, Engine::Gpu(_)) {
            let sys_slice = &prompt_ids[..sys_prefix_len];
            if let Engine::Gpu(g) = &mut self.eng {
                g.prefill_prefix(sys_slice);
            }
            self.cached_ids.extend_from_slice(sys_slice);
            let reuse = self.ckpt_pool.pop();
            if let Engine::Gpu(g) = &self.eng {
                let ckpt = g.save_checkpoint(self.cached_ids.clone(), reuse);
                self.checkpoints.push(ckpt);
            }
            cache_hit = sys_prefix_len;
            cache_kind = "miss+sys";
        }
        let feed_ids = &prompt_ids[cache_hit..];
        debug_assert!(!feed_ids.is_empty());

        let seq = self.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let created = unix_timestamp();
        let req_id = match req.kind {
            EndpointKind::Chat => format!("chatcmpl-{seq}"),
            EndpointKind::Completion => format!("cmpl-{seq}"),
        };
        let in_think = matches!(req.kind, EndpointKind::Chat) && req.effort != "off";
        let tools_active = matches!(req.kind, EndpointKind::Chat) && !req.tools.is_empty() && !matches!(req.tool_choice, ToolChoice::None);
        let want_logprobs = req.top_logprobs.is_some();
        let defer_sse = req.stream && req.response_format.requires_validation();
        let mut deferred_chunks: Vec<Value> = Vec::new();

        if req.stream && !defer_sse && start_sse(&mut stream).is_err() {
            return;
        }

        let extras = SamplingExtras {
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            logit_bias: &req.logit_bias,
            top_logprobs: req.top_logprobs,
        };
        let overlap_single = req.stop_seqs.is_empty() && !extras.needs_exact_logits();
        let base_seed = req.sample.seed.unwrap_or_else(|| Rng::new(None).next_u64());

        // n > 1 のときは prompt_ids[..len-1] までを 1 回だけ先行 Prefill して状態スナップショットを取り、
        // 各候補 (0..n) は末尾 1 トークンのみを再供給して独立派生シードで生成する (プロンプト再計算ゼロ!)
        let split = prompt_ids.len().saturating_sub(1);
        let mut multi_gpu_ckpt: Option<StateCheckpoint> = None;
        let mut multi_cpu_state: Option<crate::model::State> = None;
        let mut prefill_toks_total = 0usize;
        let mut prefill_dur_total = Duration::ZERO;
        if req.n > 1 && split > 0 {
            if cache_hit < split {
                let t_pf = std::time::Instant::now();
                let prefix_slice = &prompt_ids[cache_hit..split];
                match &mut self.eng {
                    Engine::Gpu(g) => g.prefill_prefix(prefix_slice),
                    Engine::Cpu(w, st) => {
                        for &t in prefix_slice {
                            let _ = w.forward(st, t);
                        }
                    }
                }
                prefill_toks_total += prefix_slice.len();
                prefill_dur_total += t_pf.elapsed();
                self.cached_ids.extend_from_slice(prefix_slice);
            }
            match &self.eng {
                Engine::Gpu(g) => {
                    let reuse = self.ckpt_pool.pop().or_else(|| {
                        if self.checkpoints.len() >= MAX_CHECKPOINTS {
                            let evict_idx = if self.checkpoints.len() > 1 { 1 } else { 0 };
                            Some(self.checkpoints.remove(evict_idx))
                        } else {
                            None
                        }
                    });
                    multi_gpu_ckpt = Some(g.save_checkpoint(self.cached_ids.clone(), reuse));
                }
                Engine::Cpu(_, st) => {
                    multi_cpu_state = Some(st.clone());
                }
            }
        }

        // n == 1 の通常パスでは Prefill 直後にプロンプト末尾チェックポイントを保存する
        let want_prompt_ckpt = req.n == 1
            && matches!(self.eng, Engine::Gpu(_))
            && prompt_ids.len() >= MIN_PROMPT_CKPT_TOKS
            && self.checkpoints.last().is_none_or(|c| c.pos < prompt_ids.len());
        let mut pending_reuse = if want_prompt_ckpt {
            self.ckpt_pool.pop().or_else(|| {
                if self.checkpoints.len() >= MAX_CHECKPOINTS {
                    let evict_idx = if self.checkpoints.len() > 1 { 1 } else { 0 };
                    Some(self.checkpoints.remove(evict_idx))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let mut saved_ckpt: Option<StateCheckpoint> = None;

        let streaming = req.stream;
        let use_fast_sse = streaming && req.n == 1 && !tools_active && !defer_sse && !want_logprobs;
        let mut sse_writer = use_fast_sse.then(|| SseDeltaWriter::new(req.kind, &req_id, created, &req.model_id));

        let mut choices_out: Vec<Value> = Vec::with_capacity(if streaming { 0 } else { req.n });
        let mut total_gen_toks = 0usize;
        let mut total_gen_dur = Duration::ZERO;
        let mut total_rounds = 0usize;
        let mut last_finish_reason = "stop";
        let mut any_aborted = false;

        for choice_idx in 0..req.n {
            if choice_idx > 0 {
                if split > 0 {
                    match &mut self.eng {
                        Engine::Gpu(g) => g.restore_checkpoint(multi_gpu_ckpt.as_ref().unwrap()),
                        Engine::Cpu(_, st) => *st = multi_cpu_state.as_ref().unwrap().clone(),
                    }
                    self.cached_ids.truncate(split);
                } else {
                    self.eng.reset();
                    self.cached_ids.clear();
                }
            }

            if streaming && matches!(req.kind, EndpointKind::Chat) {
                let mut first_choice = json!({"index": choice_idx, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null});
                if want_logprobs {
                    first_choice["logprobs"] = Value::Null;
                }
                let first_chunk = json!({
                    "id": &req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": &req.model_id,
                    "choices": [first_choice]
                });
                if defer_sse {
                    deferred_chunks.push(first_chunk);
                } else if send_sse_json(&mut stream, &first_chunk).is_err() {
                    any_aborted = true;
                    break;
                }
            }

            let mut final_content = String::new();
            let mut tool_calls_json: Vec<Value> = Vec::new();
            let mut stream_tool_idx = 0usize;
            let mut stream_text_offset = 0usize;
            let mut tool_parser = ToolStreamParser::new_with_choice(tools_active, &req.tools, Some(&req.tool_choice));

            let mut dispatch_event = |ev: StreamEvent<'_>, lps: &[TokenLogprob], stream_out: &mut TcpStream, sw_opt: &mut Option<SseDeltaWriter>| -> bool {
                match ev {
                    StreamEvent::Reasoning(piece) => {
                        if !streaming || (piece.is_empty() && (!want_logprobs || lps.is_empty())) {
                            return true;
                        }
                        if let Some(sw) = sw_opt.as_mut() {
                            return sw.write_delta(stream_out, true, piece).is_ok();
                        }
                        let mut choice = json!({"index": choice_idx, "delta": {"reasoning_content": piece}, "finish_reason": Value::Null});
                        if want_logprobs {
                            choice["logprobs"] = format_chat_stream_logprobs(true, lps);
                        }
                        let chunk = json!({
                            "id": &req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": &req.model_id,
                            "choices": [choice]
                        });
                        if defer_sse {
                            deferred_chunks.push(chunk);
                            true
                        } else {
                            send_sse_json(stream_out, &chunk).is_ok()
                        }
                    }
                    StreamEvent::Content(piece) => {
                        if tools_active {
                            final_content.push_str(piece);
                        }
                        if !streaming || (piece.is_empty() && (!want_logprobs || lps.is_empty())) {
                            return true;
                        }
                        if let Some(sw) = sw_opt.as_mut() {
                            return sw.write_delta(stream_out, false, piece).is_ok();
                        }
                        let chunk = match req.kind {
                            EndpointKind::Chat => {
                                let mut choice = json!({"index": choice_idx, "delta": {"content": piece}, "finish_reason": Value::Null});
                                if want_logprobs {
                                    choice["logprobs"] = format_chat_stream_logprobs(false, lps);
                                }
                                json!({
                                    "id": &req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": &req.model_id,
                                    "choices": [choice]
                                })
                            }
                            EndpointKind::Completion => {
                                let mut choice = json!({"index": choice_idx, "text": piece, "finish_reason": Value::Null});
                                if want_logprobs {
                                    choice["logprobs"] = format_completion_logprobs(lps, &mut stream_text_offset);
                                }
                                json!({
                                    "id": &req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": &req.model_id,
                                    "choices": [choice]
                                })
                            }
                        };
                        if defer_sse {
                            deferred_chunks.push(chunk);
                            true
                        } else {
                            send_sse_json(stream_out, &chunk).is_ok()
                        }
                    }
                    StreamEvent::ToolCall(tc) => {
                        let call_id = if req.n == 1 { format!("call_{seq}_{stream_tool_idx}") } else { format!("call_{seq}_{choice_idx}_{stream_tool_idx}") };
                        let call_idx = stream_tool_idx;
                        stream_tool_idx += 1;
                        tool_calls_json.push(json!({
                            "id": &call_id,
                            "type": "function",
                            "function": {
                                "name": &tc.name,
                                "arguments": &tc.arguments_json,
                            }
                        }));
                        if !streaming {
                            return true;
                        }
                        let mut choice = json!({
                            "index": choice_idx,
                            "delta": {
                                "tool_calls": [{
                                    "index": call_idx,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments_json,
                                    }
                                }]
                            },
                            "finish_reason": Value::Null
                        });
                        if want_logprobs {
                            choice["logprobs"] = format_chat_stream_logprobs(false, lps);
                        }
                        let chunk = json!({
                            "id": &req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": &req.model_id,
                            "choices": [choice]
                        });
                        if defer_sse {
                            deferred_chunks.push(chunk);
                            true
                        } else {
                            send_sse_json(stream_out, &chunk).is_ok()
                        }
                    }
                }
            };

            let choice_feed = if req.n == 1 { &prompt_ids[cache_hit..] } else { &prompt_ids[split..] };
            let cand_seed = derive_seed(base_seed, choice_idx);
            let mut choice_sample = req.sample;
            choice_sample.seed = Some(cand_seed);
            let mut rng = Rng::new(Some(cand_seed));

            let (res, mut out) = {
                let mut emitter = TokenEmitter::new_with_tools(&self.tok, in_think, &req.stop_seqs, tools_active, |is_reasoning, piece, lps| {
                    tool_parser.push(is_reasoning, piece, lps, |ev, ev_lps| dispatch_event(ev, ev_lps, &mut stream, &mut sse_writer))
                });
                let res = self.eng.generate_with_hook(
                    choice_feed,
                    GenOpts { stops: &self.stops, max_new: req.max_tokens, sample: choice_sample, extras, overlap_single },
                    &mut rng,
                    |g| {
                        if want_prompt_ckpt {
                            saved_ckpt = Some(g.save_checkpoint(prompt_ids.clone(), pending_reuse.take()));
                        }
                    },
                    |tk, lp| emitter.push_with_lp(tk, lp),
                );
                let out = emitter.finish_output();
                (res, out)
            };
            if !out.aborted && !tool_parser.finish(|ev, ev_lps| dispatch_event(ev, ev_lps, &mut stream, &mut sse_writer)) {
                out.aborted = true;
            }

            self.cached_ids.extend_from_slice(&res.committed);
            debug_assert_eq!(self.cached_ids.len(), self.eng.pos());

            prefill_toks_total += res.prefill_toks;
            prefill_dur_total += res.prefill_dur;
            total_gen_toks += res.gen_toks;
            total_gen_dur += res.gen_dur;
            total_rounds += res.turn_rounds;

            let EmitterOutput { reasoning, content, reasoning_lps, content_lps, stopped_by_seq, aborted } = out;
            let final_content = if tools_active { final_content } else { content };
            let base_finish = if stopped_by_seq || res.hit_stop_tok {
                "stop"
            } else if res.gen_toks >= req.max_tokens || res.hit_ctx_limit {
                "length"
            } else {
                "stop"
            };
            let finish_reason = if !tool_calls_json.is_empty() && base_finish == "stop" { "tool_calls" } else { base_finish };
            last_finish_reason = finish_reason;

            if req.response_format.requires_validation()
                && (!req.stream || !aborted)
                && (tool_calls_json.is_empty() || !final_content.trim().is_empty())
                && let Err(msg) = req.response_format.validate_output(&final_content)
            {
                if let Some(c) = multi_gpu_ckpt
                    && self.ckpt_pool.len() < MAX_CHECKPOINTS
                {
                    self.ckpt_pool.push(c);
                }
                if let Some(c) = saved_ckpt {
                    self.checkpoints.push(c);
                } else if let Some(unused) = pending_reuse
                    && self.ckpt_pool.len() < MAX_CHECKPOINTS
                {
                    self.ckpt_pool.push(unused);
                }
                send_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg);
                return;
            }

            if streaming {
                if aborted {
                    any_aborted = true;
                    break;
                }
                let end_chunk = match req.kind {
                    EndpointKind::Chat => {
                        let mut choice = json!({"index": choice_idx, "delta": {}, "finish_reason": finish_reason});
                        if want_logprobs {
                            choice["logprobs"] = Value::Null;
                        }
                        json!({
                            "id": &req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": &req.model_id,
                            "choices": [choice]
                        })
                    }
                    EndpointKind::Completion => {
                        let mut choice = json!({"index": choice_idx, "text": "", "finish_reason": finish_reason});
                        if want_logprobs {
                            choice["logprobs"] = Value::Null;
                        }
                        json!({
                            "id": &req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": &req.model_id,
                            "choices": [choice]
                        })
                    }
                };
                if defer_sse {
                    deferred_chunks.push(end_chunk);
                } else if send_sse_json(&mut stream, &end_chunk).is_err() {
                    any_aborted = true;
                    break;
                }
            } else {
                match req.kind {
                    EndpointKind::Chat => {
                        let content_val = if final_content.is_empty() && !tool_calls_json.is_empty() { Value::Null } else { Value::String(final_content) };
                        let mut msg = json!({"role": "assistant", "content": content_val});
                        if !reasoning.is_empty() {
                            msg["reasoning_content"] = Value::String(reasoning);
                        }
                        if !tool_calls_json.is_empty() {
                            msg["tool_calls"] = Value::Array(tool_calls_json);
                        }
                        let mut choice = json!({"index": choice_idx, "message": msg, "finish_reason": finish_reason});
                        if want_logprobs {
                            choice["logprobs"] = format_chat_choice_logprobs(&content_lps, &reasoning_lps);
                        }
                        choices_out.push(choice);
                    }
                    EndpointKind::Completion => {
                        let mut choice = json!({"index": choice_idx, "text": final_content, "finish_reason": finish_reason});
                        if want_logprobs {
                            choice["logprobs"] = format_completion_logprobs(&content_lps, &mut 0);
                        }
                        choices_out.push(choice);
                    }
                }
            }
        }

        if let Some(c) = saved_ckpt {
            debug_assert!(self.cached_ids.starts_with(&c.ids));
            self.checkpoints.push(c);
        } else if let Some(unused) = pending_reuse
            && self.ckpt_pool.len() < MAX_CHECKPOINTS
        {
            self.ckpt_pool.push(unused);
        }
        if let Some(c) = multi_gpu_ckpt {
            if split >= MIN_PROMPT_CKPT_TOKS && self.checkpoints.len() < MAX_CHECKPOINTS && self.checkpoints.last().is_none_or(|last| last.pos < split) {
                debug_assert!(self.cached_ids.starts_with(&c.ids));
                self.checkpoints.push(c);
            } else if self.ckpt_pool.len() < MAX_CHECKPOINTS {
                self.ckpt_pool.push(c);
            }
        }

        let prompt_tokens = prompt_ids.len();
        let completion_tokens = total_gen_toks;
        let usage = json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        });

        if streaming {
            if !any_aborted {
                let mut flush_ok = true;
                if defer_sse {
                    if start_sse(&mut stream).is_err() {
                        flush_ok = false;
                    } else {
                        for chunk in &deferred_chunks {
                            if send_sse_json(&mut stream, chunk).is_err() {
                                flush_ok = false;
                                break;
                            }
                        }
                    }
                }
                if flush_ok {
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
            let obj = match req.kind {
                EndpointKind::Chat => "chat.completion",
                EndpointKind::Completion => "text_completion",
            };
            let resp = json!({
                "id": &req_id,
                "object": obj,
                "created": created,
                "model": &req.model_id,
                "choices": choices_out,
                "usage": usage
            });
            send_json(&mut stream, 200, "OK", &resp);
        }

        let pf_tps = prefill_toks_total as f64 / prefill_dur_total.as_secs_f64().max(1e-9);
        let gen_tps = total_gen_toks as f64 / total_gen_dur.as_secs_f64().max(1e-9);
        let dfly = if total_rounds > 0 { format!(", τ={:.2}", total_gen_toks as f64 / total_rounds as f64) } else { String::new() };
        let path = match req.kind {
            EndpointKind::Chat => "/v1/chat/completions",
            EndpointKind::Completion => "/v1/completions",
        };
        let cache_str = if cache_hit > 0 { format!("{cache_kind}({cache_hit})") } else { cache_kind.into() };
        eprintln!(
            "POST {path} stream={} n={} sample={} cache={cache_str} prefill={} tok ({pf_tps:.0} tok/s) gen={} tok ({gen_tps:.1} tok/s{dfly}) finish={last_finish_reason} ctx={}/{max_ctx}",
            req.stream,
            req.n,
            req.sample.summary(),
            prefill_toks_total,
            total_gen_toks,
            self.eng.pos(),
        );
    }
}

pub(crate) fn run_server(
    eng: Engine,
    tok: Arc<tokenizers::Tokenizer>,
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
    eprintln!("  GET  /                     (Web チャット UI)");
    eprintln!("  GET  /health");
    eprintln!("  GET  /v1/models");
    eprintln!("  POST /v1/chat/completions");
    eprintln!("  POST /v1/completions");

    struct ConnGuard(Arc<AtomicUsize>);
    impl Drop for ConnGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct AliveGuard(Arc<AtomicBool>);
    impl Drop for AliveGuard {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    let (tx, rx) = mpsc::channel::<Job>();
    let started_at = unix_timestamp();
    let tok_http = Arc::clone(&tok);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let worker_alive = Arc::new(AtomicBool::new(true));
    let worker_alive_http = Arc::clone(&worker_alive);

    // 接続受付・HTTP 解析・トークナイズ・軽量 GET は別スレッドで並列実行し、推論ジョブのみ CUDA スレッド (main) へ直列投入する
    let _ = std::thread::Builder::new().name("http-accept".into()).spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut stream) = conn else { continue };
            let prev = active_conns.fetch_add(1, Ordering::AcqRel);
            if prev >= MAX_CONCURRENT_CONNS {
                active_conns.fetch_sub(1, Ordering::AcqRel);
                send_error(&mut stream, 503, "Service Unavailable", "server_error", "同時接続数が上限に達しています");
                continue;
            }
            let guard = ConnGuard(Arc::clone(&active_conns));
            let tx = tx.clone();
            let effort = default_effort.clone();
            let tok = Arc::clone(&tok_http);
            let alive = Arc::clone(&worker_alive_http);
            let spawn_res = std::thread::Builder::new().name("http-conn".into()).spawn(move || {
                let _guard = guard;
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
                    ("GET", "/" | "/index.html") => {
                        send_html(&mut stream, CHAT_HTML);
                    }
                    ("GET", "/health") => {
                        if !alive.load(Ordering::Acquire) {
                            send_error(&mut stream, 503, "Service Unavailable", "server_error", "推論ワーカーが停止しています");
                            return;
                        }
                        let round6 = |x: f32| ((x as f64) * 1e6).round() / 1e6;
                        send_json(
                            &mut stream,
                            200,
                            "OK",
                            &json!({
                                "status": "ok",
                                "engine": engine_label,
                                "kv_cache": kv_label,
                                "constant_memory": kv_label == "mes",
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
                            match tokenize_job(&tok, parsed, max_ctx, stream) {
                                Ok(job) => {
                                    if let Err(err) = tx.send(job) {
                                        let mut s = err.0.stream;
                                        send_error(&mut s, 500, "Internal Server Error", "server_error", "推論ワーカーに接続できません");
                                    }
                                }
                                Err((mut s, msg)) => send_error(&mut s, 400, "Bad Request", "invalid_request_error", &msg),
                            }
                        }
                        Err(msg) => send_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg),
                    },
                    ("POST", "/v1/completions") => match parse_completion_request(&req.body, default_max_new, max_ctx, default_sample) {
                        Ok(parsed) => {
                            let _ = stream.set_read_timeout(None);
                            match tokenize_job(&tok, parsed, max_ctx, stream) {
                                Ok(job) => {
                                    if let Err(err) = tx.send(job) {
                                        let mut s = err.0.stream;
                                        send_error(&mut s, 500, "Internal Server Error", "server_error", "推論ワーカーに接続できません");
                                    }
                                }
                                Err((mut s, msg)) => send_error(&mut s, 400, "Bad Request", "invalid_request_error", &msg),
                            }
                        }
                        Err(msg) => send_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg),
                    },
                    (_, "/" | "/index.html" | "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/completions") => {
                        send_error(&mut stream, 405, "Method Not Allowed", "invalid_request_error", "許可されていない HTTP メソッドです");
                    }
                    _ => {
                        send_error(&mut stream, 404, "Not Found", "invalid_request_error", "エンドポイントが見つかりません");
                    }
                }
            });
            if spawn_res.is_err() {
                eprintln!("HTTP ワーカースレッドの作成に失敗しました");
            }
        }
    });

    let _alive_guard = AliveGuard(worker_alive);
    let mut state = ServerState { eng, tok, stops: *stops, cached_ids: Vec::new(), checkpoints: Vec::new(), ckpt_pool: Vec::new(), req_seq: AtomicU64::new(0) };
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
    fn read_chunked_body_rejects_overflow_bad_crlf_and_parses_spaced_ext() {
        // 1. Huge chunk size after non-empty body must return PayloadTooLarge, never overflow usize!
        let overflow_raw = format!("4\r\nWiki\r\n{:x}\r\n", usize::MAX);
        let mut cur = io::Cursor::new(overflow_raw.as_bytes());
        assert!(matches!(read_chunked_body(&mut cur), Err(ParseHttpErr::PayloadTooLarge)));

        // 2. Valid RFC 9112 chunk extension with whitespace before ';'
        let ext_raw = b"4 ;ext=1\r\nWiki\r\n0 ;last=true\r\n\r\n";
        let mut cur = io::Cursor::new(&ext_raw[..]);
        assert_eq!(read_chunked_body(&mut cur).unwrap(), b"Wiki");

        // 3. Corrupt chunk terminator (not \r\n) must be rejected
        let bad_crlf = b"4\r\nWikiXX0\r\n\r\n";
        let mut cur = io::Cursor::new(&bad_crlf[..]);
        assert!(matches!(read_chunked_body(&mut cur), Err(ParseHttpErr::BadRequest(_))));

        // 4. Leading '+' in chunk size is not valid hex per RFC 9112
        let plus_size = b"+4\r\nWiki\r\n0\r\n\r\n";
        let mut cur = io::Cursor::new(&plus_size[..]);
        assert!(matches!(read_chunked_body(&mut cur), Err(ParseHttpErr::BadRequest(_))));

        // 5. Overlong chunk-size line without LF must fail cleanly instead of unbounded allocation
        let mut huge_line = vec![b'0'; MAX_HEADER_BYTES + 128];
        huge_line.extend_from_slice(b"\r\n\r\n");
        let mut cur = io::Cursor::new(&huge_line[..]);
        assert!(matches!(read_chunked_body(&mut cur), Err(ParseHttpErr::BadRequest(_))));

        // 6. Missing terminating empty line after 0-chunk must fail
        let mut cur = io::Cursor::new(&b"0\r\n"[..]);
        assert!(matches!(read_chunked_body(&mut cur), Err(ParseHttpErr::BadRequest(_))));

        // 7. Conflicting duplicate Content-Length or signed Content-Length must be rejected
        let send_and_parse = |req_bytes: Vec<u8>| -> Result<HttpRequest, ParseHttpErr> {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let cli = std::thread::spawn(move || {
                let mut c = TcpStream::connect(addr).unwrap();
                let _ = c.write_all(&req_bytes);
                let _ = c.flush();
            });
            let (mut s, _) = listener.accept().unwrap();
            let res = read_http_request(&mut s);
            let _ = cli.join();
            res
        };
        assert!(matches!(
            send_and_parse(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 5\r\n\r\n{}".to_vec()),
            Err(ParseHttpErr::BadRequest(_))
        ));
        assert!(matches!(send_and_parse(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: +2\r\n\r\n{}".to_vec()), Err(ParseHttpErr::BadRequest(_))));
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
        let mut emitter = TokenEmitter::new(&tok, true, &stops, |is_r, piece, _| {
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
        let mut emitter = TokenEmitter::new(&tok, true, &[], |is_r, piece, _| {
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
    fn openai_penalties_logit_bias_response_format_and_logprobs_validation() {
        // 1. presence_penalty / frequency_penalty (-2.0..=2.0)
        assert_eq!(extract_penalty(&json!({}), "presence_penalty").unwrap(), 0.0);
        assert_eq!(extract_penalty(&json!({"presence_penalty": -2.0}), "presence_penalty").unwrap(), -2.0);
        assert_eq!(extract_penalty(&json!({"frequency_penalty": 1.25}), "frequency_penalty").unwrap(), 1.25);
        assert!(extract_penalty(&json!({"presence_penalty": 2.01}), "presence_penalty").is_err());
        assert!(extract_penalty(&json!({"frequency_penalty": -2.5}), "frequency_penalty").is_err());
        assert!(extract_penalty(&json!({"presence_penalty": "0.5"}), "presence_penalty").is_err());

        // 2. logit_bias (0..VOCAB, -100.0..=100.0, zero filtered, sorted by id)
        let lb = extract_logit_bias(&json!({"logit_bias": {"248044": -100.0, "10": 12.5, "5": 0.0}})).unwrap();
        assert_eq!(lb, vec![(10, 12.5), (248044, -100.0)]);
        assert!(extract_logit_bias(&json!({"logit_bias": {"248320": 1.0}})).is_err());
        assert!(extract_logit_bias(&json!({"logit_bias": {"-1": 1.0}})).is_err());
        assert!(extract_logit_bias(&json!({"logit_bias": {"10": 100.1}})).is_err());
        assert!(extract_logit_bias(&json!({"logit_bias": [1, 2]})).is_err());

        // 3. response_format (text / json_object / json_schema)
        assert_eq!(extract_response_format(&json!({})).unwrap(), ResponseFormat::Text);
        assert_eq!(extract_response_format(&json!({"response_format": {"type": "text"}})).unwrap(), ResponseFormat::Text);
        assert_eq!(extract_response_format(&json!({"response_format": {"type": "json_object"}})).unwrap(), ResponseFormat::JsonObject);
        // Missing schema or missing name on json_schema -> HTTP 400 error
        assert!(extract_response_format(&json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}})).is_err());
        assert!(
            extract_response_format(&json!({"response_format": {"type": "json_schema", "json_schema": {"name": "", "schema": {"type": "object"}}}})).is_err()
        );
        assert!(extract_response_format(&json!({"response_format": {"type": "json_schema"}})).is_err());
        assert!(extract_response_format(&json!({"response_format": "json_object"})).is_err());

        // 4. validate_json_object
        assert!(validate_json_object("  {\"answer\": 42, \"ok\": true}\n").is_ok());
        assert!(validate_json_object("[1, 2, 3]").is_err());
        assert!(validate_json_object("\"hello\"").is_err());
        assert!(validate_json_object("{broken").is_err());

        // 5. chat & completion logprobs / top_logprobs (0..=20)
        assert_eq!(extract_chat_logprobs(&json!({})).unwrap(), None);
        assert_eq!(extract_chat_logprobs(&json!({"logprobs": false})).unwrap(), None);
        assert_eq!(extract_chat_logprobs(&json!({"logprobs": true})).unwrap(), Some(0));
        assert_eq!(extract_chat_logprobs(&json!({"logprobs": true, "top_logprobs": 20})).unwrap(), Some(20));
        assert!(extract_chat_logprobs(&json!({"logprobs": false, "top_logprobs": 2})).is_err());
        assert!(extract_chat_logprobs(&json!({"top_logprobs": 1})).is_err());
        assert!(extract_chat_logprobs(&json!({"logprobs": true, "top_logprobs": 21})).is_err());

        assert_eq!(extract_completion_logprobs(&json!({})).unwrap(), None);
        assert_eq!(extract_completion_logprobs(&json!({"logprobs": 5})).unwrap(), Some(5));
        assert_eq!(extract_completion_logprobs(&json!({"logprobs": true, "top_logprobs": 3})).unwrap(), Some(3));
        assert!(extract_completion_logprobs(&json!({"logprobs": 25})).is_err());
    }

    #[test]
    fn bytelevel_decode_token_repr_and_emitter_logprobs_split_cleanly() {
        let path = Path::new("models/compact/tokenizer.json");
        if !path.exists() {
            return;
        }
        let tok = tokenizers::Tokenizer::from_file(path).unwrap();

        // Special tokens >= EOS (248044) return (token_str, None)
        assert_eq!(decode_token_repr(&tok, 248044), ("<|endoftext|>".into(), None));
        assert_eq!(decode_token_repr(&tok, 248068), ("<think>".into(), None));
        assert_eq!(decode_token_repr(&tok, 248069), ("</think>".into(), None));

        // Round-trip raw bytes of arbitrary Japanese + emoji text across ByteLevel BPE tokens
        let sample_text = "日本語と🦀Rust!";
        let enc = tok.encode(sample_text, false).unwrap();
        let mut reconstructed = Vec::new();
        for &id in enc.get_ids() {
            let (repr, bytes) = decode_token_repr(&tok, id);
            assert!(!repr.is_empty());
            reconstructed.extend_from_slice(&bytes.expect("base vocab token must carry bytes"));
        }
        assert_eq!(std::str::from_utf8(&reconstructed).unwrap(), sample_text);

        // TokenEmitter separates reasoning_lps vs content_lps, drops </think> (248069) & stop ("END残り") logprobs
        let stops = vec!["END".to_string()];
        let mut stream_r_lps = Vec::new();
        let mut stream_c_lps = Vec::new();
        let mut emitter = TokenEmitter::new(&tok, true, &stops, |is_r, _piece, lps| {
            if is_r {
                stream_r_lps.extend_from_slice(lps);
            } else {
                stream_c_lps.extend_from_slice(lps);
            }
            true
        });
        let ids = tok.encode("思考中</think>答えは42ですEND残り", false).unwrap();
        for (step, &id) in ids.get_ids().iter().enumerate() {
            let raw = RawTokenLogprob { token_id: id, logprob: -(step as f64) * 0.1 - 0.05, top_candidates: vec![(id, -(step as f64) * 0.1 - 0.05)] };
            if !emitter.push_with_lp(id, Some(raw)) {
                break;
            }
        }
        let out = emitter.finish_output();
        assert!(out.stopped_by_seq && !out.aborted);
        assert_eq!(out.reasoning, "思考中");
        assert_eq!(out.content, "答えは42です");
        assert_eq!(out.reasoning_lps, stream_r_lps);
        assert_eq!(out.content_lps, stream_c_lps);
        // Reconstruct reasoning & content bytes purely from emitted logprobs!
        let r_bytes: Vec<u8> = out.reasoning_lps.iter().flat_map(|lp| lp.chosen.bytes.clone().unwrap_or_default()).collect();
        let c_bytes: Vec<u8> = out.content_lps.iter().flat_map(|lp| lp.chosen.bytes.clone().unwrap_or_default()).collect();
        assert_eq!(std::str::from_utf8(&r_bytes).unwrap(), "思考中");
        assert_eq!(std::str::from_utf8(&c_bytes).unwrap(), "答えは42です");
        assert!(!out.reasoning_lps.iter().chain(&out.content_lps).any(|lp| lp.chosen.id == 248069));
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

    #[test]
    fn sse_delta_writer_emits_single_write_valid_openai_json() {
        struct CountWriter {
            writes: usize,
            buf: Vec<u8>,
        }
        impl Write for CountWriter {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                self.writes += 1;
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut w = CountWriter { writes: 0, buf: Vec::new() };
        let mut sw = SseDeltaWriter::new(EndpointKind::Chat, "chatcmpl-7", 1700000000, "qwen4-35b-a3b");
        sw.write_delta(&mut w, true, "思考\"改行\nテスト").unwrap();
        assert_eq!(w.writes, 1, "each SSE delta must be flushed in a single write_all syscall");
        sw.write_delta(&mut w, false, "答え: 42").unwrap();
        assert_eq!(w.writes, 2);
        // Decode chunked transfer encoding back to SSE events and parse JSON
        w.buf.extend_from_slice(b"0\r\n\r\n");
        let mut cur = io::Cursor::new(&w.buf);
        let decoded = String::from_utf8(read_chunked_body(&mut cur).unwrap()).unwrap();
        let events: Vec<&str> = decoded.split("\n\n").filter(|s| !s.is_empty()).collect();
        assert_eq!(events.len(), 2);
        let v0: Value = serde_json::from_str(events[0].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(v0["id"], "chatcmpl-7");
        assert_eq!(v0["choices"][0]["delta"]["reasoning_content"], "思考\"改行\nテスト");
        assert!(v0["choices"][0]["finish_reason"].is_null());
        let v1: Value = serde_json::from_str(events[1].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(v1["choices"][0]["delta"]["content"], "答え: 42");
    }

    #[test]
    fn prefix_checkpoint_selection_and_invariants() {
        let sys = [1u32, 2, 3, 4];
        let turn1_prompt = [1u32, 2, 3, 4, 10, 11, 12]; // end of Turn 1 prompt (before reasoning)
        let turn1_full = [1u32, 2, 3, 4, 10, 11, 12, 99, 98, 20, 21]; // includes reasoning [99,98] + reply [20,21]
        let ckpts: [&[u32]; 2] = [&sys, &turn1_prompt];

        // 1. Live tail hit when client preserves reasoning_content
        let turn2_with_reason = [1u32, 2, 3, 4, 10, 11, 12, 99, 98, 20, 21, 30, 31];
        assert_eq!(select_prefix_action(&turn2_with_reason, &turn1_full, &ckpts), PrefixAction::LiveTail(turn1_full.len()));

        // 2. OpenAI client strips reasoning_content -> rewinds to deepest matching prompt checkpoint (turn1_prompt)!
        let turn2_stripped = [1u32, 2, 3, 4, 10, 11, 12, 20, 21, 30, 31];
        assert_eq!(select_prefix_action(&turn2_stripped, &turn1_full, &ckpts), PrefixAction::RestoreCheckpoint { idx: 1, pos: turn1_prompt.len() });

        // 3. New user query sharing same system prompt -> rewinds to system checkpoint (idx 0)!
        let new_query_same_sys = [1u32, 2, 3, 4, 50, 51, 52];
        assert_eq!(select_prefix_action(&new_query_same_sys, &turn1_full, &ckpts), PrefixAction::RestoreCheckpoint { idx: 0, pos: sys.len() });

        // 4. Exact prompt retry (prompt == turn1_prompt) cannot hit turn1_prompt (needs >=1 feed token) -> falls back to sys checkpoint
        assert_eq!(select_prefix_action(&turn1_prompt, &turn1_full, &ckpts), PrefixAction::RestoreCheckpoint { idx: 0, pos: sys.len() });

        // 5. Completely unrelated prompt -> FullReset
        let unrelated = [9u32, 8, 7, 6];
        assert_eq!(select_prefix_action(&unrelated, &turn1_full, &ckpts), PrefixAction::FullReset);
    }

    #[test]
    fn extract_n_and_derive_seed_behavior() {
        assert_eq!(extract_n(&json!({})).unwrap(), 1);
        assert_eq!(extract_n(&json!({"n": 1})).unwrap(), 1);
        assert_eq!(extract_n(&json!({"n": 4})).unwrap(), 4);
        assert_eq!(extract_n(&json!({"n": 128})).unwrap(), 128);
        assert!(extract_n(&json!({"n": 0})).is_err());
        assert!(extract_n(&json!({"n": 129})).is_err());
        assert!(extract_n(&json!({"n": "2"})).is_err());

        assert_eq!(derive_seed(42, 0), 42);
        let s1 = derive_seed(42, 1);
        let s2 = derive_seed(42, 2);
        assert_ne!(s1, 42);
        assert_ne!(s1, s2);
        assert_eq!(s1, derive_seed(42, 1));
    }

    #[test]
    fn qwen4_tools_template_reordering_and_tool_choice_validation() {
        let req_body = json!({
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "days": {"type": "integer"}
                            },
                            "required": ["city"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "write_code",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "code": {"type": "string"}
                            }
                        }
                    }
                }
            ]
        });
        let tools = extract_tools(&req_body).unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(extract_tool_choice(&json!({}), &tools).unwrap(), ToolChoice::Auto);
        assert_eq!(extract_tool_choice(&json!({"tool_choice": "none"}), &tools).unwrap(), ToolChoice::None);
        assert_eq!(extract_tool_choice(&json!({"tool_choice": "required"}), &tools).unwrap(), ToolChoice::Required);
        assert_eq!(
            extract_tool_choice(&json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}), &tools).unwrap(),
            ToolChoice::Named("get_weather".into())
        );
        // Unknown function or missing tools -> error
        assert!(extract_tool_choice(&json!({"tool_choice": {"type": "function", "function": {"name": "unknown"}}}), &tools).is_err());
        assert!(extract_tool_choice(&json!({"tool_choice": "required"}), &[]).is_err());

        // Assistant tool_calls + out-of-order tool results must reorder by tool_call_id matching chat_template.jinja!
        let messages = vec![
            json!({"role": "user", "content": "東京と大阪の天気は？"}),
            json!({
                "role": "assistant",
                "reasoning_content": "2都市を調べる",
                "content": null,
                "tool_calls": [
                    {"id": "c_tokyo", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\",\"days\":1}"}},
                    {"id": "c_osaka", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Osaka", "days": 2}}}
                ]
            }),
            // Intentionally reversed order: c_osaka first, c_tokyo second
            json!({"role": "tool", "tool_call_id": "c_osaka", "content": "{\"temp\":18}"}),
            json!({"role": "tool", "tool_call_id": "c_tokyo", "content": "{\"temp\":16}"}),
        ];
        let (rendered, sys_end) = render_chat_messages_with_sys_end(&messages, "low", &tools, &ToolChoice::Auto, &ResponseFormat::Text).unwrap();
        assert!(rendered[..sys_end].contains("# Tools\n\nYou may call one or more functions"));
        assert!(rendered[..sys_end].contains("<tools>\n"));
        assert!(rendered.contains(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n1\n</parameter>\n</function>\n</tool_call>"
        ));
        let idx_tokyo_res = rendered.find("{\"temp\":16}").unwrap();
        let idx_osaka_res = rendered.find("{\"temp\":18}").unwrap();
        assert!(idx_tokyo_res < idx_osaka_res, "tool results must be reordered to match assistant.tool_calls order");
    }

    #[test]
    fn qwen4_tool_stream_parser_handles_schema_types_nested_tags_and_parallel_calls() {
        let tools = extract_tools(&json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "edit_code",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "line": {"type": "integer"},
                            "apply": {"type": "boolean"},
                            "tags": {"type": "array"},
                            "snippet": {"type": "string"}
                        }
                    }
                }
            }]
        }))
        .unwrap();

        let mut parser = ToolStreamParser::new(true, &tools);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<ParsedToolCall> = Vec::new();

        // Streamed chunks: reasoning -> leading newline -> 2 parallel tool calls (including literal `</parameter>` inside snippet!)
        let chunks = [
            (true, "編集プランを考える"),
            (false, "\n"),
            (false, "<tool_"),
            (false, "call>\n<function=edit_code>\n<parameter=id>\n0042\n</parameter>\n"),
            (false, "<parameter=line>\n15\n</parameter>\n<parameter=apply>\ntrue\n</parameter>\n"),
            (false, "<parameter=tags>\n[\"rust\", \"cuda\"]\n</parameter>\n"),
            (false, "<parameter=snippet>\n    let x = \"</parameter> inside code\";\n</parameter>\n</function>\n</tool_call>"),
            (false, "\n<tool_call>{\"name\":\"edit_code\",\"arguments\":{\"id\":\"99\",\"line\":3}}</tool_call>\n"),
        ];
        for (is_r, piece) in chunks {
            assert!(parser.push(is_r, piece, &[], |ev, _| {
                match ev {
                    StreamEvent::Reasoning(s) => reasoning.push_str(s),
                    StreamEvent::Content(s) => content.push_str(s),
                    StreamEvent::ToolCall(tc) => calls.push(tc),
                }
                true
            }));
        }
        parser.finish(|ev, _| {
            match ev {
                StreamEvent::Reasoning(s) => reasoning.push_str(s),
                StreamEvent::Content(s) => content.push_str(s),
                StreamEvent::ToolCall(tc) => calls.push(tc),
            }
            true
        });

        assert_eq!(reasoning, "編集プランを考える");
        assert_eq!(content, "", "pure tool-call turn must not leak surrounding whitespace into content");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "edit_code");
        let a0: Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        // `"id"` is schema-typed as string, so `"0042"` MUST remain a JSON string, while line/apply/tags are typed JSON!
        assert_eq!(a0["id"], json!("0042"));
        assert_eq!(a0["line"], json!(15));
        assert_eq!(a0["apply"], json!(true));
        assert_eq!(a0["tags"], json!(["rust", "cuda"]));
        assert_eq!(a0["snippet"], json!("    let x = \"</parameter> inside code\";"));

        assert_eq!(calls[1].name, "edit_code");
        let a1: Value = serde_json::from_str(&calls[1].arguments_json).unwrap();
        assert_eq!(a1["id"], json!("99"));
        assert_eq!(a1["line"], json!(3));
    }

    #[test]
    fn qwen4_tool_stream_parser_does_not_execute_truncated_tool_call_and_propagates_finish_abort() {
        let tools = extract_tools(&json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "delete_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "confirm": {"type": "boolean"}
                        }
                    }
                }
            }]
        }))
        .unwrap();

        // 1. Truncated right after <function=delete_file>\n (no </function>, no </tool_call>) must NOT emit ToolCall("{}")
        let mut p1 = ToolStreamParser::new(true, &tools);
        let mut content1 = String::new();
        let mut calls1 = Vec::new();
        assert!(p1.push(false, "<tool_call>\n<function=delete_file>\n", &[], |ev, _| {
            match ev {
                StreamEvent::Content(s) => content1.push_str(s),
                StreamEvent::ToolCall(tc) => calls1.push(tc),
                StreamEvent::Reasoning(_) => {}
            }
            true
        }));
        p1.finish(|ev, _| {
            match ev {
                StreamEvent::Content(s) => content1.push_str(s),
                StreamEvent::ToolCall(tc) => calls1.push(tc),
                StreamEvent::Reasoning(_) => {}
            }
            true
        });
        assert!(calls1.is_empty(), "truncated unclosed tool_call must not be executed as a tool call");
        assert_eq!(content1, "<tool_call>\n<function=delete_file>\n");

        // 2. Truncated mid-second-parameter (<param) must NOT emit partial arguments
        let mut p2 = ToolStreamParser::new(true, &tools);
        let mut content2 = String::new();
        let mut calls2 = Vec::new();
        let truncated_mid = "<tool_call>\n<function=delete_file>\n<parameter=path>\n/tmp/x\n</parameter>\n<param";
        assert!(p2.push(false, truncated_mid, &[], |ev, _| {
            match ev {
                StreamEvent::Content(s) => content2.push_str(s),
                StreamEvent::ToolCall(tc) => calls2.push(tc),
                StreamEvent::Reasoning(_) => {}
            }
            true
        }));
        p2.finish(|ev, _| {
            match ev {
                StreamEvent::Content(s) => content2.push_str(s),
                StreamEvent::ToolCall(tc) => calls2.push(tc),
                StreamEvent::Reasoning(_) => {}
            }
            true
        });
        assert!(calls2.is_empty(), "truncated mid-parameter tool_call must not be executed with partial args");
        assert_eq!(content2, truncated_mid);

        // 3. Complete </function> missing only trailing </tool_call> at EOS should still parse cleanly
        let mut p3 = ToolStreamParser::new(true, &tools);
        let mut calls3 = Vec::new();
        assert!(p3.push(false, "<tool_call>\n<function=delete_file>\n<parameter=path>\n/tmp/ok\n</parameter>\n</function>", &[], |ev, _| {
            if let StreamEvent::ToolCall(tc) = ev {
                calls3.push(tc);
            }
            true
        }));
        p3.finish(|ev, _| {
            if let StreamEvent::ToolCall(tc) = ev {
                calls3.push(tc);
            }
            true
        });
        assert_eq!(calls3.len(), 1);
        assert_eq!(calls3[0].name, "delete_file");
        assert_eq!(serde_json::from_str::<Value>(&calls3[0].arguments_json).unwrap()["path"], json!("/tmp/ok"));

        // 4. Closed </tool_call> with trailing truncated <param tag must also be rejected
        assert!(parse_qwen4_tool_call("<function=delete_file>\n<parameter=path>\n/tmp/x\n</parameter>\n<param", &tools).is_none());

        // 5. ToolStreamParser::finish must propagate callback abort (false)
        let mut p4 = ToolStreamParser::new(true, &tools);
        assert!(p4.push(false, "<tool_call>\n<function=delete_file>\n</function>", &[], |_, _| true));
        assert!(!p4.finish(|_, _| false));
    }

    #[test]
    fn json_schema_structured_outputs_validation_and_template_injection() {
        let rf = extract_response_format(&json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "research_summary",
                    "description": "Structured research metadata",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "minLength": 2, "maxLength": 10},
                            "score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "multipleOf": 0.25},
                            "count": {"type": "integer", "exclusiveMinimum": 0},
                            "status": {"type": "string", "enum": ["draft", "published"]},
                            "note": {"type": ["string", "null"]},
                            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3, "uniqueItems": true},
                            "root": {"$ref": "#/$defs/Node"}
                        },
                        "required": ["title", "score", "count", "status", "note", "tags"],
                        "additionalProperties": false,
                        "$defs": {
                            "Node": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string"},
                                    "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                                },
                                "required": ["label", "next"],
                                "additionalProperties": false
                            }
                        }
                    }
                }
            }
        }))
        .unwrap();
        assert!(rf.requires_validation());

        // Valid instance (including Unicode char length, nullable union, and recursive $defs/$ref!)
        let valid = r#"{
            "title": "量子化実験",
            "score": 0.75,
            "count": 3,
            "status": "published",
            "note": null,
            "tags": ["cuda", "sm_120"],
            "root": {"label": "head", "next": {"label": "tail", "next": null}}
        }"#;
        assert!(rf.validate_output(valid).is_ok());

        // Rejects extra property when additionalProperties == false
        let extra_prop = r#"{"title":"実験","score":0.5,"count":1,"status":"draft","note":"ok","tags":["a"],"extra":1}"#;
        assert!(rf.validate_output(extra_prop).is_err());

        // Rejects missing required property
        let missing_req = r#"{"title":"実験","score":0.5,"count":1,"status":"draft","tags":["a"]}"#;
        assert!(rf.validate_output(missing_req).is_err());

        // Rejects enum mismatch, duplicate uniqueItems, and non-multiple score
        assert!(rf.validate_output(r#"{"title":"実験","score":0.5,"count":1,"status":"archived","note":null,"tags":["a"]}"#).is_err());
        assert!(rf.validate_output(r#"{"title":"実験","score":0.5,"count":1,"status":"draft","note":null,"tags":["a","a"]}"#).is_err());
        assert!(rf.validate_output(r#"{"title":"実験","score":0.3,"count":1,"status":"draft","note":null,"tags":["a"]}"#).is_err());

        // Rejects broken $ref or invalid schema type at request parse time
        assert!(
            extract_response_format(&json!({
                "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"$ref": "#/$defs/Missing"}}}
            }))
            .is_err()
        );
        assert!(
            extract_response_format(&json!({
                "response_format": {"type": "json_schema", "json_schema": {"name": "bad_type", "schema": {"type": "float"}}}
            }))
            .is_err()
        );

        // Guard against direct self-referential $ref cycles (`A -> B -> A`) without stack overflow
        let cyclic = extract_response_format(&json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "cycle",
                    "schema": {
                        "$ref": "#/$defs/A",
                        "$defs": {
                            "A": {"$ref": "#/$defs/B"},
                            "B": {"$ref": "#/$defs/A"}
                        }
                    }
                }
            }
        }))
        .unwrap();
        assert!(cyclic.validate_output("{}").is_err());

        // Prompt template injects `# Response Format` inside sys_end boundary for prefix checkpoint reuse
        let msgs = vec![json!({"role": "user", "content": "要約を返して"})];
        let (prompt, sys_end) = render_chat_messages_with_sys_end(&msgs, "low", &[], &ToolChoice::None, &rf).unwrap();
        assert!(prompt[..sys_end].contains("# Response Format"));
        assert!(prompt[..sys_end].contains("<json_schema>"));
        assert!(prompt[..sys_end].contains("research_summary"));
    }

    #[test]
    fn json_schema_numeric_equality_multiple_of_and_additional_items_validation() {
        // 1. JSON Schema numeric equality: 1 == 1.0, 0 == -0.0, nested objects/arrays for const / enum / uniqueItems
        let rf_eq = extract_response_format(&json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "num_eq",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "c": {"const": 1},
                            "e": {"enum": [{"v": 2}, 0]},
                            "u": {"type": "array", "uniqueItems": true}
                        },
                        "required": ["c", "e", "u"]
                    }
                }
            }
        }))
        .unwrap();
        // 1.0 must match const 1, {"v": 2.0} must match enum {"v": 2}
        assert!(rf_eq.validate_output(r#"{"c": 1.0, "e": {"v": 2.0}, "u": [1, 2]}"#).is_ok());
        // [1, 1.0] violates uniqueItems because 1 == 1.0 in JSON Schema
        assert!(rf_eq.validate_output(r#"{"c": 1, "e": 0.0, "u": [1, 1.0]}"#).is_err());
        // Large integer 2^53 + 1 must NOT falsely equal float 2^53
        let rf_big = extract_response_format(&json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "big", "schema": {"const": 9007199254740992.0}}
            }
        }))
        .unwrap();
        assert!(rf_big.validate_output("9007199254740993").is_err());

        // 2. multipleOf: no overflow-to-NaN bypass, no false accept near zero, no false reject on large multiples, exact int check
        let rf_m1 = extract_response_format(&json!({
            "response_format": {"type": "json_schema", "json_schema": {"name": "m1", "schema": {"type": "number", "multipleOf": 1.0}}}
        }))
        .unwrap();
        assert!(rf_m1.validate_output("1e-10").is_err(), "1e-10 is not a multiple of 1.0");

        let rf_m2 = extract_response_format(&json!({
            "response_format": {"type": "json_schema", "json_schema": {"name": "m2", "schema": {"type": "number", "multipleOf": 0.3}}}
        }))
        .unwrap();
        assert!(rf_m2.validate_output("300000000").is_ok(), "3e8 is an exact multiple of 0.3");

        let rf_m3 = extract_response_format(&json!({
            "response_format": {"type": "json_schema", "json_schema": {"name": "m3", "schema": {"type": "number", "multipleOf": 3e-308}}}
        }))
        .unwrap();
        assert!(rf_m3.validate_output("1e308").is_err(), "1e308 is not a multiple of 3e-308 (must not bypass via inf/NaN)");

        let rf_m4 = extract_response_format(&json!({
            "response_format": {"type": "json_schema", "json_schema": {"name": "m4", "schema": {"type": "integer", "multipleOf": 2}}}
        }))
        .unwrap();
        assert!(rf_m4.validate_output("9007199254740993").is_err(), "odd 64-bit integer is not a multiple of 2");

        // 3. validate_schema_node must catch broken $ref inside additionalItems and invalid multipleOf <= 0
        assert!(
            extract_response_format(&json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "bad_add_items",
                        "schema": {"type": "array", "items": [{"type": "string"}], "additionalItems": {"$ref": "#/$defs/Missing"}}
                    }
                }
            }))
            .is_err()
        );
        assert!(
            extract_response_format(&json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bad_mult", "schema": {"type": "number", "multipleOf": 0}}
                }
            }))
            .is_err()
        );
    }

    #[test]
    fn embedded_chat_html_serves_valid_ui_over_http() {
        assert!(CHAT_HTML.contains("<!doctype html>"));
        assert!(CHAT_HTML.contains("<title>qwenling</title>"));
        assert!(CHAT_HTML.contains("/v1/chat/completions"));
        assert!(CHAT_HTML.contains("Qwen4-35B-A3B"));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let req = read_http_request(&mut s).unwrap();
            assert_eq!(req.method, "GET");
            assert_eq!(req.path, "/");
            send_html(&mut s, CHAT_HTML);
        });
        let mut cli = TcpStream::connect(addr).unwrap();
        cli.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
        let mut resp = String::new();
        cli.read_to_string(&mut resp).unwrap();
        srv.join().unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"));
        assert!(resp.contains("<title>qwenling</title>"));
    }

    #[test]
    fn srv1_tool_call_roundtrip_preserves_newlines_and_key_order() {
        let tools = extract_tools(&json!({
            "tools": [{
                "type": "function",
                "function": {"name": "calc", "parameters": {"type": "object", "properties": {"z": {"type": "integer"}, "a": {"type": "object"}}}}
            }]
        }))
        .unwrap();
        let raw_assistant = "<think>r</think>\n<tool_call>\n<function=calc>\n<parameter=z>\n1\n</parameter>\n<parameter=a>\n{\"y\":2,\"x\":3}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=calc>\n<parameter=z>\n4\n</parameter>\n</function>\n</tool_call>";
        let mut p = ToolStreamParser::new(true, &tools);
        let mut calls = Vec::new();
        let mut content = String::new();
        assert!(p.push(false, raw_assistant.strip_prefix("<think>r</think>").unwrap(), &[], |ev, _| {
            match ev {
                StreamEvent::ToolCall(tc) => calls.push(tc),
                StreamEvent::Content(s) => content.push_str(s),
                StreamEvent::Reasoning(_) => {}
            }
            true
        }));
        assert!(p.finish(|_, _| true));
        assert_eq!(content, "");
        assert_eq!(calls.len(), 2);
        let msgs = vec![
            json!({"role": "user", "content": "hi"}),
            json!({
                "role": "assistant",
                "reasoning_content": "r",
                "content": "",
                "tool_calls": calls.iter().enumerate().map(|(i, tc)| json!({
                    "id": format!("c{i}"),
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json}
                })).collect::<Vec<_>>()
            }),
        ];
        let rendered = render_chat_messages_with_sys_end(&msgs, "low", &tools, &ToolChoice::Auto, &ResponseFormat::Text).unwrap().0;
        assert!(rendered.contains(&format!("<|im_start|>assistant\n{raw_assistant}<|im_end|>\n")), "rendered=\n{rendered}");
    }

    #[test]
    fn srv2_chunk_boundary_independence_unregistered_tool_and_stop_inside_tool() {
        let tools = extract_tools(&json!({
            "tools": [{"type": "function", "function": {"name": "ok_fn", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}}]
        }))
        .unwrap();
        let sample = "説明:\n<tool_call>\n<function=ok_fn>\n</function>\n</tool_call>\n<tool_call>\n<function=bad_fn>\n</function>\n</tool_call>";
        let run = |chunks: &[&str]| {
            let mut p = ToolStreamParser::new(true, &tools);
            let mut c = String::new();
            let mut calls = Vec::new();
            for ch in chunks {
                assert!(p.push(false, ch, &[], |ev, _| {
                    match ev {
                        StreamEvent::Content(s) => c.push_str(s),
                        StreamEvent::ToolCall(tc) => calls.push(tc),
                        StreamEvent::Reasoning(_) => {}
                    }
                    true
                }));
            }
            assert!(p.finish(|ev, _| {
                match ev {
                    StreamEvent::Content(s) => c.push_str(s),
                    StreamEvent::ToolCall(tc) => calls.push(tc),
                    StreamEvent::Reasoning(_) => {}
                }
                true
            }));
            (c, calls.into_iter().map(|t| t.name).collect::<Vec<_>>())
        };
        let whole = run(&[sample]);
        let byte_by_byte_owned: Vec<String> = sample.chars().map(|ch| ch.to_string()).collect();
        let byte_by_byte: Vec<&str> = byte_by_byte_owned.iter().map(String::as_str).collect();
        let split = run(&byte_by_byte);
        assert_eq!(whole, split);
        assert_eq!(whole.1, vec!["ok_fn"]);
        assert!(whole.0.starts_with("説明:"));
        assert!(whole.0.contains("<function=bad_fn>"));

        let mut pt = ToolStreamParser::new(true, &tools);
        let mut out_t = String::new();
        assert!(pt.push(false, "<tool_call>", &[], |ev, _| {
            if let StreamEvent::Content(s) = ev {
                out_t.push_str(s);
            }
            true
        }));
        assert!(pt.finish(|ev, _| {
            if let StreamEvent::Content(s) = ev {
                out_t.push_str(s);
            }
            true
        }));
        assert_eq!(out_t, "<tool_call>");

        // Custom stop sequence inside <tool_call> must NOT truncate the tool call, while stop outside must still fire
        use tokenizers::models::bpe::BPE;
        let vocab: tokenizers::models::bpe::Vocab = [("hello".to_string(), 0u32)].into_iter().collect();
        let tok = tokenizers::Tokenizer::new(BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap());
        let stops = vec!["STOP".to_string()];
        let mut tool_calls_seen = Vec::new();
        let mut content_seen = String::new();
        let mut tp = ToolStreamParser::new(true, &tools);
        let mut em = TokenEmitter::new_with_tools(&tok, false, &stops, true, |is_r, piece, lps| {
            tp.push(is_r, piece, lps, |ev, _| {
                match ev {
                    StreamEvent::ToolCall(tc) => tool_calls_seen.push(tc),
                    StreamEvent::Content(s) => content_seen.push_str(s),
                    StreamEvent::Reasoning(_) => {}
                }
                true
            })
        });
        assert!(!em.push_text("<tool_call>\n<function=ok_fn>\n<parameter=code>\na=STOP\n</parameter>\n</function>\n</tool_call>\n完STOP後"));
        let out = em.finish_output();
        assert!(tp.finish(|ev, _| {
            if let StreamEvent::Content(s) = ev {
                content_seen.push_str(s);
            }
            true
        }));
        assert!(out.stopped_by_seq);
        assert_eq!(tool_calls_seen.len(), 1);
        assert!(tool_calls_seen[0].arguments_json.contains("STOP"));
        assert_eq!(content_seen, "\n完");

        // SRV-6: Padding vocab ID (248100) must not lose its TokenLogprob when dec.finish() returns None
        let mut emitted_lps = 0usize;
        let mut em_pad = TokenEmitter::new_with_tools(&tok, false, &[], false, |_is_r, _piece, lps| {
            emitted_lps += lps.len();
            true
        });
        assert!(em_pad.push_with_lp(248100, Some(RawTokenLogprob { token_id: 248100, logprob: -0.5, top_candidates: Vec::new() })));
        let out_pad = em_pad.finish_output();
        assert_eq!(out_pad.content_lps.len(), 1);
        assert_eq!(emitted_lps, 1);
    }

    #[test]
    fn srv4_rejects_te_cl_smuggling_and_unknown_transfer_encoding() {
        let send_and_parse = |req_bytes: Vec<u8>| -> Result<HttpRequest, ParseHttpErr> {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let cli = std::thread::spawn(move || {
                let mut c = TcpStream::connect(addr).unwrap();
                let _ = c.write_all(&req_bytes);
                let _ = c.flush();
            });
            let (mut s, _) = listener.accept().unwrap();
            let res = read_http_request(&mut s);
            let _ = cli.join();
            res
        };
        assert!(matches!(
            send_and_parse(b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}".to_vec()),
            Err(ParseHttpErr::BadRequest(_))
        ));
        assert!(matches!(send_and_parse(b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n".to_vec()), Err(ParseHttpErr::BadRequest(_))));
        assert!(matches!(
            send_and_parse(b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked, gzip\r\n\r\n".to_vec()),
            Err(ParseHttpErr::BadRequest(_))
        ));
    }

    #[test]
    fn srv5_schema_strictness_and_big_integer_multiple_of() {
        assert!(
            extract_response_format(
                &json!({"response_format": {"type": "json_schema", "json_schema": {"name": "u", "schema": {"type": "string", "pattern": "^a$"}}}})
            )
            .is_err()
        );
        assert!(
            extract_response_format(
                &json!({"response_format": {"type": "json_schema", "json_schema": {"name": "f", "schema": {"type": "string", "minLength": 2.5}}}})
            )
            .is_err()
        );
        assert!(
            extract_response_format(
                &json!({"response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "string", "minLength": -1}}}})
            )
            .is_err()
        );
        let rf7 = extract_response_format(
            &json!({"response_format": {"type": "json_schema", "json_schema": {"name": "m7", "schema": {"type": "integer", "multipleOf": 7}}}}),
        )
        .unwrap();
        let ok40 = format!("7{}", "0".repeat(39));
        let ng40 = format!("7{}1", "0".repeat(38));
        assert!(rf7.validate_output(&ok40).is_ok());
        assert!(rf7.validate_output(&ng40).is_err());
    }
}
