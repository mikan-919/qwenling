//! OpenAI 互換 HTTP API サーバーモード (外部クレート追加なし・std::net + serde_json のみ)。
//!
//! 対応エンドポイント:
//!   GET  /health               稼働確認・エンジン情報
//!   GET  /v1/models            モデル一覧
//!   POST /v1/chat/completions  OpenAI 互換チャット補完 (SSE / reasoning_content / stop / penalties / logit_bias / response_format / logprobs 対応)
//!   POST /v1/completions       テキスト補完 (SSE / stop / penalties / logit_bias / response_format / logprobs 対応)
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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DEFAULT_MODEL_ID: &str = "qwen4-35b-a3b";
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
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

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, ParseHttpErr> {
    let mut reader = BufReader::new(&mut *stream);
    let mut line = String::with_capacity(256);
    let n = reader.read_line(&mut line).map_err(|_| ParseHttpErr::Closed)?;
    if n == 0 {
        return Err(ParseHttpErr::Closed);
    }
    let mut header_bytes = n;
    let mut parts = line.trim_end_matches(['\r', '\n']).split_whitespace();
    let method = parts.next().ok_or(ParseHttpErr::BadRequest("空のリクエスト行"))?.to_ascii_uppercase();
    let raw_target = parts.next().ok_or(ParseHttpErr::BadRequest("パスがありません"))?;
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut expect_continue = false;

    loop {
        line.clear();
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResponseFormat {
    Text,
    JsonObject,
}

fn extract_response_format(body: &Value) -> Result<ResponseFormat, String> {
    match body.get("response_format") {
        None | Some(Value::Null) => Ok(ResponseFormat::Text),
        Some(Value::Object(map)) => match map.get("type").and_then(Value::as_str) {
            Some("text") => Ok(ResponseFormat::Text),
            Some("json_object") => Ok(ResponseFormat::JsonObject),
            Some("json_schema") => Err("response_format の json_schema は未対応です (type は text または json_object を指定してください)".into()),
            Some(other) => Err(format!("未対応の response_format.type: {other} (text または json_object を指定してください)")),
            None => Err("response_format に type がありません".into()),
        },
        _ => Err("response_format はオブジェクトで指定してください".into()),
    }
}

fn validate_json_object(text: &str) -> Result<(), String> {
    match serde_json::from_str::<Value>(text.trim()) {
        Ok(Value::Object(_)) => Ok(()),
        Ok(_) => Err("response_format=json_object が指定されましたが、出力が JSON オブジェクトではありません".into()),
        Err(e) => Err(format!("response_format=json_object が指定されましたが、出力が有効な JSON ではありません: {e}")),
    }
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
static GPT2_CHAR_TO_BYTE: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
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
fn render_chat_messages_with_sys_end(messages: &[Value], effort: &str) -> Result<(String, usize), String> {
    if messages.is_empty() {
        return Err("messages は 1 件以上必要です".into());
    }
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
    let mut sys_end = s.len();
    let mut in_leading_sys = true;
    for msg in messages {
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
                s.push_str(&format!("<|im_start|>assistant\n<think>{reasoning}</think>{body}<|im_end|>\n"));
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
    render_chat_messages_with_sys_end(messages, effort).map(|(s, _)| s)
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
    max_tokens: usize,
    sample: SampleConfig,
    presence_penalty: f32,
    frequency_penalty: f32,
    logit_bias: Vec<(u32, f32)>,
    response_format: ResponseFormat,
    top_logprobs: Option<usize>,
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
    let max_tokens = extract_max_tokens(&v, default_max, max_ctx)?;
    let sample = extract_sampling(&v, default_sample)?;
    let presence_penalty = extract_penalty(&v, "presence_penalty")?;
    let frequency_penalty = extract_penalty(&v, "frequency_penalty")?;
    let logit_bias = extract_logit_bias(&v)?;
    let response_format = extract_response_format(&v)?;
    let top_logprobs = extract_chat_logprobs(&v)?;
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let stop_seqs = extract_stop_seqs(&v)?;
    let (prompt_text, sys_prefix_bytes) = render_chat_messages_with_sys_end(messages, &effort)?;
    Ok(InferenceRequest {
        kind: EndpointKind::Chat,
        model_id,
        prompt_text,
        sys_prefix_bytes,
        effort,
        max_tokens,
        sample,
        presence_penalty,
        frequency_penalty,
        logit_bias,
        response_format,
        top_logprobs,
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
        max_tokens,
        sample,
        presence_penalty,
        frequency_penalty,
        logit_bias,
        response_format,
        top_logprobs,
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
    fn new(tok: &'a tokenizers::Tokenizer, in_think: bool, stop_seqs: &'a [String], on_delta: F) -> Self {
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
        if delta.is_empty() {
            return true;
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

    fn push_content_with_lps(&mut self, delta: &str, batch_lps: Vec<TokenLogprob>) -> bool {
        if delta.is_empty() {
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
            if let Some(rel) = self.st.content_buf[search_from..].find(seq.as_str()) {
                let pos = search_from + rel;
                earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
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
            if let Some(tail) = self.st.dec.finish() {
                let _ = self.push_text_with_lps(&tail, pending);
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
        let want_logprobs = req.top_logprobs.is_some();
        let defer_sse = req.stream && req.response_format == ResponseFormat::JsonObject;
        let mut deferred_chunks: Vec<Value> = Vec::new();

        if req.stream {
            if !defer_sse && start_sse(&mut stream).is_err() {
                return;
            }
            if matches!(req.kind, EndpointKind::Chat) {
                let mut first_choice = json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null});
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
                    return;
                }
            }
        }

        let streaming = req.stream;
        let use_fast_sse = streaming && !defer_sse && !want_logprobs;
        let mut sse_writer = use_fast_sse.then(|| SseDeltaWriter::new(req.kind, &req_id, created, &req.model_id));
        let mut stream_text_offset = 0usize;
        let mut emitter = TokenEmitter::new(&self.tok, in_think, &req.stop_seqs, |is_reasoning, piece, lps| {
            if !streaming || (piece.is_empty() && (!want_logprobs || lps.is_empty())) {
                return true;
            }
            if let Some(sw) = sse_writer.as_mut() {
                return sw.write_delta(&mut stream, is_reasoning, piece).is_ok();
            }
            let chunk = match req.kind {
                EndpointKind::Chat => {
                    let delta = if is_reasoning { json!({"reasoning_content": piece}) } else { json!({"content": piece}) };
                    let mut choice = json!({"index": 0, "delta": delta, "finish_reason": Value::Null});
                    if want_logprobs {
                        choice["logprobs"] = format_chat_stream_logprobs(is_reasoning, lps);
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
                    let mut choice = json!({"index": 0, "text": piece, "finish_reason": Value::Null});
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
                send_sse_json(&mut stream, &chunk).is_ok()
            }
        });

        // Prefill 直後 (生成トークン確定前) にプロンプト末尾チェックポイントを保存するためのスロットを事前確保
        let want_prompt_ckpt =
            matches!(self.eng, Engine::Gpu(_)) && prompt_ids.len() >= MIN_PROMPT_CKPT_TOKS && self.checkpoints.last().is_none_or(|c| c.pos < prompt_ids.len());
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

        let extras = SamplingExtras {
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            logit_bias: &req.logit_bias,
            top_logprobs: req.top_logprobs,
        };
        let mut rng = Rng::new(req.sample.seed);
        let overlap_single = req.stop_seqs.is_empty() && !extras.needs_exact_logits();
        let res = self.eng.generate_with_hook(
            feed_ids,
            GenOpts { stops: &self.stops, max_new: req.max_tokens, sample: req.sample, extras, overlap_single },
            &mut rng,
            |g| {
                if want_prompt_ckpt {
                    saved_ckpt = Some(g.save_checkpoint(prompt_ids.clone(), pending_reuse.take()));
                }
            },
            |tk, lp| emitter.push_with_lp(tk, lp),
        );
        self.cached_ids.extend_from_slice(&res.committed);
        debug_assert_eq!(self.cached_ids.len(), self.eng.pos());
        if let Some(c) = saved_ckpt {
            debug_assert!(self.cached_ids.starts_with(&c.ids));
            self.checkpoints.push(c);
        } else if let Some(unused) = pending_reuse
            && self.ckpt_pool.len() < MAX_CHECKPOINTS
        {
            self.ckpt_pool.push(unused);
        }

        let EmitterOutput { reasoning, content, reasoning_lps, content_lps, stopped_by_seq, aborted } = emitter.finish_output();
        let finish_reason = if stopped_by_seq || res.hit_stop_tok {
            "stop"
        } else if res.gen_toks >= req.max_tokens || res.hit_ctx_limit {
            "length"
        } else {
            "stop"
        };

        if req.response_format == ResponseFormat::JsonObject
            && (!req.stream || !aborted)
            && let Err(msg) = validate_json_object(&content)
        {
            send_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }

        let prompt_tokens = prompt_ids.len();
        let completion_tokens = res.gen_toks;
        let usage = json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        });

        if req.stream {
            if !aborted {
                if defer_sse {
                    if start_sse(&mut stream).is_err() {
                        return;
                    }
                    for chunk in &deferred_chunks {
                        if send_sse_json(&mut stream, chunk).is_err() {
                            return;
                        }
                    }
                }
                let end_chunk = match req.kind {
                    EndpointKind::Chat => {
                        let mut choice = json!({"index": 0, "delta": {}, "finish_reason": finish_reason});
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
                        let mut choice = json!({"index": 0, "text": "", "finish_reason": finish_reason});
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
                    let mut choice = json!({"index": 0, "message": msg, "finish_reason": finish_reason});
                    if want_logprobs {
                        choice["logprobs"] = format_chat_choice_logprobs(&content_lps, &reasoning_lps);
                    }
                    json!({
                        "id": &req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": &req.model_id,
                        "choices": [choice],
                        "usage": usage
                    })
                }
                EndpointKind::Completion => {
                    let mut choice = json!({"index": 0, "text": content, "finish_reason": finish_reason});
                    if want_logprobs {
                        choice["logprobs"] = format_completion_logprobs(&content_lps, &mut 0);
                    }
                    json!({
                        "id": &req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": &req.model_id,
                        "choices": [choice],
                        "usage": usage
                    })
                }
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
        let cache_str = if cache_hit > 0 { format!("{cache_kind}({cache_hit})") } else { cache_kind.into() };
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
    eprintln!("  GET  /health");
    eprintln!("  GET  /v1/models");
    eprintln!("  POST /v1/chat/completions");
    eprintln!("  POST /v1/completions");

    let (tx, rx) = mpsc::channel::<Job>();
    let started_at = unix_timestamp();
    let tok_http = Arc::clone(&tok);

    // 接続受付・HTTP 解析・トークナイズ・軽量 GET は別スレッドで並列実行し、推論ジョブのみ CUDA スレッド (main) へ直列投入する
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut stream) = conn else { continue };
            let tx = tx.clone();
            let effort = default_effort.clone();
            let tok = Arc::clone(&tok_http);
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
                            match tokenize_job(&tok, parsed, max_ctx, stream) {
                                Ok(job) => {
                                    let _ = tx.send(job);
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
                                    let _ = tx.send(job);
                                }
                                Err((mut s, msg)) => send_error(&mut s, 400, "Bad Request", "invalid_request_error", &msg),
                            }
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

        // 3. response_format (text / json_object, explicit HTTP 400 error on json_schema)
        assert_eq!(extract_response_format(&json!({})).unwrap(), ResponseFormat::Text);
        assert_eq!(extract_response_format(&json!({"response_format": {"type": "text"}})).unwrap(), ResponseFormat::Text);
        assert_eq!(extract_response_format(&json!({"response_format": {"type": "json_object"}})).unwrap(), ResponseFormat::JsonObject);
        let schema_err = extract_response_format(&json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}));
        assert!(schema_err.is_err());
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
}
