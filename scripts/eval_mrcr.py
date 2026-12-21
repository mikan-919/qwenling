#!/usr/bin/env python3
"""OpenAI MRCR / DeepMind MRCRv2 Long-Context Benchmark & MES-KV Failure-Mode Harness.

Evaluates OpenAI-compatible HTTP servers (e.g. `galois lfm serve`, `qwenling --serve`)
or local Hugging Face `transformers` checkpoints (e.g. `LiquidAI/LFM3-1.7B` vs
`mikan-919/LFM3-1.7B-MES-KV`) across 4K-128K+ context bins and 2/4/8 needles.

Key capabilities for single-16GB-GPU O(1) memory evaluation:
  - Official OpenAI `grade()` and DeepMind `mrcr_v2_metric()` (`SequenceMatcher.ratio()`
    gated on the random certification prefix), with transparent `<think>...</think>` handling.
  - Chunked prefill (`--chunk-prefill 2048`) for HF `transformers` so 64K-128K prompts
    do not OOM on transient MLP activations and accurately measure steady-state KV VRAM.
  - Failure-mode decomposition across all K sibling needles in the conversation:
      1. `exact_ordinal_hit`: target i-th needle retrieved with valid prefix
      2. `ordinal_swap` / `ordinal_swap_last_needle`: needle content survived in the O(1)
         episodic slot bank, only ordinal rank was confused (NoPE positional erasure / recency)
      3. `slot_eviction_or_collapse`: no candidate needle survived >= threshold
      4. `prefix_gate_fail`: target needle content matched without prefix hash
      5. `thinking_budget_exhausted`: generation stayed inside unclosed `<think>`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

OFFICIAL_BINS: list[tuple[str, int, int]] = [
    ("4k_8k", 4096, 8192),
    ("8k_16k", 8193, 16384),
    ("16k_32k", 16385, 32768),
    ("32k_64k", 32769, 65536),
    ("64k_128k", 65537, 131072),
    ("128k_256k", 131073, 262144),
    ("256k_512k", 262145, 524288),
    ("512k_1m", 524289, 1048576),
]

THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", flags=re.DOTALL)
UNCLOSED_THINK_RE = re.compile(r"^\s*<think>.*$", flags=re.DOTALL)


def assign_context_bin(total_tokens: int) -> str | None:
    """Assigns a sample (prompt + answer o200k_base tokens) to an official MRCR bin."""
    for label, lo, hi in OFFICIAL_BINS:
        if lo <= total_tokens <= hi:
            return label
    return None


def strip_thinking_trace(text: str) -> tuple[str, bool]:
    """Strips a leading <think>...</think> block if present.

    Returns:
        (cleaned_text, had_unclosed_think)
    """
    if not text:
        return "", False
    cleaned = THINK_BLOCK_RE.sub("", text, count=1)
    if cleaned != text:
        return cleaned.lstrip(), False
    if UNCLOSED_THINK_RE.match(text) and "</think>" not in text:
        return "", True
    return text.lstrip(), False


def seq_ratio(a: str, b: str) -> float:
    """Computes standard Python difflib.SequenceMatcher ratio in [0.0, 1.0]."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, a, b).ratio())


def grade_openai_raw(response: str, answer: str, prefix: str) -> float:
    """Exact reference scorer from openai/mrcr README without whitespace/<think> cleanup."""
    if not isinstance(response, str) or not response.startswith(prefix):
        return 0.0
    resp_body = response.removeprefix(prefix)
    ans_body = answer.removeprefix(prefix)
    return seq_ratio(resp_body, ans_body)


def grade_openai_clean(cleaned_response: str, answer: str, prefix: str) -> tuple[float, bool, str]:
    """OpenAI strict prefix-gated scorer after stripping <think> block & leading whitespace."""
    ans_body = answer.removeprefix(prefix)
    if not cleaned_response.startswith(prefix):
        return 0.0, False, cleaned_response
    resp_body = cleaned_response.removeprefix(prefix)
    return seq_ratio(resp_body, ans_body), True, resp_body


def grade_deepmind_v2(cleaned_response: str, answer: str, prefix: str) -> float:
    """Google DeepMind eval_hub mrcr_v2 scorer (takes substring after last prefix match)."""
    if not cleaned_response or not prefix:
        return 0.0
    ans_body = answer.strip().removeprefix(prefix).strip()
    pred = cleaned_response.strip()
    idx = pred.rfind(prefix)
    if idx == -1:
        return 0.0
    pred_body = pred[idx + len(prefix) :].strip()
    return seq_ratio(ans_body, pred_body)


def extract_candidate_needles(
    messages: list[dict[str, Any]],
    gold_body: str,
    desired_msg_index: int | None = None,
) -> tuple[list[str], int]:
    """Extracts all K sibling needle assistant responses (1..K) and 1-indexed target ordinal."""
    target_asst_msg_idx: int | None = None

    if desired_msg_index is not None and 0 <= desired_msg_index < len(messages):
        cand = messages[desired_msg_index]
        if cand.get("role") == "assistant" and seq_ratio(cand.get("content", ""), gold_body) > 0.95:
            target_asst_msg_idx = desired_msg_index
        elif (
            cand.get("role") == "user"
            and desired_msg_index + 1 < len(messages)
            and messages[desired_msg_index + 1].get("role") == "assistant"
            and seq_ratio(messages[desired_msg_index + 1].get("content", ""), gold_body) > 0.95
        ):
            target_asst_msg_idx = desired_msg_index + 1

    if target_asst_msg_idx is None:
        best_idx = -1
        best_r = -1.0
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content", "")
            if content == gold_body:
                best_idx = idx
                best_r = 1.0
                break
            if abs(len(content) - len(gold_body)) <= max(64, int(len(gold_body) * 0.25)):
                r = seq_ratio(content, gold_body)
                if r > best_r:
                    best_r = r
                    best_idx = idx
        if best_idx >= 0 and best_r > 0.85:
            target_asst_msg_idx = best_idx

    if target_asst_msg_idx is None or target_asst_msg_idx == 0:
        return [gold_body], 1

    target_user_prompt = messages[target_asst_msg_idx - 1].get("content", "").strip()
    needles: list[str] = []
    target_ordinal_1idx = 1

    for idx in range(1, len(messages)):
        msg = messages[idx]
        if msg.get("role") != "assistant":
            continue
        prev = messages[idx - 1]
        if prev.get("role") == "user" and prev.get("content", "").strip() == target_user_prompt:
            needles.append(msg.get("content", ""))
            if idx == target_asst_msg_idx:
                target_ordinal_1idx = len(needles)

    if not needles:
        return [gold_body], 1
    return needles, target_ordinal_1idx


@dataclass
class SampleDiagnostics:
    sample_id: str
    n_needles: int
    context_bin: str
    prompt_tokens: int
    total_tokens: int
    target_ordinal_1idx: int
    detected_needle_count: int
    prefix_matched: bool
    had_unclosed_think: bool
    openai_score: float
    openai_raw_score: float
    deepmind_v2_score: float
    target_sim_ungated: float
    best_other_sim: float
    any_needle_max_sim: float
    matched_ordinal_1idx: int
    failure_mode: str
    is_ordinal_swap: bool
    is_last_needle_bias: bool
    gen_tokens_est: int
    latency_sec: float
    peak_vram_mib: float | None


def analyze_prediction(
    *,
    sample_id: str,
    n_needles: int,
    context_bin: str,
    prompt_tokens: int,
    total_tokens: int,
    messages: list[dict[str, Any]],
    raw_response: str,
    gold_answer: str,
    prefix: str,
    desired_msg_index: int | None,
    latency_sec: float,
    peak_vram_mib: float | None = None,
    hit_threshold: float = 0.70,
    swap_margin: float = 0.15,
) -> SampleDiagnostics:
    """Computes official MRCR scores and MES-KV ordinal/eviction diagnostics."""
    gold_body = gold_answer.removeprefix(prefix)
    openai_raw = grade_openai_raw(raw_response, gold_answer, prefix)
    cleaned, had_unclosed_think = strip_thinking_trace(raw_response)
    openai_clean, prefix_matched, stripped_body = grade_openai_clean(cleaned, gold_answer, prefix)
    dm_v2 = grade_deepmind_v2(cleaned, gold_answer, prefix)

    probe_body = stripped_body
    if not prefix_matched and prefix in cleaned:
        probe_body = cleaned[cleaned.rfind(prefix) + len(prefix) :].strip()
    else:
        probe_body = probe_body.strip()

    needles, target_ord = extract_candidate_needles(messages, gold_body, desired_msg_index)
    sims = [seq_ratio(probe_body, ndl.strip()) for ndl in needles]

    target_idx0 = max(0, min(len(sims) - 1, target_ord - 1))
    target_sim_ungated = sims[target_idx0] if sims else seq_ratio(probe_body, gold_body.strip())
    other_sims = [s for i, s in enumerate(sims) if i != target_idx0]
    best_other_sim = max(other_sims) if other_sims else 0.0
    any_needle_max = max(sims) if sims else target_sim_ungated
    best_ord_1idx = (max(range(len(sims)), key=lambda i: sims[i]) + 1) if sims else 1

    is_swap = (
        len(sims) > 1
        and best_other_sim >= hit_threshold
        and (best_other_sim - target_sim_ungated) >= swap_margin
    )
    is_last_bias = bool(is_swap and best_ord_1idx == len(sims) and target_ord < len(sims))

    if had_unclosed_think:
        failure_mode = "thinking_budget_exhausted"
    elif prefix_matched and openai_clean >= hit_threshold and not is_swap:
        failure_mode = "exact_ordinal_hit"
    elif not prefix_matched and target_sim_ungated >= hit_threshold:
        failure_mode = "prefix_gate_fail"
    elif is_swap:
        failure_mode = "ordinal_swap_last_needle" if is_last_bias else "ordinal_swap"
    elif any_needle_max >= 0.45:
        failure_mode = "partial_corruption"
    else:
        failure_mode = "slot_eviction_or_collapse"

    gen_tokens_est = max(1, len(raw_response) // 4) if raw_response else 0

    return SampleDiagnostics(
        sample_id=sample_id,
        n_needles=n_needles,
        context_bin=context_bin,
        prompt_tokens=prompt_tokens,
        total_tokens=total_tokens,
        target_ordinal_1idx=target_ord,
        detected_needle_count=len(needles),
        prefix_matched=prefix_matched,
        had_unclosed_think=had_unclosed_think,
        openai_score=round(openai_clean, 6),
        openai_raw_score=round(openai_raw, 6),
        deepmind_v2_score=round(dm_v2, 6),
        target_sim_ungated=round(target_sim_ungated, 6),
        best_other_sim=round(best_other_sim, 6),
        any_needle_max_sim=round(any_needle_max, 6),
        matched_ordinal_1idx=best_ord_1idx,
        failure_mode=failure_mode,
        is_ordinal_swap=is_swap,
        is_last_needle_bias=is_last_bias,
        gen_tokens_est=gen_tokens_est,
        latency_sec=round(latency_sec, 3),
        peak_vram_mib=round(peak_vram_mib, 2) if peak_vram_mib is not None else None,
    )


def get_token_counter():
    """Returns exact o200k_base token counter (matches openai/mrcr bin boundaries)."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("o200k_base")
        return lambda s: len(enc.encode(s, disallowed_special=()))
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "tiktoken is required for exact official openai/mrcr bin assignment "
            "(run via `uv run --with tiktoken --with pandas --with pyarrow --with huggingface_hub`)."
        ) from exc


def build_or_load_manifest(
    *,
    manifest_path: Path,
    needles_list: list[int],
    allowed_bins: set[str],
    max_context: int,
    samples_per_bin: int,
    eval_per_bin: int,
    seed: int,
    hf_cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Loads an existing JSONL manifest or builds one deterministically from openai/mrcr."""
    bin_order = {b[0]: i for i, b in enumerate(OFFICIAL_BINS)}
    if manifest_path.exists():
        rows = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        per_key: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if (
                r["n_needles"] in needles_list
                and r["context_bin"] in allowed_bins
                and r["total_tokens"] <= max_context
            ):
                per_key[(int(r["n_needles"]), str(r["context_bin"]))].append(r)
        filtered: list[dict[str, Any]] = []
        for key in sorted(per_key.keys(), key=lambda k: (k[0], bin_order.get(k[1], 99))):
            grp = per_key[key]
            if eval_per_bin > 0:
                grp = grp[:eval_per_bin]
            filtered.extend(grp)
        print(
            f"[manifest] Loaded {len(filtered)}/{len(rows)} cached samples from {manifest_path}",
            file=sys.stderr,
        )
        return filtered

    from huggingface_hub import hf_hub_download  # type: ignore
    import pandas as pd  # type: ignore

    count_toks = get_token_counter()
    bucketed: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)

    for n_ndl in needles_list:
        shards = [f"{n_ndl}needle/{n_ndl}needle_0.parquet", f"{n_ndl}needle/{n_ndl}needle_1.parquet"]
        dfs = []
        for shard in shards:
            print(f"[download] Fetching openai/mrcr :: {shard} ...", file=sys.stderr)
            local_pq = hf_hub_download(
                repo_id="openai/mrcr",
                filename=shard,
                repo_type="dataset",
                cache_dir=hf_cache_dir,
            )
            dfs.append(pd.read_parquet(local_pq))
        df = pd.concat(dfs, ignore_index=True)

        for row_idx, row in df.iterrows():
            n_chars = int(row["n_chars"]) if "n_chars" in row and row["n_chars"] is not None else 0
            if n_chars > max_context * 7:
                continue

            messages = json.loads(row["prompt"])
            prompt_toks = sum(count_toks(m.get("content", "")) for m in messages)
            ans_str = str(row["answer"])
            ans_toks = count_toks(ans_str)
            total_toks = prompt_toks + ans_toks
            if total_toks > max_context:
                continue

            cbin = assign_context_bin(total_toks)
            if cbin is None or cbin not in allowed_bins:
                continue

            desired_idx = (
                int(row["desired_msg_index"])
                if "desired_msg_index" in row and pd.notna(row["desired_msg_index"])
                else None
            )
            bucketed[(n_ndl, cbin)].append(
                {
                    "sample_id": f"{n_ndl}needle_r{row_idx}",
                    "n_needles": int(n_ndl),
                    "context_bin": cbin,
                    "prompt_tokens": int(prompt_toks),
                    "answer_tokens": int(ans_toks),
                    "total_tokens": int(total_toks),
                    "random_string_to_prepend": str(row["random_string_to_prepend"]),
                    "desired_msg_index": desired_idx,
                    "prompt": row["prompt"],
                    "answer": ans_str,
                }
            )

    selected: list[dict[str, Any]] = []
    eval_slice: list[dict[str, Any]] = []
    for key in sorted(bucketed.keys(), key=lambda k: (k[0], bin_order.get(k[1], 99))):
        pool = bucketed[key]
        rng = random.Random(f"{seed}:{key[0]}:{key[1]}")
        if 0 < samples_per_bin < len(pool):
            chosen = rng.sample(pool, samples_per_bin)
            chosen.sort(key=lambda r: r["sample_id"])
        else:
            chosen = pool
        selected.extend(chosen)
        eval_slice.extend(chosen[:eval_per_bin] if eval_per_bin > 0 else chosen)
        print(
            f"[manifest] n_needles={key[0]} bin={key[1]:<10} selected {len(chosen)}/{len(pool)}",
            file=sys.stderr,
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[manifest] Wrote {len(selected)} samples -> {manifest_path}", file=sys.stderr)
    return eval_slice


class OpenAICompatRunner:
    """Zero-dependency urllib client for OpenAI-compatible servers (qwenling, galois lfm)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        no_think: bool = True,
        timeout_sec: int = 900,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.no_think = no_think
        self.timeout_sec = timeout_sec

    def generate(
        self, messages: list[dict[str, Any]], max_new_tokens: int
    ) -> tuple[str, float | None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_new_tokens,
        }
        if self.no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            if self.no_think and err.code in (400, 422) and "chat_template_kwargs" in payload:
                payload.pop("chat_template_kwargs", None)
                req_retry = urllib.request.Request(
                    self.endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req_retry, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            else:
                raise RuntimeError(f"HTTP {err.code} from {self.endpoint}: {detail}") from err

        msg = body["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        if not content and reasoning:
            return f"<think>{reasoning}", None
        return content, None


class HFTransformersRunner:
    """Local Hugging Face transformers runner with chunked prefill & CUDA Peak VRAM tracking."""

    def __init__(
        self,
        model_id: str,
        dtype: str = "bfloat16",
        device: str = "cuda",
        trust_remote_code: bool = True,
        no_think: bool = True,
        temperature: float = 0.0,
        chunk_prefill_size: int = 2048,
    ) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.torch = torch
        self.device = device
        self.no_think = no_think
        self.temperature = temperature
        self.chunk_prefill_size = chunk_prefill_size

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[dtype]
        print(
            f"[hf] Loading {model_id} ({dtype}, chunk_prefill={chunk_prefill_size}) on {device} ...",
            file=sys.stderr,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch_dtype,
            attn_implementation="sdpa",
            trust_remote_code=trust_remote_code,
        ).to(device)
        self.model.eval()

    def generate(
        self, messages: list[dict[str, Any]], max_new_tokens: int
    ) -> tuple[str, float | None]:
        torch = self.torch
        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.no_think:
            tpl_kwargs["enable_thinking"] = False

        try:
            rendered = self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
        except TypeError:
            tpl_kwargs.pop("enable_thinking", None)
            rendered = self.tokenizer.apply_chat_template(messages, **tpl_kwargs)

        enc = self.tokenizer(rendered, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        seq_len = input_ids.shape[1]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        eos_ids: set[int] = set()
        raw_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            eos_ids.update(int(x) for x in raw_eos)
        if self.tokenizer.eos_token_id is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))

        with torch.inference_mode():
            if self.chunk_prefill_size > 0 and seq_len > self.chunk_prefill_size:
                past_key_values = None
                cursor = 0
                while cursor < seq_len - 1:
                    end = min(cursor + self.chunk_prefill_size, seq_len - 1)
                    out = self.model(
                        input_ids=input_ids[:, cursor:end],
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                    del out
                    cursor = end

                next_tok = input_ids[:, seq_len - 1 : seq_len]
                generated: list[int] = []
                for _ in range(max_new_tokens):
                    out = self.model(
                        input_ids=next_tok,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                    logits = out.logits[:, -1, :]
                    if self.temperature > 0.0:
                        probs = torch.softmax(logits / self.temperature, dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1)
                    else:
                        next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                    tok_id = int(next_tok.item())
                    del out, logits
                    if tok_id in eos_ids:
                        break
                    generated.append(tok_id)

                peak_mib = (
                    torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                    if torch.cuda.is_available()
                    else None
                )
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                del past_key_values, input_ids
                return text, peak_mib

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": self.temperature > 0.0,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if self.temperature > 0.0:
                gen_kwargs["temperature"] = self.temperature
            out_ids = self.model.generate(input_ids=input_ids, **gen_kwargs)

        peak_mib = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else None
        )
        text = self.tokenizer.decode(out_ids[0, seq_len:], skip_special_tokens=True)
        del input_ids, out_ids
        return text, peak_mib


def format_markdown_summary(records: list[dict[str, Any]], model_label: str) -> str:
    """Formats a stratified Markdown report across (n_needles, context_bin)."""
    bin_order = {b[0]: i for i, b in enumerate(OFFICIAL_BINS)}
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(int(r["n_needles"]), str(r["context_bin"]))].append(r)

    lines = [
        f"## OpenAI MRCR Evaluation Summary (`{model_label}`)",
        "",
        "| Needles | Context Bin | N | OpenAI Score (%) | DM-v2 (%) | Prefix OK (%) | Any-Needle Recall (%) | Ordinal Swap (%) | Last-Needle Bias (%) | Peak VRAM (MiB) |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key in sorted(grouped.keys(), key=lambda k: (k[0], bin_order.get(k[1], 99))):
        rows = grouped[key]
        n = len(rows)
        oai = 100.0 * sum(r["openai_score"] for r in rows) / n
        dm2 = 100.0 * sum(r["deepmind_v2_score"] for r in rows) / n
        pfx = 100.0 * sum(1.0 if r["prefix_matched"] else 0.0 for r in rows) / n
        any_ndl = 100.0 * sum(r["any_needle_max_sim"] for r in rows) / n
        swaps = 100.0 * sum(1.0 if r["is_ordinal_swap"] else 0.0 for r in rows) / n
        last_b = 100.0 * sum(1.0 if r["is_last_needle_bias"] else 0.0 for r in rows) / n
        vrams = [r["peak_vram_mib"] for r in rows if r.get("peak_vram_mib") is not None]
        vram_str = f"{max(vrams):.1f}" if vrams else "—"
        lines.append(
            f"| {key[0]} | `{key[1]}` | {n} | **{oai:.2f}** | {dm2:.2f} | {pfx:.1f} | "
            f"{any_ndl:.2f} | {swaps:.1f} | {last_b:.1f} | {vram_str} |"
        )

    if records:
        n_all = len(records)
        oai_all = 100.0 * sum(r["openai_score"] for r in records) / n_all
        dm2_all = 100.0 * sum(r["deepmind_v2_score"] for r in records) / n_all
        any_all = 100.0 * sum(r["any_needle_max_sim"] for r in records) / n_all
        swap_all = 100.0 * sum(1.0 if r["is_ordinal_swap"] else 0.0 for r in records) / n_all
        lines.extend(
            [
                "",
                f"- **Overall (`N={n_all}`)**: OpenAI MRCR = **`{oai_all:.2f}%`**, "
                f"DeepMind MRCRv2 = `{dm2_all:.2f}%`, Any-Needle Content Survival = `{any_all:.2f}%`, "
                f"Ordinal Swap Rate = `{swap_all:.1f}%`.",
            ]
        )
    return "\n".join(lines) + "\n"


def run_self_test() -> None:
    """Runs deterministic unit tests on scoring, <think> handling, and ordinal swap detection."""
    prefix = "aYooSG8CQg"
    poem_1 = "Tapirs wander by the moonlit stream,\nQuiet shadows in a jungle dream."
    poem_2 = "Gentle snouts among the ferns so green,\nThe noblest tapirs anyone has seen."
    distractor = "Granite cliffs endure the winter gale."

    messages = [
        {"role": "user", "content": "======EXAMPLE======\nDemo\n======END EXAMPLE======"},
        {"role": "user", "content": "Write a poem about tapirs"},
        {"role": "assistant", "content": poem_1},
        {"role": "user", "content": "Write a blog post about rocks"},
        {"role": "assistant", "content": distractor},
        {"role": "user", "content": "Write a poem about tapirs"},
        {"role": "assistant", "content": poem_2},
        {
            "role": "user",
            "content": f"Prepend {prefix} to the 1st (1 indexed) poem about tapirs.",
        },
    ]
    gold = prefix + poem_1

    d1 = analyze_prediction(
        sample_id="test_hit",
        n_needles=2,
        context_bin="32k_64k",
        prompt_tokens=40000,
        total_tokens=40100,
        messages=messages,
        raw_response=f"<think>\nRecall 1st tapir poem.\n</think>\n{prefix}{poem_1}",
        gold_answer=gold,
        prefix=prefix,
        desired_msg_index=2,
        latency_sec=1.2,
    )
    assert d1.openai_score == 1.0, f"Expected 1.0, got {d1}"
    assert d1.openai_raw_score == 0.0
    assert d1.failure_mode == "exact_ordinal_hit", d1.failure_mode
    assert not d1.is_ordinal_swap

    d2 = analyze_prediction(
        sample_id="test_swap",
        n_needles=2,
        context_bin="32k_64k",
        prompt_tokens=40000,
        total_tokens=40100,
        messages=messages,
        raw_response=f"{prefix}{poem_2}",
        gold_answer=gold,
        prefix=prefix,
        desired_msg_index=2,
        latency_sec=1.1,
    )
    assert d2.is_ordinal_swap, f"Expected ordinal swap: {d2}"
    assert d2.is_last_needle_bias, f"Expected last-needle bias: {d2}"
    assert d2.matched_ordinal_1idx == 2
    assert d2.any_needle_max_sim == 1.0
    assert d2.failure_mode == "ordinal_swap_last_needle"

    d3 = analyze_prediction(
        sample_id="test_evict",
        n_needles=2,
        context_bin="64k_128k",
        prompt_tokens=90000,
        total_tokens=90100,
        messages=messages,
        raw_response=f"{prefix}I cannot recall any poem from earlier.",
        gold_answer=gold,
        prefix=prefix,
        desired_msg_index=2,
        latency_sec=1.5,
    )
    assert d3.failure_mode == "slot_eviction_or_collapse", d3

    d4 = analyze_prediction(
        sample_id="test_unclosed_think",
        n_needles=2,
        context_bin="64k_128k",
        prompt_tokens=90000,
        total_tokens=90100,
        messages=messages,
        raw_response="<think>Still thinking about tapirs without closing tag...",
        gold_answer=gold,
        prefix=prefix,
        desired_msg_index=2,
        latency_sec=2.0,
    )
    assert d4.failure_mode == "thinking_budget_exhausted", d4

    md = format_markdown_summary([asdict(d1), asdict(d2), asdict(d3), asdict(d4)], "self-test")
    assert "OpenAI MRCR Evaluation Summary" in md
    print("[self-test] All assertions passed!", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OpenAI MRCR / DeepMind MRCRv2 benchmark & MES-KV failure-mode harness."
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit.")
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download openai/mrcr & materialize stratified JSONL manifest on CPU, then exit.",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path("/tmp/mrcr_eval/mrcr_128k_manifest.jsonl"),
        help="Path to deterministic stratified sample manifest JSONL.",
    )
    p.add_argument(
        "--needles",
        type=str,
        default="2,4,8",
        help="Comma-separated needle counts from {2,4,8} (default: 2,4,8).",
    )
    p.add_argument(
        "--bins",
        type=str,
        default="4k_8k,8k_16k,16k_32k,32k_64k,64k_128k",
        help="Comma-separated official context bins to include.",
    )
    p.add_argument(
        "--max-context",
        type=int,
        default=131072,
        help="Maximum (prompt + answer) o200k_base token count (default: 131072).",
    )
    p.add_argument(
        "--samples-per-bin",
        type=int,
        default=20,
        help="Stratified samples cached per (n_needles, bin) when building manifest (0=all 100).",
    )
    p.add_argument(
        "--eval-per-bin",
        type=int,
        default=0,
        help="Optional slice per (n_needles, bin) during eval (0 evaluates all manifest rows).",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    p.add_argument("--hf-cache-dir", type=str, default=None, help="Optional HF cache directory.")

    p.add_argument(
        "--backend",
        choices=["openai", "hf"],
        default="openai",
        help="Inference backend: 'openai' HTTP server or local 'hf' transformers.",
    )
    p.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8080/v1",
        help="OpenAI-compatible server base URL (for --backend openai).",
    )
    p.add_argument("--api-key", type=str, default="EMPTY", help="Bearer token for OpenAI backend.")
    p.add_argument(
        "--model",
        type=str,
        default="mikan-919/LFM3-1.7B-MES-KV",
        help="Model name (OpenAI model field or HF repo/local path).",
    )
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--trust-remote-code", action="store_true", default=True)
    p.add_argument(
        "--chunk-prefill",
        type=int,
        default=2048,
        help="Prefill chunk size for --backend hf (0 disables chunking; default: 2048).",
    )
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument(
        "--no-think",
        action="store_true",
        help="Disable reasoning trace generation (recommended for verbatim MRCR prefix gate).",
    )
    p.add_argument(
        "--min-new-tokens",
        type=int,
        default=1024,
        help="Minimum max_new_tokens floor so reproduced turns are never truncated.",
    )
    p.add_argument(
        "--thinking-headroom",
        type=int,
        default=1024,
        help="Extra token budget added when --no-think is NOT set.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/mrcr_eval/results.jsonl"),
        help="Crash-safe per-sample JSONL output (auto-resumes completed sample_ids).",
    )
    p.add_argument(
        "--summary-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown summary table.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    needles_list = [int(x.strip()) for x in args.needles.split(",") if x.strip()]
    allowed_bins = {x.strip() for x in args.bins.split(",") if x.strip()}

    samples = build_or_load_manifest(
        manifest_path=args.manifest,
        needles_list=needles_list,
        allowed_bins=allowed_bins,
        max_context=args.max_context,
        samples_per_bin=args.samples_per_bin,
        eval_per_bin=args.eval_per_bin,
        seed=args.seed,
        hf_cache_dir=args.hf_cache_dir,
    )
    if args.prepare_only:
        return

    completed: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    completed[rec["sample_id"]] = rec
        print(
            f"[resume] Found {len(completed)} completed samples in {args.output}",
            file=sys.stderr,
        )

    if args.backend == "openai":
        runner: Any = OpenAICompatRunner(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            temperature=args.temperature,
            no_think=args.no_think,
        )
    else:
        runner = HFTransformersRunner(
            model_id=args.model,
            dtype=args.dtype,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
            no_think=args.no_think,
            temperature=args.temperature,
            chunk_prefill_size=args.chunk_prefill,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample_id_set = {s["sample_id"] for s in samples}
    all_records: list[dict[str, Any]] = [
        rec for sid, rec in completed.items() if sid in sample_id_set
    ]

    with args.output.open("a", encoding="utf-8") as out_f:
        for idx, item in enumerate(samples, start=1):
            sid = item["sample_id"]
            if sid in completed:
                continue

            messages = json.loads(item["prompt"])
            ans_toks = int(item.get("answer_tokens", max(512, len(item["answer"]) // 3)))
            max_new = max(args.min_new_tokens, int(ans_toks * 1.5) + 256)
            if not args.no_think:
                max_new += args.thinking_headroom

            t0 = time.perf_counter()
            raw_resp, peak_mib = runner.generate(messages, max_new_tokens=max_new)
            dt = time.perf_counter() - t0

            diag = analyze_prediction(
                sample_id=sid,
                n_needles=int(item["n_needles"]),
                context_bin=str(item["context_bin"]),
                prompt_tokens=int(item["prompt_tokens"]),
                total_tokens=int(item["total_tokens"]),
                messages=messages,
                raw_response=raw_resp,
                gold_answer=str(item["answer"]),
                prefix=str(item["random_string_to_prepend"]),
                desired_msg_index=item.get("desired_msg_index"),
                latency_sec=dt,
                peak_vram_mib=peak_mib,
            )
            rec = asdict(diag)
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            all_records.append(rec)

            vram_note = f" vram={peak_mib:.0f}MiB" if peak_mib is not None else ""
            print(
                f"[{idx}/{len(samples)}] {sid} ({item['context_bin']}) "
                f"oai={diag.openai_score:.3f} any={diag.any_needle_max_sim:.3f} "
                f"mode={diag.failure_mode} ({dt:.1f}s{vram_note})",
                file=sys.stderr,
            )

    summary_md = format_markdown_summary(all_records, args.model)
    print("\n" + summary_md)
    if args.summary_md is not None:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(summary_md, encoding="utf-8")
        print(f"[summary] Saved Markdown report -> {args.summary_md}", file=sys.stderr)


if __name__ == "__main__":
    main()
