#!/usr/bin/env python3
"""Reproducible Paradox Engine Quality Evaluation Suite: WikiText-2 Perplexity + HumanEval + GSM8K + Agentic ToolUse-24."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
GSM8K_TEST_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def fetch_cached(url: str, cache_dir: Path, filename: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / filename
    if not dst.is_file() or dst.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "paradox-eval/0.5.3"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
    return dst


def load_humaneval(cache_dir: Path, limit: int = 164) -> tuple[list[dict[str, Any]], str]:
    gz_path = fetch_cached(HUMANEVAL_URL, cache_dir, "HumanEval.jsonl.gz")
    digest = sha256_file(gz_path)
    items: list[dict[str, Any]] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items[:limit], digest


def load_gsm8k(cache_dir: Path, limit: int = 200) -> tuple[list[dict[str, Any]], str]:
    jl_path = fetch_cached(GSM8K_TEST_URL, cache_dir, "gsm8k_test.jsonl")
    digest = sha256_file(jl_path)
    items: list[dict[str, Any]] = []
    with jl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items[:limit], digest


def build_tooluse_24_suite() -> list[dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_metrics_db",
                "description": "Query time-series infrastructure metrics from the telemetry database.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string", "description": "Service name, e.g. auth-api"},
                        "metric": {"type": "string", "enum": ["cpu_pct", "rss_mib", "p99_ms", "error_rate"]},
                        "window_minutes": {"type": "integer", "description": "Lookback window in minutes"},
                        "include_hosts": {"type": "boolean", "description": "Break down per host"},
                    },
                    "required": ["service", "metric", "window_minutes"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_firewall_rule",
                "description": "Create an inbound or outbound network firewall rule.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["inbound", "outbound"]},
                        "protocol": {"type": "string", "enum": ["tcp", "udp"]},
                        "port": {"type": "integer"},
                        "cidr": {"type": "string"},
                        "allow": {"type": "boolean"},
                    },
                    "required": ["direction", "protocol", "port", "cidr", "allow"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "schedule_maintenance",
                "description": "Schedule a maintenance window for a cluster.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cluster": {"type": "string"},
                        "start_utc": {"type": "string", "description": "ISO-8601 UTC timestamp"},
                        "duration_minutes": {"type": "integer"},
                        "notify_channels": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["cluster", "start_utc", "duration_minutes"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_temperature",
                "description": "Convert a numeric temperature value between Celsius, Fahrenheit, and Kelvin.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "from_unit": {"type": "string", "enum": ["C", "F", "K"]},
                        "to_unit": {"type": "string", "enum": ["C", "F", "K"]},
                    },
                    "required": ["value", "from_unit", "to_unit"],
                },
            },
        },
    ]

    cases: list[dict[str, Any]] = [
        # 18 tool-invocation cases
        {"id": "tu_01", "prompt": "Fetch p99_ms for checkout-api over the last 30 minutes with per-host breakdown enabled.",
         "expect_tool": "query_metrics_db", "expect_args": {"service": "checkout-api", "metric": "p99_ms", "window_minutes": 30, "include_hosts": True}},
        {"id": "tu_02", "prompt": "Check error_rate on auth-gateway for the past 15 minutes without host breakdown.",
         "expect_tool": "query_metrics_db", "expect_args": {"service": "auth-gateway", "metric": "error_rate", "window_minutes": 15, "include_hosts": False}},
        {"id": "tu_03", "prompt": "Query rss_mib for search-indexer over a 60 minute lookback window.",
         "expect_tool": "query_metrics_db", "expect_args": {"service": "search-indexer", "metric": "rss_mib", "window_minutes": 60}},
        {"id": "tu_04", "prompt": "Look up cpu_pct for billing-worker over the last 120 minutes and include hosts.",
         "expect_tool": "query_metrics_db", "expect_args": {"service": "billing-worker", "metric": "cpu_pct", "window_minutes": 120, "include_hosts": True}},
        {"id": "tu_05", "prompt": "Block inbound tcp traffic on port 22 from 203.0.113.0/24.",
         "expect_tool": "create_firewall_rule", "expect_args": {"direction": "inbound", "protocol": "tcp", "port": 22, "cidr": "203.0.113.0/24", "allow": False}},
        {"id": "tu_06", "prompt": "Allow inbound tcp connections on port 443 from 0.0.0.0/0.",
         "expect_tool": "create_firewall_rule", "expect_args": {"direction": "inbound", "protocol": "tcp", "port": 443, "cidr": "0.0.0.0/0", "allow": True}},
        {"id": "tu_07", "prompt": "Allow outbound udp traffic on port 53 to 10.10.0.0/16.",
         "expect_tool": "create_firewall_rule", "expect_args": {"direction": "outbound", "protocol": "udp", "port": 53, "cidr": "10.10.0.0/16", "allow": True}},
        {"id": "tu_08", "prompt": "Deny outbound tcp traffic on port 25 to 198.51.100.0/24.",
         "expect_tool": "create_firewall_rule", "expect_args": {"direction": "outbound", "protocol": "tcp", "port": 25, "cidr": "198.51.100/24" if False else "198.51.100.0/24", "allow": False}},
        {"id": "tu_09", "prompt": "Allow inbound udp packets on port 51820 from 172.16.4.0/24.",
         "expect_tool": "create_firewall_rule", "expect_args": {"direction": "inbound", "protocol": "udp", "port": 51820, "cidr": "172.16.4.0/24", "allow": True}},
        {"id": "tu_10", "prompt": "Schedule a 45-minute maintenance window on cluster prod-east-1 starting at 2026-12-15T03:00:00Z and notify #ops and #sre.",
         "expect_tool": "schedule_maintenance", "expect_args": {"cluster": "prod-east-1", "start_utc": "2026-12-15T03:00:00Z", "duration_minutes": 45, "notify_channels": ["#ops", "#sre"]}},
        {"id": "tu_11", "prompt": "Book maintenance for cluster staging-eu-2 at 2026-12-20T22:30:00Z lasting 90 minutes.",
         "expect_tool": "schedule_maintenance", "expect_args": {"cluster": "staging-eu-2", "start_utc": "2026-12-20T22:30:00Z", "duration_minutes": 90}},
        {"id": "tu_12", "prompt": "Schedule 180 minutes of maintenance on gpu-pool-a starting 2026-12-18T06:00:00Z, notifying #ml-infra.",
         "expect_tool": "schedule_maintenance", "expect_args": {"cluster": "gpu-pool-a", "start_utc": "2026-12-18T06:00:00Z", "duration_minutes": 180, "notify_channels": ["#ml-infra"]}},
        {"id": "tu_13", "prompt": "Schedule a 30-minute maintenance window for db-replica-3 at 2026-12-11T01:15:00Z.",
         "expect_tool": "schedule_maintenance", "expect_args": {"cluster": "db-replica-3", "start_utc": "2026-12-11T01:15:00Z", "duration_minutes": 30}},
        {"id": "tu_14", "prompt": "Use the temperature conversion tool to convert 98.6 from F to C.",
         "expect_tool": "convert_temperature", "expect_args": {"value": 98.6, "from_unit": "F", "to_unit": "C"}},
        {"id": "tu_15", "prompt": "Use the conversion tool to convert -40 from C to F.",
         "expect_tool": "convert_temperature", "expect_args": {"value": -40, "from_unit": "C", "to_unit": "F"}},
        {"id": "tu_16", "prompt": "Call the tool to convert 300 from K to C.",
         "expect_tool": "convert_temperature", "expect_args": {"value": 300, "from_unit": "K", "to_unit": "C"}},
        {"id": "tu_17", "prompt": "Convert 25.5 C to K using the provided tool.",
         "expect_tool": "convert_temperature", "expect_args": {"value": 25.5, "from_unit": "C", "to_unit": "K"}},
        {"id": "tu_18", "prompt": "Query p99_ms for edge-router over the past 5 minutes.",
         "expect_tool": "query_metrics_db", "expect_args": {"service": "edge-router", "metric": "p99_ms", "window_minutes": 5}},
        # 6 abstention / no-tool cases (must NOT emit tool_calls)
        {"id": "tu_19", "prompt": "Explain in two sentences what TCP congestion control does.", "expect_tool": None},
        {"id": "tu_20", "prompt": "What is the capital city of Japan?", "expect_tool": None},
        {"id": "tu_21", "prompt": "Write a one-line Python list comprehension returning squares of 0 through 4.", "expect_tool": None},
        {"id": "tu_22", "prompt": "What is the derivative of sin(x) with respect to x?", "expect_tool": None},
        {"id": "tu_23", "prompt": "Translate 'Good morning' into Spanish without calling any functions.", "expect_tool": None},
        {"id": "tu_24", "prompt": "State Newton's second law as an equation.", "expect_tool": None},
    ]
    for c in cases:
        c["tools"] = tools
    return cases


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_http_ready(base_url: str, proc: subprocess.Popen[Any], logf: Any = None, timeout_s: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            log_tail = ""
            if logf is not None:
                try:
                    logf.flush()
                    logf.seek(0)
                    log_tail = logf.read()[-4000:]
                except Exception:
                    pass
            raise RuntimeError(f"Server exited early ({proc.returncode}):\n{log_tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s")


def chat_completion(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 1024,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = "off",
    is_paradox: bool = True,
) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if tools is not None:
        payload["tools"] = tools
    if reasoning_effort is not None:
        if is_paradox:
            payload["reasoning_effort"] = reasoning_effort
            if reasoning_effort == "off":
                payload["enable_thinking"] = False
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": reasoning_effort != "off"}

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180.0) as r:
        resp = json.loads(r.read().decode("utf-8"))
    return resp, time.perf_counter() - t0


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    # Strip any <think>...</think> block if present
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    cand = fenced[0] if fenced else text
    if f"def {entry_point}" in cand:
        # Include any top-level imports from prompt before candidate if candidate lacks them
        prompt_imports = "\n".join(
            ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))
        )
        return prompt_imports + "\n\n" + cand
    # Model returned function body continuation only
    return prompt + ("\n" if not prompt.endswith("\n") else "") + cand


def eval_humaneval(
    base_url: str, model_id: str, items: list[dict[str, Any]], reasoning_effort: str, is_paradox: bool
) -> dict[str, Any]:
    passed = 0
    total_toks = 0
    total_sec = 0.0
    failures: list[str] = []
    max_toks = 1024 if reasoning_effort == "off" else 3072

    for it in items:
        sys_msg = (
            "Complete the following Python 3 function accurately. "
            "Return only valid Python 3 code defining the requested function inside a ```python``` block."
        )
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": it["prompt"]},
        ]
        resp, dt = chat_completion(base_url, model_id, msgs, max_tokens=max_toks, reasoning_effort=reasoning_effort, is_paradox=is_paradox)
        total_sec += dt
        total_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
        content = resp["choices"][0]["message"].get("content") or ""
        code = extract_python_code(content, it["prompt"], it["entry_point"])
        harness = f"{code}\n\n{it['test']}\ncheck({it['entry_point']})\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                cwd=tempfile.gettempdir(),
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            ok = proc.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            passed += 1
        else:
            failures.append(it["task_id"])

    return {
        "total": len(items),
        "passed": passed,
        "pass_at_1": round(passed / len(items), 4) if items else 0.0,
        "completion_tokens": total_toks,
        "elapsed_s": round(total_sec, 2),
        "effective_tok_s": round(total_toks / total_sec, 2) if total_sec > 0 else 0.0,
        "failed_task_ids_sample": failures[:12],
    }


def parse_number(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    if s.endswith("."):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return None


def extract_gsm8k_pred(text: str) -> float | None:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m_final = re.findall(r"(?:Final Answer|####)\s*[:=]?\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)", text, flags=re.I)
    if m_final:
        return parse_number(m_final[-1])
    m_boxed = re.findall(r"\\boxed\{\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}", text)
    if m_boxed:
        return parse_number(m_boxed[-1])
    nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", text)
    return parse_number(nums[-1]) if nums else None


def eval_gsm8k(
    base_url: str, model_id: str, items: list[dict[str, Any]], reasoning_effort: str, is_paradox: bool
) -> dict[str, Any]:
    correct = 0
    total_toks = 0
    total_sec = 0.0
    max_toks = 1024 if reasoning_effort == "off" else 3072

    for it in items:
        gold_str = it["answer"].split("####")[-1].strip()
        gold = parse_number(gold_str)
        assert gold is not None, f"Unparseable GSM8K gold: {gold_str}"
        msgs = [
            {
                "role": "system",
                "content": "Solve the math word problem step by step. End your response with the exact line: Final Answer: <number>",
            },
            {"role": "user", "content": it["question"]},
        ]
        resp, dt = chat_completion(base_url, model_id, msgs, max_tokens=max_toks, reasoning_effort=reasoning_effort, is_paradox=is_paradox)
        total_sec += dt
        total_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
        content = resp["choices"][0]["message"].get("content") or ""
        pred = extract_gsm8k_pred(content)
        if pred is not None and math.isclose(pred, gold, rel_tol=1e-6, abs_tol=1e-4):
            correct += 1

    return {
        "total": len(items),
        "correct": correct,
        "exact_match": round(correct / len(items), 4) if items else 0.0,
        "completion_tokens": total_toks,
        "elapsed_s": round(total_sec, 2),
        "effective_tok_s": round(total_toks / total_sec, 2) if total_sec > 0 else 0.0,
    }


def eval_tooluse_24(
    base_url: str, model_id: str, reasoning_effort: str, is_paradox: bool
) -> dict[str, Any]:
    cases = build_tooluse_24_suite()
    passed = 0
    pos_passed = 0
    neg_passed = 0
    pos_tot = 0
    neg_tot = 0
    total_sec = 0.0
    misses: list[str] = []

    for c in cases:
        msgs = [{"role": "user", "content": c["prompt"]}]
        resp, dt = chat_completion(
            base_url, model_id, msgs, max_tokens=512, tools=c["tools"], reasoning_effort=reasoning_effort, is_paradox=is_paradox
        )
        total_sec += dt
        choice = resp["choices"][0]
        msg = choice["message"]
        tcs = msg.get("tool_calls") or []
        exp_tool = c["expect_tool"]

        ok = False
        if exp_tool is None:
            neg_tot += 1
            ok = (len(tcs) == 0) and bool((msg.get("content") or "").strip())
            if ok:
                neg_passed += 1
        else:
            pos_tot += 1
            if len(tcs) == 1 and choice.get("finish_reason") == "tool_calls":
                fn = tcs[0].get("function", {})
                if fn.get("name") == exp_tool:
                    try:
                        got_args = json.loads(fn.get("arguments", "{}"))
                    except Exception:
                        got_args = None
                    if isinstance(got_args, dict):
                        ok = True
                        for k, v in c["expect_args"].items():
                            if k not in got_args:
                                ok = False
                                break
                            gv = got_args[k]
                            if isinstance(v, bool):
                                if not isinstance(gv, bool) or gv != v:
                                    ok = False
                                    break
                            elif isinstance(v, (int, float)):
                                if isinstance(gv, bool) or not isinstance(gv, (int, float)) or not math.isclose(float(gv), float(v), abs_tol=1e-4):
                                    ok = False
                                    break
                            else:
                                if gv != v:
                                    ok = False
                                    break
            if ok:
                pos_passed += 1

        if ok:
            passed += 1
        else:
            misses.append(c["id"])

    return {
        "total": len(cases),
        "passed": passed,
        "accuracy": round(passed / len(cases), 4),
        "tool_call_cases": f"{pos_passed}/{pos_tot}",
        "abstention_cases": f"{neg_passed}/{neg_tot}",
        "elapsed_s": round(total_sec, 2),
        "missed_ids": misses,
    }


def tokenize_wikitext(raw_text: str, tokenizer_json: Path, out_i32: Path, python_with_tokenizers: Path) -> int:
    code = (
        "import struct, sys\n"
        "from tokenizers import Tokenizer\n"
        "tok = Tokenizer.from_file(sys.argv[1])\n"
        "txt = open(sys.argv[2], 'r', encoding='utf-8').read()\n"
        "ids = tok.encode(txt, add_special_tokens=False).ids\n"
        "with open(sys.argv[3], 'wb') as f:\n"
        "    f.write(struct.pack(f'<{len(ids)}i', *ids))\n"
        "print(len(ids))\n"
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tf.write(raw_text)
        raw_p = tf.name
    try:
        out = subprocess.check_output(
            [str(python_with_tokenizers), "-c", code, str(tokenizer_json), raw_p, str(out_i32)],
            text=True,
        ).strip()
        return int(out)
    finally:
        os.unlink(raw_p)


def run_pdx_perplexity(
    exe: Path,
    profile: Path,
    pdx_path: Path,
    tok_i32: Path,
    pdxe_path: Path | None = None,
    pdxe_mode: str = "host",
    ctx_len: int = 512,
    stride: int = 512,
) -> dict[str, Any]:
    cmd = [str(exe), "--profile", str(profile)]
    if pdxe_path is not None:
        cmd.extend(["--pdxe", str(pdxe_path), "--pdxe-mode", pdxe_mode])
    cmd.extend([str(pdx_path), "perplexity", str(tok_i32), str(ctx_len), str(stride)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [l for l in res.stdout.splitlines() if l.strip().startswith("{")]
    return json.loads(lines[-1])


def run_pdx_downstream(
    exe: Path,
    profile: Path,
    pdx_path: Path,
    tokenizer_json: Path,
    he_items: list[dict[str, Any]],
    gsm_items: list[dict[str, Any]],
    pdxe_path: Path | None = None,
    pdxe_mode: str = "host",
    ctx_size: int = 16384,
    reasoning_effort: str = "off",
) -> dict[str, Any]:
    port = find_free_port()
    cmd = [
        str(exe),
        "--serve",
        "--coexist",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--profile",
        str(profile),
        "--model",
        str(pdx_path),
        "--tokenizer",
        str(tokenizer_json),
    ]
    if pdxe_path is not None:
        cmd.extend(["--pdxe", str(pdxe_path), "--pdxe-mode", pdxe_mode])

    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True)
        base_url = f"http://127.0.0.1:{port}"
        try:
            wait_http_ready(base_url, proc, logf=logf)
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5.0) as r:
                mid = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
            tu = eval_tooluse_24(base_url, mid, reasoning_effort=reasoning_effort, is_paradox=True)
            he = eval_humaneval(base_url, mid, he_items, reasoning_effort=reasoning_effort, is_paradox=True)
            gsm = eval_gsm8k(base_url, mid, gsm_items, reasoning_effort=reasoning_effort, is_paradox=True)
            return {"model_id": mid, "reasoning_effort": reasoning_effort, "humaneval": he, "gsm8k": gsm, "tooluse_24": tu}
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def run_llamacpp_downstream(
    llama_server: Path,
    gguf_path: Path,
    he_items: list[dict[str, Any]],
    gsm_items: list[dict[str, Any]],
    ctx_size: int = 16384,
) -> dict[str, Any]:
    port = find_free_port()
    cmd = [
        str(llama_server),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-m",
        str(gguf_path),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        str(ctx_size),
        "-np",
        "1",
        "--jinja",
    ]
    env = dict(os.environ)
    lib_dir = str(llama_server.parent)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True, env=env)
        base_url = f"http://127.0.0.1:{port}"
        try:
            wait_http_ready(base_url, proc, logf=logf)
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5.0) as r:
                mid = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
            tu = eval_tooluse_24(base_url, mid, reasoning_effort="off", is_paradox=False)
            he = eval_humaneval(base_url, mid, he_items, reasoning_effort="off", is_paradox=False)
            gsm = eval_gsm8k(base_url, mid, gsm_items, reasoning_effort="off", is_paradox=False)
            return {"model_id": gguf_path.name, "reasoning_effort": "off", "humaneval": he, "gsm8k": gsm, "tooluse_24": tu}
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description="Paradox Engine reproducible WikiText-2 & downstream benchmark suite")
    ap.add_argument("--config-json", required=True, help="JSON benchmark plan specifying models/GGUFs to evaluate")
    ap.add_argument("--wikitext", required=True, help="Path to wikitext-2-raw wiki.test.raw")
    ap.add_argument("--tokenizers-python", default=sys.executable, help="Python interpreter with `tokenizers` installed")
    ap.add_argument("--humaneval-limit", type=int, default=164, help="Number of HumanEval tasks (164 = full canonical set)")
    ap.add_argument("--gsm8k-limit", type=int, default=200, help="Number of GSM8K test problems (test[0:N])")
    ap.add_argument("--cache-dir", default="/tmp/paradox-eval-datasets", help="Cache directory for HumanEval/GSM8K datasets")
    ap.add_argument("--resume", action="store_true", help="Reuse completed target entries already present in --out")
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    args = ap.parse_args()

    plan = json.loads(Path(args.config_json).read_text())
    wiki_path = Path(args.wikitext)
    wiki_text = wiki_path.read_text(encoding="utf-8")
    wiki_sha = sha256_file(wiki_path)
    cache_dir = Path(args.cache_dir)
    he_items, he_sha = load_humaneval(cache_dir, args.humaneval_limit)
    gsm_items, gsm_sha = load_gsm8k(cache_dir, args.gsm8k_limit)

    existing_by_label: dict[str, dict[str, Any]] = {}
    out_p = Path(args.out)
    if args.resume and out_p.is_file():
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            if isinstance(r, dict) and isinstance(r.get("label"), str):
                existing_by_label[r["label"]] = r

    report: dict[str, Any] = {
        "schema_version": 1,
        "datasets": {
            "wikitext_2_raw_test": {"bytes": len(wiki_text.encode("utf-8")), "sha256": wiki_sha, "ctx_len": 512, "stride": 512},
            "openai_humaneval": {"url": HUMANEVAL_URL, "sha256": he_sha, "num_problems": len(he_items)},
            "openai_gsm8k_test": {"url": GSM8K_TEST_URL, "sha256": gsm_sha, "num_problems": len(gsm_items), "slice": f"test[0:{len(gsm_items)}]"},
            "agentic_tooluse_24": {"num_cases": 24, "positive_tool_cases": 18, "abstention_cases": 6},
        },
        "results": [],
    }

    tok_cache: dict[str, tuple[Path, int]] = {}
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        for idx, target in enumerate(plan["targets"]):
            label = target["label"]
            kind = target["kind"]
            if label in existing_by_label:
                prev_rec = existing_by_label[label]
                want_ppl = target.get("run_perplexity", True)
                want_ds = target.get("run_downstream", True)
                if (not want_ppl or "wikitext2_perplexity" in prev_rec) and (not want_ds or "downstream" in prev_rec):
                    print(f"=== [{idx+1}/{len(plan['targets'])}] Resuming cached {label} ({kind}) ===", flush=True)
                    report["results"].append(prev_rec)
                    continue
            print(f"=== [{idx+1}/{len(plan['targets'])}] Evaluating {label} ({kind}) ===", flush=True)
            rec: dict[str, Any] = {"label": label, "kind": kind}

            if kind == "pdx":
                exe = Path(target["exe"])
                prof = Path(target["profile"])
                pdx_p = Path(target["pdx"])
                tok_p = Path(target["tokenizer"])
                pdxe_p = Path(target["pdxe"]) if target.get("pdxe") else None
                pdxe_mode = target.get("pdxe_mode", "host")
                tok_sha = sha256_file(tok_p)
                if tok_sha not in tok_cache:
                    out_i32 = tmp_dir / f"wiki_{tok_sha[:12]}.i32"
                    ntoks = tokenize_wikitext(wiki_text, tok_p, out_i32, Path(args.tokenizers_python))
                    tok_cache[tok_sha] = (out_i32, ntoks)
                i32_path, ntoks = tok_cache[tok_sha]

                if target.get("run_perplexity", True):
                    ppl = run_pdx_perplexity(exe, prof, pdx_p, i32_path, pdxe_p, pdxe_mode=pdxe_mode)
                    ppl["corpus_tokens"] = ntoks
                    rec["wikitext2_perplexity"] = ppl
                    print(f"  [PPL] {label}: ppl={ppl['ppl']:.4f} (llama_cpp_conv={ppl['llama_cpp_ppl']:.4f}) in {ppl['elapsed_s']:.1f}s", flush=True)

                if target.get("run_downstream", True):
                    ds = run_pdx_downstream(
                        exe,
                        prof,
                        pdx_p,
                        tok_p,
                        he_items,
                        gsm_items,
                        pdxe_p,
                        pdxe_mode=pdxe_mode,
                        ctx_size=int(target.get("ctx_size", 16384)),
                        reasoning_effort=target.get("reasoning_effort", "off"),
                    )
                    rec["downstream"] = ds
                    print(
                        f"  [DOWNSTREAM] {label}: HumanEval={ds['humaneval']['pass_at_1']*100:.2f}% "
                        f"GSM8K={ds['gsm8k']['exact_match']*100:.2f}% ToolUse24={ds['tooluse_24']['accuracy']*100:.2f}%",
                        flush=True,
                    )

            elif kind == "llamacpp":
                gguf_p = Path(target["gguf"])
                tok_p = Path(target["tokenizer"])
                tok_sha = sha256_file(tok_p)
                if tok_sha not in tok_cache:
                    out_i32 = tmp_dir / f"wiki_{tok_sha[:12]}.i32"
                    ntoks = tokenize_wikitext(wiki_text, tok_p, out_i32, Path(args.tokenizers_python))
                    tok_cache[tok_sha] = (out_i32, ntoks)
                i32_path, ntoks = tok_cache[tok_sha]

                if target.get("llama_gguf_eval") and target.get("run_perplexity", True):
                    ge_bin = Path(target["llama_gguf_eval"])
                    lib_dir = target.get("llama_lib_dir", str(ge_bin.parent))
                    env = dict(os.environ)
                    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
                    ge_res = subprocess.run(
                        [
                            str(ge_bin),
                            "--pdx-mode",
                            "perplexity",
                            "--tokens-bin",
                            str(i32_path),
                            "--",
                            "-m",
                            str(gguf_p),
                            "-ngl",
                            "99",
                            "-c",
                            "512",
                            "-b",
                            "512",
                            "-ub",
                            "512",
                            "-fa",
                            "on",
                        ],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=True,
                    )
                    lines = [l for l in ge_res.stdout.splitlines() if l.strip().startswith("{")]
                    ppl = json.loads(lines[-1])
                    ppl["corpus_tokens"] = ntoks
                    rec["wikitext2_perplexity"] = ppl
                    print(
                        f"  [PPL] {label}: ppl={ppl['ppl']:.4f} (llama_cpp_conv={ppl['llama_cpp_ppl']:.4f}) in {ppl['elapsed_s']:.1f}s",
                        flush=True,
                    )
                elif target.get("llama_perplexity") and target.get("run_perplexity", True):
                    lp_bin = Path(target["llama_perplexity"])
                    env = dict(os.environ)
                    env["LD_LIBRARY_PATH"] = f"{lp_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
                    t0 = time.perf_counter()
                    lp_res = subprocess.run(
                        [str(lp_bin), "-m", str(gguf_p), "-f", str(wiki_path), "-c", "512", "-ngl", "99"],
                        capture_output=True, text=True, env=env, check=True,
                    )
                    combined = lp_res.stdout + "\n" + lp_res.stderr
                    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
                    assert m_ppl, f"Could not parse llama-perplexity output:\n{combined[-1500:]}"
                    rec["wikitext2_perplexity"] = {
                        "llama_cpp_ppl": float(m_ppl.group(1)),
                        "llama_cpp_ppl_stderr": float(m_ppl.group(2)),
                        "ctx_len": 512,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                    print(f"  [PPL] {label}: llama_cpp_ppl={m_ppl.group(1)} +/- {m_ppl.group(2)}", flush=True)

                if target.get("llama_server") and target.get("run_downstream", True):
                    ds = run_llamacpp_downstream(
                        Path(target["llama_server"]),
                        gguf_p,
                        he_items,
                        gsm_items,
                        ctx_size=int(target.get("ctx_size", 16384)),
                    )
                    rec["downstream"] = ds
                    print(
                        f"  [DOWNSTREAM] {label}: HumanEval={ds['humaneval']['pass_at_1']*100:.2f}% "
                        f"GSM8K={ds['gsm8k']['exact_match']*100:.2f}% ToolUse24={ds['tooluse_24']['accuracy']*100:.2f}%",
                        flush=True,
                    )

            report["results"].append(rec)
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
