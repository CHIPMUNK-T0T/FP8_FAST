#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT_DIR / "benchmark_suite.json"
DEFAULT_RESULTS_ROOT = ROOT_DIR / "benchmark_results"


@dataclass
class ServerRun:
    suite_id: str
    role: str
    kv_variant_id: str
    model_id: str
    port: int
    log_path: Path
    startup_gpu_delta_mb: int
    model_loading_gib: float | None


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_model_pair(path: Path) -> tuple[str, dict[str, str]]:
    pair_name = ""
    roles: dict[str, str] = {}
    current_role: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("pair_name:"):
            pair_name = line.split(":", 1)[1].strip().strip('"')
            continue
        role_match = re.match(r'-\s*role:\s*"([^"]+)"', line)
        if role_match:
            current_role = role_match.group(1)
            continue
        model_match = re.match(r'model_id:\s*"([^"]+)"', line)
        if model_match and current_role:
            roles[current_role] = model_match.group(1)
            current_role = None
    if not roles:
        raise ValueError(f"Failed to parse model pair file: {path}")
    return pair_name, roles


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_gpu_memory_used_mb() -> int:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(output.strip().splitlines()[0].strip())


def wait_http_ready(base_url: str, timeout_sec: int, process: subprocess.Popen[str]) -> None:
    deadline = time.time() + timeout_sec
    last_error = ""
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {process.returncode}")
        try:
            req = urllib.request.Request(f"{base_url}/v1/models", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for server readiness: {last_error}")


def extract_model_loading_gib(log_path: Path) -> float | None:
    pattern = re.compile(r"Model loading took ([0-9.]+) GiB memory")
    if not log_path.exists():
        return None
    matches = pattern.findall(log_path.read_text(encoding="utf-8", errors="ignore"))
    if not matches:
        return None
    return float(matches[-1])


def start_server(
    *,
    suite_id: str,
    role: str,
    kv_variant_id: str,
    model_id: str,
    dtype: str,
    kv_cache_dtype: str,
    port: int,
    server_cfg: dict[str, Any],
    logs_dir: Path,
) -> tuple[subprocess.Popen[str], ServerRun]:
    log_path = logs_dir / f"{suite_id}__{role}__{kv_variant_id}.log"
    before_mb = get_gpu_memory_used_mb()
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        server_cfg["host"],
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(server_cfg["tensor_parallel_size"]),
        "--gpu-memory-utilization",
        str(server_cfg["gpu_memory_utilization"]),
        "--max-model-len",
        str(server_cfg["max_model_len"]),
        "--kv-cache-dtype",
        kv_cache_dtype,
        "--performance-mode",
        server_cfg["performance_mode"],
        f"-O{server_cfg['optimization_level']}",
    ]
    if dtype and dtype != "auto":
        cmd.extend(["--dtype", dtype])
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    log_file = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    base_url = f"http://{server_cfg['host']}:{port}"
    try:
        wait_http_ready(base_url, int(server_cfg["startup_timeout_sec"]), process)
    except Exception:
        log_file.flush()
        log_file.close()
        raise
    after_mb = get_gpu_memory_used_mb()
    log_file.flush()
    model_loading_gib = extract_model_loading_gib(log_path)
    server_run = ServerRun(
        suite_id=suite_id,
        role=role,
        kv_variant_id=kv_variant_id,
        model_id=model_id,
        port=port,
        log_path=log_path,
        startup_gpu_delta_mb=after_mb - before_mb,
        model_loading_gib=model_loading_gib,
    )
    return process, server_run


def stop_server(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            process.wait(timeout=15)


def image_to_data_url(image_path: Path) -> str:
    ext = image_path.suffix.lower().lstrip(".") or "png"
    mime = "image/png" if ext == "png" else f"image/{ext}"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_messages(task_type: str, prompt: str, image_data_url: str | None) -> list[dict[str, Any]]:
    if task_type == "text":
        return [{"role": "user", "content": prompt}]
    if task_type == "image":
        if not image_data_url:
            raise ValueError("image_data_url is required for image tasks")
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ]
    raise ValueError(f"Unsupported task type: {task_type}")


def extract_delta_text(chunk: dict[str, Any]) -> str:
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta", {})
    content = delta.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return ""


def stream_chat_completion(
    *,
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    timeout_sec: int,
) -> tuple[str, float | None, float]:
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started_at = time.perf_counter()
    first_token_at: float | None = None
    fragments: list[str] = []

    with urllib.request.urlopen(request, timeout=timeout_sec) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta_text = extract_delta_text(chunk)
            if delta_text:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                fragments.append(delta_text)

    finished_at = time.perf_counter()
    ttft_ms = None if first_token_at is None else (first_token_at - started_at) * 1000.0
    e2e_ms = (finished_at - started_at) * 1000.0
    return "".join(fragments), ttft_ms, e2e_ms


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        if record["status"] != "ok":
            continue
        key = (record["suite_id"], record["variant_id"], record["task_id"])
        grouped.setdefault(key, []).append(record)

    summaries: list[dict[str, Any]] = []
    for (suite_id, variant_id, task_id), items in sorted(grouped.items()):
        ttfts = [item["ttft_ms"] for item in items if item["ttft_ms"] is not None]
        tps_values = [item["tps"] for item in items if item["tps"] is not None]
        chars_values = [item["output_chars"] for item in items]
        tokens_values = [item["output_tokens"] for item in items]
        first = items[0]
        summaries.append(
            {
                "suite_id": suite_id,
                "variant_id": variant_id,
                "task_id": task_id,
                "model_id": first["model_id"],
                "runs": len(items),
                "target_chars": first["target_chars"],
                "max_tokens": first["max_tokens"],
                "model_loading_gib": first["model_loading_gib"],
                "startup_gpu_delta_mb": first["startup_gpu_delta_mb"],
                "ttft_ms_mean": round(statistics.mean(ttfts), 3) if ttfts else None,
                "ttft_ms_median": round(statistics.median(ttfts), 3) if ttfts else None,
                "ttft_ms_stdev": round(statistics.stdev(ttfts), 3) if len(ttfts) > 1 else 0.0 if ttfts else None,
                "tps_mean": round(statistics.mean(tps_values), 3) if tps_values else None,
                "tps_median": round(statistics.median(tps_values), 3) if tps_values else None,
                "tps_stdev": round(statistics.stdev(tps_values), 3) if len(tps_values) > 1 else 0.0 if tps_values else None,
                "output_chars_mean": round(statistics.mean(chars_values), 3),
                "output_tokens_mean": round(statistics.mean(tokens_values), 3),
            }
        )
    return summaries


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run blog-friendly vLLM benchmarks.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--only-suite", action="append", default=[])
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_json(config_path)
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = args.results_root.resolve() / run_stamp
    logs_dir = results_dir / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "started_at_utc": utc_now(),
        "config_path": str(config_path),
        "root_dir": str(ROOT_DIR),
        "results_dir": str(results_dir),
        "python": sys.version,
        "runs_per_case": config["runs_per_case"],
        "warmup_requests": config["warmup_requests"],
        "server": config["server"],
    }
    write_json(results_dir / "manifest.json", manifest)

    raw_records: list[dict[str, Any]] = []
    server_runs: list[dict[str, Any]] = []
    port = int(config["server"]["base_port"])

    suites = config["suites"]
    if args.only_suite:
        suites = [suite for suite in suites if suite["suite_id"] in set(args.only_suite)]

    for suite in suites:
        suite_id = suite["suite_id"]
        pair_name, model_roles = parse_model_pair((ROOT_DIR / suite["pair_file"]).resolve())
        suite_server_cfg = dict(config["server"])
        suite_server_cfg.update(suite.get("server_overrides", {}))
        image_data_url = None
        if suite["task_type"] == "image":
            image_data_url = image_to_data_url((ROOT_DIR / suite["image_path"]).resolve())

        for role, model_id in model_roles.items():
            role_cfg = suite["roles"][role]
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

            for kv_variant in config["kv_cache_variants"]:
                variant_id = f"{role}__{kv_variant['id']}"
                process = None
                server_run = None
                try:
                    process, server_run = start_server(
                        suite_id=suite_id,
                        role=role,
                        kv_variant_id=kv_variant["id"],
                        model_id=model_id,
                        dtype=role_cfg.get("dtype", "auto"),
                        kv_cache_dtype=kv_variant["kv_cache_dtype"],
                        port=port,
                        server_cfg=suite_server_cfg,
                        logs_dir=logs_dir,
                    )
                    server_runs.append(
                        {
                            "suite_id": suite_id,
                            "pair_name": pair_name,
                            "role": role,
                            "variant_id": variant_id,
                            "model_id": model_id,
                            "port": port,
                            "log_path": str(server_run.log_path),
                            "startup_gpu_delta_mb": server_run.startup_gpu_delta_mb,
                            "model_loading_gib": server_run.model_loading_gib,
                        }
                    )

                    base_url = f"http://{config['server']['host']}:{port}"

                    # One warmup request per server variant to reduce first-run noise.
                    warmup_task = suite["tasks"][0]
                    warmup_messages = build_messages(suite["task_type"], warmup_task["prompt"], image_data_url)
                    try:
                        stream_chat_completion(
                            base_url=base_url,
                            model_id=model_id,
                            messages=warmup_messages,
                            max_tokens=min(64, int(warmup_task["max_tokens"])),
                            temperature=0.2,
                            timeout_sec=600,
                        )
                    except Exception:
                        pass

                    for task in suite["tasks"]:
                        messages = build_messages(suite["task_type"], task["prompt"], image_data_url)
                        for run_index in range(1, int(config["runs_per_case"]) + 1):
                            record = {
                                "timestamp_utc": utc_now(),
                                "suite_id": suite_id,
                                "pair_name": pair_name,
                                "role": role,
                                "variant_id": variant_id,
                                "model_id": model_id,
                                "task_id": task["task_id"],
                                "task_type": suite["task_type"],
                                "target_chars": task["target_chars"],
                                "max_tokens": task["max_tokens"],
                                "run_index": run_index,
                                "kv_cache_dtype": kv_variant["kv_cache_dtype"],
                                "model_loading_gib": server_run.model_loading_gib,
                                "startup_gpu_delta_mb": server_run.startup_gpu_delta_mb,
                                "status": "ok",
                                "error": None,
                            }
                            try:
                                output_text, ttft_ms, e2e_ms = stream_chat_completion(
                                    base_url=base_url,
                                    model_id=model_id,
                                    messages=messages,
                                    max_tokens=int(task["max_tokens"]),
                                    temperature=0.2,
                                    timeout_sec=1800,
                                )
                                output_tokens = len(tokenizer.encode(output_text, add_special_tokens=False))
                                generation_ms = None if ttft_ms is None else max(e2e_ms - ttft_ms, 0.0)
                                tps = None
                                if generation_ms and generation_ms > 0 and output_tokens > 0:
                                    tps = output_tokens / (generation_ms / 1000.0)
                                record.update(
                                    {
                                        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
                                        "e2e_ms": round(e2e_ms, 3),
                                        "generation_ms": round(generation_ms, 3) if generation_ms is not None else None,
                                        "output_tokens": output_tokens,
                                        "output_chars": len(output_text),
                                        "tps": round(tps, 3) if tps is not None else None,
                                        "output_text": output_text,
                                    }
                                )
                            except Exception as exc:  # noqa: BLE001
                                record.update(
                                    {
                                        "status": "error",
                                        "error": str(exc),
                                        "ttft_ms": None,
                                        "e2e_ms": None,
                                        "generation_ms": None,
                                        "output_tokens": None,
                                        "output_chars": None,
                                        "tps": None,
                                        "output_text": None,
                                    }
                                )
                            raw_records.append(record)
                finally:
                    if process is not None:
                        stop_server(process)
                port += 1

    summaries = summarize(raw_records)
    write_jsonl(results_dir / "requests.jsonl", raw_records)
    write_jsonl(results_dir / "server_runs.jsonl", server_runs)
    write_csv(results_dir / "summary.csv", summaries)
    write_json(results_dir / "summary.json", summaries)

    manifest["finished_at_utc"] = utc_now()
    manifest["request_records"] = len(raw_records)
    manifest["server_runs"] = len(server_runs)
    write_json(results_dir / "manifest.json", manifest)
    print(f"Saved results to: {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
