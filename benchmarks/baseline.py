"""Experiment 001: fresh-process model startup and independent I/O probes."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

EXPERIMENT = "001"
SCHEMA_VERSION = 1
MIB = 1024 * 1024
PROMPT = "Explain why the sky appears blue in two sentences."
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"]
DEVICE_RE = re.compile(r"cuda:\d+\Z")
REV_RE = re.compile(r"[0-9a-f]{40}\Z")


def now_ns():
    return time.perf_counter_ns()


def elapsed_s(start, end):
    return (end - start) / 1e9


def summary(values):
    values = list(values)
    if not values:
        return None
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def command_output(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL,
                                       timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_metadata():
    root = Path(__file__).resolve().parent.parent
    sha = command_output(["git", "-C", str(root), "rev-parse", "HEAD"])
    status = command_output(["git", "-C", str(root), "status", "--porcelain",
                             "--untracked-files=no"])
    return {"commit": sha, "tracked_dirty": bool(status) if status is not None else None}


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment():
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in (
            "torch", "transformers", "accelerate", "safetensors", "huggingface_hub")},
        "nvidia_smi": command_output([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits"]),
        "git": git_metadata(),
    }


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def linux_process_read_bytes():
    """Kernel-reported bytes fetched from storage; not equivalent to user reads."""
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split(":", 1)[1])
    except (OSError, ValueError):
        pass
    return None


def read_files(paths, *, digest=False, chunk_mib=8):
    """Sequential buffered read. No claim that bytes came from physical storage."""
    buffer = bytearray(chunk_mib * MIB)
    view = memoryview(buffer)
    count = 0
    hashes = []
    physical_before = linux_process_read_bytes()
    begin = now_ns()
    for path in paths:
        h = hashlib.sha256() if digest else None
        size = 0
        with Path(path).open("rb", buffering=0) as f:
            while (n := f.readinto(buffer)):
                size += n
                if h is not None:
                    h.update(view[:n])
        count += size
        if h is not None:
            hashes.append({"name": Path(path).name, "bytes": size, "sha256": h.hexdigest()})
    duration = elapsed_s(begin, now_ns())
    physical_after = linux_process_read_bytes()
    physical = (physical_after - physical_before
                if physical_before is not None and physical_after is not None else None)
    return {
        "bytes": count, "seconds": duration,
        "effective_GBps": count / duration / 1e9 if duration > 0 else None,
        "linux_process_read_bytes_delta": physical,
        "hashes": hashes,
    }


class Stages:
    def __init__(self):
        self.started_ns = now_ns()
        self.intervals = []
        self.current = None

    @contextlib.contextmanager
    def stage(self, name):
        self.current = name
        start = now_ns()
        status = "success"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            end = now_ns()
            self.intervals.append({
                "name": name, "start_s": elapsed_s(self.started_ns, start),
                "seconds": elapsed_s(start, end), "status": status,
            })


def gpu_metadata(torch, device):
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "name": props.name, "compute_capability": list(torch.cuda.get_device_capability(device)),
        "device_index": device.index, "torch_cuda": torch.version.cuda,
        "reported_total_bytes": props.total_memory, "free_bytes": free,
        "allocator_visible_total_bytes": total,
    }


def allocator_profile(torch, device):
    raw = torch.cuda.memory_stats(device)
    keys = ("allocated_bytes","reserved_bytes","active_bytes","inactive_split_bytes",
            "allocation","active","inactive_split","segment")
    return {key: raw[key] for name in keys for pool in ("all","large_pool","small_pool")
            for key in (f"{name}.{pool}.current",) if key in raw}


def model_worker(cfg, stages, result, *, loader=None, on_loaded=None,
                 on_logits=None, on_finished=None):
    with stages.stage("import_torch"):
        import torch
    with stages.stage("import_transformers"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch.device(cfg["device"])
    with stages.stage("cuda_context"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this Python environment")
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.synchronize(device)
        result["gpu_before"] = gpu_metadata(torch, device)
        torch.cuda.reset_peak_memory_stats(device)
    with stages.stage("tokenizer"):
        tokenizer = AutoTokenizer.from_pretrained(
            cfg["model_dir"], local_files_only=True, trust_remote_code=False)
    if loader is None:
        with stages.stage("model_from_pretrained"):
            # Combined stage: I/O, allocation, conversion and placement may overlap.
            model = AutoModelForCausalLM.from_pretrained(
                cfg["model_dir"], local_files_only=True, trust_remote_code=False,
                use_safetensors=True, torch_dtype=torch.bfloat16,
                device_map={"": cfg["device"]}, low_cpu_mem_usage=True,
                attn_implementation="sdpa")
            model.eval()
            torch.cuda.synchronize(device)
    else:
        model = loader(torch, device, stages, result)
    with stages.stage("validate_placement"):
        params = list(model.parameters())
        if not params or any(p.device != device for p in params):
            raise RuntimeError("Model parameters not entirely on requested GPU")
        result["parameter_count"] = sum(p.numel() for p in params)
        result["parameter_dtypes"] = sorted({str(p.dtype) for p in params})
        result["gpu_after_load"] = gpu_metadata(torch, device)
        result["peak_cuda_allocated_bytes_at_ready"] = torch.cuda.max_memory_allocated(device)
        result["peak_cuda_reserved_bytes_at_ready"] = torch.cuda.max_memory_reserved(device)
    if cfg.get("allocator_profile"):
        with stages.stage("allocator_profile_ready"):
            result["allocator_stats_at_ready"] = allocator_profile(torch, device)
    result["events_ns"]["ready"] = now_ns()
    if on_loaded is not None:
        on_loaded(model, device, stages, result)
    with stages.stage("tokenize_and_place_input"):
        inputs = tokenizer(PROMPT, return_tensors="pt")
        ids = inputs["input_ids"].to(device)
        mask = inputs["attention_mask"].to(device)
        torch.cuda.synchronize(device)
        result["prompt_tokens"] = ids.shape[1]
    with torch.inference_mode():
        with stages.stage("prefill_and_first_token"):
            out = model(input_ids=ids, attention_mask=mask, use_cache=True)
            token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cache = out.past_key_values
            first_logits = out.logits[:, -1, :].detach() if on_logits is not None else None
            del out
            torch.cuda.synchronize(device)
        result["events_ns"]["first_token"] = now_ns()
        generated = [token]
        with stages.stage("decode_additional_tokens"):
            # Fixed number of greedy decode steps, independent of EOS.
            for _ in range(cfg["decode_tokens"]):
                mask = torch.cat((mask, torch.ones_like(token, dtype=mask.dtype)), dim=1)
                out = model(input_ids=token, attention_mask=mask,
                            past_key_values=cache, use_cache=True)
                token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cache = out.past_key_values
                generated.append(token)
                del out
            torch.cuda.synchronize(device)
        decode = stages.intervals[-1]["seconds"]
        result["additional_decode_tokens"] = cfg["decode_tokens"]
        result["decode_tokens_per_s"] = cfg["decode_tokens"] / decode
        result["generated_token_ids"] = torch.cat(generated, dim=1).cpu().tolist()[0]
    result["peak_cuda_allocated_bytes_total"] = torch.cuda.max_memory_allocated(device)
    result["peak_cuda_reserved_bytes_total"] = torch.cuda.max_memory_reserved(device)
    if cfg.get("allocator_profile"):
        result["allocator_stats_after_decode"] = allocator_profile(torch, device)
    if on_logits is not None:
        on_logits(first_logits, stages, result)
    if on_finished is not None:
        on_finished(model, device, stages, result)


def transfer_worker(cfg, stages, result):
    with stages.stage("import_torch"):
        import torch
    device = torch.device(cfg["device"])
    with stages.stage("cuda_context"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.synchronize(device)
        result["gpu"] = gpu_metadata(torch, device)
    size = cfg["transfer_mib"] * MIB
    result["transfer_bytes"] = size
    result["transfers"] = {}
    for pinned in (False, True):
        label = "pinned" if pinned else "pageable"
        with stages.stage(label + "_allocation_and_touch"):
            src = torch.empty(size, dtype=torch.uint8, pin_memory=pinned)
            src.fill_(37)
            dst = torch.empty(size, dtype=torch.uint8, device=device)
            torch.cuda.synchronize(device)
        samples = []
        for i in range(cfg["transfer_repeats"] + 1):
            start = now_ns()
            dst.copy_(src, non_blocking=pinned)
            torch.cuda.synchronize(device)
            seconds = elapsed_s(start, now_ns())
            samples.append({"seconds": seconds, "GBps": size / seconds / 1e9})
        result["transfers"][label] = {
            "first_copy": samples[0], "reused_buffer_samples": samples[1:],
            "reused_buffer_GBps": summary(s["GBps"] for s in samples[1:]),
            "non_blocking": pinned,
        }
        if dst[0].item() != 37 or dst[-1].item() != 37:
            raise RuntimeError("Transfer verification failed")
        del src, dst


def worker_main(mode, cfg_path, out_path):
    stages = Stages()
    result = {"status": "failed", "mode": mode, "events_ns": {
        "worker_started": stages.started_ns}}
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        (model_worker if mode == "model" else transfer_worker)(cfg, stages, result)
        result["status"] = "success"
    except Exception as exc:
        result["error"] = {"type": type(exc).__name__, "stage": stages.current}
        traceback.print_exc()
    finally:
        result["stages"] = stages.intervals
        atomic_json(out_path, result)
    return 0 if result["status"] == "success" else 1


def run_worker(mode, cfg, timeout_s, *, module=None):
    with tempfile.TemporaryDirectory(prefix="kilovolt-") as d:
        cfg_path, out_path = Path(d) / "config.json", Path(d) / "worker.json"
        atomic_json(cfg_path, cfg)
        launch = now_ns()
        try:
            command = ([sys.executable, "-m", module] if module else
                       [sys.executable, str(Path(__file__).resolve())])
            proc = subprocess.run(
                [*command, "--worker", mode, str(cfg_path), str(out_path)],
                timeout=timeout_s, cwd=Path(__file__).resolve().parent.parent)
            code = proc.returncode
            result = (json.loads(out_path.read_text(encoding="utf-8"))
                      if out_path.is_file() else {
                          "status": "failed", "error": {"type": "MissingWorkerReport"}})
        except subprocess.TimeoutExpired:
            code = None
            result = {"status": "failed", "error": {"type": "WorkerTimeout"}}
        end = now_ns()
        events = result.pop("events_ns", {})
        result["launch_to_exit_s"] = elapsed_s(launch, end)
        for label, timestamp in events.items():
            result["launch_to_" + label + "_s"] = elapsed_s(launch, timestamp)
        result["exit_code"] = code
        if code != 0:
            result["status"] = "failed"
        return result


def get_snapshot(args):
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(
        repo_id=args.model_id, revision=args.revision, allow_patterns=MODEL_PATTERNS,
        local_files_only=args.local_files_only))
    # Standard hub cache snapshot paths end in the resolved commit SHA.
    resolved = folder.name
    if not REV_RE.fullmatch(resolved):
        raise RuntimeError("Could not identify immutable Hugging Face snapshot revision")
    weights = sorted(folder.glob("*.safetensors"))
    if not weights:
        raise RuntimeError("Snapshot contains no safetensors weights")
    return folder, resolved, weights


def summarize_trials(trials):
    successful = [t for t in trials if t.get("status") == "success"]
    result = {"successful": len(successful), "failed": len(trials) - len(successful)}
    for metric in ("launch_to_ready_s", "launch_to_first_token_s",
                   "launch_to_exit_s", "decode_tokens_per_s",
                   "peak_cuda_allocated_bytes_at_ready"):
        result[metric] = summary(t[metric] for t in successful if metric in t)
    names = sorted({s["name"] for t in successful for s in t.get("stages", [])})
    result["stage_seconds"] = {
        name: summary(s["seconds"] for t in successful for s in t["stages"]
                      if s["name"] == name and s["status"] == "success")
        for name in names
    }
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--revision", default="main", help="Use exact resolved SHA for replication")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--cache-state", choices=["warm", "unknown"], default="warm",
                   help="warm: explicitly pre-read weights before each run; not proof of residency")
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--transfer-mib", type=int, default=128)
    p.add_argument("--transfer-repeats", type=int, default=5)
    p.add_argument("--timeout-s", type=int, default=600)
    p.add_argument("--output", type=Path, required=True)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 4 and argv[0] == "--worker" and argv[1] in ("model", "transfer"):
        return worker_main(*argv[1:])
    p = parser()
    args = p.parse_args(argv)
    if not DEVICE_RE.fullmatch(args.device):
        p.error("--device must be cuda:N")
    if any(v <= 0 for v in (args.trials, args.decode_tokens, args.transfer_mib,
                             args.transfer_repeats, args.timeout_s)):
        p.error("counts, buffer size and timeout must be positive")
    report = {
        "experiment_id": EXPERIMENT, "schema_version": SCHEMA_VERSION, "status": "running",
        "environment": environment(),
        "configuration": {
            "model_id": args.model_id, "requested_revision": args.revision,
            "device": args.device, "dtype": "bfloat16", "attention": "sdpa",
            "engine": "transformers", "cache_state_requested": args.cache_state,
            "trials": args.trials, "decode_additional_tokens": args.decode_tokens,
            "transfer_mib": args.transfer_mib, "transfer_repeats": args.transfer_repeats,
            "timeout_s": args.timeout_s, "prompt": PROMPT,
            "concurrency": 1, "batch_size": 1,
        },
        "limitations": [
            "Model download/resolution is outside startup timings.",
            "Warm means a pre-read was attempted, not guaranteed cache residency.",
            "Unknown cache state must not be labeled cold.",
            "model_from_pretrained combines I/O, allocation, conversion and placement.",
            "Transfer and file-read probes are separate from model startup.",
            "TTFT is local greedy generation, not an API/server readiness measurement.",
            "CUDA allocator counters are not total physical memory, especially on shared-memory GPUs.",
            "Single-stream, batch-one throughput is not a concurrency or capacity test.",
            "No explicit CUDA graph capture or kernel compilation decomposition in this baseline.",
        ],
        "trials": [],
    }
    phase = "snapshot_resolution"
    try:
        print("Resolving local model snapshot (outside measurement)...", flush=True)
        start = now_ns()
        folder, revision, weights = get_snapshot(args)
        report["model"] = {"resolved_revision": revision,
                           "resolution_and_download_s": elapsed_s(start, now_ns()),
                           "weight_bytes": sum(f.stat().st_size for f in weights),
                           "weight_files": [f.name for f in weights]}
        atomic_json(args.output, report)
        cfg = {
            "model_dir": str(folder), "device": args.device,
            "decode_tokens": args.decode_tokens,
            "transfer_mib": args.transfer_mib, "transfer_repeats": args.transfer_repeats,
        }
        phase = "startup_trials"
        for i in range(args.trials):
            print(f"Model startup {i + 1}/{args.trials} ({args.cache_state})", flush=True)
            prewarm = read_files(weights) if args.cache_state == "warm" else None
            trial = run_worker("model", cfg, args.timeout_s)
            trial.update({"trial": i + 1, "prewarm": prewarm,
                          "cache_state": "pre_read_attempted" if prewarm else "unknown"})
            report["trials"].append(trial)
            report["summary"] = summarize_trials(report["trials"])
            atomic_json(args.output, report)
            if trial["status"] != "success":
                # Avoid repeating OOM/unsupported environment errors. Keep partial data.
                break
        phase = "independent_probes"
        print("Independent sequential file-read and transfer probes...", flush=True)
        report["file_read_probe"] = {
            "cache_state": "post_startup_trials_uncontrolled",
            **read_files(weights),
        }
        report["transfer_probe"] = run_worker("transfer", cfg, args.timeout_s)
        atomic_json(args.output, report)
        phase = "source_hashes"
        files = sorted(f for f in folder.iterdir() if f.is_file())
        report["model"]["file_hashes"] = read_files(files, digest=True)["hashes"]
        report["status"] = (
            "success" if len(report["trials"]) == args.trials
            and all(t["status"] == "success" for t in report["trials"])
            and report["transfer_probe"]["status"] == "success" else "failed")
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["error"] = {"type": "KeyboardInterrupt", "stage": phase}
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "stage": phase}
        traceback.print_exc()
    finally:
        report["summary"] = summarize_trials(report["trials"])
        atomic_json(args.output, report)
        print(f"Report: {args.output} ({report['status']})", flush=True)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
