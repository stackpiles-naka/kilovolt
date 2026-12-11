"""Experiment 006b preflight: inspect exact installed SGLang source.

Run inside the pinned image without GPU, model mount, network or engine import.
Output is a local JSON source report, NOT a publication artifact.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path("/sgl-workspace/sglang/python/sglang/srt")
PINNED = {
    "model_loader/loader.py": "9bc3f333eac50f0baf7b34089e3e9b7d0a0b37da728293258b44391fe6e2a593",
    "model_executor/model_runner.py": "80b0d11deb77e3ae2d141f9e578e67d857392faa6cb1550261e2a863924ba013",
}
DEFINITIONS = {
    "load_weights_and_postprocess", "post_load_weights",
    "load_model_with_memory_saver", "_get_quantization_config",
    "device_loading_context", "reserve_rope_cache_for_long_sequences",
    "copy_ple_rows_to_tp_embedding", "get_model_loader",
    "load_kv_cache_scales", "get_offloader",
    "build_dispatcher_quant_config",
    "maybe_precompile_model_kernels_after_loading",
    "set_embed_and_head", "get_embed_and_head",
}
CALLS = {
    "set_embed_and_head", "get_embed_and_head",
    "post_load_weights", "load_weights_and_postprocess",
    "copy_ple_rows_to_tp_embedding",
}
FULL_CLASSES = {
    "Qwen4ExpPinnedHostEmbedding", "Qwen4ExpNGramEmbedding",
    "Qwen4ExpPLELayer", "Fp8KVCacheMethod",
}
MODEL_CLASSES = {
    "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP",
    "Qwen4ExpVLModel", "Qwen4ExpModel", "Qwen3_5GatedDeltaNet",
}
MAX_SOURCE_BYTES = 3 * 1024 * 1024


def inspect_source(relative, source):
    tree = ast.parse(source, filename=relative)
    lines = source.splitlines(keepends=True)
    entries = []
    seen = set()
    calls = []

    def add(name, node):
        start = min([node.lineno] + [x.lineno for x in getattr(node, "decorator_list", ())])
        end = node.end_lineno
        key = (start, end)
        if key not in seen:
            seen.add(key)
            entries.append({"name": name, "start_line": start, "end_line": end,
                            "source": "".join(lines[start-1:end])})

    def visit(node, scope=()):
        if isinstance(node, ast.ClassDef):
            scope = (*scope, node.name)
            if node.name in FULL_CLASSES or "preshard" in node.name.lower():
                add(".".join(scope), node)
            for child in node.body:
                visit(child, scope)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
            owner = scope[-1] if scope else ""
            full = ".".join((*scope, name))
            matched = name in DEFINITIONS
            if owner == "DefaultModelLoader":
                matched |= name in ("__init__", "load_model", "_get_all_weights", "_filter_mtp_weights")
            if owner in MODEL_CLASSES:
                matched |= (name in ("__init__", "load_weights", "forward") and
                            name != "forward")
                matched |= any(x in name.lower() for x in ("post_load", "fused", "weight", "ple", "mtp_input"))
            if owner == "Fp8MoEMethod":
                matched |= any(x in name for x in ("process_weights", "create_weights", "create_fp8_moe_weight"))
            if owner in ("GemmaRMSNorm", "StandardDispatcher", "GroupedGemmaRMSNorm"):
                matched |= name in ("__init__", "set_quant_config") or "weight" in name or "load" in name
            if matched:
                add(full, node)
            for child in node.body:
                visit(child, (*scope, name))
            return
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            if name in CALLS:
                calls.append({"function": name, "scope": ".".join(scope),
                              "line": node.lineno,
                              "context_start": max(1, node.lineno-12),
                              "context": "".join(lines[max(0,node.lineno-13):min(len(lines),node.end_lineno+12)])})
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree)
    return entries, calls


def main():
    for rel, expected in PINNED.items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise RuntimeError("source hash mismatch: " + rel)
    # Full class/method excerpts from the exact local installation. Search
    # remaining Python files for named helper definitions and call sites.
    primary = {
        "model_loader/loader.py", "model_executor/model_runner.py",
        "models/qwen4_exp.py", "models/qwen4_exp_mtp.py",
        "models/qwen3_5.py", "models/qwen3_5_mtp.py",
        "layers/quantization/fp8.py", "layers/quantization/kv_cache.py",
        "layers/layernorm.py", "layers/hyperconnection.py",
        "layers/moe/token_dispatcher/standard.py",
        "layers/moe/token_dispatcher/base.py",
    }
    needles = [n.encode() for n in DEFINITIONS | CALLS | FULL_CLASSES] + [b"PreshardedModelLoader"]
    output = {}
    errors = []
    total_bytes = 0
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        raw = path.read_bytes()
        if rel not in primary and not any(n in raw for n in needles):
            continue
        try:
            definitions, calls = inspect_source(rel, raw.decode("utf-8"))
        except (SyntaxError, UnicodeError) as exc:
            errors.append({"file": rel, "error": type(exc).__name__})
            continue
        if not definitions and not calls:
            continue
        entry = {"sha256": hashlib.sha256(raw).hexdigest(),
                 "definitions": definitions, "call_sites": calls}
        total_bytes += sum(len(x["source"].encode()) for x in definitions)
        total_bytes += sum(len(x["context"].encode()) for x in calls)
        if total_bytes > MAX_SOURCE_BYTES:
            raise RuntimeError("source report exceeded explicit byte budget")
        output[rel] = entry
    found = {x["name"].split(".")[-1] for f in output.values() for x in f["definitions"]}
    required = {"load_weights_and_postprocess", "post_load_weights",
                "load_model_with_memory_saver", "Qwen4ExpPinnedHostEmbedding",
                "set_embed_and_head"}
    report = {"experiment": "006b-preflight", "schema": 1,
              "status": "completed" if required <= found and not errors else "incomplete",
              "pinned_sources": PINNED, "missing_required": sorted(required-found),
              "parse_errors": errors, "files": output,
              "source_excerpt_bytes": total_bytes,
              "warning": "local source audit only; no runtime initialization or byte equality proof"}
    json.dump(report, sys.stdout, indent=2, ensure_ascii=True)
    print()
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
