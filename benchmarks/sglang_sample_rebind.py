"""006c-pilot: bind verified sample storages to the actual SGLang model.

Only layer 0 GPU sample weights are substituted. All other checkpoint values,
including the full PLE table and MTP, follow the native loading route.
The iterator still materializes the omitted checkpoint tensors; this is a
correctness/adapter pilot, not a claimed storage-I/O optimization.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import time

SCHEMA = "kilovolt-sglang-sample-rebind-1"
MANIFEST_SHA256 = "cdaf795150c9b23d5fe6645a481d9d25467effef4cb937c7f1629ab15e69cf93"
GPU_BYTES = 856162496
OMITTED_CHECKPOINT_BYTES = 856162432
LP = "model.layers.0.linear_attn."
EP = "model.layers.0.mlp.experts."
IMAGE_DIR = Path("/kilovolt-sample")
REPORT_DIR = Path("/kilovolt-report")


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def check_manifest(manifest):
    if canonical_digest(manifest) != MANIFEST_SHA256:
        raise ValueError("sample manifest differs from the verified 006b-r2 image")


def source_names():
    names = {LP + name for name in (
        "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight",
        "in_proj_a.weight", "conv1d.weight", "A_log", "dt_bias"
    )}
    for expert in range(256):
        names.update(EP + str(expert) + "." + name
                     for name in ("gate_proj.weight", "up_proj.weight", "down_proj.weight",
                                  "gate_proj.weight_scale_inv", "up_proj.weight_scale_inv",
                                  "down_proj.weight_scale_inv"))
    if len(names) != 1543:
        raise RuntimeError("invalid omission plan")
    return names


def normalize(name):
    return name.replace("model.language_model.", "model.")


def filtered_weights(weights, *, expected, expected_bytes, finished):
    seen = set()
    byte_count = 0
    for name, tensor in weights:
        normalized = normalize(name)
        if normalized in expected:
            if normalized in seen:
                raise ValueError("duplicate omitted checkpoint key: " + normalized)
            seen.add(normalized)
            byte_count += tensor.numel() * tensor.element_size()
            continue
        yield name, tensor
    if seen != expected:
        raise ValueError("missing omitted checkpoint keys: " + repr(sorted(expected-seen)[:20]))
    if byte_count != expected_bytes:
        raise ValueError("omitted checkpoint byte count mismatch")
    finished({"omitted_keys": len(seen), "omitted_checkpoint_bytes": byte_count})


def patch_loader(source):
    # Pinned source guard is performed by the host harness before this patch.
    old = "        DefaultModelLoader.load_weights_only(model, weights, target_device)\n        DefaultModelLoader.postprocess_weights(model, target_device)"
    new = """        if _KILOVOLT_DRAFT_LOAD.get() is False:
            import runpy
            pilot = runpy.run_path("/kilovolt-probe/inventory.py")
            weights = pilot["prepare_target"](model, weights)
        elif _KILOVOLT_DRAFT_LOAD.get() is True:
            import os
            if os.environ.get("KILOVOLT_MTP_MODE") == "rebind":
                import runpy
                pilot = runpy.run_path("/kilovolt-probe/inventory.py")
                weights = pilot["prepare_draft"](model, weights)
        DefaultModelLoader.load_weights_only(model, weights, target_device)
        DefaultModelLoader.postprocess_weights(model, target_device)"""
    if source.count(old) != 1:
        raise ValueError("unexpected load_weights_and_postprocess anchor")
    return source.replace(old, new, 1)


def sample_module():
    return runpy.run_path("/kilovolt-probe/storage_sample.py")


def prepare_target(model, weights):
    """Run inside the native target loader, before it reads checkpoint tensors."""
    import torch

    if type(model).__name__ != "Qwen4ExpForConditionalGeneration":
        raise ValueError("unsupported target class")
    sample = sample_module()
    manifest = json.loads((IMAGE_DIR / "manifest.json").read_text())
    check_manifest(manifest)
    before = torch.cuda.memory_allocated()
    started = time.perf_counter()
    restore, views = sample["restore"](str(IMAGE_DIR), return_views=True)
    if restore["verified_bytes"] != 872939712:
        raise ValueError("unexpected sample restore bytes")
    layer = model.model.layers[0]
    lin, exp = layer.linear_attn, layer.mlp.experts
    if (lin._fused_in_proj_weight is not None or
        lin._fused_in_proj_scale is not None or
        lin._fused_in_proj_sources is not None or
        lin._fused_in_proj_qkvz_width != 0):
        raise ValueError("unexpected pre-load GDN fusion state")
    if lin.attn.A_log is not lin.A_log or lin.attn.dt_bias is not lin.dt_bias:
        raise ValueError("native Parameter alias differs before binding")

    def bind_parameter(module, name, path):
        current, replacement = module._parameters[name], views[path]
        if not isinstance(current, torch.nn.Parameter) or not isinstance(replacement, torch.nn.Parameter):
            raise TypeError("unsupported parameter binding: " + path)
        if (current.shape != replacement.shape or current.dtype != replacement.dtype or
            current.device != replacement.device or current.requires_grad != replacement.requires_grad):
            raise ValueError("pre-load parameter descriptor mismatch: " + path)
        # Retain the engine-created Parameter object and its loader attributes.
        current.data = replacement.detach()
        if module._parameters[name] is not current:
            raise ValueError("parameter object changed during binding")
        if current.untyped_storage()._cdata != replacement.untyped_storage()._cdata:
            raise ValueError("parameter storage did not bind: " + path)

    with torch.no_grad():
        bind_parameter(lin.in_proj_qkvz, "weight", LP + "in_proj_qkvz.weight")
        bind_parameter(lin.in_proj_ba, "weight", LP + "in_proj_ba.weight")
        bind_parameter(lin.conv1d, "weight", LP + "conv1d.weight")
        bind_parameter(lin, "A_log", LP + "A_log")
        bind_parameter(lin, "dt_bias", LP + "dt_bias")
        for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            bind_parameter(exp, name, EP + name)
        # Match the native BF16 finalize_fused_in_proj layout and width.
        lin._fused_in_proj_weight = views[LP + "_fused_in_proj_weight"]
        lin._fused_in_proj_qkvz_width = lin.in_proj_qkvz.weight.shape[0]
        lin.attn.refresh_conv_weights(lin.conv1d.weight)
        if lin.attn.conv_weights.untyped_storage()._cdata != lin.conv1d.weight.untyped_storage()._cdata:
            raise ValueError("native convolution view did not rebind")
    torch.cuda.synchronize()
    # PLE.prefix is deliberately not bound to the full native table.
    del views
    binding = {
        "status": "bound", "sample_manifest_sha256": MANIFEST_SHA256,
        "gpu_bytes_bound": GPU_BYTES, "sample_restore": restore,
        "restore_and_bind_seconds": time.perf_counter()-started,
        "cuda_allocated_before": before,
        "cuda_allocated_after": torch.cuda.memory_allocated(),
        "scope": "native layer 0 GPU storage binding; PLE and draft unchanged",
    }
    sample["write_report"](REPORT_DIR / "binding.json", binding)
    print("KILOVOLT_006C_BINDING", json.dumps(binding), flush=True)

    def finished(result):
        sample["write_report"](REPORT_DIR / "omission.json", result)
        print("KILOVOLT_006C_OMISSION", json.dumps(result), flush=True)

    return filtered_weights(weights, expected=source_names(),
                            expected_bytes=OMITTED_CHECKPOINT_BYTES,
                            finished=finished)


def capture(runner, role, output_dir):
    """After native postprocessing: verify the actual serving object's sample."""
    import torch
    sample = sample_module()
    out = Path(output_dir)
    if role == "draft":
        sample["write_report"](out / "draft.json", {
            "schema": SCHEMA, "role": role, "summary": {"status": "native_draft_load"}
        })
        return
    started = time.perf_counter()
    expected = json.loads((IMAGE_DIR / "manifest.json").read_text())
    check_manifest(expected)
    binding = json.loads((out / "binding.json").read_text())
    omission = json.loads((out / "omission.json").read_text())
    if binding["status"] != "bound" or omission != {
        "omitted_keys": 1543, "omitted_checkpoint_bytes": OMITTED_CHECKPOINT_BYTES
    }:
        raise ValueError("incomplete substitution")
    torch.cuda.synchronize()
    proof = sample["prove_checkpoint"](runner.model)
    if proof != expected["source_proof"]:
        raise ValueError("native sample source proof differs from capture")
    selected = sample["select_views"](runner.model)
    actual, raw = sample["describe"](selected)
    if actual["views"] != expected["views"]:
        raise ValueError("live model view/alias mismatch after native postprocess")
    for key in ("torch_version", "cuda_version", "device_capability", "payload_bytes"):
        if actual[key] != expected[key]:
            raise ValueError("live model manifest mismatch: " + key)
    stage = torch.empty(sample["CHUNK"], dtype=torch.uint8, device="cpu", pin_memory=True)
    for b, reference, value in zip(actual["blocks"], expected["blocks"], raw, strict=True):
        if {k:v for k,v in b.items() if k != "sha256"} != {k:v for k,v in reference.items() if k != "sha256"}:
            raise ValueError("live storage descriptor mismatch")
        h = hashlib.sha256()
        for pos in range(0, b["nbytes"], sample["CHUNK"]):
            piece = sample["cpu_chunk"](value, stage, pos, min(pos+sample["CHUNK"], b["nbytes"]))
            h.update(memoryview(piece.numpy()))
        if h.hexdigest() != reference["sha256"]:
            raise ValueError("live model block differs after native postprocess: " + str(b["id"]))
    torch.cuda.synchronize()
    result = {
        "status": "verified", "verified_sample_bytes": expected["payload_bytes"],
        "gpu_bytes_bound": GPU_BYTES, "verified_blocks": len(raw),
        "verified_views": len(actual["views"]), "source_checks": proof["source_checks"],
        "binding": binding, "omission": omission,
        "post_load_verification_seconds": time.perf_counter()-started,
        "scope": "sample subset in actual model; other weights loaded normally",
    }
    sample["write_report"](out / "target.json", {"schema": SCHEMA, "role": role, "summary": result})
    print("KILOVOLT_006C_LIVE_VERIFIED", json.dumps(result), flush=True)


CLIENT = """
import concurrent.futures
import json
import threading
import time
import urllib.request

def request(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:18977" + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as f:
        return json.loads(f.read())

info = request("/server_info")
summary = {k: info[k] for k in ("version", "max_total_num_tokens",
           "max_running_requests", "context_length", "kv_cache_dtype", "startup_time")}
assert summary["max_running_requests"] == 11
assert summary["context_length"] == 524288
assert summary["kv_cache_dtype"] == "fp4_e4m3_block16"

def generate(prompt, tokens, ignore_eos):
    t = time.perf_counter()
    r = request("/generate", {"text": prompt, "sampling_params": {
        "temperature": 0, "max_new_tokens": tokens, "ignore_eos": ignore_eos}})
    count = r["meta_info"]["completion_tokens"]
    assert 0 < count <= tokens
    if ignore_eos:
        assert count == tokens
    return {"text": r["text"], "output_ids": r.get("output_ids"),
            "completion_tokens": count, "seconds": time.perf_counter()-t}

quality = [generate(p, 64, False) for p in (
    "Explain why the sky appears blue.",
    "Write a Python function that computes the greatest common divisor.",
    "Calculate 137 * 29 and explain the calculation.")]
barrier = threading.Barrier(11)
def worker(i):
    barrier.wait(timeout=60)
    result = generate("Experiment 006c " + str(i) + ". " +
                      "Describe the principles of computer science. " * 64, 64, True)
    return {"completion_tokens": result["completion_tokens"], "seconds": result["seconds"]}
t = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=11) as pool:
    batch = list(pool.map(worker, range(11)))
elapsed = time.perf_counter()-t
print("KILOVOLT_006C_CLIENT " + json.dumps({
    "status": "completed", "server_info": summary, "quality": quality,
    "concurrent_requests": len(batch), "batch": batch, "batch_wall_seconds": elapsed,
    "kv_capacity_gate": summary["max_total_num_tokens"] == 5799936,
    "scope": "single-start smoke test, not throughput or quality equivalence"
}), flush=True)
"""
