"""006b-sample: verified, bounded native storage capture and standalone restore.

A deliberately narrow Qwen4-Exp FP8 experiment. No model serving from the
restored image, no arbitrary allocation dump, no pickle or pointer persistence.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

SCHEMA = "kilovolt-native-sample-1"
ROLE_SCHEMA = "kilovolt-sglang-storage-sample-1"
CHUNK = 16 * 1024**2
LIMIT = 1024**3
PLE_ROWS = 131072
DTYPE_BYTES = {
    "torch.float8_e4m3fn": 1, "torch.bfloat16": 2,
    "torch.float32": 4, "torch.int64": 8,
}
MODEL_TYPE = "Qwen4ExpForConditionalGeneration"


def fail(message):
    raise ValueError(message)


def validate(manifest):
    """Validate the compact, local-only manifest before any restore allocation."""
    if manifest["schema"] != SCHEMA:
        fail("invalid schema")
    blocks, views = manifest["blocks"], manifest["views"]
    if not 1 <= len(blocks) <= 32 or not 1 <= len(views) <= 64:
        fail("invalid block/view count")
    offset = 0
    for i, b in enumerate(blocks):
        if b["id"] != i or b["offset"] != offset or type(b["nbytes"]) is not int or b["nbytes"] <= 0:
            fail("invalid block extent")
        if b["device"] not in ("cpu", "cuda:0") or type(b["pinned"]) is not bool:
            fail("invalid device/pin policy")
        if b["pinned"] != (b["device"] == "cpu"):
            fail("unsupported pin policy")
        if b["region"] not in ("full", "prefix"):
            fail("invalid region")
        if type(b["source_storage_bytes"]) is not int or b["source_storage_bytes"] < b["nbytes"]:
            fail("invalid source storage extent")
        if b["region"] == "full" and b["source_storage_bytes"] != b["nbytes"]:
            fail("full block does not cover storage")
        if len(b["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in b["sha256"]):
            fail("invalid checksum")
        offset += b["nbytes"]
        if offset > LIMIT:
            fail("sample image byte budget exceeded")
    if offset != manifest["payload_bytes"]:
        fail("invalid payload size")
    paths, objects, coverage = set(), {}, {i: [] for i in range(len(blocks))}
    for v in views:
        if not isinstance(v["path"], str) or not v["path"] or v["path"] in paths:
            fail("invalid or repeated path")
        paths.add(v["path"])
        idx = v["block"]
        if type(idx) is not int or not 0 <= idx < len(blocks):
            fail("invalid block reference")
        if v["dtype"] not in DTYPE_BYTES or v["kind"] not in ("parameter", "tensor"):
            fail("unsupported view dtype/kind")
        if type(v["requires_grad"]) is not bool or (v["kind"] == "tensor" and v["requires_grad"]):
            fail("unsupported requires_grad")
        if type(v["object"]) is not int or v["object"] < 0:
            fail("invalid object reference")
        shape, stride = v["shape"], v["stride"]
        if len(shape) != len(stride) or len(shape) > 8:
            fail("invalid shape/stride rank")
        expected = 1
        for size, step in zip(reversed(shape), reversed(stride)):
            if type(size) is not int or size <= 0 or type(step) is not int or step < 0:
                fail("invalid shape/stride")
            if size != 1 and step != expected:
                fail("noncontiguous sample view")
            expected *= size
        size = DTYPE_BYTES[v["dtype"]]
        start = v["byte_offset"]
        if type(start) is not int or start < 0 or start % size:
            fail("invalid byte offset")
        end = start + expected * size
        if end > blocks[idx]["nbytes"]:
            fail("view exceeds block")
        coverage[idx].append((start, end))
        meta = {k: val for k, val in v.items() if k != "path"}
        if v["object"] in objects and objects[v["object"]] != meta:
            fail("object alias descriptors differ")
        objects[v["object"]] = meta
    for i, regions in coverage.items():
        end = 0
        for lo, hi in sorted(regions):
            if lo > end:
                fail("uncovered block bytes")
            end = max(end, hi)
        if end != blocks[i]["nbytes"]:
            fail("incomplete block coverage")
    return offset


def byte_view(t, nbytes=None):
    import torch
    storage = t.untyped_storage()
    n = storage.nbytes() if nbytes is None else nbytes
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
        storage, 0, (n,), (1,)
    )


def flat_bytes(t):
    import torch
    if not t.is_contiguous():
        fail("source comparison requires contiguous tensor")
    return t.detach().reshape(-1).view(torch.uint8)


def prove_tensor_bytes(dst, src, name, *, reshape=False, allow_layer_a_log=False):
    """Compare against native destination representation, not numerical tolerance.

    Only the audited GDN A_log BF16 -> FP32 widening is permitted here.
    Other dtype differences or layout transformations fail closed.
    """
    import torch

    if reshape and src.numel() == dst.numel():
        src = src.reshape(dst.shape)
    if src.shape != dst.shape:
        fail(f"source shape mismatch: {name}: checkpoint={tuple(src.shape)} runtime={tuple(dst.shape)}")
    source_dtype = str(src.dtype)
    source_bytes = src.numel() * src.element_size()
    conversion = None
    if src.dtype != dst.dtype:
        import re
        allowed = name == "model.layers.0.linear_attn.A_log" or (
            allow_layer_a_log and re.fullmatch(r"model\.layers\.(?:[0-9]|[1-3][0-9])\.linear_attn\.A_log", name)
        )
        if (allowed and src.dtype == torch.bfloat16 and dst.dtype == torch.float32):
            # Qwen3_5GatedDeltaNet explicitly allocates A_log in FP32.
            # Reproduce copy_ widening on the reference only, never modify dst.
            src = src.to(device="cpu", dtype=torch.float32)
            conversion = {"name": name, "source_dtype": source_dtype,
                          "runtime_dtype": str(dst.dtype),
                          "source_bytes": source_bytes,
                          "verified_runtime_bytes": dst.numel() * dst.element_size(),
                          "operation": "bf16_to_fp32"}
        else:
            fail(f"source dtype mismatch: {name}: checkpoint={src.dtype} runtime={dst.dtype}")
    x, y = flat_bytes(dst), flat_bytes(src)
    for start in range(0, x.numel(), CHUNK):
        if not torch.equal(x[start:start+CHUNK].cpu(), y[start:start+CHUNK].cpu()):
            fail(f"source bytes differ: {name}: byte offset={start}, checkpoint={source_dtype}, runtime={dst.dtype}")
    return source_bytes, x.numel(), conversion


def prove_checkpoint(model):
    """Prove selected bytes match the original checkpoint BEFORE saving.

    Use exact runtime bytes after the one explicitly audited widening.
    A different native transformation can fail; that is not proof of corruption.
    """
    import torch
    from safetensors import safe_open

    weights = Path("/weights")
    prefix = "model.layers.0."
    layer = model.model.layers[0]
    lin = layer.linear_attn
    exp = layer.mlp.experts
    table = model.model.layers[1].ple.ple_embedding.ngram_embedding.weight
    if tuple(table.shape) != (160003584, 128) or not table.is_pinned() or table.dtype != torch.float8_e4m3fn:
        fail("unexpected PLE allocation")
    if tuple(exp.w13_weight.shape) != (256, 1024, 2048) or tuple(exp.w2_weight.shape) != (256, 2048, 512):
        fail("unexpected expert weight layout")
    if tuple(exp.w13_weight_scale_inv.shape) != (256, 8, 16) or tuple(exp.w2_weight_scale_inv.shape) != (256, 16, 4):
        fail("unexpected expert scale layout")

    keys = {}
    for path in sorted(weights.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for name in f.keys():
                normalized = name.replace("model.language_model.", "model.")
                if normalized.startswith(prefix) or (
                    normalized.startswith("model.layers.1.ple.ple_embedding.ngram_embedding.")
                    and normalized.endswith("shard_0.weight")
                ):
                    if normalized in keys:
                        fail("ambiguous checkpoint key: " + normalized)
                    keys[normalized] = (path, name)

    checks, checked_bytes, input_bytes = 0, 0, 0
    conversions = []
    with contextlib.ExitStack() as stack:
        handles = {}

        def get(name, rows=None):
            if name not in keys:
                fail("source checkpoint key missing: " + name)
            path, raw_name = keys[name]
            if path not in handles:
                handles[path] = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            f = handles[path]
            return f.get_tensor(raw_name) if rows is None else f.get_slice(raw_name)[:rows]

        def compare(dst, name, *, rows=None, reshape=False):
            nonlocal checks, checked_bytes, input_bytes
            original_bytes, runtime_bytes, conversion = prove_tensor_bytes(
                dst, get(name, rows), name, reshape=reshape
            )
            if conversion is not None:
                conversions.append(conversion)
                print("KILOVOLT_SAMPLE_SOURCE_CONVERSION", json.dumps(conversion), flush=True)
            checks += 1
            input_bytes += original_bytes
            checked_bytes += runtime_bytes

        lp = prefix + "linear_attn."
        for target, names, widths in (
            (lin.in_proj_qkvz.weight, ("in_proj_qkv", "in_proj_z"), (8192, 4096)),
            (lin.in_proj_ba.weight, ("in_proj_b", "in_proj_a"), (32, 32)),
        ):
            combined = "in_proj_qkvz" if target.shape[0] == 12288 else "in_proj_ba"
            if lp + combined + ".weight" in keys:
                compare(target, lp + combined + ".weight")
            else:
                start = 0
                for name, width in zip(names, widths):
                    compare(target[start:start+width], lp + name + ".weight")
                    start += width
                if start != target.shape[0]:
                    fail("projection coverage mismatch")

        compare(lin.conv1d.weight, lp + "conv1d.weight", reshape=True)
        compare(lin.A_log, lp + "A_log")
        compare(lin.dt_bias, lp + "dt_bias")
        print("KILOVOLT_SAMPLE_PROOF_PROGRESS linear_attention", checks, checked_bytes, flush=True)
        for e in range(256):
            ep = prefix + "mlp.experts." + str(e) + "."
            compare(exp.w13_weight[e, :512], ep + "gate_proj.weight")
            compare(exp.w13_weight[e, 512:], ep + "up_proj.weight")
            compare(exp.w2_weight[e], ep + "down_proj.weight")
            compare(exp.w13_weight_scale_inv[e, :4], ep + "gate_proj.weight_scale_inv")
            compare(exp.w13_weight_scale_inv[e, 4:], ep + "up_proj.weight_scale_inv")
            compare(exp.w2_weight_scale_inv[e], ep + "down_proj.weight_scale_inv")
            if (e + 1) % 64 == 0:
                print("KILOVOLT_SAMPLE_PROOF_PROGRESS experts", e+1, checks, checked_bytes, flush=True)

        ple_key = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        compare(table[:PLE_ROWS], ple_key, rows=PLE_ROWS)

    return {"source_checks": checks, "source_bytes_compared": checked_bytes,
            "checkpoint_input_bytes": input_bytes, "source_conversions": conversions,
            "ple_prefix_rows": PLE_ROWS,
            "source_method": "exact runtime bytes; explicit A_log BF16-to-FP32 widening only"}


def select_views(model):
    layer = model.model.layers[0]
    lin = layer.linear_attn
    exp = layer.mlp.experts
    lp = "model.layers.0.linear_attn."
    ep = "model.layers.0.mlp.experts."
    table = model.model.layers[1].ple.ple_embedding.ngram_embedding.weight
    result = [
        (lp + "_fused_in_proj_weight", lin._fused_in_proj_weight, None),
        (lp + "in_proj_qkvz.weight", lin.in_proj_qkvz.weight, None),
        (lp + "in_proj_ba.weight", lin.in_proj_ba.weight, None),
        (lp + "conv1d.weight", lin.conv1d.weight, None),
        (lp + "attn.conv_weights", lin.attn.conv_weights, None),
        (lp + "A_log", lin.A_log, None),
        (lp + "attn.A_log", lin.attn.A_log, None),
        (lp + "dt_bias", lin.dt_bias, None),
        (lp + "attn.dt_bias", lin.attn.dt_bias, None),
    ]
    for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
        result.append((ep + name, getattr(exp, name), None))
    result.append(("PLE.prefix", table[:PLE_ROWS], PLE_ROWS * 128))
    return result


def describe(selected, *, linear_prefix="model.layers.0.linear_attn."):
    import torch
    blocks, views, storage_map, object_map, raw = [], [], {}, {}, []
    offset = 0
    for path, t, length in selected:
        if type(t) not in (torch.Tensor, torch.nn.Parameter) or not t.is_contiguous():
            fail("unsupported sample tensor: " + path)
        s = t.untyped_storage()
        n = s.nbytes() if length is None else length
        key = (str(t.device), s._cdata)
        if key not in storage_map:
            idx = len(blocks)
            storage_map[key] = idx
            blocks.append({"id": idx, "offset": offset, "nbytes": n,
                           "device": str(t.device), "pinned": bool(t.is_pinned()) if t.device.type == "cpu" else False,
                           "source_storage_bytes": s.nbytes(),
                           "region": "full" if length is None else "prefix",
                           "sha256": "0"*64})
            raw.append(byte_view(t, n))
            offset += n
        idx = storage_map[key]
        if blocks[idx]["nbytes"] != n:
            fail("inconsistent sample region")
        views.append({
            "path": path, "block": idx,
            "object": object_map.setdefault(id(t), len(object_map)),
            "dtype": str(t.dtype), "shape": list(t.shape), "stride": list(t.stride()),
            "byte_offset": t.storage_offset() * t.element_size(),
            "kind": "parameter" if isinstance(t, torch.nn.Parameter) else "tensor",
            "requires_grad": bool(t.requires_grad),
        })
    manifest = {"schema": SCHEMA, "payload_bytes": offset, "blocks": blocks,
                "views": views, "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda, "device_capability": list(torch.cuda.get_device_capability())}
    validate(manifest)
    by_path = {x["path"]: x for x in views}
    lp = linear_prefix
    if lp is not None:
        for names, field in (
            (("_fused_in_proj_weight", "in_proj_qkvz.weight", "in_proj_ba.weight"), "block"),
            (("conv1d.weight", "attn.conv_weights"), "block"),
            (("A_log", "attn.A_log"), "object"),
            (("dt_bias", "attn.dt_bias"), "object"),
        ):
            if len({by_path[lp+n][field] for n in names}) != 1:
                fail("expected native alias missing: " + repr(names))
    # Only independent source-compared views count as coverage.
    excluded = set() if lp is None else {lp + name for name in (
        "_fused_in_proj_weight", "attn.conv_weights", "attn.A_log", "attn.dt_bias"
    )}
    verified_ranges = {b["id"]: [] for b in blocks}
    for v in views:
        if v["path"] not in excluded:
            lo = v["byte_offset"]
            hi = lo + math.prod(v["shape"]) * DTYPE_BYTES[v["dtype"]]
            verified_ranges[v["block"]].append((lo, hi))
    for b in blocks:
        end = 0
        for lo, hi in sorted(verified_ranges[b["id"]]):
            if lo != end:
                fail("source-verified ranges overlap or leave a gap")
            end = hi
        if end != b["nbytes"]:
            fail("source-verified ranges do not cover storage")
    return manifest, raw


def cpu_chunk(raw, stage, start, end):
    if raw.device.type == "cpu":
        return raw[start:end]
    piece = stage[:end-start]
    piece.copy_(raw[start:end], non_blocking=False)
    return piece


def write_report(path, report):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.chmod(0o644)  # private parent dir; host SSH user can read
    os.replace(tmp, path)


def capture(runner, role, output_dir):
    import torch
    out = Path(output_dir)
    if role == "draft":
        write_report(out / "draft.json", {"schema": ROLE_SCHEMA, "role": role,
                     "summary": {"status": "not_captured_in_target_sample"}})
        return
    if type(runner.model).__name__ != MODEL_TYPE:
        fail("unexpected model class")
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    try:
        proof = prove_checkpoint(runner.model)
    except Exception as exc:
        write_report(out / "sample-error.json", {"stage": "source_proof", "role": role,
                     "type": type(exc).__name__, "error": str(exc)})
        raise
    proof_s = time.perf_counter() - start
    print("KILOVOLT_SAMPLE_SOURCE_PROOF", json.dumps(proof), flush=True)
    selected = select_views(runner.model)
    manifest, raw = describe(selected)
    if manifest["payload_bytes"] != proof["source_bytes_compared"]:
        fail("selected source proof does not match payload byte count")
    if shutil.disk_usage(out).free < manifest["payload_bytes"] + 2 * 1024**3:
        fail("insufficient free disk space for sample")
    manifest["source_proof"] = proof
    partial = out / "sample-image.partial"
    partial.mkdir(mode=0o700)
    t = time.perf_counter()
    stage = torch.empty(CHUNK, dtype=torch.uint8, device="cpu", pin_memory=True)
    with (partial / "payload.bin").open("xb") as f:
        for b, data in zip(manifest["blocks"], raw):
            h = hashlib.sha256()
            for start in range(0, b["nbytes"], CHUNK):
                piece = cpu_chunk(data, stage, start, min(start+CHUNK, b["nbytes"]))
                mv = memoryview(piece.numpy())
                h.update(mv)
                if f.write(mv) != len(mv):
                    fail("short image write")
            b["sha256"] = h.hexdigest()
        f.flush()
        os.fsync(f.fileno())
    validate(manifest)
    # Host need not read payload; leave the image root-private and mount it
    # read-only into the separate root container. Only summary is transferred.
    write_report(partial / "manifest.json", manifest)
    final = out / "sample-image"
    if final.exists():
        fail("sample image already exists")
    os.rename(partial, final)
    capture_s = time.perf_counter() - t
    del raw, selected, stage, data, piece, mv
    torch.cuda.synchronize()
    result = {"status": "captured", "payload_bytes": manifest["payload_bytes"],
              "blocks": len(manifest["blocks"]), "views": len(manifest["views"]),
              "source_proof": proof, "source_proof_seconds": proof_s,
              "capture_seconds": capture_s, "cuda_allocated_before": before,
              "cuda_allocated_after": torch.cuda.memory_allocated(),
              "manifest": manifest}
    write_report(out / "target.json", {"schema": ROLE_SCHEMA, "role": role, "summary": result})


def bind_views(manifest, raw):
    """Reconstruct and verify typed views over already restored byte storages."""
    import torch
    objects, views = {}, {}
    with torch.no_grad():
        for v in manifest["views"]:
            if v["object"] not in objects:
                data = raw[v["block"]]
                dtype = getattr(torch, v["dtype"].removeprefix("torch."))
                typed = torch.empty(0, dtype=dtype, device=data.device).set_(
                    data.untyped_storage(), v["byte_offset"] // DTYPE_BYTES[v["dtype"]],
                    tuple(v["shape"]), tuple(v["stride"])
                )
                if v["kind"] == "parameter":
                    typed = torch.nn.Parameter(typed, requires_grad=v["requires_grad"])
                objects[v["object"]] = typed
            views[v["path"]] = objects[v["object"]]
    if len({t.untyped_storage()._cdata for t in raw}) != len(raw):
        fail("unexpected alias across independent blocks")
    if len({id(t) for t in views.values()}) != len(objects):
        fail("unexpected object alias")
    for v in manifest["views"]:
        t = views[v["path"]]
        b = manifest["blocks"][v["block"]]
        if (t.untyped_storage()._cdata != raw[v["block"]].untyped_storage()._cdata or
            t.untyped_storage().nbytes() != b["nbytes"] or str(t.device) != b["device"] or
            str(t.dtype) != v["dtype"] or list(t.shape) != v["shape"] or
            list(t.stride()) != v["stride"] or t.storage_offset()*t.element_size() != v["byte_offset"] or
            bool(t.requires_grad) != v["requires_grad"] or
            (isinstance(t, torch.nn.Parameter) != (v["kind"] == "parameter")) or
            (t.device.type == "cpu" and t.is_pinned() != b["pinned"])):
            fail("restored descriptor mismatch: " + v["path"])
    return objects, views


def restore(directory, *, return_views=False):
    """Fresh standalone process: reconstruct selected storage/view identities."""
    import torch
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    n = validate(manifest)
    if (manifest["torch_version"] != str(torch.__version__) or
        manifest["cuda_version"] != torch.version.cuda or
        manifest["device_capability"] != list(torch.cuda.get_device_capability())):
        fail("incompatible runtime")
    payload = root / "payload.bin"
    if payload.stat().st_size != n:
        fail("payload length mismatch")
    torch.cuda.synchronize()
    start = time.perf_counter()
    stage = torch.empty(CHUNK, dtype=torch.uint8, device="cpu", pin_memory=True)
    raw = []
    with payload.open("rb", buffering=0) as f:
        for b in manifest["blocks"]:
            storage = torch.empty(b["nbytes"], dtype=torch.uint8,
                                  device=b["device"], pin_memory=b["pinned"])
            h = hashlib.sha256()
            for pos in range(0, b["nbytes"], CHUNK):
                end = min(pos+CHUNK, b["nbytes"])
                piece = cpu_chunk(storage, stage, pos, end) if b["device"] == "cpu" else stage[:end-pos]
                mv = memoryview(piece.numpy())
                if f.readinto(mv) != len(mv):
                    fail("short image read")
                h.update(mv)
                if b["device"] != "cpu":
                    storage[pos:end].copy_(piece, non_blocking=False)
            if h.hexdigest() != b["sha256"]:
                fail("payload checksum mismatch")
            raw.append(storage)
    torch.cuda.synchronize()
    copy_s = time.perf_counter() - start
    objects, views = bind_views(manifest, raw)
    verify_start = time.perf_counter()
    for b, storage in zip(manifest["blocks"], raw):
        h = hashlib.sha256()
        for pos in range(0, b["nbytes"], CHUNK):
            piece = cpu_chunk(storage, stage, pos, min(pos+CHUNK, b["nbytes"]))
            h.update(memoryview(piece.numpy()))
        if h.hexdigest() != b["sha256"]:
            fail("restored storage byte mismatch")
    torch.cuda.synchronize()
    result = {"status": "completed", "schema": SCHEMA,
              "payload_bytes": n, "verified_bytes": n, "blocks": len(raw),
              "views": len(views), "objects": len(objects),
              "pinned_cpu_bytes": sum(b["nbytes"] for b in manifest["blocks"] if b["pinned"]),
              "read_hash_copy_seconds": copy_s,
              "bind_and_verify_seconds": time.perf_counter()-start-copy_s,
              "readback_sha256_seconds": time.perf_counter()-verify_start,
              "total_seconds": time.perf_counter()-start,
              "scope": "standalone restored views, not a serving model"}
    if return_views:
        return result, views
    print("KILOVOLT_SAMPLE_RESTORE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "restore":
        raise SystemExit("usage: storage_sample.py restore IMAGE_DIR")
    restore(sys.argv[2])
