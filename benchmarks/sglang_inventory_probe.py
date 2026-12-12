"""Metadata-only inventory of live model-owned tensors. No tensor payload is read.

This is a discovery tool, NOT a restorable image manifest or a coverage proof.
Storage IDs are local to one inventory; never persist addresses or reuse IDs
across target/draft or processes.
"""
from __future__ import annotations

import collections
import inspect
import json
import os
import pathlib
import tempfile
import time


def qualified(obj):
    cls = type(obj)
    return cls.__module__ + "." + cls.__qualname__


def collect(model, *, max_nodes=1_000_000, tensor_observer=None):
    import torch

    if not isinstance(model, torch.nn.Module):
        raise TypeError("expected torch.nn.Module")
    tensors, blocks, modules, module_aliases = [], [], [], []
    tensor_ids, storage_ids, module_ids = {}, {}, {}
    null_slots, opaque = [], collections.Counter()
    opaque_examples, quant_methods, issues = [], {}, []
    intervals = collections.defaultdict(list)
    nodes = 0

    def tick():
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise RuntimeError("inventory node budget exceeded")

    def opaque_value(path, obj, reason):
        kind = qualified(obj)
        opaque[(kind, reason)] += 1
        if len(opaque_examples) < 256:
            opaque_examples.append({"path": path, "type": kind, "reason": reason})

    def record(path, obj, kind, persistent=None):
        tick()
        entry = {
            "path": path, "kind": kind, "persistent": persistent,
            "tensor_type": qualified(obj),
            "object_id": tensor_ids.setdefault(id(obj), len(tensor_ids)),
        }
        try:
            entry.update(
                dtype=str(obj.dtype), device=str(obj.device),
                shape=list(obj.shape), layout=str(obj.layout),
                requires_grad=bool(obj.requires_grad),
                numel=obj.numel(), element_size=obj.element_size(),
                is_quantized=bool(obj.is_quantized),
            )
            if obj.layout != torch.strided or obj.is_meta or obj.is_quantized:
                raise ValueError("non-strided, meta or quantized tensor")
            entry.update(
                stride=list(obj.stride()),
                storage_offset=obj.storage_offset(),
                contiguous=obj.is_contiguous(),
                pinned=bool(obj.is_pinned()) if obj.device.type == "cpu" else None,
            )
            storage = obj.untyped_storage()
            nbytes = storage.nbytes()
            # _cdata is used ONLY as an in-process deduplication key.
            key = (str(obj.device), storage._cdata)
            idx = storage_ids.get(key)
            if idx is None:
                idx = len(blocks)
                storage_ids[key] = idx
                blocks.append({
                    "id": idx, "device": str(obj.device), "nbytes": nbytes,
                    "views": 0, "first_path": path,
                })
            elif blocks[idx]["nbytes"] != nbytes:
                raise ValueError("inconsistent storage size")
            entry["storage_id"] = idx
            blocks[idx]["views"] += 1
            # This is only observed contiguous byte coverage, not proof that
            # bytes are initialized or that an arbitrary dtype is restorable.
            if entry["contiguous"] and obj.numel():
                lo = obj.storage_offset() * obj.element_size()
                hi = lo + obj.numel() * obj.element_size()
                if not 0 <= lo <= hi <= nbytes:
                    raise ValueError("contiguous view out of bounds")
                intervals[idx].append((lo, hi))
        except Exception as exc:
            entry["issue"] = type(exc).__name__ + ": " + str(exc)
            issues.append({"path": path, "issue": entry["issue"]})
        tensors.append(entry)
        if tensor_observer is not None:
            tensor_observer(path,obj)

    def walk_value(path, obj, active, depth, kind="attribute"):
        tick()
        if isinstance(obj, torch.Tensor):
            record(path, obj, kind)
            return
        if obj is None or type(obj) in (str, int, float, bool, bytes, complex):
            return
        if isinstance(obj, torch.nn.Module):
            opaque_value(path, obj, "unregistered module reference")
            return
        if type(obj) in (list, tuple, dict):
            if id(obj) in active or depth >= 8:
                opaque_value(path, obj, "container cycle or depth limit")
                return
            active.add(id(obj))
            try:
                values = obj.items() if type(obj) is dict else enumerate(obj)
                for key, value in values:
                    if type(key) not in (str, int):
                        opaque_value(path, value, "unsupported container key")
                        continue
                    walk_value(path + "[" + json.dumps(key) + "]", value,
                               active, depth + 1, kind)
            finally:
                active.remove(id(obj))
            return
        opaque_value(path, obj, "opaque object; not traversed")

    stack = [("", model)]
    while stack:
        path, module = stack.pop()
        tick()
        if id(module) in module_ids:
            module_aliases.append({"path": path, "canonical": module_ids[id(module)]})
            continue
        module_ids[id(module)] = path
        modules.append({"path": path, "type": qualified(module)})
        attrs = vars(module)
        for field, kind in (("_parameters", "parameter"), ("_buffers", "buffer")):
            for name, obj in attrs.get(field, {}).items():
                full = path + "." + name if path else name
                tick()
                if obj is None:
                    null_slots.append({"path": full, "kind": kind})
                    continue
                persistent = (name not in attrs.get("_non_persistent_buffers_set", ())) if kind == "buffer" else None
                record(full, obj, kind, persistent)
        for name, value in attrs.items():
            if name in ("_parameters", "_buffers", "_modules"):
                continue
            full = path + "." + name if path else name
            # Quant methods can own tensor state outside the registered tree.
            # Inspect their direct dictionaries only, never arbitrary objects.
            if name == "quant_method" and value is not None:
                key = qualified(value)
                if key not in quant_methods:
                    quant_methods[key] = source_notes(type(value), ("process_weights_after_loading", "create_weights"))
                try:
                    qattrs = vars(value)
                except TypeError:
                    opaque_value(full, value, "quant method without __dict__")
                else:
                    for k, v in qattrs.items():
                        walk_value(full + "." + k, v, set(), 0, "quant_method_attribute")
                continue
            walk_value(full, value, set(), 0)
        for name, child in reversed(list(attrs.get("_modules", {}).items())):
            if child is not None:
                stack.append((path + "." + name if path else name, child))

    by_device = collections.Counter()
    for b in blocks:
        seen_end, covered = 0, 0
        for lo, hi in sorted(intervals[b["id"]]):
            covered += max(0, hi - max(lo, seen_end))
            seen_end = max(seen_end, hi)
        b["observed_contiguous_bytes"] = covered
        by_device[b["device"]] += b["nbytes"]
    return {
        "model_type": qualified(model), "modules": modules,
        "module_aliases": module_aliases, "tensors": tensors,
        "storages": blocks, "null_slots": null_slots,
        "opaque_counts": [
            {"type": t, "reason": r, "count": n}
            for (t, r), n in sorted(opaque.items())
        ],
        "opaque_examples": opaque_examples, "issues": issues,
        "quant_method_source_notes": quant_methods,
        "summary": {
            "module_count": len(modules), "module_alias_count": len(module_aliases),
            "tensor_slots": len(tensors), "unique_tensor_objects": len(tensor_ids),
            "unique_storages": len(blocks), "storage_bytes_by_device": dict(by_device),
            "tensor_slots_by_kind": dict(collections.Counter(t["kind"] for t in tensors)),
            "tensor_slots_by_dtype": dict(collections.Counter(t.get("dtype", "unknown") for t in tensors)),
            "tensor_slots_by_type": dict(collections.Counter(t["tensor_type"] for t in tensors)),
            "shared_storage_count": sum(b["views"] > 1 for b in blocks),
            "storage_with_uncovered_bytes": sum(b["observed_contiguous_bytes"] < b["nbytes"] for b in blocks),
            "pinned_cpu_slots": sum(t.get("pinned") is True for t in tensors),
            "issue_count": len(issues), "opaque_value_count": sum(opaque.values()),
            "visited_nodes": nodes,
        },
    }


def source_notes(cls, names):
    result = {}
    for name in names:
        try:
            fn = inspect.getattr_static(cls, name)
            if isinstance(fn, (staticmethod, classmethod)):
                fn = fn.__func__
            lines, start = inspect.getsourcelines(fn)
            result[name] = {
                "module": getattr(fn, "__module__", None), "start_line": start,
                "line_count": len(lines), "source": "".join(lines[:300]),
                "truncated": len(lines) > 300,
            }
        except (AttributeError, TypeError, OSError) as exc:
            result[name] = {"unavailable": type(exc).__name__}
    return result


def capture(runner, role, output_dir):
    import torch

    if role not in ("target", "draft"):
        raise ValueError("unexpected model role")
    start = time.perf_counter()
    torch.cuda.synchronize()
    before = {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
    }
    result = collect(runner.model)
    result.update(
        schema="kilovolt-sglang-inventory-0",
        role=role, torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        model_source_notes=source_notes(type(runner.model), (
            "__init__", "load_weights", "get_embed_and_head", "set_embed_and_head",
            "get_input_embeddings", "get_output_embeddings",
        )),
        cuda_before=before,
        cuda_after={
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
        },
        inventory_seconds=time.perf_counter() - start,
        warning="metadata only; opaque objects, uninitialized bytes, cross-role aliases and later runtime mutations are unresolved",
    )
    out = pathlib.Path(output_dir)
    dest = out / (role + ".json")
    if dest.exists():
        raise RuntimeError("duplicate role inventory")
    fd, tmp = tempfile.mkstemp(prefix="." + role + "-", dir=out)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=True, separators=(",", ":"))
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print("KILOVOLT_006A_INVENTORY", role, json.dumps(result["summary"]), flush=True)
