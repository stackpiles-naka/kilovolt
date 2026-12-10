"""Experimental v0: raw model-owned storage blocks, not a CUDA context dump."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

VERSION = 0
ALIGNMENT = 256
MAX_IMAGE = 256 * 1024**3
MAX_MANIFEST = 16 * 1024**2
MAX_ENTRIES = 100_000
DTYPE_BYTES = {"float32": 4, "float64": 8, "float16": 2, "bfloat16": 2,
               "int64": 8, "int32": 4, "int16": 2, "int8": 1, "uint8": 1, "bool": 1}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def align(n):
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def integer(n, lo=0, hi=MAX_IMAGE):
    return type(n) is int and lo <= n <= hi


def validate_manifest(m, file_bytes):
    """Pure metadata checks; no allocations or pointer use before validation."""
    require(isinstance(m, dict), "manifest must be an object")
    require(type(m.get("version")) is int and m["version"] == VERSION, "unsupported image version")
    require(m.get("byteorder") == sys.byteorder == "little", "unsupported byte order")
    require(integer(file_bytes, 1) and m.get("payload_bytes") == file_bytes,
            "invalid payload size")
    require(isinstance(m.get("source"), dict), "missing source metadata")
    blocks, entries = m.get("blocks"), m.get("tensors")
    require(isinstance(blocks, list) and 0 < len(blocks) <= MAX_ENTRIES, "invalid blocks")
    require(isinstance(entries, list) and 0 < len(entries) <= MAX_ENTRIES, "invalid tensors")
    end = 0
    for i, b in enumerate(blocks):
        require(isinstance(b, dict), "invalid block")
        require(type(b.get("id")) is int and b["id"] == i, "noncanonical block ID")
        require(integer(b.get("offset")) and b["offset"] == align(end), "invalid block offset")
        require(integer(b.get("nbytes"), 1), "invalid block size")
        end = b["offset"] + b["nbytes"]
        require(end <= file_bytes, "block out of bounds")
        require(b.get("device_kind") in ("cpu", "cuda"), "unsupported device kind")
        require(isinstance(b.get("sha256"), str) and HEX.fullmatch(b["sha256"]), "invalid digest")
    require(end == file_bytes, "unexpected trailing bytes")
    names, objects, covered = set(), {}, set()
    for t in entries:
        require(isinstance(t, dict), "invalid tensor descriptor")
        name, kind = t.get("name"), t.get("kind")
        require(isinstance(name, str) and 0 < len(name) <= 1024 and name not in names, "invalid tensor name")
        names.add(name)
        require(kind in ("parameter", "buffer", "attribute"), "invalid tensor kind")
        require(type(t.get("requires_grad")) is bool, "invalid gradient flag")
        require(type(t.get("persistent")) is bool, "invalid persistence flag")
        dtype = t.get("dtype")
        require(isinstance(dtype, str) and dtype in DTYPE_BYTES, "unsupported dtype")
        require(integer(t.get("block"), 0, len(blocks)-1), "invalid tensor block")
        require(integer(t.get("object"), 0, len(entries)-1), "invalid object alias")
        require(integer(t.get("storage_offset")), "invalid storage offset")
        shape, stride = t.get("shape"), t.get("stride")
        require(isinstance(shape, list) and isinstance(stride, list)
                and len(shape) == len(stride) <= 16, "invalid rank")
        require(all(integer(x, 1, 2**31-1) for x in shape), "empty or oversized tensor dimension")
        require(all(integer(x) for x in stride), "invalid stride")
        item = DTYPE_BYTES[dtype]
        count = math.prod(shape)
        block = blocks[t["block"]]
        last = t["storage_offset"] + sum((d-1)*s for d,s in zip(shape,stride))
        require(count * item <= MAX_IMAGE and (last+1)*item <= block["nbytes"],
                "tensor view out of bounds")
        require(kind != "parameter" or block["device_kind"] == "cuda" or m["source"].get("test_cpu") is True,
                "parameters must originate on CUDA")
        contiguous = True
        expected = 1
        for d,s in zip(reversed(shape),reversed(stride)):
            if d != 1 and s != expected:
                contiguous = False
            expected *= d
        if contiguous and t["storage_offset"] == 0 and count*item == block["nbytes"]:
            covered.add(t["block"])
        identity = (t["block"], dtype, tuple(shape), tuple(stride), t["storage_offset"], t["requires_grad"])
        require(t["object"] not in objects or objects[t["object"]] == identity,
                "inconsistent tensor object alias")
        objects[t["object"]] = identity
    require(len(covered) == len(blocks), "block not fully covered by a contiguous model tensor")
    return m


def load_manifest(directory):
    directory = Path(directory)
    path = directory / "manifest.json"
    require(path.stat().st_size <= MAX_MANIFEST, "manifest too large")
    return validate_manifest(json.loads(path.read_text(encoding="utf-8")),
                             (directory / "payload.bin").stat().st_size)


def slots(model):
    """Registered parameters, persistent/nonpersistent buffers, direct Tensor attributes."""
    import torch
    result = {}
    for prefix, module in model.named_modules():
        start = prefix + "." if prefix else ""
        for kind, mapping in (("parameter", module._parameters), ("buffer", module._buffers),
                              ("attribute", vars(module))):
            for name, value in mapping.items():
                if isinstance(value, torch.Tensor):
                    result[start+name] = (module, name, kind, value,
                                          kind != "buffer" or name not in module._non_persistent_buffers_set)
    return result


def storage_key(t):
    s = t.untyped_storage()
    return str(s.device), s.data_ptr(), s.nbytes()


def raw_storage(t):
    import torch
    s = t.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(s, 0, (s.nbytes(),), (1,))


def describe(model, device, source):
    import torch
    device = torch.device(device)
    groups, objs, representatives, entries, blocks = {}, {}, [], [], []
    end = 0
    for name, (_, _, kind, t, persistent) in slots(model).items():
        require(t.layout == torch.strided and t.device in (device, torch.device("cpu")),
                "unsupported tensor layout or device: " + name)
        require(not t.is_conj() and not t.is_neg() and not t.is_quantized, "unsupported tensor flags")
        require(t.numel() > 0, "empty tensor unsupported: " + name)
        key = storage_key(t)
        if key not in groups:
            i = groups[key] = len(blocks)
            size = t.untyped_storage().nbytes()
            end = align(end)
            blocks.append({"id": i, "offset": end, "nbytes": size,
                           "device_kind": t.device.type, "sha256": "0"*64})
            representatives.append(t)
            end += size
        entries.append({"name": name, "kind": kind, "persistent": persistent,
                        "block": groups[key], "object": objs.setdefault(id(t), len(objs)),
                        "dtype": str(t.dtype).removeprefix("torch."),
                        "shape": list(t.shape), "stride": list(t.stride()),
                        "storage_offset": t.storage_offset(), "requires_grad": t.requires_grad})
    m = {"version": VERSION, "byteorder": sys.byteorder, "source": source,
         "payload_bytes": end, "blocks": blocks, "tensors": entries}
    validate_manifest(m, end)
    return m, representatives


def chunks(nbytes, chunk_size):
    for off in range(0, nbytes, chunk_size):
        yield off, min(chunk_size, nbytes-off)


def read_exact(f, view):
    offset = 0
    while offset < len(view):
        n = f.readinto(view[offset:])
        if not n:
            raise ValueError("truncated payload")
        offset += n


def capture(model, directory, device, source, chunk_size):
    """Serialize only fully-covered model storage, excluding allocator slack."""
    import torch
    require(integer(chunk_size, 1, 512*1024**2), "invalid chunk size")
    directory = Path(directory)
    require(not directory.exists(), "image directory already exists")
    directory.parent.mkdir(parents=True, exist_ok=True)
    manifest, reps = describe(model, device, source)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    temporary = Path(tempfile.mkdtemp(prefix=".image-", dir=directory.parent))
    try:
        with (temporary / "payload.bin").open("wb") as f, torch.no_grad():
            end = 0
            for b,t in zip(manifest["blocks"], reps):
                f.write(bytes(b["offset"]-end))
                raw = raw_storage(t)
                h = hashlib.sha256()
                for off,n in chunks(b["nbytes"], chunk_size):
                    host = raw[off:off+n].cpu()
                    view = memoryview(host.numpy()).cast("B")
                    h.update(view)
                    f.write(view)
                b["sha256"] = h.hexdigest()
                end = b["offset"] + b["nbytes"]
            f.flush()
            os.fsync(f.fileno())
        with (temporary / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        require(not directory.exists(), "image directory already exists")
        temporary.rename(directory)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


def check_skeleton(model, manifest):
    actual = slots(model)
    expected = {t["name"]: t for t in manifest["tensors"]}
    require(actual.keys() == expected.keys(), "model skeleton tensor names differ")
    for name, (_, _, kind, t, persistent) in actual.items():
        e = expected[name]
        require(kind == e["kind"] and persistent == e["persistent"] and list(t.shape) == e["shape"],
                "model skeleton mismatch: " + name)
    return actual


def load_blocks(directory, manifest, device, chunk_size, stages):
    """One allocation per source storage; bounded reusable pinned staging."""
    import torch
    require(integer(chunk_size, 1, 512*1024**2), "invalid chunk size")
    device = torch.device(device)
    with stages.stage("image_allocate_blocks"):
        blocks = [torch.empty(b["nbytes"], dtype=torch.uint8,
                              device=device if b["device_kind"] == "cuda" else "cpu")
                  for b in manifest["blocks"]]
        host = torch.empty(min(chunk_size, manifest["payload_bytes"]), dtype=torch.uint8,
                           pin_memory=device.type == "cuda")
        view = memoryview(host.numpy()).cast("B")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    # Read/hash/copy measured together, including synchronization. Hashes always checked.
    with stages.stage("image_read_hash_copy"):
        with (Path(directory) / "payload.bin").open("rb", buffering=0) as f, torch.no_grad():
            for b,dst in zip(manifest["blocks"], blocks):
                f.seek(b["offset"])
                h = hashlib.sha256()
                for off,n in chunks(b["nbytes"], len(view)):
                    read_exact(f, view[:n])
                    h.update(view[:n])
                    dst[off:off+n].copy_(host[:n], non_blocking=dst.is_cuda)
                    if dst.is_cuda:
                        torch.cuda.synchronize(device)
                require(h.hexdigest() == b["sha256"], "block checksum mismatch")
    return blocks


def bind(model, manifest, blocks):
    import torch
    actual = check_skeleton(model, manifest)
    param_ids = {t["object"] for t in manifest["tensors"] if t["kind"] == "parameter"}
    objects = {}
    with torch.no_grad():
        for e in manifest["tensors"]:
            module,name,kind,_,_ = actual[e["name"]]
            oid = e["object"]
            if oid not in objects:
                raw = blocks[e["block"]]
                t = torch.empty(0, dtype=getattr(torch,e["dtype"]), device=raw.device)
                t.set_(raw.untyped_storage(), e["storage_offset"], tuple(e["shape"]), tuple(e["stride"]))
                if oid in param_ids:
                    t = torch.nn.Parameter(t, requires_grad=e["requires_grad"])
                else:
                    t.requires_grad_(e["requires_grad"])
                objects[oid] = t
            setattr(module,name,objects[oid])
    return model


def validate_bound(model, manifest, device):
    actual = check_skeleton(model, manifest)
    expected_groups, actual_groups = {}, {}
    expected_objects, actual_objects = {}, {}
    representatives = {}
    import torch
    device = torch.device(device)
    for e in manifest["tensors"]:
        t = actual[e["name"]][3]
        b = manifest["blocks"][e["block"]]
        require(t.device == (device if b["device_kind"] == "cuda" else torch.device("cpu"))
                and str(t.dtype).removeprefix("torch.") == e["dtype"]
                and list(t.shape) == e["shape"] and list(t.stride()) == e["stride"]
                and t.storage_offset() == e["storage_offset"] and t.requires_grad == e["requires_grad"]
                and t.untyped_storage().nbytes() == b["nbytes"], "bound tensor mismatch: "+e["name"])
        key = storage_key(t)
        group = e["block"]
        require(expected_groups.setdefault(group,key)==key and actual_groups.setdefault(key,group)==group,
                "storage alias mismatch")
        oid = e["object"]
        require(expected_objects.setdefault(oid,id(t))==id(t) and actual_objects.setdefault(id(t),oid)==oid,
                "tensor object alias mismatch")
        representatives[group] = t
    return representatives


def verify_readback(model, manifest, device, chunk_size):
    """Read actual bound GPU storage back and compare captured hashes."""
    reps = validate_bound(model, manifest, device)
    for b in manifest["blocks"]:
        raw = raw_storage(reps[b["id"]])
        h = hashlib.sha256()
        for off,n in chunks(b["nbytes"],chunk_size):
            host = raw[off:off+n].cpu()
            h.update(memoryview(host.numpy()).cast("B"))
        require(h.hexdigest()==b["sha256"], "bound storage bytes differ from capture")
    return {"verified_blocks": len(reps), "verified_bytes": sum(b["nbytes"] for b in manifest["blocks"]),
            "bitwise_storage_equal": True, "storage_and_object_aliases_equal": True}
