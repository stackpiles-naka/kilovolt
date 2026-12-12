"""006c-wide-fast: reuse certified image, skip source materialization, pipeline restore.

Exact pinned Qwen4-Exp experiment, not a general safetensors loader.
The one-time CPU source certification is outside measured server startup.
Image payload hashes and final live device readback remain mandatory.
A failed load is never published; this process must be discarded.
"""
from __future__ import annotations

import ast
import contextlib
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import threading
import time
from types import SimpleNamespace

INDEX_SHA256 = "581b2f89c4b1d9150e3331db0814257242c8b98817facd8c7f6ef9e7df64344d"
CHECKPOINT_SHA256 = "25117ac77b3a0acb253d52b23a7c394b9f6af6571580ac41048d8dc3c7c6282c"
TOTAL_BYTES = 33739904640
SOURCE_BYTES = 33739902720
SOURCE_KEYS = 61650
CHUNK = 32 * 1024**2
SLOTS = 4
HASH_WORKERS = 2
PROBE = Path("/kilovolt-probe")
REPORT = Path("/kilovolt-report")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def wide_module():
    return runpy.run_path(str(PROBE / "wide_storage.py"))


def sample_module():
    return runpy.run_path(str(PROBE / "storage_sample.py"))


def file_signatures(files):
    rows = []
    for path in files:
        s = path.stat()
        rows.append((path.name, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return rows


def checkpoint_fingerprint(weights):
    """Host-only full fingerprint matching Experiment 005g serialization."""
    files = [weights / "config.json", *sorted(weights.glob("*.safetensors"))]
    require(len(files) == 34, "checkpoint shard count mismatch")
    before = file_signatures(files)
    started = time.perf_counter()
    records = []
    for path in files:
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        records.append([path.name, path.stat().st_size, sha])
    fingerprint = hashlib.sha256(json.dumps(records, separators=(",", ":"),
                                           ensure_ascii=True).encode()).hexdigest()
    require(file_signatures(files) == before, "checkpoint changed during fingerprint")
    require(fingerprint == CHECKPOINT_SHA256, "checkpoint fingerprint mismatch: " + fingerprint)
    return files, before, {"checkpoint_sha256": fingerprint,
                          "fingerprint_seconds": time.perf_counter()-started,
                          "checkpoint_files": len(files),
                          "fingerprinted_bytes": sum(row[1] for row in records)}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def read_header(path):
    """Strict extent partition; payloads are not read by this function."""
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(8)
        require(len(raw) == 8, "truncated safetensors header length")
        size = int.from_bytes(raw, "little")
        require(0 < size <= 100_000_000 and size <= path.stat().st_size-8,
                "invalid safetensors header length")
        header = f.read(size)
        require(len(header) == size, "truncated safetensors header")
    values = json.loads(header, object_pairs_hook=unique_object)
    payload = path.stat().st_size - 8 - size
    rows = {}
    for key, item in values.items():
        if key == "__metadata__":
            continue
        lo, hi = item["data_offsets"]
        require(type(lo) is int and type(hi) is int and 0 <= lo <= hi <= payload,
                "invalid safetensors extent")
        rows[key] = item
    end = 0
    for lo, hi in sorted(row["data_offsets"] for row in rows.values()):
        require(lo == end, "safetensors overlapping or uncovered extent")
        end = hi
    require(end == payload, "safetensors payload coverage mismatch")
    return 8+size, rows


def header_extents(path):
    _, rows = read_header(path)
    return {key: row["data_offsets"][1]-row["data_offsets"][0]
            for key,row in rows.items()}


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=True).encode()).hexdigest()


# Intentionally limited to byte-addressable types supported by the installed
# torch build. Unknown, sub-byte or packed dtypes fail closed.
HEADER_DTYPES = {
    "BOOL":"bool", "U8":"uint8", "I8":"int8", "U16":"uint16", "I16":"int16",
    "U32":"uint32", "I32":"int32", "U64":"uint64", "I64":"int64",
    "F16":"float16", "BF16":"bfloat16", "F32":"float32", "F64":"float64",
    "F8_E4M3":"float8_e4m3fn", "F8_E5M2":"float8_e5m2",
}


def descriptor(row):
    import torch
    require(row.get("dtype") in HEADER_DTYPES,"unsupported checkpoint dtype")
    dtype = getattr(torch,HEADER_DTYPES[row["dtype"]])
    shape = row["shape"]
    require(isinstance(shape,list) and len(shape)<=16 and
            all(type(x) is int and 0<=x<=2**31-1 for x in shape),"invalid tensor shape")
    lo,hi=row["data_offsets"]
    itemsize=torch.empty((),dtype=dtype,device="cpu").element_size()
    require(math.prod(shape)*itemsize==hi-lo,"tensor byte extent disagrees with shape/dtype")
    return dtype,shape,hi-lo


def tensor_digest(tensor):
    import torch
    require(tensor.device.type=="cpu" and tensor.is_contiguous(),"expected contiguous CPU tensor")
    raw=tensor.detach().reshape(-1).view(torch.uint8)
    return hashlib.sha256(memoryview(raw.numpy())).hexdigest()


def readinto_exact(f, dest):
    n=0
    while n<len(dest):
        count=f.readinto(dest[n:])
        require(count is not None and count>0,"truncated tensor payload")
        n+=count


def readinto_shard(path, names, certificate):
    """Read only retained extents directly into their final CPU storage.

    The native safetensors implementation produced the certificate during the
    source preflight. Validate the actual bytes here before returning tensors.
    No mmap of payloads and no weight-file rewrite.
    """
    import torch
    base, rows = read_header(path)
    require(set(names)<=set(rows) and set(certificate)==set(names),
            "retained certificate key coverage mismatch")
    result={}
    read_s=hash_s=allocation_s=0.0
    nbytes=0
    with open(path,"rb",buffering=0) as f:
        for name in sorted(names,key=lambda key:rows[key]["data_offsets"][0]):
            row=rows[name]
            dtype,shape,size=descriptor(row)
            expected=certificate[name]
            require(expected["dtype"]==str(dtype) and expected["shape"]==shape and
                    expected["nbytes"]==size,"retained descriptor mismatch: "+name)
            t=time.perf_counter()
            raw=torch.empty(size,dtype=torch.uint8,device="cpu")
            mv=memoryview(raw.numpy())
            allocation_s+=time.perf_counter()-t
            t=time.perf_counter()
            f.seek(base+row["data_offsets"][0])
            readinto_exact(f,mv)
            read_s+=time.perf_counter()-t
            t=time.perf_counter()
            require(hashlib.sha256(mv).hexdigest()==expected["sha256"],
                    "retained tensor checksum mismatch: "+name)
            hash_s+=time.perf_counter()-t
            result[name]=raw.view(dtype).reshape(shape)
            nbytes+=size
            del mv,raw
    return result,{"payload_bytes_read":nbytes,"file_read_s":read_s,
                   "sha256_s":hash_s,"allocation_s":allocation_s}


def certify_retained(shards, plan):
    """Independent native-reader SHA-256 of every retained mixed-shard tensor."""
    from safetensors import safe_open
    started=time.perf_counter()
    cert={"schema":"kilovolt-retained-source-1","checkpoint_sha256":CHECKPOINT_SHA256,
          "index_sha256":INDEX_SHA256,"shards":{}}
    total=count=0
    stats=[]
    for value in shards:
        path=os.fspath(value)
        names,omit=plan[path]
        if not omit:
            continue
        _,rows=read_header(path)
        per={}
        t=time.perf_counter()
        with safe_open(path,framework="pt",device="cpu") as f:
            require(set(f.keys())==names,"native certificate shard key mismatch")
            for name in sorted(names-omit):
                dtype,shape,size=descriptor(rows[name])
                tensor=f.get_tensor(name)
                require(tensor.dtype==dtype and list(tensor.shape)==shape and
                        tensor.numel()*tensor.element_size()==size,"native certificate descriptor mismatch")
                per[name]={"dtype":str(dtype),"shape":shape,"nbytes":size,
                           "sha256":tensor_digest(tensor)}
                total+=size
                count+=1
                del tensor
        cert["shards"][Path(path).name]=per
        stats.append({"shard":Path(path).name,"keys":len(per),
                      "bytes":sum(v["nbytes"] for v in per.values()),
                      "seconds":time.perf_counter()-t})
    return cert,{"status":"certified","sha256":canonical_digest(cert),"keys":count,
                 "bytes":total,"shards":len(stats),"seconds":time.perf_counter()-started,
                 "per_shard":stats}


class SelectiveShardFilter:
    """Created on caller thread, shared by native bounded shard workers."""
    def __init__(self, paths, expected, expected_bytes, report_dir=REPORT,
                 *, reader="mmap", certificate=None, report_prefix="", normalize_names=True):
        require(report_prefix in ("","draft-"),"unexpected report prefix")
        self.report_prefix=report_prefix
        require(reader in ("mmap","readinto"),"unsupported selective reader")
        self.reader=reader
        self.certificate=certificate
        self.shard_stats={}
        self.direct_stats={}
        self.expected = set(expected)
        self.plan = {}
        self.lock = threading.Lock()
        self.loaded = set()
        self.report_dir = report_dir
        self.started = time.perf_counter()
        seen = set()
        count = 0
        for value in paths:
            path = os.fspath(value)
            require(path not in self.plan, "duplicate shard")
            rows = header_extents(path)
            def normalize(key):
                return key.replace("model.language_model.", "model.") if normalize_names else key
            omitted = {key for key in rows if normalize(key) in self.expected}
            for key in omitted:
                name = normalize(key)
                require(name not in seen, "duplicate omitted key: " + name)
                seen.add(name)
                count += rows[key]
            self.plan[path] = (set(rows), omitted)
        require(seen == self.expected and count == expected_bytes,
                "selective source key/byte coverage mismatch")
        self.expected_bytes = expected_bytes
        if self.reader=="readinto":
            require(isinstance(certificate,dict) and
                    certificate.get("schema")=="kilovolt-retained-source-1" and
                    certificate.get("checkpoint_sha256")==CHECKPOINT_SHA256 and
                    certificate.get("index_sha256")==INDEX_SHA256,"invalid retained certificate")
            expected_shards={Path(p).name:names-omit for p,(names,omit) in self.plan.items() if omit}
            require(set(certificate["shards"])==set(expected_shards),"retained certificate shard mismatch")
            for shard,names in expected_shards.items():
                require(set(certificate["shards"][shard])==names,"retained certificate key mismatch")

    def omits(self, path):
        return bool(self.plan[os.fspath(path)][1])

    def load(self, path):
        from safetensors import safe_open
        path = os.fspath(path)
        names, omitted = self.plan[path]
        require(bool(omitted), "unfiltered shard entered selective branch")
        direct=None
        if self.reader=="readinto":
            result,direct=readinto_shard(path,names-omitted,
                                       self.certificate["shards"][Path(path).name])
        else:
            with safe_open(path, framework="pt", device="cpu") as f:
                require(set(f.keys()) == names, "shard header keys changed")
                # Crucial: no get_tensor call for the certified omitted names.
                result = {name: f.get_tensor(name) for name in sorted(names-omitted)}
        with self.lock:
            if direct is not None:
                self.direct_stats[path]=direct
            require(path not in self.loaded, "duplicate selective shard materialization")
            self.loaded.add(path)
        return result

    def record_shard(self,path,result,seconds):
        path=os.fspath(path)
        names,omit=self.plan[path]
        require(set(result)==names-omit,"materialized key coverage mismatch")
        item={"shard":Path(path).name,"mode":self.reader if omit else "native_buffered",
              "retained_keys":len(result),"omitted_keys":len(omit),
              "retained_bytes":sum(t.numel()*t.element_size() for t in result.values()),
              "materialization_seconds":seconds}
        with self.lock:
            require(path not in self.shard_stats,"duplicate shard timing")
            if path in self.direct_stats:
                item.update(self.direct_stats[path])
                require(item["payload_bytes_read"]==item["retained_bytes"],"direct read byte count mismatch")
            self.shard_stats[path]=item

    def finish(self):
        planned = {p for p, (_, omitted) in self.plan.items() if omitted}
        require(self.loaded == planned, "incomplete selective shard consumption")
        require(set(self.shard_stats)==set(self.plan),"incomplete materialization profile")
        result = {"omitted_keys": len(self.expected),
                  "omitted_checkpoint_bytes": self.expected_bytes}
        sample = sample_module()
        sample["write_report"](self.report_dir/(self.report_prefix+"omission.json"), result)
        stats = {**result, "filtered_shards": len(planned),
                 "unchanged_buffered_shards": len(self.plan)-len(planned),
                 "selected_shard_retained_keys": sum(len(names-omit) for names,omit in self.plan.values() if omit),
                 "selected_payload_materialized": False,
                 "reader":self.reader,
                 "shard_materialization":[self.shard_stats[p] for p in sorted(self.plan)],
                 "materialized_bytes":sum(x["retained_bytes"] for x in self.shard_stats.values()),
                 "direct_bytes_read":sum(x["payload_bytes_read"] for x in self.direct_stats.values()),
                 "iterator_elapsed_seconds": time.perf_counter()-self.started,
                 "scope": "logical tensor materialization skipped; physical disk reads not measured"}
        sample["write_report"](self.report_dir/(self.report_prefix+"selective.json"), stats)
        print("KILOVOLT_FAST_OMISSION",json.dumps(stats),flush=True)


def ple_module():
    return runpy.run_path(str(PROBE / "ple_direct.py"))


def ple_enabled():
    return os.environ.get("KILOVOLT_PLE_DIRECT","0")=="1"


def omission_plan():
    wide=wide_module()
    expected=set().union(*(wide["source_names"](i) for i in range(wide["LAYERS"])))
    require(len(expected)==SOURCE_KEYS,"source plan count")
    size=SOURCE_BYTES
    if ple_enabled():
        names,n=ple_module()["omission_spec"](globals())
        require(not (expected & names),"PLE source plan overlaps wide plan")
        expected.update(names)
        size+=n
    return expected,size


def residual_enabled():
    return os.environ.get("KILOVOLT_RESIDUAL_IMAGE","0")=="1"


def residual_module():
    return runpy.run_path(str(PROBE/"residual_image.py"))


def effective_omission_plan():
    expected,size=omission_plan()
    if residual_enabled():
        names,n=residual_module()["extra_omission"]()
        require(not expected&names,"residual omission overlaps existing image")
        expected.update(names)
        size+=n
    return expected,size


def make_filter(paths):
    wide = wide_module()
    require(len(paths) == 33 and all(Path(p).parent == Path("/weights") for p in paths),
            "unexpected source shard list")
    expected,size=effective_omission_plan()
    reader=os.environ.get("KILOVOLT_SELECTIVE_READER","mmap")
    require(not ple_enabled() or reader=="mmap","PLE direct requires proven mmap selective reader")
    certificate=None
    if reader=="readinto":
        certificate=json.loads((REPORT/"retained-certification.json").read_text())
        require(canonical_digest(certificate)==os.environ["KILOVOLT_RETAINED_CERT_SHA256"],
                "retained certificate digest mismatch")
    return SelectiveShardFilter(paths, expected, size, reader=reader,
                                certificate=certificate)


def mtp_module():
    return runpy.run_path(str(PROBE/"mtp_image.py"))


def mtp_enabled():
    return os.environ.get("KILOVOLT_MTP_MODE")=="rebind"


def draft_role_enabled():
    return os.environ.get("KILOVOLT_DRAFT_ROLE_SELECTIVE","0")=="1"


def draft_role_module():
    return runpy.run_path(str(PROBE/"draft_role.py"))


def make_draft_filter(paths):
    require(mtp_enabled(),"unexpected draft selective filter")
    require(len(paths)==33 and all(Path(p).parent==Path("/weights") for p in paths),
            "unexpected draft source shard list")
    mtp=mtp_module()
    expected=mtp["source_names"]()
    require(len(expected)==mtp["SOURCE_KEYS"],"unexpected draft source plan")
    if draft_role_enabled():
        omitted,plan=draft_role_module()["build_plan"](paths,header_extents,
                                                       expected,mtp["TOTAL_BYTES"])
        sample_module()["write_report"](REPORT/"draft-role-plan.json",plan)
        return SelectiveShardFilter(paths,omitted,plan["omitted_checkpoint_bytes"],
                                    reader="mmap",report_prefix="draft-",
                                    normalize_names=False)
    # Default remains the verified 006e expert-only omission.
    return SelectiveShardFilter(paths,expected,mtp["TOTAL_BYTES"],
                                reader="mmap",report_prefix="draft-")


def prepare_draft(model,weights):
    require(mtp_enabled(),"unexpected draft restore")
    mtp_module()["restore_native"](model,globals())
    if draft_role_enabled():
        return draft_role_module()["checked_weights"](weights,REPORT)
    return weights


def patch_weight_utils(source):
    """Preserve native sliding window/order; draft filtering is opt-in."""
    tree = ast.parse(source)
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef)
           and n.name=="buffered_multi_thread_safetensors_weights_iterator"]
    inner, = [n for n in fn.body if isinstance(n,ast.FunctionDef) and n.name=="_load_file"]
    branch, = [n for n in inner.body if isinstance(n,ast.If)
               and isinstance(n.test,ast.Name) and n.test.id=="disable_mmap"]
    require(ast.get_docstring(fn) is not None and fn.body[0].end_lineno < branch.lineno,
            "unexpected native iterator structure")
    require(not any(isinstance(n, ast.Return) for n in fn.body),
            "unexpected native early return")
    lines = source.splitlines(keepends=True)
    require(lines[branch.lineno-1].strip()=="if disable_mmap:","unexpected shard branch")
    # Insert in reverse line order to preserve source locations.
    lines.insert(fn.end_lineno, "    if _kv_filter is not None:\n        _kv_filter.finish()\n")
    lines.insert(inner.end_lineno,
        "    _kv_original_load_file = _load_file\n"
        "    def _load_file(st_file):\n"
        "        if _kv_filter is None:\n"
        "            return _kv_original_load_file(st_file)\n"
        "        started = _kv_clock.perf_counter()\n"
        "        result = _kv_original_load_file(st_file)\n"
        "        _kv_filter.record_shard(st_file, result, _kv_clock.perf_counter()-started)\n"
        "        return result\n")
    lines[branch.lineno-1:branch.lineno] = [
        "        if _kv_filter is not None and _kv_filter.omits(st_file):\n",
        "            result = _kv_filter.load(st_file)\n",
        "        elif disable_mmap:\n",
    ]
    lines.insert(fn.body[0].end_lineno,
        "    from sglang.srt.model_loader.loader import _KILOVOLT_DRAFT_LOAD\n"
        "    import time as _kv_clock\n"
        "    _kv_filter = None\n"
        "    if _KILOVOLT_DRAFT_LOAD.get() is False:\n"
        "        import runpy\n"
        "        _kv_filter = runpy.run_path('/kilovolt-probe/inventory.py')['make_filter'](hf_weights_files)\n"
        "    elif _KILOVOLT_DRAFT_LOAD.get() is True:\n"
        "        import os as _kv_os\n"
        "        if _kv_os.environ.get('KILOVOLT_MTP_MODE') == 'rebind':\n"
        "            import runpy\n"
        "            _kv_filter = runpy.run_path('/kilovolt-probe/inventory.py')['make_draft_filter'](hf_weights_files)\n")
    result = "".join(lines)
    compile(result,"<weight_utils>","exec")
    return result


def snapshot():
    import torch
    def read_fields(path, wanted):
        result = {}
        for line in Path(path).read_text().splitlines():
            key,sep,value = line.partition(":")
            if sep and key in wanted:
                result[key] = int(value.split()[0])
        return result
    torch.cuda.synchronize()
    free,total = torch.cuda.mem_get_info()
    stats = torch.cuda.memory_stats()
    result = {
        "cuda_free_bytes":free,"cuda_total_bytes":total,
        "cuda_allocated_bytes":torch.cuda.memory_allocated(),
        "cuda_reserved_bytes":torch.cuda.memory_reserved(),
        "cuda_inactive_split_bytes":stats.get("inactive_split_bytes.all.current"),
        "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes":torch.cuda.max_memory_reserved(),
        "proc_status_kib":read_fields("/proc/self/status",{"VmRSS","RssAnon","RssFile","RssShmem","VmSwap","VmLck","VmPin"}),
        "host_meminfo_kib":read_fields("/proc/meminfo",{"MemFree","MemAvailable","Cached","SwapFree","SReclaimable","Shmem"}),
    }
    fn = getattr(torch.cuda.memory,"host_memory_stats",None)
    if fn is not None:
        try:
            result["pinned_allocator_stats"] = {k:v for k,v in fn().items()
                                               if k.endswith(".current")}
        except (RuntimeError,NotImplementedError,AttributeError) as exc:
            result["pinned_stats_unavailable"] = type(exc).__name__
    return result


def reclaim():
    import torch
    start = time.perf_counter()
    torch.cuda.synchronize()
    gc.collect()
    trim = ctypes.CDLL(None).malloc_trim
    trim.argtypes=[ctypes.c_size_t]
    trim.restype=ctypes.c_int
    trimmed=trim(0)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return {"seconds":time.perf_counter()-start,"malloc_trim_result":trimmed}


def resolve_parameter(layer, i, path):
    p = f"model.layers.{i}."
    require(path.startswith(p),"wrong layer path")
    obj = layer
    for name in path[len(p):].split("."):
        obj = getattr(obj,name)
    return obj


def native_destinations(sample, layer, i, manifest):
    """Reuse whole native storages; only fused qkvz+ba needs new storage."""
    import torch
    sizes = sample["DTYPE_BYTES"]
    raw = []
    reused = 0
    for b in manifest["blocks"]:
        full = [v for v in manifest["views"] if v["block"] == b["id"]
                and v["kind"] == "parameter" and v["byte_offset"] == 0
                and math.prod(v["shape"])*sizes[v["dtype"]] == b["nbytes"]]
        if not full:
            fused = f"model.layers.{i}.linear_attn._fused_in_proj_weight"
            require(any(v["path"]==fused and v["block"]==b["id"] for v in manifest["views"]),
                    "unhandled destination block")
            require(b["nbytes"]==50593792,"unexpected fused destination size")
            raw.append(torch.empty(b["nbytes"],dtype=torch.uint8,device="cuda:0"))
            continue
        v=full[0]
        t=resolve_parameter(layer,i,v["path"])
        require(isinstance(t,torch.nn.Parameter) and
                str(t.dtype)==v["dtype"] and str(t.device)==b["device"] and
                list(t.shape)==v["shape"] and list(t.stride())==v["stride"] and
                t.storage_offset()==0 and t.is_contiguous() and
                t.untyped_storage().nbytes()==b["nbytes"] and
                bool(t.requires_grad)==v["requires_grad"],"native destination mismatch: "+v["path"])
        require(all(resolve_parameter(layer,i,x["path"]).untyped_storage()._cdata ==
                    t.untyped_storage()._cdata for x in full),"native destination aliases differ")
        raw.append(sample["byte_view"](t))
        reused += b["nbytes"]
    return raw,reused


class Stages:
    def stage(self, name):
        return contextlib.nullcontext()


def restore_layer(sample, directory, manifest, destinations):
    import torch
    if str(PROBE) not in sys.path:
        sys.path.insert(0,str(PROBE))
    from kilovolt.stage_pipeline import load_blocks
    size=sample["validate"](manifest)
    require((directory/"payload.bin").stat().st_size==size,"payload size mismatch")
    require(manifest["torch_version"]==str(torch.__version__) and
            manifest["cuda_version"]==torch.version.cuda and
            manifest["device_capability"]==list(torch.cuda.get_device_capability()),"incompatible runtime")
    adapted={"payload_bytes":size,"blocks":[{**b,"device_kind":"cuda"} for b in manifest["blocks"]]}
    metrics={}
    started=time.perf_counter()
    raw=load_blocks(directory,adapted,"cuda:0",CHUNK,Stages(),
                    hash_workers=HASH_WORKERS,slots=SLOTS,metrics=metrics,
                    destination_blocks=destinations)
    objects,views=sample["bind_views"](manifest,raw)
    return views,{"seconds":time.perf_counter()-started,"pipeline":metrics,
                  "bytes_read_and_hashed":size,"blocks":len(raw),"views":len(views),
                  "objects":len(objects)}


def prepare_target(model,weights):
    import torch
    wide=wide_module()
    sample=sample_module()
    index=wide["load_index"]()
    require(wide["canonical"](index)==INDEX_SHA256,"uncertified wide image")
    layers=wide["validate_model"](model)
    before=snapshot()
    started=time.perf_counter()
    results=[]
    reused_total=0
    io_stats=None
    if os.environ.get("KILOVOLT_RESTORE_IO","legacy")=="direct4":
        parallel=runpy.run_path(str(PROBE/"parallel_restore.py"))
        results,reused_total,io_stats=parallel["restore_wide"](layers,index,wide,sample,globals())
    else:
        for i,layer in enumerate(layers):
            directory,m=wide["manifest_for"](index,i,sample)
            t=time.perf_counter()
            dest,reused=native_destinations(sample,layer,i,m)
            views,result=restore_layer(sample,directory,m,dest)
            wide["bind_layer"](layer,i,views)
            del views,dest
            torch.cuda.synchronize()
            reused_total+=reused
            item={"layer":i,"reused_bytes":reused,"new_bytes":m["payload_bytes"]-reused,
                  "restore":result,"restore_bind_seconds":time.perf_counter()-t,
                  "cuda_allocated":torch.cuda.memory_allocated()}
            results.append(item)
            print("KILOVOLT_FAST_BIND",i,item["restore_bind_seconds"],flush=True)
    require(reused_total==TOTAL_BYTES-30*50593792,"unexpected native reuse coverage")
    after_bind=snapshot()
    require(after_bind["cuda_allocated_bytes"]<=before["cuda_allocated_bytes"]+128*1024**2,
            "unexpected retained CUDA allocation")
    trim=reclaim()
    binding={"status":"bound","index_sha256":INDEX_SHA256,"gpu_bytes_bound":TOTAL_BYTES,
             "reused_native_bytes":reused_total,"new_storage_bytes":TOTAL_BYTES-reused_total,
             "restore_bind_seconds":time.perf_counter()-started,"layers":results,
             "memory_before":before,"memory_after_bind":after_bind,
             "reclaim":trim,"memory_after_reclaim":snapshot()}
    if io_stats is not None:
        binding["direct_io"]=io_stats
    sample["write_report"](REPORT/"binding.json",binding)
    if residual_enabled():
        require(os.environ.get("KILOVOLT_RESTORE_IO")=="direct4" and ple_enabled(),
                "residual pilot requires full direct4 restore")
        residual=residual_module()["restore"](model,sample)
        sample["write_report"](REPORT/"residual-binding.json",residual)
    # Native _load_file filters before get_tensor for the exact subset.
    # PLE is restored into its original native pinned allocation and the
    # original loader receives its row views for loaded-shard accounting.
    if ple_enabled():
        try:
            return ple_module()["restore"](model,weights,globals())
        except Exception as exc:
            sample["write_report"](REPORT/"wide-error.json",
                {"role":"target","mode":"ple-direct","type":type(exc).__name__,"error":str(exc)})
            raise
    return weights


def verify_live(model,out):
    import torch
    wide=wide_module()
    sample=sample_module()
    index=wide["load_index"]()
    layers=wide["validate_model"](model)
    binding=json.loads((out/"binding.json").read_text())
    omission=json.loads((out/"omission.json").read_text())
    require(binding["status"]=="bound" and binding["index_sha256"]==INDEX_SHA256,"incomplete binding")
    expected_keys,expected_bytes=effective_omission_plan()
    require(omission=={"omitted_keys":len(expected_keys),"omitted_checkpoint_bytes":expected_bytes},"incomplete omission")
    before=snapshot()
    started=time.perf_counter()
    workers=int(os.environ.get("KILOVOLT_VERIFY_WORKERS","1"))
    require(workers in (1,4),"unsupported verification worker count")
    verify_metrics=None
    if os.environ.get("KILOVOLT_RESTORE_IO","legacy")=="direct4":
        reader=runpy.run_path(str(PROBE/"parallel_restore.py"))
        require(reader["CHUNK"]==sample["CHUNK"],"restore/verification stage size differs")
        stage_factory=reader["allocate_gpu_stage"]
        stage_request_bytes=reader["CHUNK"]+reader["ALIGNMENT"]-1
        stage_policy="reuse-direct4-allocation-class"
    else:
        def stage_factory():
            return torch.empty(sample["CHUNK"],dtype=torch.uint8,device="cpu",pin_memory=True)
        stage_request_bytes=sample["CHUNK"]
        stage_policy="legacy"
    if workers==4:
        parallel=runpy.run_path(str(PROBE/"parallel_verify.py"))
        results,verify_metrics=parallel["verify_wide"](layers,index,wide,sample,stage_factory)
    else:
        stage=stage_factory()
        seen=set()
        results=[]
        for i,layer in enumerate(layers):
            _,expected=wide["manifest_for"](index,i,sample)
            t=time.perf_counter()
            actual,raw=wide["describe"](sample,layer,i,seen)
            actual["source_proof"]=expected["source_proof"]
            # Verify actual device bytes once, after all native weight postprocess.
            # Source proof was performed in the separate preflight container.
            wide["stream_blocks"](sample,actual,raw,stage)
            require(actual==expected,"live model storage bytes/metadata mismatch: layer "+str(i))
            results.append({"layer":i,"verified_bytes":actual["payload_bytes"],
                            "seconds":time.perf_counter()-t})
            del actual,raw
        del stage
    verify_seconds=time.perf_counter()-started
    ple_result=ple_module()["verify"](model,globals()) if ple_enabled() else None
    residual_result=None
    if residual_enabled() and os.environ.get("KILOVOLT_STATE_AUDIT")!="1":
        require(workers==4,"qualified residual verification requires four workers")
        residual_result=residual_module()["verify_selected"](model,out,sample,stage_factory)
        sample["write_report"](out/"residual-live.json",residual_result)
    after=snapshot()
    trim=reclaim()
    final=snapshot()
    cache_before=before.get("pinned_allocator_stats",{}).get("allocated_bytes.current")
    cache_after=after.get("pinned_allocator_stats",{}).get("allocated_bytes.current")
    cache_final=final.get("pinned_allocator_stats",{}).get("allocated_bytes.current")
    staging={"policy":stage_policy,"request_bytes_per_worker":stage_request_bytes,
             "workers":workers,"logical_staging_bytes":workers*sample["CHUNK"],
             "pinned_cache_before_bytes":cache_before,"pinned_cache_after_bytes":cache_after,
             "pinned_cache_after_reclaim_bytes":cache_final,
             "pinned_cache_growth_bytes":None if cache_before is None or cache_final is None
                                         else cache_final-cache_before}
    print("KILOVOLT_VERIFY_STAGING",json.dumps(staging,sort_keys=True),flush=True)
    return {"status":"verified","verified_sample_bytes":TOTAL_BYTES,
            "ple":ple_result,
            "gpu_bytes_bound":TOTAL_BYTES,"verified_layers":40,"linear_layers":30,
            "index_sha256":INDEX_SHA256,"source_checks_preflight":SOURCE_KEYS,
            "binding":binding,"omission":omission,
            "selective":json.loads((out/"selective.json").read_text()),
            "verification_seconds":verify_seconds,"layers":results,
            "verification_workers":workers,"parallel_verification":verify_metrics,
            "memory_before_verification":before,"memory_after_verification":after,
            "reclaim":trim,"memory_after_reclaim":final,
            "verification_staging":staging,
            **({"residual_live":residual_result} if residual_result is not None else {}),
            "scope":"one final live SHA256 readback; no checkpoint reread in startup verification"}


def capture(runner,role,output_dir):
    sample=sample_module()
    out=Path(output_dir)
    try:
        if role=="draft":
            result=(mtp_module()["verify_live"](runner.model,globals()) if mtp_enabled()
                    else {"status":"native_draft_load","memory_after_reclaim":snapshot()})
        else:
            result=verify_live(runner.model,out)
        sample["write_report"](out/(role+".json"),{"schema":"kilovolt-sglang-wide-1",
                                                  "role":role,"summary":result})
    except Exception as exc:
        sample["write_report"](out/"wide-error.json",{"role":role,"mode":"fast",
                            "type":type(exc).__name__,"error":str(exc)})
        raise


def cpu_proof_layer(sample, m, directory, i):
    """Read-only private mapping; reconstruct only source-proof views on CPU."""
    import torch
    n=m["payload_bytes"]
    require((directory/"payload.bin").stat().st_size==n,"audit payload length")
    data=torch.from_file(str(directory/"payload.bin"),shared=False,size=n,dtype=torch.uint8,device="cpu")
    for b in m["blocks"]:
        region=data[b["offset"]:b["offset"]+b["nbytes"]]
        require(hashlib.sha256(memoryview(region.numpy())).hexdigest()==b["sha256"],
                "audit image block hash mismatch")
    views={}
    for v in m["views"]:
        b=m["blocks"][v["block"]]
        dtype=getattr(torch,v["dtype"].removeprefix("torch."))
        size=sample["DTYPE_BYTES"][v["dtype"]]
        absolute=b["offset"]+v["byte_offset"]
        require(absolute%size==0,"audit typed offset alignment")
        views[v["path"]]=torch.empty(0,dtype=dtype,device="cpu").set_(
            data.untyped_storage(),absolute//size,tuple(v["shape"]),tuple(v["stride"]))
    p=f"model.layers.{i}."
    ep=p+"mlp.experts."
    layer=SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(**{
        name:views[ep+name] for name in ("w13_weight","w2_weight","w13_weight_scale_inv","w2_weight_scale_inv")})))
    lp=p+"linear_attn."
    if lp+"A_log" in views:
        layer.linear_attn=SimpleNamespace(
            in_proj_qkvz=SimpleNamespace(weight=views[lp+"in_proj_qkvz.weight"]),
            in_proj_ba=SimpleNamespace(weight=views[lp+"in_proj_ba.weight"]),
            conv1d=SimpleNamespace(weight=views[lp+"conv1d.weight"]),
            A_log=views[lp+"A_log"],dt_bias=views[lp+"dt_bias"])
    return layer


def audit():
    import torch
    torch.set_num_threads(1)
    require(not torch.cuda.is_available(),"audit must run without visible CUDA device")
    sample=sample_module()
    wide=wide_module()
    index=wide["load_index"]()
    require(wide["canonical"](index)==INDEX_SHA256,"unexpected audit index")
    started=time.perf_counter()
    rows=[]
    with wide["checkpoint_reader"]() as get:
        for i in range(40):
            directory,m=wide["manifest_for"](index,i,sample)
            t=time.perf_counter()
            layer=cpu_proof_layer(sample,m,directory,i)
            proof=wide["prove"](sample,layer,i,get)
            require(proof==m["source_proof"],"audit source proof mismatch")
            rows.append({"layer":i,"bytes":m["payload_bytes"],"source_checks":proof["source_checks"],
                         "seconds":time.perf_counter()-t})
            del layer
    require(sum(r["bytes"] for r in rows)==TOTAL_BYTES and
            sum(r["source_checks"] for r in rows)==SOURCE_KEYS,"audit incomplete")
    result={"status":"certified",
            "index_sha256":INDEX_SHA256,"verified_bytes":TOTAL_BYTES,"source_checks":SOURCE_KEYS,
            "audit_seconds":time.perf_counter()-started,"layers":rows}
    if os.environ.get("KILOVOLT_SELECTIVE_READER","mmap")=="readinto":
        shards=sorted(Path("/weights").glob("*.safetensors"))
        expected=set().union(*(wide["source_names"](i) for i in range(wide["LAYERS"])))
        plan=SelectiveShardFilter(shards,expected,SOURCE_BYTES)
        cert,stats=certify_retained(shards,plan.plan)
        sample["write_report"](REPORT/"retained-certification.json",cert)
        result["retained_certification"]=stats
        print("KILOVOLT_RETAINED_CERTIFIED",stats["keys"],stats["bytes"],stats["seconds"],flush=True)
    if ple_enabled():
        require(os.environ.get("KILOVOLT_SELECTIVE_READER","mmap")=="mmap","unsupported PLE reader combination")
        result["ple_certification"]=ple_module()["certify"](globals())
        print("KILOVOLT_PLE_CERTIFIED",json.dumps(result["ple_certification"]),flush=True)
    print("KILOVOLT_FAST_AUDIT "+json.dumps(result),flush=True)


if __name__=="__main__":
    if sys.argv[1:]!=["audit"]:
        raise SystemExit("usage: inventory.py audit")
    audit()
