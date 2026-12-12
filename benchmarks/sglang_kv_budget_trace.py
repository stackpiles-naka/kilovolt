"""006j-r5: observe the native KV budget and optionally reclaim idle memory.

Only one exact-source guarded native method is decorated. The original
function executes once, with its original arguments, budget, result and
exceptions. No fabricated memory reading, capacity override or graph change.
Trace is confined to the current thread during native sizing, not inference.
"""
from __future__ import annotations

import ast
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

PREFIX = "KILOVOLT_KV_BUDGET_TRACE "
NATIVE = {
    "mem_cache/kv_cache_configurator.py":
        "6d25d16f2489483bd6f39bc70bab4212154e81d32668be997a75882725edb228",
    "model_executor/pool_configurator.py":
        "f34ab973d1e2bb74c8364c804126d782a38d3f74d5affe003a6de1f29860ef25",
    "utils/device.py":
        "4262028c2ffbf43a43b993da48b206d4c346ff057a5d0fbb912575132c75f430",
    "model_executor/model_runner.py":
        "80b0d11deb77e3ae2d141f9e578e67d857392faa6cb1550261e2a863924ba013",
    "managers/scheduler.py":
        "2f925c4e8785a316cff2d2b42cf259bc3c5ca434cbb6d875b5a43f92fa4cad0d",
}
CONFIG = "mem_cache/kv_cache_configurator.py"
REQUIRED = {"_profile_available_bytes", "config_from_budget",
            "_apply_token_constraints", "_resolve_memory_pool_config"}
INTEREST = re.compile(
    r"(?:profile|budget|capacity|pool_sizes|cell_size|memory_pool_config|"
    r"resolve_max_num_reqs|reservation|activation_reserve|"
    r"get_available_gpu_memory|get_device_memory_capacity|account_preloaded_weights|"
    r"init_target_memory_pool)"
)
POOL_FIELDS = ("max_total_num_tokens", "max_running_requests",
               "full_max_total_num_tokens", "swa_max_total_num_tokens",
               "unified_memory_pool_bytes", "mem_fraction_static")
MAX_EVENTS = 512


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def interesting(name):
    return name in REQUIRED or INTEREST.search(name) is not None


def source_notes(source,rel):
    tree=ast.parse(source)
    lines=source.splitlines(keepends=True)
    items=[]
    for n in ast.walk(tree):
        if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
            continue
        if not interesting(n.name):
            continue
        start=min([n.lineno]+[d.lineno for d in n.decorator_list])
        items.append({"name":n.name,"line":start,"end_line":n.end_lineno,
                      "source":"".join(lines[start-1:n.end_lineno])})
    if rel==CONFIG:
        require(REQUIRED <= {n["name"] for n in items},
                "native sizing functions missing")
    return sorted(items,key=lambda n:n["line"])


def patch_configurator(source):
    tree=ast.parse(source)
    cls,=[n for n in tree.body if isinstance(n,ast.ClassDef)
          and n.name=="KVCacheConfigurator"]
    method,=[n for n in cls.body if isinstance(n,ast.FunctionDef)
             and n.name=="_resolve_memory_pool_config"]
    require(not method.decorator_list,"unexpected native sizing decorator")
    helper="""
def _kilovolt_kv_budget_trace(fn):
    from functools import wraps
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        import runpy
        scope = runpy.run_path("/kilovolt-probe/kv_budget_trace.py")["trace_scope"]
        return scope(fn, self, *args, **kwargs)
    return wrapped


"""
    lines=source.splitlines(keepends=True)
    lines.insert(method.lineno-1,"    @_kilovolt_kv_budget_trace\n")
    first=min([cls.lineno]+[d.lineno for d in cls.decorator_list])
    lines.insert(first-1,helper)
    patched="".join(lines)
    compile(patched,"kv_cache_configurator.py","exec")
    return patched


def prepare_native(docker,image,root,directory):
    """Fetch only pinned native source, mount only the modified configurator."""
    directory=Path(directory)
    directory.mkdir()
    cid=docker("create","--pull=never","--network","none",
               "--entrypoint","python3",image,"-c","pass")
    report={}
    try:
        for rel,expected in NATIVE.items():
            dest=directory/Path(rel).name
            docker("cp",f"{cid}:{root}/{rel}",str(dest))
            raw=dest.read_bytes()
            require(hashlib.sha256(raw).hexdigest()==expected,
                    "native KV budget source hash mismatch: "+rel)
            source=raw.decode("utf-8")
            report[rel]={"sha256":expected,"functions":source_notes(source,rel)}
            if rel==CONFIG:
                dest.write_text(patch_configurator(source),encoding="utf-8")
                dest.chmod(0o644)
    finally:
        docker("rm","-f",cid)
    path=directory/Path(CONFIG).name
    return (["--mount",f"type=bind,src={path},dst={root}/{CONFIG},readonly"],
            {CONFIG:hashlib.sha256(path.read_bytes()).hexdigest()},report)


def read_kib(path,fields):
    result={}
    try:
        for line in Path(path).read_text().splitlines():
            k,sep,v=line.partition(":")
            if sep and k in fields:
                result[k]=int(v.split()[0])
    except (OSError,ValueError):
        pass
    return result


def snapshot():
    import torch
    stats=torch.cuda.memory_stats()
    host_stats=torch.cuda.memory.host_memory_stats()
    return {
        "monotonic_seconds":time.monotonic(),
        "integrated":bool(torch.cuda.get_device_properties(0).is_integrated),
        "host_meminfo_kib":read_kib("/proc/meminfo",{
            "MemTotal","MemAvailable","MemFree","Cached","Buffers",
            "Active(file)","Inactive(file)","Active(anon)","Inactive(anon)",
            "AnonPages","Shmem","Slab","SReclaimable","SUnreclaim",
            "Unevictable","Mlocked","PageTables","KernelStack","Dirty",
            "Writeback","SwapFree","SwapTotal"}),
        "process_status_kib":read_kib("/proc/self/status",{
            "VmRSS","RssAnon","RssFile","RssShmem","VmSwap","VmLck","VmPin"}),
        "process_smaps_rollup_kib":read_kib("/proc/self/smaps_rollup",{
            "Rss","Pss","Pss_Anon","Pss_File","Pss_Shmem","Private_Dirty",
            "Private_Clean","Shared_Dirty","Shared_Clean","Anonymous","Swap"}),
        "cuda_allocated_bytes":torch.cuda.memory_allocated(),
        "cuda_reserved_bytes":torch.cuda.memory_reserved(),
        "cuda_inactive_split_bytes":stats.get("inactive_split_bytes.all.current"),
        "pinned_allocator_stats":{k:v for k,v in host_stats.items()
                                  if k.endswith(".current")},
    }


def reclaim_idle():
    """Only normal allocator/GC cleanup; never global OS cache eviction."""
    import torch
    started=time.perf_counter()
    torch.cuda.synchronize()
    collected=gc.collect()
    trim=ctypes.CDLL(None).malloc_trim
    trim.argtypes=[ctypes.c_size_t]
    trim.restype=ctypes.c_int
    trimmed=trim(0)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return {"seconds":time.perf_counter()-started,
            "gc_collected":collected,"malloc_trim_result":trimmed}


def simple(value):
    return (type(value) in (int,bool,type(None)) or
            (type(value) is float and math.isfinite(value)))


def numeric_locals(frame):
    # Never serialize model objects, tensors, prompt text, environment or paths.
    return {k:v for k,v in frame.f_locals.items() if simple(v)}


def value_summary(value):
    if simple(value):
        return value
    fields={}
    for k in POOL_FIELDS:
        v=getattr(value,k,None)
        if simple(v) and v is not None:
            fields[k]=v
    if fields:
        return fields
    return {"type":type(value).__name__}


def make_tracer(events,state):
    def trace(frame,event,arg):
        if event!="call":
            return None
        code=frame.f_code
        rel=next((r for r in NATIVE
                  if code.co_filename.endswith("/sglang/srt/"+r)),None)
        if rel is None or not interesting(code.co_name):
            return None
        if len(events)>=MAX_EVENTS:
            state["overflow"]=True
            return None
        entry=numeric_locals(frame)
        frame.f_trace_lines=False
        frame.f_trace_opcodes=False

        def local(f,e,a):
            if e=="return":
                if len(events)>=MAX_EVENTS:
                    state["overflow"]=True
                else:
                    events.append({"file":rel,"name":code.co_name,
                                   "line":code.co_firstlineno,"entry":entry,
                                   "locals":numeric_locals(f),
                                   "result":value_summary(a)})
            return local

        return local
    return trace


def trace_scope(fn,runner,*args,**kwargs):
    mode=os.environ.get("KILOVOLT_KV_BUDGET_TRACE")
    require(mode in ("observe","reclaim"),"unexpected KV trace mode")
    require(sys.gettrace() is None,"another Python tracer is installed")
    started=time.perf_counter()
    report={"mode":mode,"is_draft_worker":bool(runner.is_draft_worker),
            "status":"failed","events":[],"before":snapshot(),"reclaim":None}
    state={"overflow":False}
    try:
        if mode=="reclaim":
            report["reclaim"]=reclaim_idle()
        report["before_native"]=snapshot()
        require(report["before"]["cuda_allocated_bytes"]==
                report["before_native"]["cuda_allocated_bytes"],
                "unexpected live CUDA allocation change at budget boundary")
        trace=make_tracer(report["events"],state)
        try:
            sys.settrace(trace)
            result=fn(runner,*args,**kwargs)
        finally:
            sys.settrace(None)
        report["result"]=value_summary(result)
        report["status"]="completed"
        return result
    finally:
        report["overflow"]=state["overflow"]
        report["after_native"]=snapshot()
        report["elapsed_seconds"]=time.perf_counter()-started
        print(PREFIX+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)


def collect(log):
    rows=[]
    for line in log.splitlines():
        if PREFIX in line:
            rows.append(json.loads(line.split(PREFIX,1)[1]))
    return rows


def validate(rows,mode):
    target=[r for r in rows if not r["is_draft_worker"]]
    require(len(target)==1,"expected one native target sizing trace")
    for row in rows:
        require(row["mode"]==mode and row["status"]=="completed" and
                not row["overflow"],"incomplete native sizing trace")
        require((row["reclaim"] is not None)==(mode=="reclaim"),
                "unexpected sizing reclaim mode")
    row=target[0]
    require(row["before_native"]["integrated"],
            "expected integrated-GPU memory accounting")
    names={e["name"] for e in row["events"]}
    require(REQUIRED <= names and "get_available_gpu_memory" in names,
            "incomplete sizing function coverage")
    prof=[e for e in row["events"] if e["name"]=="_profile_available_bytes"]
    require(len(prof)==1 and type(prof[0]["result"]) is int and
            prof[0]["result"]>0,"invalid native budget result")
    require(type(row["result"].get("max_total_num_tokens")) is int,
            "missing native resolved token capacity")
