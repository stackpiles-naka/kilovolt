"""006p: inspect installed graph persistence and JIT-cache contracts.

Run the script via stdin inside the exact pinned image. Standard library
only; do not import torch, CUDA, SGLang, TileLang, Triton or FlashInfer.
Do not access model weights or write into the image. Raw excerpts remain
private and are evidence of source availability, not runtime support.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import sysconfig

ROOT=Path("/sgl-workspace/sglang/python/sglang")
LIBRARIES=("tilelang","flashinfer","triton","torch")
ENV_NAMES=("HOME","XDG_CACHE_HOME","CUDA_CACHE_PATH","CUDA_CACHE_DISABLE",
           "CUDA_CACHE_MAXSIZE","TRITON_CACHE_DIR","TRITON_OVERRIDE_DIR",
           "TRITON_DUMP_DIR","TILELANG_CACHE_DIR","TILELANG_TMP_DIR",
           "TILELANG_DISABLE_CACHE","FLASHINFER_WORKSPACE_BASE",
           "FLASHINFER_CACHE_DIR","FLASHINFER_JIT_DIR","TORCHINDUCTOR_CACHE_DIR",
           "TORCH_EXTENSIONS_DIR","SGLANG_CACHE_DIR","TORCH_HOME")
PERSIST=("cuda_graph_persistence","cudagraphpersistence","cuda graph persistence",
         "graph_persistence","persistent_cuda_graph","persist_cuda_graph")
GRAPH=("capture_one_batch_size","init_cuda_graphs","init_device_graphs",
       "capture cuda graph","capture cuda graphs","capture graph batch",
       "capturing batches","capture batch size","torch.cuda.graph(",
       "cudagraph(","graph.capture_begin(","graph.capture_end(",
       "cuda_graph_bs_decode","cuda_graph_bs_prefill")
WARM=("gdn prefill","gdn_prefill","prewarm_gdn","warmup_gdn",
      "gdn_prewarm","gdn_warmup","gated_delta_rule")
CACHE=tuple(x.lower() for x in ENV_NAMES if x!="HOME")
CACHE_CODE=("cache_dir","cache_root","cache_path","cache_key","cache_manager",
            "get_cache_manager","get_cache_dir","cache_hit","cache_miss",
            "get_cache_path","workspace_dir","get_workspace_dir")
MAX_FILE_BYTES=4*1024**2
MAX_EXCERPT_BYTES=5*1024**2
MAX_FUNCTION_LINES=420
FUNC=(ast.FunctionDef,ast.AsyncFunctionDef)


def literals(tree):
    for n in ast.walk(tree):
        if isinstance(n,ast.Constant) and isinstance(n.value,str):
            yield n.lineno,n.value.lower()
        elif isinstance(n,ast.JoinedStr):
            yield n.lineno,"".join(v.value if isinstance(v,ast.Constant) and
                 isinstance(v.value,str) else "{expr}" for v in n.values).lower()


def cache_related(package,rel):
    s=rel.lower()
    if package=="sglang":
        return any(x in s for x in ("cuda_graph","graph_runner","jit","compile","autotun","cache"))
    if package=="torch":
        return any(x in s for x in ("cuda/graphs.py","_inductor/runtime/cache",
                                     "_inductor/codecache","utils/cpp_extension"))
    return any(x in s for x in ("cache","jit","compile","env","autotun","runtime"))


def classify_line(package,rel,line):
    value=line.lower()
    groups=set()
    if any(x in value for x in PERSIST):
        groups.add("graph_persistence")
    if package=="sglang":
        if any(x in value for x in GRAPH):
            groups.add("graph_capture")
        if ("gdn" in value and any(x in value for x in ("warmup","prewarm"))) or (
                any(x in value for x in WARM) and
                any(x in rel.lower() for x in ("warmup","prewarm","model_runner","startup"))):
            groups.add("gdn_prewarm")
    if any(x in value for x in CACHE):
        groups.add("cache_environment")
    if cache_related(package,rel) and any(x in value for x in CACHE_CODE):
        groups.add("cache_implementation")
    return groups


def merge_ranges(ranges):
    merged=[]
    for start,end in sorted(ranges):
        if merged and start<=merged[-1][1]+1:
            merged[-1]=(merged[-1][0],max(merged[-1][1],end))
        else:
            merged.append((start,end))
    return merged


def scan_file(package,root,path):
    rel=path.relative_to(root).as_posix()
    if path.stat().st_size>MAX_FILE_BYTES:
        return None
    raw=path.read_bytes()
    source=raw.decode("utf-8")
    lines=source.splitlines(keepends=True)
    low=source.lower()
    # Admit split string literals as well as direct source hits.
    candidate=(any(x in low for x in PERSIST+GRAPH+WARM+CACHE) or
               ("graph" in low and "persistence" in low) or
               ("gdn" in low and ("warmup" in low or "prewarm" in low)) or
               (cache_related(package,rel) and any(x in low for x in CACHE_CODE)))
    if not candidate:
        return None
    hits={}
    for i,line in enumerate(lines,1):
        tags=classify_line(package,rel,line)
        if tags:
            hits.setdefault(i,set()).update(tags)
    tree=ast.parse(source,filename=rel)
    for i,value in literals(tree):
        tags=classify_line(package,rel,value)
        if tags:
            hits.setdefault(i,set()).update(tags)
    if not hits:
        return None
    groups=sorted(set().union(*hits.values()))
    nodes=[n for n in ast.walk(tree) if isinstance(n,FUNC)]
    selected={}
    ranges=[]
    for i,tags in sorted(hits.items()):
        # Capture surrounding class/field/config code as well as methods.
        ranges.append((max(1,i-8),min(len(lines),i+12)))
        owners=[n for n in nodes if n.lineno<=i<=n.end_lineno]
        if not owners:
            continue
        n=min(owners,key=lambda n:n.end_lineno-n.lineno)
        start=min([n.lineno]+[d.lineno for d in n.decorator_list])
        selected[(start,n.end_lineno,n.name)]=n
    for start,end,name in sorted(selected):
        if end-start<MAX_FUNCTION_LINES:
            ranges.append((start,end))
        else:
            ranges.append((start,min(end,start+79)))
    # Preserve full small persistence implementations, not just keyword lines.
    if "graph_persistence" in groups and len(lines)<=650:
        ranges.append((1,len(lines)))
    imports=[{"line":n.lineno,"source":ast.get_source_segment(source,n)}
             for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    return {"package":package,"path":rel,"sha256":hashlib.sha256(raw).hexdigest(),
            "source_bytes":len(raw),"groups":groups,
            "hits":[{"line":i,"groups":sorted(v)} for i,v in sorted(hits.items())],
            "functions":[{"name":name,"start_line":start,"end_line":end,
                          "excerpt_may_be_partial":end-start>=MAX_FUNCTION_LINES}
                         for start,end,name in sorted(selected)],
            "imports":imports,
            "excerpts":[{"start_line":lo,"end_line":hi,"source":"".join(lines[lo-1:hi])}
                        for lo,hi in merge_ranges(ranges)]}


def candidates(root,package):
    for p in sorted(root.rglob("*.py")):
        rel=p.relative_to(root).as_posix()
        # Keep the third-party scan focused on cache and compilation paths.
        if package=="torch" and not cache_related(package,rel):
            continue
        if package in ("tilelang","triton","flashinfer") and not cache_related(package,rel):
            if not p.name in ("__init__.py","env.py","jit.py"):
                continue
        if p.is_file() and not p.is_symlink():
            yield p


def inspect_sources(roots,excerpt_limit=MAX_EXCERPT_BYTES):
    found=[]
    errors=[]
    missing=[]
    for package,root in roots.items():
        if root is None or not root.is_dir():
            missing.append(package)
            continue
        for path in candidates(root,package):
            try:
                row=scan_file(package,root,path)
                if row is not None:
                    found.append(row)
            except (OSError,UnicodeError,SyntaxError) as exc:
                errors.append({"package":package,"path":path.relative_to(root).as_posix(),
                               "error":type(exc).__name__+": "+str(exc)[:300]})
    priority={"graph_persistence":0,"graph_capture":1,"gdn_prewarm":2,
              "cache_environment":3,"cache_implementation":4}
    found.sort(key=lambda x:(min(priority[g] for g in x["groups"]),x["package"],x["path"]))
    used=0
    omitted=[]
    for row in found:
        count=sum(len(e["source"].encode()) for e in row["excerpts"])
        if used+count>excerpt_limit:
            row["excerpts"]=[]
            row["excerpts_omitted_due_to_budget"]=True
            omitted.append({"package":row["package"],"path":row["path"],"bytes":count})
        else:
            row["excerpts_omitted_due_to_budget"]=False
            used+=count
    coverage={g:[{"package":r["package"],"path":r["path"],
                  "has_excerpts":bool(r["excerpts"])}
                 for r in found if g in r["groups"]] for g in priority}
    # Absence of a persistence implementation is a useful result, not a
    # reason to discard evidence. Require only actual SGLang graph source.
    status="completed" if any(r["package"]=="sglang" and r["has_excerpts"]
                                 for r in coverage["graph_capture"]) else "partial"
    return {"status":status,"coverage":coverage,"files":found,"parse_errors":errors,
            "missing_packages":missing,"excerpt_bytes":used,"omitted_excerpts":omitted}


def package_roots():
    sites=[Path(sysconfig.get_paths()["purelib"]),
           *sorted(Path("/opt/sglang/lib").glob("python*/site-packages")),
           *sorted(Path("/usr/local/lib").glob("python*/site-packages"))]
    roots={"sglang":ROOT}
    for package in LIBRARIES:
        roots[package]=next((p/package for p in sites if (p/package).is_dir()),None)
    return roots


def cache_metadata():
    env={k:os.environ[k] for k in ENV_NAMES if k in os.environ}
    home=Path.home()
    paths={Path("/cache"),home/".cache",home/".tilelang",home/".triton",
           home/".nv/ComputeCache",home/".cache/flashinfer",
           home/".cache/torch_extensions",home/".cache/tilelang"}
    for k,v in env.items():
        if k.endswith(("_DIR","_PATH","_BASE","_HOME")) and v and Path(v).is_absolute():
            paths.add(Path(v))
    # No recursive enumeration, file reads, or cache writes.
    return {"explicit_environment":env,"candidate_paths":[
        {"path":str(p),"exists":p.exists(),"is_directory":p.is_dir()}
        for p in sorted(paths)]}


def main():
    roots=package_roots()
    report={"experiment":"006p-graph-startup-contract",
            "scope":"installed source and cache-path metadata only; no CUDA or model execution",
            "roots":{k:str(v) if v is not None else None for k,v in roots.items()}}
    try:
        report.update(inspect_sources(roots))
        report["installed_versions"]={}
        for name in ("sglang","tilelang","flashinfer-python","flashinfer","triton","torch"):
            try:
                report["installed_versions"][name]=md.version(name)
            except md.PackageNotFoundError:
                report["installed_versions"][name]=None
        report["cache_metadata"]=cache_metadata()
    except Exception as exc:
        report.update(status="failed",error=type(exc).__name__+": "+str(exc))
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    return 0 if report["status"]=="completed" else 2


if __name__=="__main__":
    raise SystemExit(main())
