"""Read-only contract scan of the exact installed KV sizing implementation.

Run via stdin in the pinned SGLang image, without GPU or model mounts.
Only Python stdlib is imported. This is source inspection, not an execution
of the allocator, and is kept separate from the source-certificate identity.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re


ROOT = Path("/sgl-workspace/sglang/python/sglang/srt")
TORCH_MEMORY = Path("/opt/sglang/lib/python3.12/site-packages/torch/cuda/memory.py")
MARKERS = ("is larger than the profiled value", "post-sizing multimodal allocations",
           "def get_available_gpu_memory(", "def profile_max_num_token",
           "def profile_max_total_tokens", "def init_memory_pool(")
NAME = re.compile(r"^(?:get_available_gpu_memory|.*profile.*(?:token|memory).*|"
                  r".*memory.*(?:pool|budget|capacity|available).*|"
                  r".*(?:kv|KV).*(?:budget|capacity|profile|size|config).*|"
                  r".*max.*(?:num_)?tokens.*|.*host.*(?:cache|memory).*|"
                  r"init_memory_pool|allocate_memory_pool)$")


def scan(path,root,markers,names=NAME):
    raw=path.read_bytes()
    source=raw.decode("utf-8")
    lines=source.splitlines()
    if not any(marker in source for marker in markers):
        return None
    tree=ast.parse(source,filename=str(path))
    hits=[{"line":i,"marker":marker}
          for i,line in enumerate(lines,1) for marker in markers if marker in line]
    functions=[]
    for node in ast.walk(tree):
        if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            continue
        contained=[h for h in hits if node.lineno<=h["line"]<=node.end_lineno]
        if not contained and not names.fullmatch(node.name):
            continue
        end=min(node.end_lineno,node.lineno+499)
        functions.append({"name":node.name,"line":node.lineno,"end_line":node.end_lineno,
                          "truncated":end!=node.end_lineno,
                          "source":"\n".join(lines[node.lineno-1:end])+"\n"})
    return {"path":str(path.relative_to(root)),
            "sha256":hashlib.sha256(raw).hexdigest(),
            "hits":hits,"functions":functions}


def main():
    report={"experiment":"006j-r3-kv-budget-contract","status":"failed",
            "scope":"exact installed source only; no torch import, GPU or allocation",
            "files":[],"parse_errors":[]}
    try:
        if not ROOT.is_dir():
            raise RuntimeError("unexpected SGLang source root")
        for path in sorted(ROOT.rglob("*.py")):
            try:
                item=scan(path,ROOT,MARKERS)
                if item is not None:
                    report["files"].append(item)
            except (UnicodeError,SyntaxError,OSError) as exc:
                report["parse_errors"].append({"path":str(path.relative_to(ROOT)),
                                               "error":type(exc).__name__+": "+str(exc)})
        for marker in MARKERS[:3]:
            if not any(h["marker"]==marker for f in report["files"] for h in f["hits"]):
                raise RuntimeError("native source marker not found: "+marker)
        if TORCH_MEMORY.is_file():
            report["torch_host_allocator"]=scan(TORCH_MEMORY,TORCH_MEMORY.parent,
                 ("def host_memory_stats(", "def empty_host_cache(", "def host_empty_cache(",
                  "def empty_cache("))
        else:
            report["torch_host_allocator"]="source path not found"
        report["status"]="completed"
    except Exception as exc:
        report["error"]=type(exc).__name__+": "+str(exc)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report["status"]=="completed" else 2


if __name__=="__main__":
    raise SystemExit(main())
