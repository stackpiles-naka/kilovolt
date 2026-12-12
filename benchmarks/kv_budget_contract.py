"""006j-r4: read-only source contract scan of the installed KV sizing code.

Run via stdin in the pinned image without GPU or model mounts. Collect partial
findings even when a marker changes or a source file cannot be parsed. Never
infer runtime capacity from source matches alone.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import sysconfig


ROOT = Path("/sgl-workspace/sglang/python/sglang")
TORCH_MEMORY = Path("/opt/sglang/lib/python3.12/site-packages/torch/cuda/memory.py")
MARKERS = {
    "capacity_clamp": ("profiled value", "profiled max_total_tokens",
                       "larger than the profiled"),
    "mm_reserve": ("post-sizing multimodal", "feature-transport pools"),
}
NAME = re.compile(
    r"^(?:get_available_gpu_memory|.*profile.*(?:token|memory).*|"
    r".*memory.*(?:pool|budget|capacity|available).*|"
    r".*(?:kv|KV).*(?:budget|capacity|profile|size|config).*|"
    r".*max.*(?:num_)?tokens.*|init_memory_pool|allocate_memory_pool)$"
)
HOST_NAME = re.compile(
    r"^(?:host_memory_stats.*|empty_host_cache|host_empty_cache|empty_cache|"
    r".*host.*(?:allocator|cache|memory).*)$"
)
DEF = re.compile(r"(?m)^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)


def string_value(node):
    # Adjacent literals and f-string fragments are combined by the parser,
    # even if no individual source line contains the complete message.
    if isinstance(node, ast.Constant) and isinstance(node.value,str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v,ast.Constant) and
                       isinstance(v.value,str) else "{expr}" for v in node.values)
    return ""


def scan(path,root,markers=MARKERS,names=NAME):
    raw=path.read_bytes()
    source=raw.decode("utf-8")
    lines=source.splitlines()
    lowered=source.lower()
    terms=[term for group in markers.values() for term in group]
    # Candidate prefilter must also admit source where literals are split
    # across lines; inspect the AST for files containing distinctive words.
    if not (any(term.lower() in lowered for term in terms) or
            any(names.fullmatch(n) for n in DEF.findall(source)) or
            ("profiled" in lowered and "max_total_tokens" in lowered) or
            ("multimodal" in lowered and "post-sizing" in lowered)):
        return None
    tree=ast.parse(source,filename=str(path))
    found={}
    for node in ast.walk(tree):
        val=string_value(node).lower()
        if not val:
            continue
        for group,needles in markers.items():
            for term in needles:
                if term.lower() in val:
                    key=(group,term,node.lineno)
                    found[key]={"group":group,"marker":term,"line":node.lineno}
    hits=sorted(found.values(),key=lambda h:(h["line"],h["group"],h["marker"]))
    nodes=[n for n in ast.walk(tree) if isinstance(n,FUNC)]
    selected={n for n in nodes if names.fullmatch(n.name)}
    for h in hits:
        containing=[n for n in nodes if n.lineno<=h["line"]<=n.end_lineno]
        if containing:
            selected.add(min(containing,key=lambda n:n.end_lineno-n.lineno))
    if not selected and not hits:
        return None
    functions=[]
    for n in sorted(selected,key=lambda n:n.lineno):
        first=min([n.lineno]+[d.lineno for d in n.decorator_list])
        last=n.end_lineno
        # Preserve complete sizing functions, or explicit bounded ranges
        # for very large methods. A hit near the end must never be lost.
        ranges=[(first,min(last,first+799))]
        if last-first>=800:
            for h in hits:
                if first<=h["line"]<=last:
                    ranges.append((max(first,h["line"]-60),min(last,h["line"]+60)))
        merged=[]
        for start,end in sorted(ranges):
            if merged and start<=merged[-1][1]+1:
                merged[-1]=(merged[-1][0],max(merged[-1][1],end))
            else:
                merged.append((start,end))
        functions.append({"name":n.name,"line":first,"end_line":last,
                          "truncated":merged!=[(first,last)],
                          "excerpts":[{"start_line":s,"end_line":e,
                                       "source":"\n".join(lines[s-1:e])+"\n"}
                                      for s,e in merged]})
    for h in hits:
        # Include context for module/class-level messages too.
        start=max(1,h["line"]-8)
        end=min(len(lines),h["line"]+12)
        h["context"]={"start_line":start,"end_line":end,
                      "source":"\n".join(lines[start-1:end])+"\n"}
    imports=[{"line":n.lineno,"source":ast.get_source_segment(source,n)}
             for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    return {"path":str(path.relative_to(root)),
            "sha256":hashlib.sha256(raw).hexdigest(),"hits":hits,
            "imports":imports,"functions":functions}


def inspect_sources(root,torch_paths):
    report={"experiment":"006j-r4-kv-budget-contract","status":"partial",
            "scope":"installed source only; no torch import, GPU, model or allocation",
            "source_root":str(root),"files":[],"parse_errors":[],
            "torch_host_allocator":[]}
    if not root.is_dir():
        report["parse_errors"].append({"path":str(root),"error":"source root not found"})
    else:
        for path in sorted(root.rglob("*.py")):
            try:
                item=scan(path,root)
                if item is not None:
                    report["files"].append(item)
            except (UnicodeError,SyntaxError,OSError) as exc:
                report["parse_errors"].append({"path":str(path.relative_to(root)),
                                               "error":type(exc).__name__+": "+str(exc)})
    for path in sorted(set(torch_paths)):
        if not path.is_file():
            continue
        try:
            item=scan(path,path.parent,{},HOST_NAME)
            if item is not None:
                report["torch_host_allocator"].append(item)
        except (UnicodeError,SyntaxError,OSError) as exc:
            report["parse_errors"].append({"path":str(path),"error":type(exc).__name__+": "+str(exc)})
    coverage={k:sorted({f["path"] for f in report["files"]
                        if any(h["group"]==k for h in f["hits"])})
              for k in MARKERS}
    coverage["memory_query"]=sorted({f["path"] for f in report["files"]
                                     if any(n["name"]=="get_available_gpu_memory"
                                            for n in f["functions"])})
    report["coverage"]=coverage
    report["missing_contracts"]=[k for k,paths in coverage.items() if not paths]
    report["host_cache_release_candidates"]=sorted({n["name"]
         for f in report["torch_host_allocator"] for n in f["functions"]
         if n["name"] in ("empty_host_cache","host_empty_cache")})
    if not report["missing_contracts"]:
        report["status"]="completed"
    return report


def main():
    paths=[TORCH_MEMORY,Path(sysconfig.get_paths()["purelib"])/"torch/cuda/memory.py",
           *Path("/opt/sglang/lib").glob("python*/site-packages/torch/cuda/memory.py")]
    try:
        report=inspect_sources(ROOT,paths)
    except Exception as exc:
        report={"experiment":"006j-r4-kv-budget-contract","status":"failed",
                "error":type(exc).__name__+": "+str(exc)}
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report["status"]=="completed" else 2


if __name__=="__main__":
    raise SystemExit(main())
