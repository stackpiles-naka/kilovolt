"""006l: compare live native/restored model state before runtime setup.

Hash logical contiguous tensor extents, not allocator padding. Preserve
alias relationships without storing pointers, and explicitly report every
unsupported view. Never interpret uninitialized/generated state as weights.
No tensor payload leaves the process; only private metadata and SHA-256.
"""
from __future__ import annotations

import collections
import gc
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time

SCHEMA = "kilovolt-postload-state-audit-1"
CHUNK = 16 * 1024**2


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def extent_sha256(t,stage):
    import torch
    n=t.numel()*t.element_size()
    start=t.storage_offset()*t.element_size()
    storage=t.untyped_storage()
    require(t.is_contiguous() and t.device.type in ("cpu","cuda") and
            0<=start<=start+n<=storage.nbytes(),"invalid audit tensor extent")
    sha=hashlib.sha256()
    if n:
        raw=torch.empty(0,dtype=torch.uint8,device=t.device).set_(
            storage,start,(n,),(1,))
        for off in range(0,n,CHUNK):
            piece=raw[off:min(n,off+CHUNK)]
            if t.device.type=="cuda":
                require(stage is not None,"missing bounded CPU staging")
                dest=stage[:piece.numel()]
                dest.copy_(piece,non_blocking=False)
                piece=dest
            sha.update(memoryview(piece.numpy()))
    return sha.hexdigest()


def build_report(model,collect,role):
    import torch
    started=time.perf_counter()
    objects={}
    def observe(path,t):
        require(path not in objects,"ambiguous tensor path: "+path)
        objects[path]=t
    inv=collect(model,tensor_observer=observe)
    entries=sorted(inv["tensors"],key=lambda r:r["path"])
    require(len(entries)==len(objects),"incomplete observed tensor paths")
    storage_groups={}
    object_groups={}
    blocks={b["id"]:b for b in inv["storages"]}
    result=[]
    cache={}
    stage=None
    allocated_stage=0
    unique_hashed=0
    by_kind=collections.Counter()
    hashed_kind=collections.Counter()
    bytes_kind=collections.Counter()
    hashed_bytes_kind=collections.Counter()
    intervals=collections.defaultdict(list)
    with torch.no_grad():
        for e in entries:
            path=e["path"]
            t=objects[path]
            row={k:e.get(k) for k in ("path","kind","persistent","tensor_type",
                "dtype","device","shape","layout","requires_grad","numel",
                "element_size","stride","storage_offset","contiguous","pinned")}
            row["object_alias"]=object_groups.setdefault(e["object_id"],path)
            sid=e.get("storage_id")
            if sid is not None:
                row["storage_alias"]=storage_groups.setdefault(sid,path)
                row["storage_nbytes"]=blocks[sid]["nbytes"]
            else:
                row["storage_alias"]=None
                row["storage_nbytes"]=None
            row["logical_bytes"]=int(t.numel()*t.element_size())
            kind=row["kind"]
            by_kind[kind]+=1
            bytes_kind[kind]+=row["logical_bytes"]
            if "issue" in e or sid is None:
                row.update(hash_status="unsupported",reason=e.get("issue","no storage"))
            elif not e["contiguous"]:
                row.update(hash_status="unsupported",reason="noncontiguous logical view")
            elif t.device.type not in ("cpu","cuda"):
                row.update(hash_status="unsupported",reason="unsupported device")
            else:
                off=t.storage_offset()*t.element_size()
                size=row["logical_bytes"]
                key=(sid,off,size)
                if key not in cache:
                    if t.device.type=="cuda" and stage is None:
                        # Pageable CPU staging avoids adding a persistent pinned
                        # allocator class to the H4R control.
                        stage=torch.empty(CHUNK,dtype=torch.uint8,device="cpu")
                        allocated_stage=CHUNK
                    cache[key]=extent_sha256(t,stage)
                    unique_hashed+=size
                row.update(hash_status="hashed",sha256=cache[key])
                hashed_kind[kind]+=1
                hashed_bytes_kind[kind]+=size
                intervals[sid].append((off,off+size))
            result.append(row)
    coverage=0
    for ranges in intervals.values():
        end=0
        for lo,hi in sorted(ranges):
            coverage+=max(0,hi-max(lo,end))
            end=max(end,hi)
    return {"schema":SCHEMA,"role":role,"status":"completed",
            "model_type":inv["model_type"],
            "boundary":"post ModelRunner.load_model and original role capture; before later runtime setup or target/draft sharing",
            "scope":"observed logical contiguous extents; generated/uninitialized views may vary; not a complete engine or cross-role graph",
            "modules":sorted(inv["modules"],key=lambda r:r["path"]),
            "module_aliases":sorted(inv["module_aliases"],key=lambda r:r["path"]),
            "null_slots":sorted(inv["null_slots"],key=lambda r:r["path"]),
            "opaque_counts":inv["opaque_counts"],"issues":inv["issues"],
            "tensors":result,"summary":{
                "tensor_slots":len(result),"unique_storages":len(blocks),
                "storage_bytes":sum(b["nbytes"] for b in blocks.values()),
                "unique_hashed_extent_bytes":unique_hashed,
                "unique_storage_bytes_covered":coverage,
                "slots_by_kind":dict(by_kind),"hashed_slots_by_kind":dict(hashed_kind),
                "logical_bytes_by_kind":dict(bytes_kind),
                "hashed_logical_bytes_by_kind":dict(hashed_bytes_kind),
                "unhashed_slots":sum(r["hash_status"]!="hashed" for r in result),
                "staging_bytes":allocated_stage,
                "seconds":time.perf_counter()-started}}


def capture(runner,role,output_dir):
    import torch
    torch.cuda.synchronize()
    before=torch.cuda.memory_allocated()
    collect=runpy.run_path("/kilovolt-probe/state_inventory.py")["collect"]
    report=build_report(runner.model,collect,role)
    gc.collect()
    torch.cuda.synchronize()
    after=torch.cuda.memory_allocated()
    require(before==after,"state audit changed live CUDA allocation")
    report["summary"]["cuda_allocated_before"]=before
    report["summary"]["cuda_allocated_after"]=after
    path=Path(output_dir)/("state-audit-"+role+".json")
    tmp=path.with_suffix(".tmp")
    require(not path.exists(),"duplicate state audit role")
    with tmp.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    tmp.chmod(0o644)
    tmp.replace(path)
    print("KILOVOLT_STATE_AUDIT",role,json.dumps(report["summary"]),flush=True)


def read_report(root,role):
    report=json.loads((root/("state-audit-"+role+".json")).read_text())
    require(report["schema"]==SCHEMA and report["role"]==role and
            report["status"]=="completed","invalid state audit role report")
    rows=report["tensors"]
    require(len(rows)==report["summary"]["tensor_slots"] and
            len({r["path"] for r in rows})==len(rows) and bool(rows),
            "invalid state audit coverage")
    return report


def compare_role(native,restored):
    require(native["schema"]==restored["schema"]==SCHEMA and
            native["role"]==restored["role"],"incompatible role reports")
    a,b=({r["path"]:r for r in report["tensors"]} for report in (native,restored))
    require(len(a)==len(native["tensors"]) and len(b)==len(restored["tensors"]),
            "duplicate tensor path")
    missing=sorted(a.keys()-b.keys())
    added=sorted(b.keys()-a.keys())
    metadata_differences=[]
    digest_differences=[]
    unverified=[]
    matched=collections.Counter()
    matched_bytes=collections.Counter()
    for path in sorted(a.keys() & b.keys()):
        x,y=a[path],b[path]
        kind=x["kind"]
        category=("parameter" if kind=="parameter" else
                  "persistent_buffer" if kind=="buffer" and x["persistent"] else
                  "other_observed_state")
        fields=sorted(k for k in x.keys()|y.keys()
                      if k not in ("sha256","reason","hash_status")
                      and x.get(k)!=y.get(k))
        if fields:
            metadata_differences.append({"path":path,"category":category,"fields":fields})
        if x["hash_status"]!="hashed" or y["hash_status"]!="hashed":
            unverified.append({"path":path,"category":category,
                               "native":x.get("reason"),"restored":y.get("reason")})
        elif x["sha256"]!=y["sha256"]:
            digest_differences.append({"path":path,"category":category,
                "native_bytes":x["logical_bytes"],"restored_bytes":y["logical_bytes"]})
        elif not fields:
            matched[category]+=1
            matched_bytes[category]+=x["logical_bytes"]
    structure_equal=all(native.get(k)==restored.get(k)
                        for k in ("model_type","modules","module_aliases","null_slots"))
    param_diffs=[r for r in metadata_differences+digest_differences+unverified
                 if r["category"]=="parameter"]
    parameters_match=not param_diffs and not any(
        a[k]["kind"]=="parameter" for k in missing) and not any(
        b[k]["kind"]=="parameter" for k in added)
    return {"role":native["role"],"module_structure_equal":structure_equal,
            "all_observed_parameter_slots_match":parameters_match and matched["parameter"]>0,
            "missing_paths":missing,"added_paths":added,
            "metadata_differences":metadata_differences,"digest_differences":digest_differences,
            "unverified":unverified,"matched_slots_by_category":dict(matched),
            "matched_logical_bytes_by_category":dict(matched_bytes),
            "native_summary":native["summary"],"restored_summary":restored["summary"],
            "scope":"per-role observed slots only; logical bytes may be counted more than once by aliases; pre-sharing draft head can be transient"}


def residual_source_plan(wide):
    # Same omission plan as actual native selective loader, no tensor reads.
    paths=sorted(Path("/weights").glob("*.safetensors"))
    omitted,expected_bytes=wide["omission_plan"]()
    seen=set()
    bytes_omitted=0
    result=[]
    for p in paths:
        for key,nbytes in sorted(wide["header_extents"](p).items()):
            normalized=key.replace("model.language_model.","model.")
            if normalized in omitted:
                require(normalized not in seen,"duplicate omitted source")
                seen.add(normalized)
                bytes_omitted+=nbytes
            else:
                result.append({"shard":p.name,"key":key,"bytes":nbytes})
    require(len(paths)==33 and seen==omitted and bytes_omitted==expected_bytes and
            len(result)==2583 and sum(x["bytes"] for x in result)==5936203514,
            "residual checkpoint extent coverage mismatch")
    return {"status":"completed","scope":"retained target checkpoint keys; some may be ignored by the native model loader",
            "keys":len(result),"bytes":sum(x["bytes"] for x in result),
            "entries":result}


def aggregate(root):
    native=root/"h4r"
    restored=root/"restore"
    for directory,arm in ((native,"h4r"),(restored,"restore")):
        s=json.loads((directory/"summary.json").read_text())
        require(s["status"]=="completed" and s["comparison_arm"]==arm and
                s["client"]["kv_capacity_gate"] and s["checkpoint_stat_guard_passed"] and
                s.get("state_audit_enabled"),"incomplete state audit start: "+arm)
    roles=[compare_role(read_report(native,r),read_report(restored,r))
           for r in ("target","draft")]
    residual=json.loads((restored/"residual-source-plan.json").read_text())
    require(residual["status"]=="completed" and residual["keys"]==2583 and
            residual["bytes"]==5936203514,"incomplete residual source plan")
    return {"status":"completed","roles":roles,
            "residual_source_plan":{"keys":residual["keys"],"bytes":residual["bytes"],
                                    "scope":residual["scope"]},
            "scope":"diagnostic comparison, not a full engine equivalence or startup speed gate"}


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--aggregate":
        try:
            result=aggregate(Path(sys.argv[2]))
        except Exception as exc:
            result={"status":"failed","error":type(exc).__name__+": "+str(exc)}
        print(json.dumps(result,indent=2,allow_nan=False))
        raise SystemExit(0 if result["status"]=="completed" else 2)
    raise SystemExit("usage: sglang_state_audit.py --aggregate RUN_ROOT")
