"""006m: exact source-proven residual native-storage image pilot.

Only whole, unaliased BF16 target parameters whose source bytes equal the
006l native post-load digest are eligible. Keep all fused inputs, GemmaRMSNorm
loader refresh hooks, PLE metadata and rejected candidates native. The target's
pinned load_weights skips MTP keys unconditionally. Draft path is unchanged.
The first pilot must pass the entire 006l observed-state comparison.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import stat
import time

SCHEMA = "kilovolt-residual-image-1"
SOURCE = Path("/sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py")
SOURCE_SHA = "0095eb95813ec9070b7a8a5e81c535f73b4e5f2065c95b5f226e32cfaf01d259"
CHECKPOINT_SHA = "25117ac77b3a0acb253d52b23a7c394b9f6af6571580ac41048d8dc3c7c6282c"
EVIDENCE = {
    "reference-target.json": ("h4r/state-audit-target.json",
        "7748167de403723d1de919f0cca665fe264ba284147f8f4fa49941ab44bd0bf7"),
    "reference-draft.json": ("h4r/state-audit-draft.json",
        "0a23e6b8550235668717ab389a8e5cd49b0650c43c6585e17f065a1000fe94a0"),
    "source-plan.json": ("restore/residual-source-plan.json",
        "c6044eb46316b793d437128674a0ad785265084f728e4605712b18a29fccd5f3"),
}
# Exact private pack that passed all 006m native post-load comparisons.
QUALIFIED_MANIFEST_SHA = "47ec599a1e04ebbc6adc6a3ced066749cf0704b8459f5f4b2a983371d9bc5f6b"
BASE_KEYS,BASE_BYTES=2583,5936203514
IGNORED_KEYS,IGNORED_BYTES=1565,912139776
CANDIDATE_KEYS,CANDIDATE_BYTES=864,4478788576
GEMMA_TYPE="sglang.srt.layers.layernorm.GemmaRMSNorm"
ALIGNMENT=4096
CHUNK=8*1024**2
GROUPS=4
ROOT=Path("/kilovolt-residual")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(",",":"),
                             ensure_ascii=True).encode())


def name_map(key):
    return (key.replace("model.language_model.","model.")
               .replace(".self_attn.",".")
               .replace("attn.qkv.","attn.qkv_proj.")
               .replace("model.visual.","visual."))


def classify(plan,reference):
    rows=plan["entries"]
    require(len({x["key"] for x in rows})==len(rows),"duplicate residual source")
    paths={r["path"]:r for r in reference["tensors"]}
    modules={r["path"]:r["type"] for r in reference["modules"]}
    aliases=collections.Counter(r["storage_alias"] for r in paths.values())
    candidates={}
    ignored=[]
    native=[]
    dest=set()
    for r in rows:
        key=r["key"]
        if "mtp" in key:
            ignored.append(r)
            continue
        path=name_map(key)
        t=paths.get(path)
        if (t is not None and t["kind"]=="parameter" and t["dtype"]=="torch.bfloat16"
            and t["device"]=="cuda:0" and t["contiguous"] and t["storage_offset"]==0
            and t["logical_bytes"]==r["bytes"]==t["storage_nbytes"]>0
            and t["hash_status"]=="hashed" and aliases[t["storage_alias"]]==1
            and t["storage_alias"]==path and modules[path.rsplit(".",1)[0]]!=GEMMA_TYPE):
            require(path not in dest,"duplicate residual destination")
            dest.add(path)
            candidates[key]={**r,"path":path,"shape":t["shape"],"stride":t["stride"],
                             "dtype":t["dtype"],"sha256":t["sha256"],
                             "requires_grad":t["requires_grad"],
                             "module_type":modules[path.rsplit(".",1)[0]]}
        else:
            native.append(r)
    return candidates,ignored,native


def evidence(root):
    data={}
    for name,(_,sha) in EVIDENCE.items():
        p=root/name
        require(p.is_file() and not p.is_symlink(),"missing private reference "+name)
        raw=p.read_bytes()
        require(digest(raw)==sha,"006l evidence hash mismatch: "+name)
        data[name]=json.loads(raw)
    ref=data["reference-target.json"]
    require(ref["role"]=="target" and ref["status"]=="completed" and
            len(ref["tensors"])==1452,"unexpected target reference")
    dr=data["reference-draft.json"]
    require(dr["role"]=="draft" and dr["status"]=="completed" and
            len(dr["tensors"])==42,"unexpected draft reference")
    plan=data["source-plan.json"]
    require(plan["status"]=="completed" and plan["keys"]==len(plan["entries"])==BASE_KEYS
            and plan["bytes"]==sum(r["bytes"] for r in plan["entries"])==BASE_BYTES,
            "unexpected residual source plan")
    candidates,ignored,native=classify(plan,ref)
    require(len(candidates)==CANDIDATE_KEYS and
            sum(r["bytes"] for r in candidates.values())==CANDIDATE_BYTES and
            len(ignored)==IGNORED_KEYS and sum(r["bytes"] for r in ignored)==IGNORED_BYTES,
            "unexpected exact 006l candidate coverage")
    return data,candidates,ignored,native


def extent_copy(src,dst,offset,size,expected):
    """Copy/hash source bytes with one bounded chunk; caller may truncate reject."""
    src.seek(offset)
    h=hashlib.sha256()
    remaining=size
    while remaining:
        b=src.read(min(CHUNK,remaining))
        require(bool(b),"truncated source extent")
        h.update(b)
        require(dst.write(b)==len(b),"short image write")
        remaining-=len(b)
    return h.hexdigest()==expected


def build(weights,prior,out):
    from benchmarks import sglang_wide_fast as wide
    started=time.perf_counter()
    weights=weights.resolve(strict=True)
    prior=prior.resolve(strict=True)
    require(shutil.disk_usage(out.parent).free>=6*1024**3,"need 6 GiB free for residual image")
    out.mkdir(mode=0o700,exist_ok=False)
    # Never copy an arbitrary previous report into a trusted image.
    for name,(rel,sha) in EVIDENCE.items():
        raw=(prior/rel).read_bytes()
        require(digest(raw)==sha,"wrong 006l input report: "+rel)
        (out/name).write_bytes(raw)
    data,candidates,ignored,native=evidence(out)
    files,before,fingerprint=wide.checkpoint_fingerprint(weights)
    # Verify all prior residual keys still exist with exactly the recorded size.
    headers={}
    for p in files[1:]:
        headers[p.name]=wide.read_header(p)
    for r in data["source-plan.json"]["entries"]:
        _,header=headers[r["shard"]]
        lo,hi=header[r["key"]]["data_offsets"]
        require(hi-lo==r["bytes"],"residual source extent changed")
    # Balanced file groups so the four already-proven direct readers can run
    # simultaneously, with no new large allocation. Read original shards in
    # physical order while constructing independent compact output files.
    group_for={}
    loads=[0]*GROUPS
    for key,r in sorted(candidates.items(),key=lambda kv:(-kv[1]["bytes"],kv[0])):
        g=min(range(GROUPS),key=lambda i:loads[i])
        group_for[key]=g
        loads[g]+=r["bytes"]
    groups=[[] for _ in range(GROUPS)]
    rejected=[]
    with __import__("contextlib").ExitStack() as stack:
        outputs=[stack.enter_context((out/f"part-{i}.bin").open("xb")) for i in range(GROUPS)]
        by_shard=collections.defaultdict(list)
        for r in candidates.values():
            by_shard[r["shard"]].append(r)
        for shard,rows in sorted(by_shard.items()):
            base,header=headers[shard]
            with (weights/shard).open("rb") as source:
                for r in sorted(rows,key=lambda x:header[x["key"]]["data_offsets"][0]):
                    item=header[r["key"]]
                    if (item["dtype"]!="BF16" or item["shape"]!=r["shape"] or
                        math.prod(item["shape"])*2!=r["bytes"]):
                        rejected.append({"key":r["key"],"reason":"source descriptor differs"})
                        continue
                    g=group_for[r["key"]]
                    f=outputs[g]
                    old=f.tell()
                    off=(old+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT
                    f.write(b"\0"*(off-old))
                    if not extent_copy(source,f,base+item["data_offsets"][0],r["bytes"],r["sha256"]):
                        f.seek(old)
                        f.truncate()
                        rejected.append({"key":r["key"],"reason":"native postload digest differs"})
                        continue
                    groups[g].append({**r,"offset":off})
        for f in outputs:
            f.flush()
            os.fsync(f.fileno())
    require(wide.file_signatures(files)==before,"checkpoint changed during image build")
    selected=[r for group in groups for r in group]
    require({"lm_head.weight","model.embed_tokens.weight"}<={r["path"] for r in selected},
            "both main embedding and head must pass source proof")
    m={"schema":SCHEMA,"checkpoint_sha256":CHECKPOINT_SHA,"native_source_sha256":SOURCE_SHA,
       "source_signatures":[list(r) for r in before],"reference_sha256":{k:v[1] for k,v in EVIDENCE.items()},
       "groups":groups,"ignored":ignored,"rejected":sorted(rejected,key=lambda x:x["key"]),
       "selected_keys":len(selected),"selected_bytes":sum(r["bytes"] for r in selected),
       "remaining_keys":BASE_KEYS-len(selected)-len(ignored),
       "remaining_bytes":BASE_BYTES-sum(r["bytes"] for r in selected)-IGNORED_BYTES}
    require(all(groups),"empty residual image group")
    tmp=out/"manifest.tmp"
    tmp.write_text(json.dumps(m,indent=2)+"\n")
    tmp.replace(out/"manifest.json")
    validate_pack(out,weights)
    result={"status":"completed","candidate_keys":CANDIDATE_KEYS,"candidate_bytes":CANDIDATE_BYTES,
            "selected_keys":m["selected_keys"],"selected_bytes":m["selected_bytes"],
            "ignored_keys":IGNORED_KEYS,"ignored_bytes":IGNORED_BYTES,
            "remaining_keys":m["remaining_keys"],"remaining_bytes":m["remaining_bytes"],
            "rejected_keys":len(rejected),"rejection_reasons":dict(collections.Counter(x["reason"] for x in rejected)),
            "group_bytes":[sum(r["bytes"] for r in g) for g in groups],
            "payload_file_bytes":sum((out/f"part-{i}.bin").stat().st_size for i in range(GROUPS)),
            "fingerprint_seconds":fingerprint["fingerprint_seconds"],
            "build_seconds":time.perf_counter()-started,"manifest_sha256":digest((out/"manifest.json").read_bytes())}
    (out/"build.json").write_text(json.dumps(result,indent=2)+"\n")
    print("KILOVOLT_RESIDUAL_BUILD "+json.dumps(result),flush=True)
    return result


def signatures(root):
    names=[*EVIDENCE,"manifest.json",*(f"part-{i}.bin" for i in range(GROUPS))]
    rows=[]
    require(root.is_dir() and not root.is_symlink(),"invalid residual directory")
    for name in names:
        s=(root/name).lstat()
        require(stat.S_ISREG(s.st_mode) and s.st_nlink==1,"invalid residual image file")
        rows.append((name,s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))
    return rows


def validate_pack(root,weights):
    from benchmarks import sglang_wide_fast as wide
    before=signatures(root)
    _,candidates,ignored,_=evidence(root)
    raw=(root/"manifest.json").read_bytes()
    m=json.loads(raw)
    require(m["schema"]==SCHEMA and m["checkpoint_sha256"]==CHECKPOINT_SHA and
            m["native_source_sha256"]==SOURCE_SHA and
            m["reference_sha256"]=={k:v[1] for k,v in EVIDENCE.items()} and
            m["ignored"]==ignored and len(m["groups"])==GROUPS,"invalid residual manifest identity")
    files=[weights/"config.json",*sorted(weights.glob("*.safetensors"))]
    require([list(r) for r in wide.file_signatures(files)]==m["source_signatures"],
            "residual image checkpoint identity changed")
    seen=set()
    total=0
    for i,group in enumerate(m["groups"]):
        end=0
        require(bool(group),"empty image group")
        for r in group:
            key=r["key"]
            off=r["offset"]
            require(key not in seen and candidates[key]=={k:v for k,v in r.items() if k!="offset"}
                    and type(off) is int and off==(end+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT,
                    "invalid residual extent/descriptor")
            end=off+r["bytes"]
            seen.add(key)
            total+=r["bytes"]
        require((root/f"part-{i}.bin").stat().st_size==end,"residual payload length mismatch")
    rejects={x["key"] for x in m["rejected"]}
    require(len(rejects)==len(m["rejected"]) and not seen&rejects and
            seen|rejects==set(candidates) and len(seen)==m["selected_keys"] and total==m["selected_bytes"]
            and m["remaining_keys"]==BASE_KEYS-len(seen)-IGNORED_KEYS
            and m["remaining_bytes"]==BASE_BYTES-total-IGNORED_BYTES,
            "residual partition mismatch")
    require({"lm_head.weight","model.language_model.embed_tokens.weight"}<=seen,
            "missing source-proven embedding/head")
    require(signatures(root)==before,"residual pack changed during validation")
    return m,digest(raw),before


def checked_manifest():
    require(digest(SOURCE.read_bytes())==SOURCE_SHA,"native target loader source hash mismatch")
    raw=(ROOT/"manifest.json").read_bytes()
    require(digest(raw)==os.environ["KILOVOLT_RESIDUAL_SHA256"],"residual image manifest changed")
    m=json.loads(raw)
    require(m["schema"]==SCHEMA and m["native_source_sha256"]==SOURCE_SHA
            and m["checkpoint_sha256"]==CHECKPOINT_SHA,"unexpected residual image identity")
    return m


def extra_omission():
    m=checked_manifest()
    names={r["key"].replace("model.language_model.","model.") for g in m["groups"] for r in g}
    ignored={r["key"] for r in m["ignored"]}
    require(len(names)==m["selected_keys"] and len(ignored)==IGNORED_KEYS and
            not names&ignored and all("mtp" in x for x in ignored),"invalid residual omission")
    return names|ignored,m["selected_bytes"]+IGNORED_BYTES


def restore(model,sample):
    import torch
    started=time.perf_counter()
    m=checked_manifest()
    require(type(model).__name__=="Qwen4ExpForConditionalGeneration" and
            not model.language_model_only and not model.config.tie_word_embeddings,
            "residual native target mode mismatch")
    params=dict(model.named_parameters(remove_duplicate=False))
    modules=dict(model.named_modules())
    before=torch.cuda.memory_allocated()
    jobs=[]
    seen=set()
    identities=[]
    for i,group in enumerate(m["groups"]):
        dest=[]
        blocks=[]
        for r in group:
            t=params[r["path"]]
            mod=modules[r["path"].rsplit(".",1)[0]]
            sid=t.untyped_storage()._cdata
            require(type(mod).__module__+"."+type(mod).__qualname__==r["module_type"] and
                    isinstance(t,torch.nn.Parameter) and str(t.device)=="cuda:0" and
                    str(t.dtype)==r["dtype"] and list(t.shape)==r["shape"] and
                    list(t.stride())==r["stride"] and t.is_contiguous() and t.storage_offset()==0 and
                    t.untyped_storage().nbytes()==t.numel()*t.element_size()==r["bytes"] and
                    sid not in seen,"residual native destination mismatch: "+r["path"])
            seen.add(sid)
            identities.append((r["path"],t,sid))
            dest.append(sample["byte_view"](t))
            blocks.append({"offset":r["offset"],"nbytes":r["bytes"],"sha256":r["sha256"]})
        jobs.append((ROOT/f"part-{i}.bin",{"blocks":blocks},dest))
    torch.cuda.synchronize()
    direct=runpy.run_path("/kilovolt-probe/parallel_restore.py")
    with concurrent.futures.ThreadPoolExecutor(max_workers=GROUPS) as pool:
        futures=[pool.submit(direct["gpu_file"],*job) for job in jobs]
        results=[f.result() for f in futures]
    torch.cuda.synchronize()
    current=dict(model.named_parameters(remove_duplicate=False))
    require(all(current[path] is t and t.untyped_storage()._cdata==sid
                for path,t,sid in identities),"residual restore replaced native storage")
    totals=direct["totals"]([row for result in results for row in result["blocks"]])
    require(totals["bytes"]==m["selected_bytes"] and totals["checksums"]==m["selected_keys"]
            and torch.cuda.memory_allocated()==before,"residual restore coverage/allocation")
    report={"status":"bound","manifest_sha256":os.environ["KILOVOLT_RESIDUAL_SHA256"],
            "native_storage_identity_preserved":True,
            "selected_keys":m["selected_keys"],"selected_bytes":m["selected_bytes"],
            "ignored_keys":IGNORED_KEYS,"ignored_bytes":IGNORED_BYTES,
            "remaining_keys":m["remaining_keys"],"remaining_bytes":m["remaining_bytes"],
            "io":totals,"group_seconds":[r["seconds"] for r in results],
            "cuda_allocated_before":before,"cuda_allocated_after":torch.cuda.memory_allocated(),
            "seconds":time.perf_counter()-started}
    print("KILOVOLT_RESIDUAL_BIND "+json.dumps(report),flush=True)
    return report


def validate_binding(out,m,manifest_sha):
    binding=json.loads((out/"residual-binding.json").read_text())
    require(binding["status"]=="bound" and binding["manifest_sha256"]==manifest_sha
            and binding["native_storage_identity_preserved"] and
            binding["io"]["bytes"]==m["selected_bytes"] and binding["io"]["checksums"]==m["selected_keys"]
            and all(binding[k]==m[k] for k in ("selected_keys","selected_bytes","remaining_keys","remaining_bytes"))
            and binding["ignored_keys"]==IGNORED_KEYS and binding["ignored_bytes"]==IGNORED_BYTES,
            "residual binding proof mismatch")
    require(binding["io"]["direct_bytes"]+binding["io"]["buffered_bytes"]==m["selected_bytes"]
            and binding["cuda_allocated_before"]==binding["cuda_allocated_after"],
            "residual binding I/O or allocation mismatch")
    return binding


def qualified(m,manifest_sha):
    require(manifest_sha==QUALIFIED_MANIFEST_SHA and
            m["selected_keys"]==CANDIDATE_KEYS and m["selected_bytes"]==CANDIDATE_BYTES
            and m["remaining_keys"]==154 and m["remaining_bytes"]==545275162
            and not m["rejected"],"only the exact audited 006m residual pack is qualified")


def group_proof(rows):
    """Bind the observed full destination hashes to their canonical paths."""
    return canonical([[r["path"],r["bytes"],r["sha256"]] for r in rows])


def live_group(rows,raw,stage,stream,sample):
    import torch
    started=time.perf_counter()
    actual=[]
    with torch.cuda.device(0),torch.no_grad(),torch.cuda.stream(stream):
        try:
            for r,value in zip(rows,raw,strict=True):
                h=hashlib.sha256()
                for start in range(0,r["bytes"],stage.numel()):
                    end=min(start+stage.numel(),r["bytes"])
                    piece=sample["cpu_chunk"](value,stage,start,end)
                    h.update(memoryview(piece.numpy()))
                sha=h.hexdigest()
                require(sha==r["sha256"],"residual live SHA256 differs: "+r["path"])
                actual.append({"path":r["path"],"bytes":r["bytes"],"sha256":sha})
        finally:
            stream.synchronize()
    return {"checksums":len(actual),"verified_bytes":sum(r["bytes"] for r in actual),
            "proof_sha256":group_proof(actual),"seconds":time.perf_counter()-started}


def verify_selected(model,out,sample,stage_factory):
    """006n: verify ALL substituted residual bytes after native postprocess.

    Only the exact 006m qualified pack may omit the full diagnostic audit.
    No duplicate model storage; same four pinned staging allocations as wide.
    """
    import torch
    started=time.perf_counter()
    m=checked_manifest()
    sha=os.environ["KILOVOLT_RESIDUAL_SHA256"]
    qualified(m,sha)
    binding=validate_binding(out,m,sha)
    params=dict(model.named_parameters(remove_duplicate=False))
    modules=dict(model.named_modules())
    counts=collections.Counter(t.untyped_storage()._cdata for t in params.values())
    before=torch.cuda.memory_allocated()
    seen=set()
    jobs=[]
    for group in m["groups"]:
        raw=[]
        for r in group:
            t=params[r["path"]]
            mod=modules[r["path"].rsplit(".",1)[0]]
            sid=t.untyped_storage()._cdata
            require(type(mod).__module__+"."+type(mod).__qualname__==r["module_type"] and
                    isinstance(t,torch.nn.Parameter) and str(t.device)=="cuda:0" and
                    str(t.dtype)==r["dtype"] and list(t.shape)==r["shape"] and
                    list(t.stride())==r["stride"] and t.is_contiguous() and
                    bool(t.requires_grad)==r["requires_grad"] and t.storage_offset()==0 and
                    t.untyped_storage().nbytes()==t.numel()*t.element_size()==r["bytes"] and
                    sid not in seen and counts[sid]==1,
                    "residual live descriptor differs: "+r["path"])
            seen.add(sid)
            raw.append(sample["byte_view"](t))
        jobs.append((group,raw))
    stages=[stage_factory() for _ in range(GROUPS)]
    require(len({t.untyped_storage()._cdata for t in stages})==GROUPS and
            all(t.is_pinned() and t.numel()==sample["CHUNK"] for t in stages),
            "residual verification staging mismatch")
    streams=[torch.cuda.Stream(device=0) for _ in range(GROUPS)]
    torch.cuda.synchronize()
    with concurrent.futures.ThreadPoolExecutor(max_workers=GROUPS) as pool:
        futures=[pool.submit(live_group,*job,stages[i],streams[i],sample)
                 for i,job in enumerate(jobs)]
        rows=[f.result() for f in futures]
    torch.cuda.synchronize()
    require(torch.cuda.memory_allocated()==before,"residual live verification changed CUDA allocation")
    result={"status":"verified","manifest_sha256":sha,"workers":GROUPS,
            "verified_bytes":sum(row["verified_bytes"] for row in rows),
            "checksums":sum(row["checksums"] for row in rows),
            "groups":rows,"staging_bytes":GROUPS*sample["CHUNK"],
            "seconds":time.perf_counter()-started,
            "scope":"all selected residual live bytes and native descriptors; 006m full-state audit is the qualification"}
    validate_selected(result,m,sha)
    print("KILOVOLT_RESIDUAL_LIVE "+json.dumps(result),flush=True)
    return result


def validate_selected(result,m,manifest_sha):
    qualified(m,manifest_sha)
    require(result["status"]=="verified" and result["manifest_sha256"]==manifest_sha and
            result["workers"]==GROUPS and result["staging_bytes"]==GROUPS*16777216 and
            result["verified_bytes"]==m["selected_bytes"] and
            result["checksums"]==m["selected_keys"] and len(result["groups"])==GROUPS,
            "incomplete residual live verification")
    for row,group in zip(result["groups"],m["groups"],strict=True):
        require(row["checksums"]==len(group) and
                row["verified_bytes"]==sum(r["bytes"] for r in group) and
                row["proof_sha256"]==group_proof(group),
                "residual live group proof differs")


def validate_final(root,out,m,manifest_sha):
    from benchmarks import sglang_state_audit as audit
    binding=validate_binding(out,m,manifest_sha)
    roles={}
    for role in ("target","draft"):
        ref=json.loads((root/f"reference-{role}.json").read_text())
        current=audit.read_report(out,role)
        result=audit.compare_role(ref,current)
        require(result["module_structure_equal"] and result["all_observed_parameter_slots_match"] and
                not any(result[k] for k in ("missing_paths","added_paths","metadata_differences",
                                             "digest_differences","unverified")) and
                current["tensors"]==ref["tensors"] and current["opaque_counts"]==ref["opaque_counts"]
                and current["issues"]==ref["issues"] and
                current["summary"]["unique_storage_bytes_covered"]==ref["summary"]["storage_bytes"],
                "full 006l observed state mismatch: "+role)
        roles[role]={"slots":len(ref["tensors"]),"covered_bytes":ref["summary"]["storage_bytes"],
                     "all_metadata_and_digests_match":True}
    return {"status":"verified","binding":binding,"full_observed_state":roles}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--prior-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args()
    build(args.weights,args.prior_dir,args.output_dir)
