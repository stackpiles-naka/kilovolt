"""006f: retain only keys consumed by the pinned native MTP loader.

This is role-specific source filtering, not additional restored storage.
The native loader and its mapper remain in use. Keep both accepted embedding
names and every accepted MTP key except already verified expert image keys.
No arbitrary guessing about shared head, generated state or unused parameters.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SOURCE = Path("/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5_mtp.py")
SOURCE_SHA256 = "25191c3a8976711909cba0d0034460aaed52398b221155c989f950cb103c7f76"
CHECKPOINT_KEYS = 64361
CHECKPOINT_PAYLOAD_BYTES = 60156564986
EMBEDDING_KEYS = frozenset(("model.embed_tokens.weight",
                            "model.language_model.embed_tokens.weight"))
SCHEMA = "kilovolt-draft-role-plan-1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=True).encode()).hexdigest()


def accepts(mapped_name):
    # Exact control flow of the pinned inherited load_weights, AFTER mapper.
    # Embedding is handled first. Non-MTP and rotary inv_freq are skipped.
    return (mapped_name in EMBEDDING_KEYS or
            ("rotary_emb.inv_freq" not in mapped_name and "mtp" in mapped_name))


def mapped_stream(names, mapper, ids):
    result=[]
    last=-1
    for name,token in mapper.apply((names[i],i) for i in ids):
        require(type(name) is str and type(token) is int and
                last < token < len(names), "mapper changed payload or source order")
        last=token
        result.append((name,token))
    return result


def plan_for_headers(headers, mapper, expert_names, expert_bytes, *,
                     checkpoint_keys=CHECKPOINT_KEYS,
                     checkpoint_payload_bytes=CHECKPOINT_PAYLOAD_BYTES):
    """Pure planning helper. Header order follows native iterator shard/key order."""
    names=[]
    sizes=[]
    seen=set()
    for rows in headers:
        for name in sorted(rows):
            size=rows[name]
            require(type(name) is str and name not in seen and
                    type(size) is int and size>=0,"invalid/duplicate checkpoint key")
            seen.add(name)
            names.append(name)
            sizes.append(size)
    require(len(names)==checkpoint_keys and sum(sizes)==checkpoint_payload_bytes,
            "checkpoint key/payload total mismatch")
    mapped=mapped_stream(names,mapper,range(len(names)))
    accepted=[(name,i) for name,i in mapped if accepts(name)]
    accepted_ids={i for _,i in accepted}
    expert_ids={i for i,name in enumerate(names) if name in expert_names}
    require({names[i] for i in expert_ids}==set(expert_names) and
            sum(sizes[i] for i in expert_ids)==expert_bytes and
            expert_ids <= accepted_ids,"unproven expert omission")
    require(sum(name in EMBEDDING_KEYS for name,_ in accepted)==1,
            "expected one native draft embedding source")
    retained_ids=sorted(accepted_ids-expert_ids)
    # Check the actual native mapper on BOTH streams using opaque index tokens.
    # Removing ignored source keys must not change any retained mapping/order.
    retained_mapped=mapped_stream(names,mapper,retained_ids)
    expected_mapped=[(name,i) for name,i in accepted if i not in expert_ids]
    require(retained_mapped==expected_mapped,
            "native mapper accepted stream changed")
    omitted=set(range(len(names)))-set(retained_ids)
    ignored=omitted-expert_ids
    retained=[{"name":names[i],"mapped_name":mapped_name,"bytes":sizes[i]}
              for mapped_name,i in expected_mapped]
    retained_bytes=sum(sizes[i] for i in retained_ids)
    # Conservative budget: unexpected accepted keys fail rather than silently
    # discard them. Header proof determines actual retained count/size.
    require(0<len(retained)<=64 and 0<retained_bytes<=3*1024**3,
            "unexpected accepted draft source budget")
    report={"schema":SCHEMA,"native_loader_sha256":SOURCE_SHA256,
            "checkpoint_keys":len(names),"checkpoint_payload_bytes":sum(sizes),
            "native_accepted_keys":len(accepted),
            "native_ignored_keys":len(ignored),
            "native_ignored_bytes":sum(sizes[i] for i in ignored),
            "restored_expert_keys":len(expert_ids),"restored_expert_bytes":expert_bytes,
            "omitted_keys":len(omitted),"omitted_checkpoint_bytes":sum(sizes[i] for i in omitted),
            "retained_keys":len(retained),"retained_bytes":retained_bytes,
            "retained":retained,"mapper_equivalence":True,
            "checkpoint_key_order_sha256":digest(names),
            "scope":"verified native loader role predicate; tensor materialization, not physical I/O"}
    return {names[i] for i in omitted},report


def build_plan(paths,header_extents,expert_names,expert_bytes):
    from sglang.srt.models.qwen3_5_mtp import QWEN3_5_KV_SCALE_MAPPER
    require(hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SOURCE_SHA256,
            "MTP native source hash mismatch")
    return plan_for_headers([header_extents(p) for p in paths],
                            QWEN3_5_KV_SCALE_MAPPER,expert_names,expert_bytes)


def checked_weights(weights, report_dir):
    """Verify the actual native loader sees the planned raw keys in order.

    The iterator creates the plan lazily before yielding its first tensor.
    No raw tensor values are modified and native postprocessing is unchanged.
    """
    plan=None
    count=0
    total=0
    for name,tensor in weights:
        if plan is None:
            plan=json.loads((report_dir/"draft-role-plan.json").read_text())
            require(plan["schema"]==SCHEMA and plan["mapper_equivalence"],
                    "invalid draft role plan")
        require(count<len(plan["retained"]),"extra native draft source")
        expected=plan["retained"][count]
        n=tensor.numel()*tensor.element_size()
        require(name==expected["name"] and n==expected["bytes"],
                "native draft source name/order/extent differs: "+name)
        count+=1
        total+=n
        yield name,tensor
    require(plan is not None and count==plan["retained_keys"] and
            total==plan["retained_bytes"],"incomplete native draft source stream")
    result={"status":"verified","keys":count,"bytes":total,
            "plan_sha256":digest(plan)}
    # The report directory is a fresh isolated experiment directory.
    with (report_dir/"draft-role-stream.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
