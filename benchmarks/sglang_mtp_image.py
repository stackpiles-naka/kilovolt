"""006e: source-proven MTP expert storage capture and native restore pilot.

Only the four MoE expert parameters are captured. Embedding, LM head,
nonpersistent buffers, shared RoPE, other MTP parameters and runtime
initialization remain native. Never serialize uninitialized storage.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import time

SCHEMA = "kilovolt-sglang-mtp-image-1"
SOURCE_PREFIX = "mtp.layers.0.mlp.experts."
NATIVE_PREFIX = "model.layers.0.mlp.experts."
PARAMS = ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv")
SHAPES = ((256,1024,2048),(256,2048,512),(256,8,16),(256,16,4))
DTYPES = ("torch.float8_e4m3fn","torch.float8_e4m3fn","torch.float32","torch.float32")
KEYS = ("gate_proj.weight","up_proj.weight","down_proj.weight",
        "gate_proj.weight_scale_inv","up_proj.weight_scale_inv","down_proj.weight_scale_inv")
TOTAL_BYTES = 805502976
SOURCE_KEYS = 1536
PROBE = Path("/kilovolt-probe")
WEIGHTS = Path("/weights")
REPORT = Path("/kilovolt-report")
IMAGE = Path("/kilovolt-mtp")
MODEL_SOURCE = Path("/sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp_mtp.py")
MODEL_SHA = "5417ea8c0a2a5deec1b31bc6265b53ea83577c0892b4245a7779d9e3f0b61fc9"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=True).encode()).hexdigest()


def source_names():
    return {SOURCE_PREFIX+str(e)+"."+suffix for e in range(256) for suffix in KEYS}


def sample_module():
    return runpy.run_path(str(PROBE/"storage_sample.py"))


def selected(model):
    import torch
    require(type(model).__name__=="Qwen4ExpForCausalLMMTP","unexpected MTP model class")
    require(hashlib.sha256(MODEL_SOURCE.read_bytes()).hexdigest()==MODEL_SHA,
            "unexpected MTP model source")
    require(model.load_weights.__func__.__module__=="sglang.srt.models.qwen3_5_mtp",
            "unexpected MTP native loader")
    require(len(model.model.layers)==1,"unexpected draft layer count")
    exp=model.model.layers[0].mlp.experts
    result=[]
    identities=set()
    for name,shape,dtype in zip(PARAMS,SHAPES,DTYPES,strict=True):
        t=getattr(exp,name)
        require(type(t) is torch.nn.Parameter and tuple(t.shape)==shape and
                str(t.dtype)==dtype and str(t.device)=="cuda:0" and
                t.is_contiguous() and t.storage_offset()==0 and not t.requires_grad and
                t.untyped_storage().nbytes()==t.numel()*t.element_size(),
                "unsupported native draft descriptor: "+name)
        identity=t.untyped_storage()._cdata
        require(identity not in identities,"unexpected expert storage alias")
        identities.add(identity)
        result.append((NATIVE_PREFIX+name,t,None))
    require(sum(t.numel()*t.element_size() for _,t,_ in result)==TOTAL_BYTES,
            "unexpected draft expert bytes")
    # No selected block may be shared with a different parameter or buffer.
    native=dict(model.named_parameters(remove_duplicate=False))
    buffers=dict(model.named_buffers(remove_duplicate=False))
    require(not (set(native)&set(buffers)),"parameter/buffer path overlap")
    aliases={name for name,t in {**native,**buffers}.items()
             if t.device.type=="cuda" and t.untyped_storage()._cdata in identities}
    require(aliases=={name for name,_,_ in result},"unexpected native draft alias graph")
    return result


@contextlib.contextmanager
def checkpoint_reader():
    from safetensors import safe_open
    expected=source_names()
    shards=sorted(WEIGHTS.glob("*.safetensors"))
    require(len(expected)==SOURCE_KEYS and len(shards)==33,"unexpected draft source plan")
    found={}
    with contextlib.ExitStack() as stack:
        for path in shards:
            h=stack.enter_context(safe_open(str(path),framework="pt",device="cpu"))
            for name in h.keys():
                if name in expected:
                    require(name not in found,"duplicate MTP source key")
                    found[name]=(h,name)
        require(set(found)==expected,"MTP expert checkpoint key coverage mismatch")
        def get(name):
            h,key=found[name]
            return h.get_tensor(key)
        yield get


def prove(model,sample):
    exp=model.model.layers[0].mlp.experts
    seen=set()
    total=0
    started=time.perf_counter()
    with checkpoint_reader() as get:
        for e in range(256):
            base=SOURCE_PREFIX+str(e)+"."
            for suffix,dst in (
                ("gate_proj.weight",exp.w13_weight[e,:512]),
                ("up_proj.weight",exp.w13_weight[e,512:]),
                ("down_proj.weight",exp.w2_weight[e]),
                ("gate_proj.weight_scale_inv",exp.w13_weight_scale_inv[e,:4]),
                ("up_proj.weight_scale_inv",exp.w13_weight_scale_inv[e,4:]),
                ("down_proj.weight_scale_inv",exp.w2_weight_scale_inv[e]),
            ):
                name=base+suffix
                require(name not in seen,"duplicate draft source proof")
                a,b,cast=sample["prove_tensor_bytes"](dst,get(name),name)
                require(a==b and cast is None,"unexpected draft conversion")
                total+=b
                seen.add(name)
    require(seen==source_names() and total==TOTAL_BYTES,"incomplete draft source proof")
    return {"source_checks":len(seen),"checkpoint_input_bytes":total,
            "source_bytes_compared":total},time.perf_counter()-started


def describe(model,sample):
    m,raw=sample["describe"](selected(model),linear_prefix=None)
    require(m["payload_bytes"]==TOTAL_BYTES and len(m["blocks"])==len(m["views"])==4,
            "unexpected draft image extent")
    return m,raw


def hash_blocks(sample,m,raw,file=None):
    import torch
    stage=torch.empty(sample["CHUNK"],dtype=torch.uint8,device="cpu",pin_memory=True)
    for block,data in zip(m["blocks"],raw,strict=True):
        h=hashlib.sha256()
        for pos in range(0,block["nbytes"],sample["CHUNK"]):
            part=sample["cpu_chunk"](data,stage,pos,min(pos+sample["CHUNK"],block["nbytes"]))
            mv=memoryview(part.numpy())
            h.update(mv)
            if file is not None:
                require(file.write(mv)==len(mv),"short draft payload write")
        block["sha256"]=h.hexdigest()


def capture_image(model,out):
    import torch
    sample=sample_module()
    require(shutil.disk_usage(out).free>=TOTAL_BYTES+1024**3,"insufficient draft image disk space")
    before=torch.cuda.memory_allocated()
    started=time.perf_counter()
    m,raw=describe(model,sample)
    proof,proof_s=prove(model,sample)
    m["source_proof"]=proof
    partial=out/"mtp-image.partial"
    partial.mkdir(mode=0o700)
    t=time.perf_counter()
    with (partial/"payload.bin").open("xb") as f:
        hash_blocks(sample,m,raw,f)
        f.flush()
        os.fsync(f.fileno())
    sample["validate"](m)
    sample["write_report"](partial/"manifest.json",m)
    # Host user needs to read this small manifest; payload stays local.
    partial.chmod(0o755)
    os.rename(partial,out/"mtp-image")
    torch.cuda.synchronize()
    require(torch.cuda.memory_allocated()==before,"draft capture changed allocation")
    return {"status":"captured","payload_bytes":TOTAL_BYTES,"source_checks":SOURCE_KEYS,
            "manifest":m,"manifest_sha256":canonical(m),"source_proof_seconds":proof_s,
            "image_write_seconds":time.perf_counter()-t,
            "capture_seconds":time.perf_counter()-started,
            "cuda_allocated_before":before,"cuda_allocated_after":torch.cuda.memory_allocated(),
            "scope":"four native MTP expert parameters only"}


def load_manifest(sample):
    m=json.loads((IMAGE/"manifest.json").read_text())
    require(canonical(m)==os.environ["KILOVOLT_MTP_MANIFEST_SHA256"],"MTP image manifest digest")
    require(sample["validate"](m)==TOTAL_BYTES and
            len(m["blocks"])==len(m["views"])==4 and
            {v["path"] for v in m["views"]}=={NATIVE_PREFIX+n for n in PARAMS} and
            all(b["device"]=="cuda:0" and b["region"]=="full" and not b["pinned"] for b in m["blocks"]),
            "unexpected draft image manifest")
    require(m["source_proof"]=={"source_checks":SOURCE_KEYS,
            "checkpoint_input_bytes":TOTAL_BYTES,"source_bytes_compared":TOTAL_BYTES},
            "invalid draft image source proof")
    return m


def native_identity(model):
    return tuple((name,id(t),t.untyped_storage()._cdata) for name,t,_ in selected(model))


def restore_native(model,fast):
    import torch
    sample=sample_module()
    m=load_manifest(sample)
    before=torch.cuda.memory_allocated()
    started=time.perf_counter()
    identity=native_identity(model)
    # Match exact native descriptors and reuse all four original storages.
    dest,reused=fast["native_destinations"](sample,model.model.layers[0],0,m)
    require(reused==TOTAL_BYTES,"draft restore must reuse all native storages")
    views,metrics=fast["restore_layer"](sample,IMAGE,m,dest)
    for name,t,_ in selected(model):
        require(views[name].untyped_storage()._cdata==t.untyped_storage()._cdata,
                "draft native destination mismatch")
    del views,dest
    torch.cuda.synchronize()
    require(native_identity(model)==identity,"draft parameter identity changed")
    require(torch.cuda.memory_allocated()==before,"draft restore changed allocated bytes")
    model._kilovolt_mtp_identity=identity
    result={"status":"bound","manifest_sha256":canonical(m),
            "reused_bytes":reused,"restore_bind_seconds":time.perf_counter()-started,
            "pipeline":metrics,"cuda_allocated_before":before,
            "cuda_allocated_after":torch.cuda.memory_allocated()}
    sample["write_report"](REPORT/"draft-binding.json",result)
    print("KILOVOLT_MTP_BOUND",json.dumps(result),flush=True)


def verify_live(model,fast):
    import torch
    sample=sample_module()
    m=load_manifest(sample)
    started=time.perf_counter()
    binding=json.loads((REPORT/"draft-binding.json").read_text())
    omission=json.loads((REPORT/"draft-omission.json").read_text())
    require(binding["status"]=="bound" and binding["manifest_sha256"]==canonical(m)
            and binding["reused_bytes"]==TOTAL_BYTES,"incomplete draft binding")
    role_plan=stream=None
    expected={"omitted_keys":SOURCE_KEYS,"omitted_checkpoint_bytes":TOTAL_BYTES}
    if fast["draft_role_enabled"]():
        role_plan=json.loads((REPORT/"draft-role-plan.json").read_text())
        stream=json.loads((REPORT/"draft-role-stream.json").read_text())
        require(role_plan["mapper_equivalence"] and
                role_plan["restored_expert_keys"]==SOURCE_KEYS and
                role_plan["restored_expert_bytes"]==TOTAL_BYTES and
                stream=={"status":"verified","keys":role_plan["retained_keys"],
                         "bytes":role_plan["retained_bytes"],
                         "plan_sha256":canonical(role_plan)},"incomplete draft role proof")
        expected={k:role_plan[k] for k in expected}
    require(omission==expected,"incomplete draft omission")
    require(getattr(model,"_kilovolt_mtp_identity",None)==native_identity(model),
            "native draft storage replaced after load")
    proof,proof_s=prove(model,sample)
    actual,raw=describe(model,sample)
    actual["source_proof"]=proof
    hash_blocks(sample,actual,raw)
    require(actual==m,"draft live bytes or descriptor mismatch")
    torch.cuda.synchronize()
    del model._kilovolt_mtp_identity
    result={"status":"verified","verified_bytes":TOTAL_BYTES,"source_checks":SOURCE_KEYS,
            "native_storage_identity_preserved":True,"manifest_sha256":canonical(m),
            "binding":binding,"omission":omission,
            "selective":json.loads((REPORT/"draft-selective.json").read_text()),
            "source_proof_seconds":proof_s,"verification_seconds":time.perf_counter()-started,
            "memory_after_reclaim":fast["snapshot"](),
            "scope":"four native MTP expert parameters; other draft state remains native"}
    if role_plan is not None:
        require(result["selective"]["materialized_bytes"]==role_plan["retained_bytes"] and
                sum(s["retained_keys"] for s in result["selective"]["shard_materialization"])==role_plan["retained_keys"],
                "draft role materialization totals differ")
        result.update(role_plan=role_plan,role_stream=stream)
    return result


def capture(runner,role,output_dir):
    sample=sample_module()
    out=Path(output_dir)
    try:
        result={"status":"native_target_load"} if role=="target" else capture_image(runner.model,out)
        sample["write_report"](out/(role+".json"),{"schema":SCHEMA,"role":role,"summary":result})
    except Exception as exc:
        sample["write_report"](out/"mtp-error.json",{"role":role,"type":type(exc).__name__,"error":str(exc)})
        raise
