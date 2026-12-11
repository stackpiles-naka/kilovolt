"""006c-wide: exact-source-proven GPU image for all Qwen4 MoE and GDN layers.

One bounded (<1 GiB) layer at a time. PLE, full-attention projections, other
parameters/buffers and MTP remain native. This is a correctness expansion,
NOT a full-model restore or an I/O-elimination benchmark.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import time

SCHEMA = "kilovolt-sglang-wide-1"
INDEX_SCHEMA = "kilovolt-wide-index-1"
LAYERS = 40
LINEAR = tuple(i for i in range(LAYERS) if (i + 1) % 4 != 0)
MOE_BYTES = 805502976
LINEAR_BYTES = 50659520
TOTAL_BYTES = LAYERS * MOE_BYTES + len(LINEAR) * LINEAR_BYTES
SOURCE_KEYS = LAYERS * 1536 + len(LINEAR) * 7
SOURCE_BYTES = TOTAL_BYTES - len(LINEAR) * 64
EXPERT_PARAMS = ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv")
PROJECTION_KEYS = ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight",
                   "in_proj_a.weight", "conv1d.weight", "A_log", "dt_bias")
EXPERT_KEYS = ("gate_proj.weight", "up_proj.weight", "down_proj.weight",
               "gate_proj.weight_scale_inv", "up_proj.weight_scale_inv",
               "down_proj.weight_scale_inv")
IMAGE = Path("/kilovolt-wide")
REPORT = Path("/kilovolt-report")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def hex_digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def prefix(i):
    return f"model.layers.{i}."


def source_names(i):
    p = prefix(i)
    result = {p + "mlp.experts." + str(e) + "." + suffix
              for e in range(256) for suffix in EXPERT_KEYS}
    if i in LINEAR:
        result.update(p + "linear_attn." + k for k in PROJECTION_KEYS)
    return result


def layer_bytes(i):
    return MOE_BYTES + (LINEAR_BYTES if i in LINEAR else 0)


def expected_names(i):
    p = prefix(i)
    result = {p + "mlp.experts." + name for name in EXPERT_PARAMS}
    if i in LINEAR:
        result.update(p + "linear_attn." + name for name in (
            "_fused_in_proj_weight", "in_proj_qkvz.weight", "in_proj_ba.weight",
            "conv1d.weight", "attn.conv_weights", "A_log", "attn.A_log",
            "dt_bias", "attn.dt_bias"))
    return result


def validate_index(index):
    require(index.get("schema") == INDEX_SCHEMA, "wide index schema")
    require(index.get("payload_bytes") == TOTAL_BYTES and
            index.get("source_keys") == SOURCE_KEYS and
            index.get("checkpoint_input_bytes") == SOURCE_BYTES, "wide index totals")
    entries = index["layers"]
    require(len(entries) == LAYERS, "wide index layer count")
    for i, item in enumerate(entries):
        require(item["layer"] == i and item["linear"] is (i in LINEAR), "wide layer order/type")
        require(item["bytes"] == layer_bytes(i) and
                item["source_checks"] == len(source_names(i)), "wide layer coverage")
        require(hex_digest(item["manifest_sha256"]), "wide manifest digest")
    return canonical(index)


def sample_module():
    return runpy.run_path("/kilovolt-probe/storage_sample.py")


def pilot_module():
    return runpy.run_path("/kilovolt-probe/sample_rebind.py")


def validate_model(model):
    require(type(model).__name__ == "Qwen4ExpForConditionalGeneration", "unexpected target model")
    layers = model.model.layers
    require(len(layers) == LAYERS, "unexpected layer count")
    actual = tuple(i for i, layer in enumerate(layers) if getattr(layer, "linear_attn", None) is not None)
    require(actual == LINEAR, "unexpected GDN layers: " + repr(actual))
    for i, layer in enumerate(layers):
        exp = layer.mlp.experts
        for name, shape in zip(EXPERT_PARAMS, ((256,1024,2048), (256,2048,512), (256,8,16), (256,16,4))):
            require(tuple(getattr(exp, name).shape) == shape, f"unexpected expert shape: layer {i} {name}")
    return layers


def select(layer, i):
    p = prefix(i)
    out = []
    if i in LINEAR:
        lin = layer.linear_attn
        out = [(p+"linear_attn."+n,t,None) for n,t in (
            ("_fused_in_proj_weight", lin._fused_in_proj_weight),
            ("in_proj_qkvz.weight", lin.in_proj_qkvz.weight),
            ("in_proj_ba.weight", lin.in_proj_ba.weight),
            ("conv1d.weight", lin.conv1d.weight),
            ("attn.conv_weights", lin.attn.conv_weights),
            ("A_log", lin.A_log), ("attn.A_log", lin.attn.A_log),
            ("dt_bias", lin.dt_bias), ("attn.dt_bias", lin.attn.dt_bias),
        )]
    out += [(p+"mlp.experts."+n, getattr(layer.mlp.experts,n), None) for n in EXPERT_PARAMS]
    require({n for n,_,_ in out} == expected_names(i), "unexpected selection")
    require(all(str(t.device) == "cuda:0" for _,t,_ in out), "non-CUDA selected tensor")
    return out


def describe(sample, layer, i, seen_storages):
    selected = select(layer, i)
    local = {t.untyped_storage()._cdata for _,t,_ in selected}
    require(not (local & seen_storages), "cross-layer storage alias requires explicit handling")
    seen_storages.update(local)
    m, raw = sample["describe"](selected,
        linear_prefix=prefix(i)+"linear_attn." if i in LINEAR else None)
    require(m["payload_bytes"] == layer_bytes(i), "unexpected selected storage bytes")
    require(len(m["blocks"]) == (8 if i in LINEAR else 4), "unexpected block count")
    require(len(m["views"]) == (13 if i in LINEAR else 4), "unexpected view count")
    return m, raw


@contextlib.contextmanager
def checkpoint_reader():
    from safetensors import safe_open
    expected = set().union(*(source_names(i) for i in range(LAYERS)))
    require(len(expected) == SOURCE_KEYS, "source key plan")
    paths = {}
    shards = sorted(Path("/weights").glob("*.safetensors"))
    require(len(shards) == 33, "unexpected checkpoint shards")
    with contextlib.ExitStack() as stack:
        for path in shards:
            handle = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            for key in handle.keys():
                name = key.replace("model.language_model.", "model.")
                if name in expected:
                    require(name not in paths, "duplicate checkpoint key: " + name)
                    paths[name] = handle, key
        require(set(paths) == expected, "missing checkpoint keys: " + repr(sorted(expected-set(paths))[:10]))
        def get(name):
            h, key = paths[name]
            return h.get_tensor(key)
        yield get


def prove(sample, layer, i, get):
    p = prefix(i)
    seen, conversions = set(), []
    input_bytes = output_bytes = 0

    def compare(dst, name, *, reshape=False):
        nonlocal input_bytes, output_bytes
        require(name not in seen, "repeated proof key")
        a,b,cast = sample["prove_tensor_bytes"](dst, get(name), name,
            reshape=reshape, allow_layer_a_log=True)
        seen.add(name)
        input_bytes += a
        output_bytes += b
        if cast is not None:
            conversions.append(cast)

    if i in LINEAR:
        lin = layer.linear_attn
        lp = p + "linear_attn."
        for target, parts in (
            (lin.in_proj_qkvz.weight, (("in_proj_qkv",8192),("in_proj_z",4096))),
            (lin.in_proj_ba.weight, (("in_proj_b",32),("in_proj_a",32))),
        ):
            start = 0
            for name,width in parts:
                compare(target[start:start+width], lp+name+".weight")
                start += width
            require(start == target.shape[0], "GDN projection coverage")
        compare(lin.conv1d.weight, lp+"conv1d.weight", reshape=True)
        compare(lin.A_log, lp+"A_log")
        compare(lin.dt_bias, lp+"dt_bias")
    exp = layer.mlp.experts
    for e in range(256):
        ep = p+"mlp.experts."+str(e)+"."
        compare(exp.w13_weight[e,:512], ep+"gate_proj.weight")
        compare(exp.w13_weight[e,512:], ep+"up_proj.weight")
        compare(exp.w2_weight[e], ep+"down_proj.weight")
        compare(exp.w13_weight_scale_inv[e,:4], ep+"gate_proj.weight_scale_inv")
        compare(exp.w13_weight_scale_inv[e,4:], ep+"up_proj.weight_scale_inv")
        compare(exp.w2_weight_scale_inv[e], ep+"down_proj.weight_scale_inv")
    require(seen == source_names(i), "source proof key coverage")
    require(output_bytes == layer_bytes(i), "source proof destination coverage")
    require(input_bytes == output_bytes - (64 if i in LINEAR else 0), "source proof input coverage")
    require(len(conversions) == (1 if i in LINEAR else 0), "unexpected widening count")
    return {"source_checks": len(seen), "checkpoint_input_bytes": input_bytes,
            "source_bytes_compared": output_bytes, "source_conversions": conversions}


def stream_blocks(sample, manifest, raw, stage, file=None):
    for block, data in zip(manifest["blocks"], raw, strict=True):
        h = hashlib.sha256()
        for pos in range(0, block["nbytes"], sample["CHUNK"]):
            piece = sample["cpu_chunk"](data, stage, pos, min(pos+sample["CHUNK"],block["nbytes"]))
            mv = memoryview(piece.numpy())
            h.update(mv)
            if file is not None:
                require(file.write(mv) == len(mv), "short payload write")
        block["sha256"] = h.hexdigest()


def capture_image(model, out):
    import torch
    sample = sample_module()
    layers = validate_model(model)
    require(shutil.disk_usage(out).free >= TOTAL_BYTES + 2*1024**3, "need payload plus 2 GiB free")
    partial = out/"wide-image.partial"
    partial.mkdir(mode=0o700)
    index = {"schema": INDEX_SCHEMA, "payload_bytes": TOTAL_BYTES,
             "source_keys": SOURCE_KEYS, "checkpoint_input_bytes": SOURCE_BYTES, "layers":[]}
    before = torch.cuda.memory_allocated()
    started = time.perf_counter()
    stage = torch.empty(sample["CHUNK"],dtype=torch.uint8,device="cpu",pin_memory=True)
    seen = set()
    with checkpoint_reader() as get:
        for i,layer in enumerate(layers):
            t = time.perf_counter()
            proof = prove(sample,layer,i,get)
            proof_s = time.perf_counter()-t
            m,raw = describe(sample,layer,i,seen)
            m["source_proof"] = proof
            dest = partial/f"layer-{i:02d}"
            dest.mkdir(mode=0o700)
            t = time.perf_counter()
            with (dest/"payload.bin").open("xb") as f:
                stream_blocks(sample,m,raw,stage,f)
                f.flush()
                os.fsync(f.fileno())
            sample["validate"](m)
            sample["write_report"](dest/"manifest.json",m)
            item = {"layer":i,"linear":i in LINEAR,"bytes":m["payload_bytes"],
                    "source_checks":proof["source_checks"],"manifest_sha256":canonical(m),
                    "proof_seconds":proof_s,"capture_seconds":time.perf_counter()-t}
            index["layers"].append(item)
            del raw,m
            print("KILOVOLT_WIDE_CAPTURE",json.dumps(item),flush=True)
    digest = validate_index(index)
    sample["write_report"](partial/"index.json",index)
    os.rename(partial,out/"wide-image")
    torch.cuda.synchronize()
    require(torch.cuda.memory_allocated()==before, "capture changed live CUDA allocation")
    return {"status":"captured","index":index,"index_sha256":digest,
            "payload_bytes":TOTAL_BYTES,"source_checks":SOURCE_KEYS,
            "capture_seconds":time.perf_counter()-started,
            "cuda_allocated_before":before,"cuda_allocated_after":torch.cuda.memory_allocated(),
            "scope":"40 MoE / 30 GDN layers only; no PLE or draft payload"}


def load_index():
    index = json.loads((IMAGE/"index.json").read_text())
    require(validate_index(index)==os.environ["KILOVOLT_WIDE_INDEX_SHA256"],"wide image index mismatch")
    return index


def manifest_for(index,i,sample):
    directory = IMAGE/f"layer-{i:02d}"
    m = json.loads((directory/"manifest.json").read_text())
    require(canonical(m)==index["layers"][i]["manifest_sha256"],"layer manifest mismatch")
    require(sample["validate"](m)==layer_bytes(i),"layer payload extent")
    require({v["path"] for v in m["views"]}==expected_names(i),"layer view coverage")
    require(all(b["device"]=="cuda:0" and b["region"]=="full" and not b["pinned"] for b in m["blocks"]),"layer device/region")
    return directory,m


def bind_layer(layer,i,views):
    import torch
    p = prefix(i)
    def bind(module,name,path):
        current,replacement=module._parameters[name],views[path]
        require(isinstance(current,torch.nn.Parameter) and isinstance(replacement,torch.nn.Parameter),"nonparameter bind")
        require((current.shape,current.dtype,current.device,current.requires_grad)==
                (replacement.shape,replacement.dtype,replacement.device,replacement.requires_grad),"native descriptor mismatch: "+path)
        current.data=replacement.detach()
        require(module._parameters[name] is current and
                current.untyped_storage()._cdata==replacement.untyped_storage()._cdata,"native storage bind failed: "+path)
    with torch.no_grad():
        if i in LINEAR:
            lin=layer.linear_attn
            lp=p+"linear_attn."
            require(lin._fused_in_proj_weight is None and lin._fused_in_proj_scale is None and
                    lin._fused_in_proj_sources is None and lin._fused_in_proj_qkvz_width==0,"unexpected pre-load fusion state")
            require(lin.attn.A_log is lin.A_log and lin.attn.dt_bias is lin.dt_bias,"native object aliases")
            bind(lin.in_proj_qkvz,"weight",lp+"in_proj_qkvz.weight")
            bind(lin.in_proj_ba,"weight",lp+"in_proj_ba.weight")
            bind(lin.conv1d,"weight",lp+"conv1d.weight")
            bind(lin,"A_log",lp+"A_log")
            bind(lin,"dt_bias",lp+"dt_bias")
            lin._fused_in_proj_weight=views[lp+"_fused_in_proj_weight"]
            lin._fused_in_proj_qkvz_width=lin.in_proj_qkvz.weight.shape[0]
            lin.attn.refresh_conv_weights(lin.conv1d.weight)
            require(lin.attn.conv_weights.untyped_storage()._cdata==lin.conv1d.weight.untyped_storage()._cdata,"conv view bind")
        for n in EXPERT_PARAMS:
            bind(layer.mlp.experts,n,p+"mlp.experts."+n)


def prepare_target(model,weights):
    import torch
    sample=sample_module()
    pilot=pilot_module()
    layers=validate_model(model)
    index=load_index()
    before=torch.cuda.memory_allocated()
    started=time.perf_counter()
    results=[]
    # Each call allocates at most one layer of restored storage. Native
    # parameters keep their original objects/attributes and release old data.
    for i,layer in enumerate(layers):
        directory,m=manifest_for(index,i,sample)
        t=time.perf_counter()
        restore,views=sample["restore"](str(directory),return_views=True)
        require(restore["verified_bytes"]==layer_bytes(i),"incomplete layer restore")
        bind_layer(layer,i,views)
        del views
        torch.cuda.synchronize()
        item={"layer":i,"restore":restore,"restore_bind_seconds":time.perf_counter()-t,
              "cuda_allocated":torch.cuda.memory_allocated()}
        results.append(item)
        print("KILOVOLT_WIDE_BIND",json.dumps(item),flush=True)
    # Old data should have been released; bounded allocator rounding accepted
    # but a large retained duplicate is a hard failure before native loading.
    after=torch.cuda.memory_allocated()
    require(after <= before + 128*1024**2,"unexpected retained CUDA allocation after rebinding")
    torch.cuda.empty_cache()
    binding={"status":"bound","index_sha256":canonical(index),"gpu_bytes_bound":TOTAL_BYTES,
             "restore_bind_seconds":time.perf_counter()-started,"layers":results,
             "cuda_allocated_before":before,"cuda_allocated_after":after}
    sample["write_report"](REPORT/"binding.json",binding)
    expected=set().union(*(source_names(i) for i in range(LAYERS)))
    def finished(result):
        sample["write_report"](REPORT/"omission.json",result)
        print("KILOVOLT_WIDE_OMISSION",json.dumps(result),flush=True)
    return pilot["filtered_weights"](weights,expected=expected,expected_bytes=SOURCE_BYTES,finished=finished)


def verify_live(model,out):
    import torch
    sample=sample_module()
    index=load_index()
    layers=validate_model(model)
    binding=json.loads((out/"binding.json").read_text())
    omission=json.loads((out/"omission.json").read_text())
    require(binding["status"]=="bound" and binding["index_sha256"]==canonical(index),"incomplete binding")
    require(omission=={"omitted_keys":SOURCE_KEYS,"omitted_checkpoint_bytes":SOURCE_BYTES},"incomplete omission")
    stage=torch.empty(sample["CHUNK"],dtype=torch.uint8,device="cpu",pin_memory=True)
    seen=set()
    started=time.perf_counter()
    results=[]
    with checkpoint_reader() as get:
        for i,layer in enumerate(layers):
            _,expected=manifest_for(index,i,sample)
            t=time.perf_counter()
            proof=prove(sample,layer,i,get)
            require(proof==expected["source_proof"],"source proof changed")
            actual,raw=describe(sample,layer,i,seen)
            actual["source_proof"]=proof
            stream_blocks(sample,actual,raw,stage)
            require(actual==expected,"live model storage bytes/metadata mismatch: layer "+str(i))
            results.append({"layer":i,"verified_bytes":actual["payload_bytes"],"seconds":time.perf_counter()-t})
            del raw,actual
            print("KILOVOLT_WIDE_VERIFIED",json.dumps(results[-1]),flush=True)
    return {"status":"verified","verified_sample_bytes":TOTAL_BYTES,"gpu_bytes_bound":TOTAL_BYTES,
            "source_checks":SOURCE_KEYS,"verified_layers":LAYERS,"linear_layers":len(LINEAR),
            "index_sha256":canonical(index),"binding":binding,"omission":omission,
            "verification_seconds":time.perf_counter()-started,"layers":results,
            "scope":"native postprocess followed by exact per-layer proof and block SHA256"}


def capture(runner,role,output_dir):
    import torch
    sample=sample_module()
    out=Path(output_dir)
    mode=os.environ["KILOVOLT_WIDE_MODE"]
    require(mode in ("capture","rebind"),"unexpected mode")
    torch.cuda.synchronize()
    try:
        if role=="draft":
            result={"status":"native_draft_load"}
        elif mode=="capture":
            result=capture_image(runner.model,out)
        else:
            result=verify_live(runner.model,out)
        sample["write_report"](out/(role+".json"),{"schema":SCHEMA,"role":role,"summary":result})
    except Exception as exc:
        sample["write_report"](out/"wide-error.json",{"role":role,"mode":mode,"type":type(exc).__name__,"error":str(exc)})
        raise
