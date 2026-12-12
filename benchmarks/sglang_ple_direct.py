"""006d-ple: checkpoint-backed logical PLE image restored in native pinned memory.

The native source bytes already have the required FP8 row layout. Do not
create another 20 GB disk image, rebind pointers, or serialize native padding.
Certify every source shard using the independent safetensors reader before
startup. Restore only the logical row intersection and verify actual live
bytes after native loading. This is a hybrid virtual image, not a full snapshot.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import time

SCHEMA = "kilovolt-ple-logical-source-1"
PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding"
KEY = re.compile(re.escape(PREFIX) + r"\.shard_(\d+)\.weight\Z")
FILE = re.compile(r"model-\d{5}-of-00033\.safetensors\Z")
WIDTH = 128
TABLE_ROWS = 160003584
TABLE_BYTES = TABLE_ROWS * WIDTH
WEIGHTS = Path("/weights")
REPORT = Path("/kilovolt-report")
MODEL_SOURCE = Path("/sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py")
MODEL_SHA = "0095eb95813ec9070b7a8a5e81c535f73b4e5f2065c95b5f226e32cfaf01d259"
CHUNK = 16 * 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normalize(name):
    return name.replace("model.language_model.", "model.")


def check_engine():
    require(hashlib.sha256(MODEL_SOURCE.read_bytes()).hexdigest()==MODEL_SHA,
            "PLE model source hash mismatch")


def validate_certificate(cert, fast):
    require(cert.get("schema")==SCHEMA and
            cert.get("checkpoint_sha256")==fast["CHECKPOINT_SHA256"] and
            cert.get("index_sha256")==fast["INDEX_SHA256"] and
            cert.get("model_sha256")==MODEL_SHA,"PLE source certificate identity")
    entries=cert["entries"]
    require(isinstance(entries,list) and 1<=len(entries)<=4096,"PLE source shard count")
    source_bytes=0
    names=set()
    for i,e in enumerate(entries):
        require(e["index"]==i and isinstance(e["name"],str) and
                KEY.fullmatch(normalize(e["name"])) is not None and
                int(KEY.fullmatch(normalize(e["name"])).group(1))==i and
                normalize(e["name"]) not in names,"PLE source shard identity")
        names.add(normalize(e["name"]))
        require(isinstance(e["file"],str) and FILE.fullmatch(e["file"]) is not None,
                "PLE source filename")
        require(type(e["rows"]) is int and 0<e["rows"]<=TABLE_ROWS and
                e["dtype"]=="F8_E4M3" and e["nbytes"]==e["rows"]*WIDTH and
                type(e["file_offset"]) is int and e["file_offset"]>=8,
                "PLE source descriptor")
        require(isinstance(e["sha256"],str) and re.fullmatch(r"[0-9a-f]{64}",e["sha256"]),
                "PLE source hash")
        source_bytes+=e["nbytes"]
    require(source_bytes==cert["source_bytes"] and
            0<source_bytes<=2*TABLE_BYTES,"PLE source byte count")
    return names,source_bytes


def certify(fast):
    """CPU-only, independent native safetensors reader."""
    import torch
    from safetensors import safe_open
    check_engine()
    started=time.perf_counter()
    entries={}
    for path in sorted(WEIGHTS.glob("*.safetensors")):
        base, rows=fast["read_header"](path)
        names=[]
        for name in rows:
            normalized=normalize(name)
            if ".ngram_embedding.shard_" not in normalized or not normalized.endswith(".weight"):
                continue
            match=KEY.fullmatch(normalized)
            require(match is not None,"unexpected second PLE source table: "+normalized)
            names.append((int(match.group(1)),name))
        if not names:
            continue
        with safe_open(str(path),framework="pt",device="cpu") as f:
            require(set(f.keys())==set(rows),"native PLE source header changed")
            for i,name in names:
                require(i not in entries,"duplicate PLE source row shard")
                row=rows[name]
                dtype,shape,nbytes=fast["descriptor"](row)
                require(dtype==torch.float8_e4m3fn and len(shape)==2 and
                        shape[1]==WIDTH and shape[0]>0,"unexpected PLE source tensor")
                tensor=f.get_tensor(name)
                require(tensor.dtype==dtype and list(tensor.shape)==shape,
                        "native PLE source descriptor mismatch")
                entries[i]={"index":i,"name":name,"file":path.name,"rows":shape[0],
                            "dtype":row["dtype"],"nbytes":nbytes,
                            "file_offset":base+row["data_offsets"][0],
                            "sha256":fast["tensor_digest"](tensor)}
                del tensor
    cert={"schema":SCHEMA,"checkpoint_sha256":fast["CHECKPOINT_SHA256"],
          "index_sha256":fast["INDEX_SHA256"],"model_sha256":MODEL_SHA,
          "entries":[entries[i] for i in sorted(entries)],
          "source_bytes":sum(e["nbytes"] for e in entries.values())}
    names,size=validate_certificate(cert,fast)
    fast["sample_module"]()["write_report"](REPORT/"ple-certification.json",cert)
    return {"status":"certified","sha256":fast["canonical_digest"](cert),
            "source_keys":len(names),"source_bytes":size,
            "seconds":time.perf_counter()-started}


def load_certificate(fast):
    cert=json.loads((REPORT/"ple-certification.json").read_text())
    require(fast["canonical_digest"](cert)==os.environ["KILOVOLT_PLE_CERT_SHA256"],
            "PLE certificate hash mismatch")
    validate_certificate(cert,fast)
    return cert


def omission_spec(fast):
    return validate_certificate(load_certificate(fast),fast)


def row_plan(entries, logical_rows, split):
    """Reproduce the audited TP=1 native row intersections, fail on gaps/overlap."""
    require(type(logical_rows) is int and 0<logical_rows<=TABLE_ROWS and
            type(split) is int and 1<=split<=4096 and len(entries)==split,
            "PLE logical vocabulary or split count mismatch")
    stride=(logical_rows+split-1)//split
    result=[]
    end=0
    for i,e in enumerate(entries):
        require(e["index"]==i,"noncanonical PLE row order")
        start=i*stride
        require(start==end and start<logical_rows,"PLE row gap or excess shard")
        actual=e["rows"]
        count=min(actual,logical_rows-start)
        require(count==min(stride,logical_rows-start) and actual<=stride,
                "PLE source row coverage differs from native layout")
        # Source tail may exist only in the final shard, beyond logical vocab.
        require(actual==count or i==split-1,"nonfinal PLE source padding")
        result.append((start,count))
        end=start+count
    require(end==logical_rows,"incomplete PLE logical vocabulary coverage")
    return result


def native_table(model):
    import torch
    check_engine()
    require(type(model).__name__=="Qwen4ExpForConditionalGeneration",
            "unsupported PLE model")
    emb=model.model.layers[1].ple.ple_embedding.ngram_embedding
    pinned=[m for m in model.modules() if type(m).__name__=="Qwen4ExpPinnedHostEmbedding"]
    require(len(pinned)==1 and pinned[0] is emb,"unexpected native PLE topology")
    weight=emb.weight
    require(isinstance(weight,torch.nn.Parameter) and
            weight.device.type=="cpu" and weight.is_pinned() and
            weight.dtype==torch.float8_e4m3fn and tuple(weight.shape)==(TABLE_ROWS,WIDTH) and
            weight.is_contiguous() and weight.storage_offset()==0 and
            weight.untyped_storage().nbytes()==TABLE_BYTES and not weight.requires_grad,
            "unexpected native PLE pinned allocation")
    require(emb.tp_size==1 and emb.num_added_embeddings==0 and
            emb.shard_indices.org_vocab_start_index==0 and
            emb.shard_indices.org_vocab_end_index==emb.org_vocab_size and
            emb._file_prefetcher is None and not emb._stages_on_host,
            "unsupported PLE offload/TP contract")
    cfg=getattr(model.config,"text_config",model.config)
    split=int(getattr(cfg,"split_ngram_parts",getattr(model.config,"split_ngram_parts",512)))
    return emb,weight,int(emb.org_vocab_size),split


def byte_memory(weight,start,count):
    import torch
    return memoryview(weight.detach()[start:start+count].reshape(-1).view(torch.uint8).numpy())


def restore(model,weights,fast):
    """Fill the native allocation; replay zero-copy aliases for loaded markers.

    Native load_weights still receives the original PLE key names and the
    corresponding destination row views. Its copy_ of an exactly identical
    source/destination is a no-op; native loaded_shard_params tracking is kept.
    Native scale/buffer and other checkpoint loading remain unchanged.
    """
    import torch
    cert=load_certificate(fast)
    emb,weight,logical,split=native_table(model)
    plan=row_plan(cert["entries"],logical,split)
    started=time.perf_counter()
    headers={}
    rows=[]
    total_read=0
    io_stats=None
    if os.environ.get("KILOVOLT_RESTORE_IO","legacy")=="direct4":
        parallel=runpy.run_path("/kilovolt-probe/parallel_restore.py")
        rows,io_stats=parallel["restore_ple"](cert["entries"],plan,weight,WEIGHTS,
                                             byte_memory,fast["read_header"])
        total_read=io_stats["bytes"]
    else:
        for e,(start,count) in zip(cert["entries"],plan,strict=True):
            path=WEIGHTS/e["file"]
            if path not in headers:
                headers[path]=fast["read_header"](path)
            base, header=headers[path]
            item=header[e["name"]]
            require(item["dtype"]==e["dtype"] and item["shape"]==[e["rows"],WIDTH] and
                    base+item["data_offsets"][0]==e["file_offset"] and
                    item["data_offsets"][1]-item["data_offsets"][0]==e["nbytes"],
                    "PLE certified source extent changed")
            t=time.perf_counter()
            data=byte_memory(weight,start,count)
            logical_digest=hashlib.sha256()
            full_digest=hashlib.sha256()
            read_s=hash_s=0.0
            with path.open("rb",buffering=0) as f:
                f.seek(e["file_offset"])
                for pos in range(0,len(data),CHUNK):
                    part=data[pos:pos+CHUNK]
                    now=time.perf_counter()
                    fast["readinto_exact"](f,part)
                    read_s+=time.perf_counter()-now
                    now=time.perf_counter()
                    logical_digest.update(part)
                    # With no source padding, avoid hashing every byte twice.
                    if e["nbytes"]!=len(data):
                        full_digest.update(part)
                    hash_s+=time.perf_counter()-now
                    del part
                tail=e["nbytes"]-len(data)
                if tail:
                    stage=bytearray(min(CHUNK,tail))
                    while tail:
                        part=memoryview(stage)[:min(len(stage),tail)]
                        now=time.perf_counter()
                        fast["readinto_exact"](f,part)
                        read_s+=time.perf_counter()-now
                        now=time.perf_counter()
                        full_digest.update(part)
                        hash_s+=time.perf_counter()-now
                        tail-=len(part)
                        del part
            sha=logical_digest.hexdigest()
            source_sha=full_digest.hexdigest() if e["nbytes"]!=len(data) else sha
            require(source_sha==e["sha256"],"PLE source checksum mismatch: "+e["name"])
            rows.append({"index":e["index"],"row_start":start,"rows":count,
                         "logical_bytes":len(data),"sha256":sha,"source_sha256":source_sha,
                         "file_read_s":read_s,"sha256_s":hash_s,
                         "seconds":time.perf_counter()-t})
            total_read+=e["nbytes"]
            del data
            if (e["index"]+1)%32==0 or e["index"]+1==split:
                print("KILOVOLT_PLE_RESTORE",e["index"]+1,split,total_read,flush=True)
    require(total_read==cert["source_bytes"],"incomplete PLE source read")
    # In-process identity only: never persist virtual addresses.
    emb._kilovolt_ple_identity=(id(weight),weight.data_ptr(),weight.untyped_storage()._cdata)
    result={"status":"bound","certificate_sha256":fast["canonical_digest"](cert),
            "logical_rows":logical,"logical_bytes":logical*WIDTH,
            "native_storage_bytes":TABLE_BYTES,"excluded_native_padding_bytes":(TABLE_ROWS-logical)*WIDTH,
            "source_bytes_read":total_read,"source_keys":split,
            "restore_seconds":time.perf_counter()-started,"rows":rows,
            "scope":"direct native pinned allocation; logical source row extents, no second disk image"}
    if io_stats is not None:
        result["direct_io"]=io_stats
    fast["sample_module"]()["write_report"](REPORT/"ple-binding.json",result)

    def replay():
        for e,(start,count) in zip(cert["entries"],plan,strict=True):
            yield e["name"],weight.detach()[start:start+count]
        yield from weights
    return replay()


def verify(model,fast):
    cert=load_certificate(fast)
    emb,weight,logical,split=native_table(model)
    plan=row_plan(cert["entries"],logical,split)
    identity=(id(weight),weight.data_ptr(),weight.untyped_storage()._cdata)
    require(getattr(emb,"_kilovolt_ple_identity",None)==identity,
            "native PLE parameter or storage replaced")
    binding=json.loads((REPORT/"ple-binding.json").read_text())
    require(binding["status"]=="bound" and
            binding["certificate_sha256"]==fast["canonical_digest"](cert) and
            binding["logical_bytes"]==logical*WIDTH and
            binding["source_bytes_read"]==cert["source_bytes"] and
            binding["source_keys"]==split,"invalid PLE binding record")
    started=time.perf_counter()
    verified=0
    workers=int(os.environ.get("KILOVOLT_VERIFY_WORKERS","1"))
    require(workers in (1,4),"unsupported verification worker count")
    jobs=[]
    for e,(start,count),row in zip(cert["entries"],plan,binding["rows"],strict=True):
        require(row["index"]==e["index"] and row["row_start"]==start and
                row["rows"]==count and row["logical_bytes"]==count*WIDTH and
                row["source_sha256"]==e["sha256"],"PLE binding extent mismatch")
        if e["nbytes"]==count*WIDTH:
            require(row["sha256"]==e["sha256"],"PLE source/region digest mismatch")
        data=byte_memory(weight,start,count)
        if workers==4:
            jobs.append((data,row["sha256"]))
        else:
            require(hashlib.sha256(data).hexdigest()==row["sha256"],
                    "PLE live logical bytes differ: "+str(e["index"]))
            verified+=len(data)
        del data
    metrics=None
    if workers==4:
        parallel=runpy.run_path("/kilovolt-probe/parallel_verify.py")
        results=parallel["verify_regions"](jobs)
        verified=sum(r["verified_bytes"] for r in results)
        require(len(results)==split and
                all(r["sha256"]==row["sha256"] for r,row in zip(results,binding["rows"],strict=True)),
                "incomplete PLE live checksum results")
        metrics={"strategy":"parallel4","workers":workers,"verified_bytes":verified,
                 "checksums":len(results),"staging_limit_bytes":0,
                 "worker_seconds_sum":sum(r["seconds"] for r in results),
                 "elapsed_seconds":time.perf_counter()-started}
        print("KILOVOLT_VERIFY_PLE",metrics,flush=True)
        del jobs,results
    require(verified==logical*WIDTH,"incomplete PLE live verification")
    del emb._kilovolt_ple_identity
    return {"status":"verified","logical_bytes_verified":verified,
            "verification_seconds":time.perf_counter()-started,
            "verification_workers":workers,"parallel_verification":metrics,
            "pinned":True,"native_storage_identity_preserved":True,
            "binding":binding}
