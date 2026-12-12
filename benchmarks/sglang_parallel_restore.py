"""006i: bounded parallel exact-extent restoration into native destinations.

Four workers; one aligned 16 MiB staging buffer per worker. No new model
image, no arbitrary pointers, no global cache operation. Use O_DIRECT for
aligned interiors, buffered reads only for unaligned edges, and retain all
source and final device/live verification. On failure discard the container.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import mmap
import os
from pathlib import Path
import sys
import time

if __package__ == "benchmarks":
    from benchmarks import io_profile as io
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import io_profile as io

WORKERS=4
CHUNK=io.CHUNK
ALIGNMENT=max(4096,os.sysconf("SC_PAGE_SIZE")) if hasattr(os,"sysconf") else 4096


def require(ok,message):
    if not ok:
        raise ValueError(message)


def enabled():
    return os.environ.get("KILOVOLT_RESTORE_IO","legacy")=="direct4"


def transfer_file(path,extents,stage,consume,*,mode="direct"):
    """One independent file worker. Consume each exact chunk synchronously.

    The consumer MUST finish using stage before returning. The reader may
    fill an unready destination before its whole-extent digest is known;
    a failed digest aborts the model load, never returns a usable image.
    """
    require(mode in ("direct","buffered"),"unknown restore I/O mode")
    require(len(stage)==CHUNK and not stage.readonly and stage.c_contiguous,
            "unexpected staging buffer")
    require(CHUNK%ALIGNMENT==0 and
            ctypes.addressof(ctypes.c_char.from_buffer(stage))%ALIGNMENT==0,
            "staging buffer is not direct-I/O aligned")
    expected=io.file_signature(path)
    io.validate_extents(extents,expected[2])
    fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    direct_fd=None
    rows=[]
    started=time.perf_counter()
    try:
        require(io.signature(os.fstat(fd))==expected,"source identity changed")
        if mode=="direct":
            require(hasattr(os,"O_DIRECT"),"O_DIRECT unavailable")
            # No fallback to buffered I/O for an unsupported aligned interior.
            direct_fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_DIRECT)
            require(io.signature(os.fstat(direct_fd))==expected,"direct source identity mismatch")
        for i,e in enumerate(extents):
            t=time.perf_counter()
            read_s=hash_s=copy_s=0.0
            direct_bytes=buffered_bytes=0
            h=hashlib.sha256()
            for offset,n,use_direct in io.chunks(e,CHUNK,ALIGNMENT,mode=="direct"):
                with stage[:n] as part:
                    now=time.perf_counter()
                    io.read_exact(direct_fd if use_direct else fd,part,offset,use_direct)
                    read_s+=time.perf_counter()-now
                    now=time.perf_counter()
                    h.update(part)
                    hash_s+=time.perf_counter()-now
                    now=time.perf_counter()
                    consume(i,offset-e.offset,part)
                    copy_s+=time.perf_counter()-now
                direct_bytes+=n if use_direct else 0
                buffered_bytes+=0 if use_direct else n
            require(h.hexdigest()==e.sha256,"restore payload SHA256 mismatch: "+path.name)
            require(direct_bytes+buffered_bytes==e.size,"incomplete extent")
            rows.append({"bytes":e.size,"sha256":e.sha256,
                         "direct_bytes":direct_bytes,"buffered_bytes":buffered_bytes,
                         "file_read_s":read_s,"sha256_s":hash_s,"copy_s":copy_s,
                         "seconds":time.perf_counter()-t})
        require(io.signature(os.fstat(fd))==expected and io.file_signature(path)==expected,
                "source changed during restore")
        if direct_fd is not None:
            require(io.signature(os.fstat(direct_fd))==expected,"direct source changed")
    finally:
        if direct_fd is not None:
            os.close(direct_fd)
        os.close(fd)
    return rows,time.perf_counter()-started


def totals(rows):
    keys=("bytes","direct_bytes","buffered_bytes","file_read_s","sha256_s","copy_s")
    out={k:sum(row[k] for row in rows) for k in keys}
    require(out["bytes"]==out["direct_bytes"]+out["buffered_bytes"],"I/O byte count")
    out["checksums"]=len(rows)
    return out


def allocate_gpu_stage():
    """The identical allocation request for restore and final readback.

    The sliced tensor owns a reference to its backing storage. Reusing the
    exact size class lets the PyTorch host allocator reuse its idle blocks;
    actual reuse is measured, not assumed.
    """
    import torch
    backing=torch.empty(CHUNK+ALIGNMENT-1,dtype=torch.uint8,device="cpu",pin_memory=True)
    start=(-backing.data_ptr())%ALIGNMENT
    stage=backing[start:start+CHUNK]
    require(stage.is_pinned() and stage.data_ptr()%ALIGNMENT==0 and
            stage.numel()==CHUNK,"unaligned pinned staging")
    return stage


def gpu_file(path,manifest,destinations):
    import torch
    # Own one private pinned staging allocation and one CUDA stream. All
    # destinations were validated and allocated on the scheduler thread.
    with torch.cuda.device(0),torch.no_grad():
        stage=allocate_gpu_stage()
        stream=torch.cuda.Stream(device=0)
        extents=[io.Extent(b["offset"],b["nbytes"],b["sha256"]) for b in manifest["blocks"]]
        require(len(destinations)==len(extents),"destination extent count")
        def consume(i,offset,part):
            n=len(part)
            with torch.cuda.stream(stream):
                destinations[i][offset:offset+n].copy_(stage[:n],non_blocking=True)
            # Protect this worker's buffer from reuse until DMA completes.
            stream.synchronize()
        with memoryview(stage.numpy()) as mv:
            try:
                rows,elapsed=transfer_file(path,extents,mv,consume)
            finally:
                stream.synchronize()
        return {"seconds":elapsed,**totals(rows),"blocks":rows}


def restore_wide(layers,index,wide,sample,fast):
    import torch
    started=time.perf_counter()
    results=[]
    reused_total=0
    seen=set()
    # Allocate at most four new fused blocks at once. All other storage
    # already exists in the model. Never allocate a duplicate full layer.
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for first in range(0,len(layers),WORKERS):
            group=[]
            t=time.perf_counter()
            for i in range(first,min(first+WORKERS,len(layers))):
                directory,m=wide["manifest_for"](index,i,sample)
                require(sample["validate"](m)==m["payload_bytes"] and
                        (directory/"payload.bin").stat().st_size==m["payload_bytes"],
                        "wide payload length")
                require(m["torch_version"]==str(torch.__version__) and
                        m["cuda_version"]==torch.version.cuda and
                        m["device_capability"]==list(torch.cuda.get_device_capability(0)),
                        "incompatible restore runtime")
                dest,reused=fast["native_destinations"](sample,layers[i],i,m)
                ids={d.untyped_storage()._cdata for d in dest}
                require(len(ids)==len(dest) and not ids&seen,"overlapping native destinations")
                seen.update(ids)
                for d,b in zip(dest,m["blocks"],strict=True):
                    require(d.dtype==torch.uint8 and str(d.device)=="cuda:0" and
                            d.ndim==1 and d.is_contiguous() and d.storage_offset()==0 and
                            d.numel()==d.untyped_storage().nbytes()==b["nbytes"],
                            "invalid native destination")
                group.append((i,directory,m,dest,reused))
            torch.cuda.synchronize()
            futures=[pool.submit(gpu_file,directory/"payload.bin",m,dest)
                     for i,directory,m,dest,reused in group]
            # Drain the full group before any native binding. A worker
            # exception prevents publication and cleanup waits for workers.
            completed=[f.result() for f in futures]
            for (i,directory,m,dest,reused),metrics in zip(group,completed,strict=True):
                require(metrics["bytes"]==m["payload_bytes"] and
                        metrics["checksums"]==len(m["blocks"]),"incomplete GPU file")
                objects,views=sample["bind_views"](m,dest)
                wide["bind_layer"](layers[i],i,views)
                del objects,views
                reused_total+=reused
                results.append({"layer":i,"reused_bytes":reused,
                                "new_bytes":m["payload_bytes"]-reused,
                                "restore":metrics,"cuda_allocated":torch.cuda.memory_allocated()})
            # Drop all temporary Tensor references before next group.
            del group,futures,completed,dest
            torch.cuda.synchronize()
            print("KILOVOLT_DIRECT4_WIDE",first,len(results),
                  time.perf_counter()-t,flush=True)
    allrows=[row for item in results for row in item["restore"]["blocks"]]
    aggregate=totals(allrows)
    require(aggregate["bytes"]==fast["TOTAL_BYTES"] and aggregate["checksums"]==280 and
            len(results)==40,"incomplete wide direct restore")
    aggregate.update(strategy="direct4",workers=WORKERS,
                     staging_limit_bytes=WORKERS*(CHUNK+ALIGNMENT-1),
                     group_new_fused_limit_bytes=WORKERS*50593792,
                     elapsed_seconds=time.perf_counter()-started)
    return results,reused_total,aggregate


def ple_file(path,jobs):
    # Anonymous page-aligned staging avoids any assumption that a checkpoint
    # file offset and its native PLE destination have matching alignment.
    es=[item[0] for item in jobs]
    def consume(i,offset,part):
        data=jobs[i][3]
        data[offset:offset+len(part)]=part
    with mmap.mmap(-1,CHUNK) as mm,memoryview(mm) as mv:
        rows,_=transfer_file(path,es,mv,consume)
    output=[]
    for (_,entry,start,_),row in zip(jobs,rows,strict=True):
        output.append({"index":entry["index"],"row_start":start,
                       "rows":entry["rows"],"logical_bytes":entry["nbytes"],
                       "source_sha256":entry["sha256"],**row})
    return output


def restore_ple(entries,plan,weight,weights,byte_memory,read_header):
    started=time.perf_counter()
    jobs={}
    headers={}
    end=0
    # 006d established no padding for this exact checkpoint. Do not extend
    # the new optimized branch to unproved source/native padding.
    for e,(start,count) in zip(entries,plan,strict=True):
        require(start==end and count==e["rows"] and e["nbytes"]==count*128,
                "parallel PLE requires exact disjoint logical row coverage")
        end+=count
        path=weights/e["file"]
        if path not in headers:
            headers[path]=read_header(path)
        base,header=headers[path]
        item=header[e["name"]]
        require(item["dtype"]==e["dtype"] and item["shape"]==[count,128] and
                base+item["data_offsets"][0]==e["file_offset"] and
                item["data_offsets"][1]-item["data_offsets"][0]==e["nbytes"],
                "PLE source extent changed")
        data=byte_memory(weight,start,count)
        require(len(data)==e["nbytes"] and data.c_contiguous and not data.readonly,
                "unexpected native PLE row destination")
        jobs.setdefault(path,[]).append((io.Extent(e["file_offset"],e["nbytes"],e["sha256"]),e,start,data))
    require(end==160003584 and len(jobs)==11 and len(entries)==128,"unexpected PLE topology")
    for group in jobs.values():
        group.sort(key=lambda job:job[0].offset)
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures=[pool.submit(ple_file,path,group) for path,group in jobs.items()]
        for future in futures:
            rows.extend(future.result())
    rows.sort(key=lambda row:row["index"])
    require([r["index"] for r in rows]==list(range(128)),"incomplete PLE row results")
    aggregate=totals(rows)
    require(aggregate["bytes"]==20480458752 and aggregate["checksums"]==128,
            "incomplete PLE direct bytes")
    aggregate.update(strategy="direct4",workers=WORKERS,staging_limit_bytes=WORKERS*CHUNK,
                     elapsed_seconds=time.perf_counter()-started)
    print("KILOVOLT_DIRECT4_PLE",aggregate,flush=True)
    return rows,aggregate
