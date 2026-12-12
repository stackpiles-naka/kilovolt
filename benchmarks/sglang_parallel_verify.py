"""006j: four-worker live verification of the exact existing restored bytes.

Hash the same native storage blocks / logical PLE rows as the serial verifier.
One bounded staging buffer and one stream per active GPU worker. No mutation
of model data, digest change, sampling, or weakening of any prior gate.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import time

WORKERS=4


def require(ok,message):
    if not ok:
        raise ValueError(message)


def verify_region(data,expected):
    """Hash the actual bytes, not the source file or a restore-time digest."""
    started=time.perf_counter()
    with memoryview(data) as mv:
        require(mv.c_contiguous,"noncontiguous verification region")
        n=mv.nbytes
        actual=hashlib.sha256(mv).hexdigest()
    require(actual==expected,"live logical bytes differ")
    return {"verified_bytes":n,"sha256":actual,"seconds":time.perf_counter()-started}


def verify_regions(jobs):
    """Independent read-only region jobs, returned in canonical input order."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures=[pool.submit(verify_region,data,expected) for data,expected in jobs]
        return [f.result() for f in futures]


def gpu_layer(job,stage,stream,wide,sample):
    import torch
    i,actual,raw,expected=job
    t=time.perf_counter()
    # The scheduler thread synchronized all outstanding model work. Each
    # worker owns its stage and stream, with no aliasing between stages.
    # cpu_chunk performs a blocking device-to-host copy before CPU hashing.
    with torch.cuda.device(0),torch.no_grad(),torch.cuda.stream(stream):
        try:
            wide["stream_blocks"](sample,actual,raw,stage)
        finally:
            stream.synchronize()
    require(actual==expected,"live model storage bytes/metadata mismatch: layer "+str(i))
    return {"layer":i,"verified_bytes":actual["payload_bytes"],
            "verified_blocks":len(actual["blocks"]),"seconds":time.perf_counter()-t}


def verify_wide(layers,index,wide,sample):
    import torch
    started=time.perf_counter()
    seen=set()
    jobs=[]
    # All native descriptor extraction, alias tracking and manifest validation
    # run on the scheduler thread. The workers only read storage bytes.
    for i,layer in enumerate(layers):
        _,expected=wide["manifest_for"](index,i,sample)
        actual,raw=wide["describe"](sample,layer,i,seen)
        actual["source_proof"]=expected["source_proof"]
        require(len(raw)==len(actual["blocks"]) and
                all(str(x.device)=="cuda:0" for x in raw),"unexpected live device")
        jobs.append((i,actual,raw,expected))
    require(len(jobs)==40,"incomplete live layer plan")
    stages=[torch.empty(sample["CHUNK"],dtype=torch.uint8,device="cpu",pin_memory=True)
            for _ in range(WORKERS)]
    require(all(s.is_pinned() for s in stages) and
            len({s.untyped_storage()._cdata for s in stages})==WORKERS,
            "verification staging identity")
    streams=[torch.cuda.Stream(device=0) for _ in range(WORKERS)]
    torch.cuda.synchronize()
    results=[]
    # Reuse fixed stages across ten groups; wait for every group before
    # assigning any stage/stream to another worker. On error executor joins.
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for first in range(0,len(jobs),WORKERS):
            fs=[pool.submit(gpu_layer,job,stages[j],streams[j],wide,sample)
                for j,job in enumerate(jobs[first:first+WORKERS])]
            results.extend(f.result() for f in fs)
    torch.cuda.synchronize()
    del jobs,stages,streams
    n=sum(r["verified_bytes"] for r in results)
    blocks=sum(r["verified_blocks"] for r in results)
    require([r["layer"] for r in results]==list(range(40)) and
            n==33739904640 and blocks==280,"incomplete wide live byte verification")
    metrics={"strategy":"parallel4","workers":WORKERS,"verified_bytes":n,
             "checksums":blocks,"staging_limit_bytes":WORKERS*sample["CHUNK"],
             "worker_seconds_sum":sum(r["seconds"] for r in results),
             "elapsed_seconds":time.perf_counter()-started}
    print("KILOVOLT_VERIFY_WIDE",metrics,flush=True)
    return results,metrics
