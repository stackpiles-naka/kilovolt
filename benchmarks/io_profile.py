"""006h: bounded, checksummed real-image I/O profile on Linux.

Run CPU-only inside the same pinned SGLang image with read-only mounts.
Measure actual wide and PLE extents, not synthetic zero-filled files.
No cache eviction, file modifications, CUDA allocations, or serving claims.
O_DIRECT is an experimental storage path, not GPUDirect Storage.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import errno
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import stat
import sys
import time
from dataclasses import dataclass

INDEX_SHA = "581b2f89c4b1d9150e3331db0814257242c8b98817facd8c7f6ef9e7df64344d"
PLE_SHA = "24d43b82619d46600965182276a7cdefb5fa96bb2dffe9761035a85a7a681cf3"
CHECKPOINT_SHA = "25117ac77b3a0acb253d52b23a7c394b9f6af6571580ac41048d8dc3c7c6282c"
WIDE_BYTES = 33739904640
PLE_BYTES = 20480458752
CHUNK = 16 * 1024**2
DIRECT_ERRNOS = {errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS}
MODES = (("direct",1),("direct",4),("buffered",1),("buffered",4))


class DirectUnavailable(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=True).encode()).hexdigest()


def hexdigest(value):
    return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value) is not None


def signature(s):
    require(stat.S_ISREG(s.st_mode),"not a regular file")
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def file_signature(path):
    return signature(path.lstat())


@dataclass(frozen=True)
class Extent:
    offset: int
    size: int
    sha256: str


def validate_extents(extents, file_size):
    end=0
    for e in extents:
        require(type(e.offset) is int and type(e.size) is int and
                0<=end<=e.offset and e.size>0 and e.offset+e.size<=file_size
                and hexdigest(e.sha256),"invalid/overlapping extent")
        end=e.offset+e.size


def load_plan(wide,weights,certificate):
    wrapper=json.loads(certificate.read_text())
    record=wrapper["record"]
    require(wrapper["sha256"]==canonical(record) and
            record["schema"]=="kilovolt-local-source-certificate-2",
            "invalid local certificate")
    require(record["fingerprint"]["checkpoint_sha256"]==CHECKPOINT_SHA and
            record["audit"]["index_sha256"]==INDEX_SHA and
            record["audit"]["ple_certification"]["sha256"]==PLE_SHA,
            "unexpected certified source")
    ple=record["ple"]
    require(canonical(ple)==PLE_SHA,"PLE certificate mismatch")
    index_path=wide/"index.json"
    index=json.loads(index_path.read_text())
    require(canonical(index)==INDEX_SHA and len(index["layers"])==40,
            "unexpected wide index")
    metadata=[certificate,index_path]
    wide_plan={}
    for i,row in enumerate(index["layers"]):
        require(row["layer"]==i,"wide layer order")
        directory=wide/f"layer-{i:02d}"
        path=directory/"manifest.json"
        metadata.append(path)
        m=json.loads(path.read_text())
        require(canonical(m)==row["manifest_sha256"],"wide manifest mismatch")
        payload=directory/"payload.bin"
        extents=tuple(Extent(b["offset"],b["nbytes"],b["sha256"]) for b in m["blocks"])
        validate_extents(extents,payload.stat().st_size)
        require(sum(e.size for e in extents)==row["bytes"]==m["payload_bytes"]==
                payload.stat().st_size,"wide layer byte coverage")
        wide_plan[payload]=extents
    require(sum(e.size for es in wide_plan.values() for e in es)==WIDE_BYTES and
            sum(len(es) for es in wide_plan.values())==280,"wide payload coverage")
    ple_plan={}
    entries=ple["entries"]
    require(len(entries)==128,"PLE entry count")
    for i,e in enumerate(entries):
        require(e["index"]==i and e["dtype"]=="F8_E4M3" and
                e["rows"]*128==e["nbytes"] and
                re.fullmatch(r"model-\d{5}-of-00033\.safetensors",e["file"]) is not None,
                "unexpected PLE source descriptor")
        path=weights/e["file"]
        ple_plan.setdefault(path,[]).append(Extent(e["file_offset"],e["nbytes"],e["sha256"]))
    ple_plan={p:tuple(sorted(es,key=lambda e:e.offset)) for p,es in sorted(ple_plan.items())}
    require(sum(e.size for es in ple_plan.values() for e in es)==PLE_BYTES,"PLE payload coverage")
    for path,es in ple_plan.items():
        validate_extents(es,path.stat().st_size)
    plans={"wide":wide_plan,"ple":ple_plan}
    files=set(metadata)|set(wide_plan)|set(ple_plan)
    identities={p:file_signature(p) for p in files}
    return plans,identities


def chunks(extent,chunk,alignment,direct):
    """Exact partition: unaligned edges buffered; aligned interiors direct."""
    require(chunk>=alignment>0 and chunk%alignment==0,"invalid chunk alignment")
    pos=extent.offset
    end=pos+extent.size
    while pos<end:
        if direct and pos%alignment:
            n=min(end-pos,alignment-pos%alignment)
            use_direct=False
        elif direct and end-pos>=alignment:
            n=min(chunk,(end-pos)//alignment*alignment)
            use_direct=True
        else:
            n=min(chunk,end-pos)
            use_direct=False
        yield pos,n,use_direct
        pos+=n


def read_exact(fd,dest,offset,direct):
    total=0
    while total<len(dest):
        try:
            n=os.preadv(fd,[dest[total:]],offset+total)
        except OSError as exc:
            if direct and exc.errno in DIRECT_ERRNOS:
                raise DirectUnavailable(f"aligned O_DIRECT read rejected: {exc}") from exc
            raise
        require(n>0,"short payload read")
        total+=n
        if direct and total!=len(dest):
            # Exact aligned interior requests never cross EOF. Do not retry
            # a short direct read using a potentially misaligned buffer.
            raise IOError("short aligned O_DIRECT read")


def scan_file(path,extents,expected,mode,chunk=CHUNK):
    alignment=max(4096,os.sysconf("SC_PAGE_SIZE"))
    require(chunk%alignment==0,"staging chunk not page aligned")
    started=time.perf_counter()
    counters={"bytes":0,"direct_bytes":0,"buffered_bytes":0,
              "file_read_s":0.0,"sha256_s":0.0,"checksums":0}
    fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    direct_fd=None
    try:
        require(signature(os.fstat(fd))==expected,"input changed before read")
        if mode=="direct":
            if not hasattr(os,"O_DIRECT"):
                raise DirectUnavailable("O_DIRECT not exposed by this Python/OS")
            try:
                direct_fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_DIRECT)
            except OSError as exc:
                if exc.errno in DIRECT_ERRNOS:
                    raise DirectUnavailable(f"O_DIRECT open rejected: {exc}") from exc
                raise
            require(signature(os.fstat(direct_fd))==expected,"direct input identity mismatch")
        with mmap.mmap(-1,chunk) as buf, memoryview(buf) as mv:
            for extent in extents:
                h=hashlib.sha256()
                for offset,n,use_direct in chunks(extent,chunk,alignment,mode=="direct"):
                    with mv[:n] as part:
                        t=time.perf_counter()
                        read_exact(direct_fd if use_direct else fd,part,offset,use_direct)
                        counters["file_read_s"]+=time.perf_counter()-t
                        t=time.perf_counter()
                        h.update(part)
                        counters["sha256_s"]+=time.perf_counter()-t
                    counters["bytes"]+=n
                    counters["direct_bytes" if use_direct else "buffered_bytes"]+=n
                require(h.hexdigest()==extent.sha256,"payload SHA256 mismatch: "+path.name)
                counters["checksums"]+=1
        require(signature(os.fstat(fd))==expected,"input changed during read")
        if direct_fd is not None:
            require(signature(os.fstat(direct_fd))==expected,"direct input changed")
    finally:
        if direct_fd is not None:
            os.close(direct_fd)
        os.close(fd)
    return {**counters,"file":path.name,"seconds":time.perf_counter()-started}


def page_intervals(extents,page):
    merged=[]
    for e in extents:
        lo,hi=e.offset//page,(e.offset+e.size+page-1)//page
        if merged and lo<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:
            merged.append((lo,hi))
    return merged


def residency(plan,identities):
    """mincore reports residency at sampling time; never touch payload pages."""
    libc=ctypes.CDLL(None,use_errno=True)
    mincore=libc.mincore
    mincore.argtypes=(ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p)
    mincore.restype=ctypes.c_int
    page=os.sysconf("SC_PAGE_SIZE")
    present=total=0
    for path,es in plan.items():
        fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
        try:
            require(signature(os.fstat(fd))==identities[path],"input changed before mincore")
            size=os.fstat(fd).st_size
            with mmap.mmap(fd,size,access=mmap.ACCESS_COPY) as mm:
                vec=(ctypes.c_ubyte*((size+page-1)//page))()
                address=ctypes.addressof(ctypes.c_char.from_buffer(mm))
                if mincore(address,size,ctypes.byref(vec))!=0:
                    raise OSError(ctypes.get_errno(),"mincore failed")
                for lo,hi in page_intervals(es,page):
                    present+=sum(x&1 for x in vec[lo:hi])
                    total+=hi-lo
        finally:
            os.close(fd)
    return {"page_size":page,"selected_pages":total,"resident_pages":present,
            "resident_fraction":present/total}


def sample_residency(plan,identities):
    try:
        return residency(plan,identities)
    except (OSError,AttributeError) as exc:
        return {"unavailable":str(exc)}


def fields(path,keys):
    values={}
    for line in Path(path).read_text().splitlines():
        key,_,rest=line.replace(":"," ",1).partition(" ")
        if key in keys:
            values[key]=int(rest.split()[0])
    return values


def snapshot():
    return {"io":fields("/proc/self/io",{"read_bytes","rchar","syscr"}),
            "vmstat":fields("/proc/vmstat",{"pswpin","pswpout","pgmajfault"}),
            "meminfo_kib":fields("/proc/meminfo",{"MemAvailable","MemFree","Cached","SwapFree","Shmem"})}


def run_case(group,plan,identities,mode,workers):
    before_res=sample_residency(plan,identities)
    before=snapshot()
    t=time.perf_counter()
    rows=[]
    try:
        # At most workers independent files and workers*CHUNK anonymous
        # buffer bytes. Each extent's SHA256 remains sequential and exact.
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(scan_file,p,es,identities[p],mode) for p,es in plan.items()]
            for f in futures:
                rows.append(f.result())
    except DirectUnavailable as exc:
        return {"group":group,"mode":mode,"workers":workers,
                "status":"unsupported","error":str(exc),
                "elapsed_before_abort_seconds":time.perf_counter()-t,
                "residency_before":before_res}
    elapsed=time.perf_counter()-t
    after=snapshot()
    after_res=sample_residency(plan,identities)
    total={k:sum(r[k] for r in rows) for k in
           ("bytes","direct_bytes","buffered_bytes","file_read_s","sha256_s","checksums")}
    require(total["bytes"]==sum(e.size for es in plan.values() for e in es) and
            total["checksums"]==sum(len(es) for es in plan.values()) and
            total["bytes"]==total["direct_bytes"]+total["buffered_bytes"],
            "incomplete scan")
    if mode=="direct":
        require(total["direct_bytes"]>0,"direct case performed no direct reads")
    return {"group":group,"mode":mode,"workers":workers,"status":"verified",
            "elapsed_seconds":elapsed,**total,"effective_GBps":total["bytes"]/elapsed/1e9,
            "process_read_bytes_delta":after["io"]["read_bytes"]-before["io"]["read_bytes"],
            "process_io_before":before["io"],"process_io_after":after["io"],
            "host_vmstat_delta":{k:after["vmstat"][k]-v for k,v in before["vmstat"].items()},
            "memory_before_kib":before["meminfo_kib"],"memory_after_kib":after["meminfo_kib"],
            "residency_before":before_res,"residency_after":after_res,
            "file_count":len(rows),"files":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wide",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--certificate",type=Path,required=True)
    args=p.parse_args()
    report={"experiment":"006h-io-profile","status":"failed","cases":[],
            "chunk_bytes":CHUNK,"max_staging_bytes":4*CHUNK,
            "scope":"CPU-only full extent read+SHA256, no CUDA transfer or live model memory pressure"}
    t=time.perf_counter()
    try:
        require(sys.platform=="linux","Linux-only I/O profile")
        plans,identities=load_plan(args.wide,args.weights,args.certificate)
        report["wide_bytes"]=WIDE_BYTES
        report["ple_bytes"]=PLE_BYTES
        for group,plan in plans.items():
            for mode,workers in MODES:
                print("006h",group,mode,workers,"begin",file=sys.stderr,flush=True)
                result=run_case(group,plan,identities,mode,workers)
                report["cases"].append(result)
                print("006h",group,mode,workers,result["status"],
                      result.get("effective_GBps"),file=sys.stderr,flush=True)
        require(all(file_signature(p)==s for p,s in identities.items()),"source changed during profile")
        require(all(sum(r["status"]=="verified" and r["group"]==group and r["mode"]=="buffered"
                        for r in report["cases"])==2 for group in plans),"buffered coverage incomplete")
        report["input_stat_guard_passed"]=True
        report["status"]="completed"
    except Exception as exc:
        report["error"]=type(exc).__name__+": "+str(exc)
        print(report["error"],file=sys.stderr,flush=True)
    finally:
        report["wall_seconds"]=time.perf_counter()-t
        print(json.dumps(report,indent=2,ensure_ascii=True),flush=True)
    return 0 if report["status"]=="completed" else 2


if __name__=="__main__":
    raise SystemExit(main())
