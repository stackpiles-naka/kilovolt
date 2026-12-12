"""006o: investigate the 006n arm-associated greedy divergence and throughput.

Both arms use the exact same engine settings and all-state diagnostic audit.
First reproduce the original fixed probes after smoke; then repeat two
affected prompts and a control with explicit idle prefix-cache flush and
immediate replay. Compare identical 11-way workloads and speculative metrics.
No deterministic-mode, graph, quantization, or production changes.
"""
from __future__ import annotations
import concurrent.futures
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

if __package__:
    from . import sglang_serving_compare as cmp
else:
    import serving_compare as cmp

PREFIX="KILOVOLT_QUALITY_DIAGNOSTICS "
FOCUS=(1,10,0)
REPEATS=6
BATCH_REPEATS=5
PHASES=("baseline","residual")
URL="http://127.0.0.1:18977"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest_ids(ids):
    require(isinstance(ids,list) and all(type(i) is int and i>=0 for i in ids),
            "invalid output token IDs")
    return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def numeric_metrics(meta):
    # Some builds expose speculative acceptance counters, others do not.
    # Missing fields are explicitly unknown, never treated as zero.
    return {k:v for k,v in meta.items()
            if isinstance(k,str) and (k=="cached_tokens" or k.startswith("spec_") or "accept" in k)
            and type(v) in (int,float) and math.isfinite(v)}


def flush():
    # This endpoint is invoked only in the isolated idle experiment server.
    # Older SGLang uses GET; newer builds may expose POST. Never accept
    # a 2xx response alone as evidence of successful cache clearing.
    for method in ("GET","POST"):
        try:
            req=urllib.request.Request(URL+"/flush_cache",method=method)
            with urllib.request.urlopen(req,timeout=60) as f:
                status=f.status
                body=f.read(16384).decode("utf-8","replace").strip()
        except urllib.error.HTTPError as e:
            if method=="GET" and e.code==405:
                continue
            raise
        require(200<=status<300,"cache flush HTTP failure")
        try:
            obj=json.loads(body)
        except ValueError:
            obj=None
        low=body.lower()
        explicit=(isinstance(obj,dict) and
                  (obj.get("success") is True or obj.get("status") in ("success","ok","completed")))
        text_ok=(("cache flushed" in low or "cache flush successfully" in low or
                  "successfully flushed" in low) and not any(s in low for s in ("failed","not flushed","unsuccessful")))
        require(explicit or text_ok,"cache flush success not confirmed: "+body[:240])
        return {"method":method,"status":status,"acknowledged":True}
    raise RuntimeError("no supported cache flush method")


def top_rows(meta,chosen):
    values=meta.get("output_top_logprobs")
    if not isinstance(values,list) or len(values)!=1 or not isinstance(values[0],list):
        return {"status":"unavailable","candidates":[],"margin":None,"chosen_rank":None}
    result=[]
    for x in values[0]:
        require(isinstance(x,(tuple,list)) and len(x)>=2 and type(x[1]) is int and
                type(x[0]) in (int,float) and math.isfinite(x[0]),"invalid output top logprob")
        result.append([x[1],x[0]])
    require(len(result)==len({x[0] for x in result}) and len(result)<=5,"invalid top candidates")
    result.sort(key=lambda x:(-x[1],x[0]))
    if len(result)<2:
        return {"status":"unavailable","candidates":result,"margin":None,"chosen_rank":None}
    rank=next((i+1 for i,x in enumerate(result) if x[0]==chosen),None)
    return {"status":"observed","candidates":result,"margin":result[0][1]-result[1][1],
            "chosen_rank":rank}


def focus_probe(index):
    prompt=cmp.PROMPTS[index]
    r=cmp.request("/generate",{"text":prompt,
        "sampling_params":{"temperature":0,"max_new_tokens":1,"ignore_eos":True},
        "return_logprob":True,"logprob_start_len":0,"top_logprobs_num":5})
    meta=r["meta_info"]
    ids=r["output_ids"]
    require(meta["completion_tokens"]==1 and len(ids)==1 and type(ids[0]) is int,
            "incomplete diagnostic probe")
    return {"index":index,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
            "input_tokens":cmp.score_rows(meta.get("input_token_logprobs"),meta["prompt_tokens"]),
            "greedy_next_token":ids[0],"output_top":top_rows(meta,ids[0]),
            "runtime_metrics":numeric_metrics(meta)}


def identical_batch():
    gate=threading.Barrier(cmp.SLOTS)
    def worker(i):
        # Same original benchmark prompt family and exact same request text
        # for each index on every repetition; cache flush precedes each batch.
        prompt=(f"Experiment 11-0-{i}. "+
                "Describe the principles of computer science. "*64+
                "Provide a detailed explanation:")
        gate.wait(timeout=60)
        t=time.perf_counter()
        r=cmp.request("/generate",{"text":prompt,"sampling_params":{
            "temperature":0,"max_new_tokens":256,"ignore_eos":True}})
        meta=r["meta_info"]
        ids=r["output_ids"]
        require(meta["completion_tokens"]==len(ids)==256 and
                type(meta["prompt_tokens"]) is int and meta["prompt_tokens"]>0,
                "incomplete diagnostic decode")
        return {"index":i,"prompt_tokens":meta["prompt_tokens"],
                "completion_tokens":256,"output_ids_sha256":digest_ids(ids),
                "seconds":time.perf_counter()-t,"runtime_metrics":numeric_metrics(meta)}
    started=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=cmp.SLOTS) as pool:
        requests=list(pool.map(worker,range(cmp.SLOTS)))
    elapsed=time.perf_counter()-started
    return {"requests":requests,"wall_seconds":elapsed,
            "output_tokens_per_second":cmp.SLOTS*256/elapsed}


def run_client():
    report={"status":"incomplete","scope":"diagnostic audited starts, not startup speed or broad accuracy",
            "original_probes":[],"focus_pairs":[],"batches":[]}
    try:
        info=cmp.request("/server_info")
        cmp.check_info(info)
        report["server_contract"]={k:info[k] for k in
            ("max_total_num_tokens","max_running_requests","context_length","kv_cache_dtype")}
        for i,prompt in enumerate(cmp.PROMPTS):
            report["original_probes"].append(cmp.fixed_probe(i,prompt))
        for repeat in range(REPEATS):
            order=FOCUS if repeat%2==0 else FOCUS[::-1]
            for index in order:
                ack=flush()
                fresh=focus_probe(index)
                replay=focus_probe(index)
                report["focus_pairs"].append({"repeat":repeat,"index":index,
                                               "flush":ack,"fresh":fresh,"replay":replay})
        for trial in range(-1,BATCH_REPEATS):
            ack=flush()
            result=identical_batch()
            report["batches"].append({"trial":trial,"flush":ack,**result})
        report["status"]="completed"
        validate(report)
    except Exception as exc:
        report["status"]="incomplete"
        report["error"]=type(exc).__name__+": "+str(exc)[:500]
    return report


def validate(report):
    require(report["status"]=="completed","quality diagnostic incomplete")
    cmp.check_info(report["server_contract"])
    originals=report["original_probes"]
    require(len(originals)==len(cmp.PROMPTS),"missing original probes")
    for i,p in enumerate(originals):
        require(p["index"]==i and p["prompt_sha256"]==hashlib.sha256(cmp.PROMPTS[i].encode()).hexdigest(),
                "original prompt identity differs")
        cmp.score_rows([[v,k] for k,v in p["input_tokens"]],len(p["input_tokens"]))
    expected=[(i,j) for i in range(REPEATS) for j in (FOCUS if i%2==0 else FOCUS[::-1])]
    require([(p["repeat"],p["index"]) for p in report["focus_pairs"]]==expected,
            "focus trial coverage")
    for p in report["focus_pairs"]:
        require(p["flush"]["acknowledged"],"unconfirmed focus cache flush")
        index=p["index"]
        for kind in ("fresh","replay"):
            row=p[kind]
            require(row["index"]==index and row["prompt_sha256"]==originals[index]["prompt_sha256"]
                    and [x[0] for x in row["input_tokens"]]==[x[0] for x in originals[index]["input_tokens"]]
                    and type(row["greedy_next_token"]) is int,"focus input or output identity")
            cmp.score_rows([[v,k] for k,v in row["input_tokens"]],len(row["input_tokens"]))
    batches=report["batches"]
    require([b["trial"] for b in batches]==list(range(-1,BATCH_REPEATS)),"batch coverage")
    for b in batches:
        require(b["flush"]["acknowledged"] and
                [r["index"] for r in b["requests"]]==list(range(cmp.SLOTS)) and
                all(r["completion_tokens"]==256 and r["prompt_tokens"]>0 and
                    len(r["output_ids_sha256"])==64 and r["seconds"]>0 for r in b["requests"]) and
                math.isfinite(b["wall_seconds"]) and b["wall_seconds"]>0 and
                math.isclose(b["output_tokens_per_second"],cmp.SLOTS*256/b["wall_seconds"],rel_tol=1e-9),
                "incomplete identical batch")


def distribution(rows):
    counts={}
    for row in rows:
        token=str(row["greedy_next_token"])
        counts[token]=counts.get(token,0)+1
    margins=[row["output_top"]["margin"] for row in rows if row["output_top"]["margin"] is not None]
    cached=[row["runtime_metrics"]["cached_tokens"] for row in rows
            if "cached_tokens" in row["runtime_metrics"]]
    return {"greedy_histogram":counts,"top_margin_median":statistics.median(margins) if margins else None,
            "top_margin_samples":len(margins),"reported_cached_tokens":cached}


def compare_inputs(left,right):
    require([r[0] for r in left["input_tokens"]]==[r[0] for r in right["input_tokens"]],
            "unaligned diagnostic scores")
    values=[abs(a[1]-b[1]) for a,b in zip(left["input_tokens"],right["input_tokens"],strict=True)
            if a[1] is not None]
    return {"scored_tokens":len(values),"mean_abs_delta":statistics.mean(values),
            "max_abs_delta":max(values),"greedy_equal":left["greedy_next_token"]==right["greedy_next_token"]}


def aggregate(root):
    from benchmarks import sglang_state_audit as audit
    runs={}
    states={}
    out={"status":"incomplete","failures":{},"arms":{},"state_comparison":{},
         "scope":"two audited starts; repeated requests within a process are not independent restarts"}
    for arm in PHASES:
        try:
            s=json.loads((root/arm/"summary.json").read_text())
            report=json.loads((root/arm/"quality-diagnostics.json").read_text())
            require(s["status"]=="completed" and s["client"]["kv_capacity_gate"] and
                    s["checkpoint_stat_guard_passed"] and s["state_audit_enabled"] and
                    s["comparison_arm"]=="restore" and s["certification_cache"]["input_stat_guard_passed"]
                    and s["quality_diagnostics"]==report,"incomplete audited diagnostic")
            require(("residual_image" in s)==(arm=="residual"),"wrong diagnostic arm")
            validate(report)
            states[arm]={r:audit.read_report(root/arm,r) for r in ("target","draft")}
            runs[arm]=report
            batches=[b for b in report["batches"] if b["trial"]>=0]
            runtime=[r["runtime_metrics"] for b in batches for r in b["requests"]]
            keys=sorted(set().union(*(set(m) for m in runtime)))
            out["arms"][arm]={"focus":{
                str(i):{kind:distribution([p[kind] for p in report["focus_pairs"] if p["index"]==i])
                        for kind in ("fresh","replay")} for i in FOCUS},
                "parallel11_tps":[b["output_tokens_per_second"] for b in batches],
                "median_parallel11_tps":statistics.median(b["output_tokens_per_second"] for b in batches),
                "runtime_metrics":{k:{"samples":sum(k in m for m in runtime),
                    "median":statistics.median(m[k] for m in runtime if k in m)}
                                   for k in keys}}
        except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
            out["failures"][arm]=type(exc).__name__+": "+str(exc)
    if len(runs)!=2:
        return out
    for role in ("target","draft"):
        a,b=(states[arm][role] for arm in PHASES)
        v=audit.compare_role(a,b)
        same=all(a[k]==b[k] for k in a if k!="summary")
        v["all_observed_fields_equal"]=same
        out["state_comparison"][role]=v
    a,b=(runs[k] for k in PHASES)
    out["original_comparison"]=cmp.compare_probes(a["original_probes"],b["original_probes"])
    out["focus_comparison"]={}
    for i in FOCUS:
        pairs=[(x,y) for x,y in zip(a["focus_pairs"],b["focus_pairs"],strict=True) if x["index"]==i]
        out["focus_comparison"][str(i)]={kind:[compare_inputs(x[kind],y[kind]) for x,y in pairs]
                                       for kind in ("fresh","replay")}
    out["identical_batch_output_matches"]=[
        {"trial":x["trial"],"matching_requests":sum(
          r["output_ids_sha256"]==s["output_ids_sha256"] for r,s in zip(x["requests"],y["requests"],strict=True))}
        for x,y in zip(a["batches"],b["batches"],strict=True)]
    out["status"]="completed"
    out["quality_equivalence_established"]=False
    return out


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--aggregate":
        try:
            report=aggregate(Path(sys.argv[2]))
        except Exception as exc:
            report={"status":"incomplete","error":type(exc).__name__+": "+str(exc)}
        print(json.dumps(report,indent=2,allow_nan=False))
        raise SystemExit(0 if report["status"]=="completed" else 2)
    if len(sys.argv)!=1:
        raise SystemExit("usage: quality_diagnostics.py [--aggregate RUN_ROOT]")
    print(PREFIX+json.dumps(run_client(),separators=(",",":"),allow_nan=False),flush=True)
