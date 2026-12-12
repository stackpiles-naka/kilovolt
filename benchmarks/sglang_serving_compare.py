"""006k: matched warm-scan serving comparison, CPU/HTTP client.

Native H4R and restored engines run the same requests. No production changes.
Fixed input token logprobs separate model distribution differences from
autoregressive divergence. This is a pilot, not a task accuracy benchmark.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.request

PREFIX = "KILOVOLT_SERVING_COMPARE "
SCHEMA = "kilovolt-sglang-h4r-baseline-1"
CAPACITY = 5799936
SLOTS = 11
CONTEXT = 524288
REPEATS = 3
PHASES = ("restore1","h4r1","h4r2","restore2")
PROMPTS = (
    "水は標準大気圧で100℃で沸騰する。圧力が低くなると沸点も低くなる。",
    "日本の首都は東京である。京都はかつて日本の都であった。",
    "次の等式を計算する。137×29 = 137×(30-1) = 3973。",
    "全てのAはBであり、全てのBはCである。したがって全てのAはCである。",
    "次のPython関数はユークリッドの互除法を実装する。\ndef gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
    "光は波としての性質と粒子としての性質を持つ。量子力学では両方の性質を扱う。",
    "The sky appears blue because shorter wavelengths of sunlight are scattered more strongly by molecules in the atmosphere.",
    "A binary search on a sorted array repeatedly halves the interval and has logarithmic time complexity.",
    "A rectangle of width seven and height twelve has an area of eighty-four square units.",
    "When all members of a set satisfy a predicate, no member of that set violates the predicate.",
    "SELECT department, COUNT(*) FROM employees GROUP BY department ORDER BY department;",
    "A hash function maps input data to a fixed-length digest; collisions are possible even when they are computationally difficult to find.",
)


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def capture(runner,role,output):
    """Lightweight native H4R boundary, called by the existing reclaim wrapper."""
    import torch
    require(role==("draft" if runner.is_draft_worker else "target"),
            "H4R role mismatch")
    stats=torch.cuda.memory_stats()
    host=torch.cuda.memory.host_memory_stats()
    summary={"status":"native","cuda_allocated_bytes":torch.cuda.memory_allocated(),
             "cuda_reserved_bytes":torch.cuda.memory_reserved(),
             "cuda_inactive_split_bytes":stats.get("inactive_split_bytes.all.current"),
             "pinned_allocator_stats":{k:v for k,v in host.items() if k.endswith(".current")},
             "scope":"native H4R weights; no storage capture or substitution"}
    path=Path(output)/(role+".json")
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"role":role,"schema":SCHEMA,"summary":summary})+"\n")
    tmp.replace(path)


def request(path,body=None):
    req=urllib.request.Request("http://127.0.0.1:18977"+path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=600) as f:
        return json.loads(f.read())


def check_info(info):
    for key,expected in (("max_total_num_tokens",CAPACITY),
                         ("max_running_requests",SLOTS),
                         ("context_length",CONTEXT),
                         ("kv_cache_dtype","fp4_e4m3_block16")):
        require(info.get(key)==expected,"serving contract mismatch: "+key)


def score_rows(rows,prompt_tokens):
    require(isinstance(rows,list) and len(rows)==prompt_tokens and
            prompt_tokens>=2,"missing full input-token logprobs")
    out=[]
    for i,row in enumerate(rows):
        require(isinstance(row,(tuple,list)) and len(row)>=2 and
                type(row[1]) is int and row[1]>=0,"invalid input logprob row")
        value=row[0]
        require((i==0 and value is None) or
                (type(value) in (int,float) and math.isfinite(value)),
                "invalid/nonfinite input logprob")
        out.append([row[1],value])
    return out


def fixed_probe(i,prompt):
    result=request("/generate",{"text":prompt,
        "sampling_params":{"temperature":0,"max_new_tokens":1,"ignore_eos":True},
        "return_logprob":True,"logprob_start_len":0})
    meta=result["meta_info"]
    require(meta["completion_tokens"]==1,"incomplete fixed-input probe")
    rows=score_rows(meta.get("input_token_logprobs"),meta["prompt_tokens"])
    ids=result.get("output_ids")
    require(isinstance(ids,list) and len(ids)==1 and type(ids[0]) is int,
            "missing probe greedy token")
    return {"index":i,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
            "input_tokens":rows,"greedy_next_token":ids[0]}


def batch(concurrency,trial,repetitions,new_tokens):
    gate=threading.Barrier(concurrency)
    def worker(i):
        prompt=(f"Experiment {concurrency}-{trial}-{i}. "+
                "Describe the principles of computer science. "*repetitions+
                "Provide a detailed explanation:")
        gate.wait(timeout=60)
        started=time.perf_counter()
        r=request("/generate",{"text":prompt,"sampling_params":{
            "temperature":0,"max_new_tokens":new_tokens,"ignore_eos":True}})
        meta=r["meta_info"]
        require(meta["completion_tokens"]==new_tokens,"incomplete benchmark decode")
        require(type(meta["prompt_tokens"]) is int and meta["prompt_tokens"]>0,
                "invalid prompt length")
        return {"prompt_tokens":meta["prompt_tokens"],"completion_tokens":new_tokens,
                "seconds":time.perf_counter()-started}
    started=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        requests=list(pool.map(worker,range(concurrency)))
    elapsed=time.perf_counter()-started
    return {"concurrency":concurrency,"trial":trial,"repetitions":repetitions,
            "requests":requests,"wall_seconds":elapsed,
            "output_tokens_per_second":sum(r["completion_tokens"] for r in requests)/elapsed}


def run_client():
    info=request("/server_info")
    check_info(info)
    probes=[fixed_probe(i,p) for i,p in enumerate(PROMPTS)]
    perf={}
    for concurrency in (1,SLOTS):
        warmup=batch(concurrency,-1,64,256)
        measured=[batch(concurrency,i,64,256) for i in range(REPEATS)]
        perf[str(concurrency)]={"warmup":warmup,"measured":measured,
          "median_output_tokens_per_second":statistics.median(
              r["output_tokens_per_second"] for r in measured)}
    long=batch(SLOTS,99,1200,64)
    return {"status":"completed","server_contract":{k:info[k] for k in
            ("max_total_num_tokens","max_running_requests","context_length","kv_cache_dtype")},
            "fixed_input_probes":probes,"performance":perf,"long_input":long,
            "scope":"fixed-input logprob pilot and warmed HTTP batches, not broad accuracy or full-context saturation"}


def validate_batch(row,concurrency,trial,repetitions,tokens):
    require(row["concurrency"]==concurrency and row["trial"]==trial and
            row["repetitions"]==repetitions and len(row["requests"])==concurrency,
            "incomplete batch")
    for r in row["requests"]:
        require(r["completion_tokens"]==tokens and type(r["prompt_tokens"]) is int
                and r["prompt_tokens"]>0 and math.isfinite(r["seconds"]) and
                r["seconds"]>0,"incomplete benchmark request")
    wall=row["wall_seconds"]
    require(math.isfinite(wall) and wall>0 and math.isclose(
            row["output_tokens_per_second"],concurrency*tokens/wall,rel_tol=1e-9),
            "invalid batch throughput")


def validate(report):
    require(report["status"]=="completed","comparison client failed")
    check_info(report["server_contract"])
    probes=report["fixed_input_probes"]
    require(len(probes)==len(PROMPTS),"incomplete fixed-input probes")
    for i,(row,prompt) in enumerate(zip(probes,PROMPTS,strict=True)):
        require(row["index"]==i and
                row["prompt_sha256"]==hashlib.sha256(prompt.encode()).hexdigest(),
                "probe identity mismatch")
        tokens=row["input_tokens"]
        score_rows([[v,k] for k,v in tokens],len(tokens))
        require(type(row["greedy_next_token"]) is int,"invalid greedy token")
    for c in (1,SLOTS):
        data=report["performance"][str(c)]
        validate_batch(data["warmup"],c,-1,64,256)
        require(len(data["measured"])==REPEATS,"missing measured batches")
        for i,row in enumerate(data["measured"]):
            validate_batch(row,c,i,64,256)
        require(math.isclose(data["median_output_tokens_per_second"],
                statistics.median(r["output_tokens_per_second"] for r in data["measured"]),
                rel_tol=1e-9),"invalid throughput median")
    validate_batch(report["long_input"],SLOTS,99,1200,64)


def compare_probes(left,right):
    deltas=[]
    matches=0
    for a,b in zip(left,right,strict=True):
        require(a["prompt_sha256"]==b["prompt_sha256"],"different fixed input")
        aa,bb=a["input_tokens"],b["input_tokens"]
        for (i,x),(j,y) in zip(aa,bb,strict=True):
            require(i==j and (x is None)==(y is None),"input token alignment mismatch")
            if x is not None:
                deltas.append(abs(x-y))
        matches+=a["greedy_next_token"]==b["greedy_next_token"]
    require(bool(deltas),"no comparable scored tokens")
    ordered=sorted(deltas)
    return {"scored_tokens":len(deltas),"mean_abs_logprob_delta":statistics.mean(deltas),
            "p95_abs_logprob_delta":ordered[math.ceil(.95*len(ordered))-1],
            "max_abs_logprob_delta":max(deltas),
            "exact_greedy_next_token_matches":matches,"probes":len(left)}


def aggregate(root):
    runs={}
    failures={}
    for phase in PHASES:
        try:
            s=json.loads((root/phase/"summary.json").read_text())
            require(s["status"]=="completed" and s["client"]["kv_capacity_gate"],
                    "strict serving gate failed")
            check_info(s["client"]["server_info"])
            require(s["comparison_arm"]==("restore" if phase.startswith("restore") else "h4r"),
                    "unexpected comparison arm")
            validate(s["serving_comparison"])
            runs[phase]=s
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            failures[phase]=type(exc).__name__+": "+str(exc)
    out={"status":"completed" if len(runs)==4 else "incomplete",
         "qualified_runs":list(runs),"failures":failures,"pairs":{},"arms":{}}
    for i,a in enumerate(runs):
        for b in list(runs)[i+1:]:
            out["pairs"][a+"_"+b]=compare_probes(
                runs[a]["serving_comparison"]["fixed_input_probes"],
                runs[b]["serving_comparison"]["fixed_input_probes"])
    for arm in ("h4r","restore"):
        valid=[s for name,s in runs.items() if name.startswith(arm)]
        if not valid:
            continue
        out["arms"][arm]={"starts":len(valid),
            "median_ready_seconds":statistics.median(s["server_ready_seconds"] for s in valid),
            "median_weight_seconds":statistics.median(
                s["client"]["server_info"]["startup_time"]["load_weight"] for s in valid),
            "median_single_output_tps":statistics.median(
                s["serving_comparison"]["performance"]["1"]["median_output_tokens_per_second"]
                for s in valid),
            "median_11_output_tps":statistics.median(
                s["serving_comparison"]["performance"]["11"]["median_output_tokens_per_second"]
                for s in valid),
            "median_long_wall_seconds":statistics.median(
                s["serving_comparison"]["long_input"]["wall_seconds"] for s in valid)}
    return out




RESIDUAL_PHASES=("baseline1","residual1","residual2","baseline2")


def aggregate_residual(root):
    """Same warm-scan protocol as 006k, isolating the 006m addition."""
    from benchmarks import sglang_residual_image as residual
    runs={}
    failures={}
    for phase in RESIDUAL_PHASES:
        try:
            s=json.loads((root/phase/"summary.json").read_text())
            use_residual=phase.startswith("residual")
            require(s["status"]=="completed" and s["client"]["kv_capacity_gate"] and
                    s["comparison_arm"]=="restore" and not s.get("state_audit_enabled") and
                    s["restore_io"]=="direct4" and s["verify_workers"]==4 and
                    s["checkpoint_stat_guard_passed"],"strict restore comparison gate failed")
            check_info(s["client"]["server_info"])
            validate(s["serving_comparison"])
            cert=s["certification_cache"]
            require(cert["mode"]==("miss" if phase=="baseline1" else "hit") and
                    cert["input_stat_guard_passed"] and
                    s["comparison_warm_scan"]["checkpoint_sha256"]==residual.CHECKPOINT_SHA,
                    "unexpected cache/warm-scan protocol")
            if use_residual:
                ri=s["residual_image"]
                live=ri["verification"]["live"]
                require(ri["manifest_sha256"]==residual.QUALIFIED_MANIFEST_SHA and
                        ri["stat_guard_passed"] and ri["verification"]["status"]=="verified" and
                        live["status"]=="verified" and live["verified_bytes"]==residual.CANDIDATE_BYTES and
                        live["checksums"]==residual.CANDIDATE_KEYS and
                        s["target"]["selective"]["materialized_bytes"]==545275162,
                        "qualified residual verification incomplete")
            else:
                require("residual_image" not in s and
                        s["target"]["selective"]["materialized_bytes"]==residual.BASE_BYTES,
                        "unexpected baseline configuration")
            if runs:
                first=next(iter(runs.values()))
                require(all(s[k]==first[k] for k in ("image","config_sha256","wide_index_sha256",
                                                     "mtp_manifest_sha256","patched_source_sha256")) and
                        cert["identity_sha256"]==first["certification_cache"]["identity_sha256"],
                        "comparison identities differ")
            runs[phase]=s
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            failures[phase]=type(exc).__name__+": "+str(exc)
    out={"status":"completed" if len(runs)==4 else "incomplete","qualified_runs":list(runs),
         "failures":failures,"runs":{},"arms":{},"pairs":{},
         "scope":"matched warm-scan server timings; baseline1 seeds certificate; preflight and scan separate; not cold start or full task accuracy"}
    for name,s in runs.items():
        info=s["client"]["server_info"]["startup_time"]
        report=s["serving_comparison"]
        row={"ready_seconds":s["server_ready_seconds"],
             "weight_seconds":info["load_weight"],"target_graph_seconds":info["cuda_graph"]["target_verify"],
             "kv_allocation_seconds":info["kv_cache_allocation"],
             "target_iterator_seconds":s["target"]["selective"]["iterator_elapsed_seconds"],
             "draft_iterator_seconds":s["draft"]["selective"]["iterator_elapsed_seconds"],
             "certificate_mode":s["certification_cache"]["mode"],
             "certificate_seconds":s["certification_cache"]["preflight_wall_seconds"],
             "warm_scan_seconds":s["comparison_warm_scan"]["fingerprint_seconds"],
             "experiment_seconds":s["experiment_wall_seconds"],
             "single_tps":report["performance"]["1"]["median_output_tokens_per_second"],
             "parallel11_tps":report["performance"]["11"]["median_output_tokens_per_second"],
             "long_wall_seconds":report["long_input"]["wall_seconds"]}
        if name.startswith("residual"):
            v=s["residual_image"]["verification"]
            row["residual_restore_seconds"]=v["binding"]["seconds"]
            row["residual_live_verify_seconds"]=v["live"]["seconds"]
        out["runs"][name]=row
    for arm in ("baseline","residual"):
        rows=[row for name,row in out["runs"].items() if name.startswith(arm)]
        if not rows:
            continue
        keys=("ready_seconds","weight_seconds","target_graph_seconds","target_iterator_seconds",
              "single_tps","parallel11_tps","long_wall_seconds")
        hits=[row for row in rows if row["certificate_mode"]=="hit"]
        out["arms"][arm]={"starts":len(rows),"cache_hit_starts":len(hits),
                         "medians":{k:statistics.median(row[k] for row in rows) for k in keys},
                         "hit_only_medians":{k:statistics.median(row[k] for row in hits)
                                             for k in keys} if hits else {}}
    for i,a in enumerate(runs):
        for b in list(runs)[i+1:]:
            out["pairs"][a+"_"+b]=compare_probes(
                runs[a]["serving_comparison"]["fixed_input_probes"],
                runs[b]["serving_comparison"]["fixed_input_probes"])
    return out


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1] in ("--aggregate","--aggregate-residual"):
        try:
            fn=aggregate_residual if sys.argv[1]=="--aggregate-residual" else aggregate
            report=fn(Path(sys.argv[2]))
        except Exception as exc:
            report={"status":"failed","error":type(exc).__name__+": "+str(exc)}
        print(json.dumps(report,indent=2,allow_nan=False))
        raise SystemExit(0 if report["status"]=="completed" else 2)
    if len(sys.argv)!=1:
        raise SystemExit("usage: sglang_serving_compare.py [--aggregate|--aggregate-residual RUN_ROOT]")
    result=run_client()
    validate(result)
    print(PREFIX+json.dumps(result,separators=(",",":"),allow_nan=False),flush=True)
