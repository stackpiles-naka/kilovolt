"""Experiment 003: controlled restore pipeline ablation, fresh processes."""
from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import traceback
from pathlib import Path

from benchmarks import baseline as b
from benchmarks import restore as r

VARIANTS = ("baseline", "v0", "v1", "v2", "v3")
DESCRIPTIONS = {
    "baseline": "conventional Transformers loader",
    "v0": "instrumented serial reference",
    "v1": "double-buffered pinned H2D stream",
    "v2": "overlap skeleton and serial I/O",
    "v3": "overlap skeleton and double-buffered I/O",
}


def round_order(index, variants=VARIANTS):
    # Rotate all methods through positions; reverse every full rotation.
    shift = index % len(variants)
    ordered = variants[shift:] + variants[:shift]
    return ordered[::-1] if (index // len(variants)) % 2 else ordered


def telemetry():
    # Endpoints only; not sampled during inference or used for timing.
    return b.command_output([
        "nvidia-smi", "--query-gpu=index,name,temperature.gpu,power.draw,utilization.gpu,clocks.sm,clocks.mem",
        "--format=csv,noheader,nounits",
    ])


def load_time(trial):
    if trial["variant"] == "baseline":
        return next(s["seconds"] for s in trial["stages"] if s["name"]=="model_from_pretrained")
    return trial["image_restore_total_s"]


def summarize(trials, variants=VARIANTS, references=("baseline","v0")):
    by_mode = {v:[t for t in trials if t["variant"]==v] for v in variants}
    output = {}
    for variant, group in by_mode.items():
        ok = [t for t in group if t["status"]=="success"]
        row = b.summarize_trials(group)
        row["model_load_s"] = b.summary(load_time(t) for t in ok)
        for key in ("peak_cuda_reserved_bytes_at_ready", "peak_cuda_allocated_bytes_total",
                    "peak_cuda_reserved_bytes_total"):
            row[key] = b.summary(t[key] for t in ok if key in t)
        keys = sorted({k for t in ok for k in t.get("io_metrics", {})
                       if type(t["io_metrics"][k]) in (float,int)})
        row["io_metrics"] = {k:b.summary(t["io_metrics"][k] for t in ok
                                         if k in t.get("io_metrics", {})
                                         and type(t["io_metrics"][k]) in (float,int))
                             for k in keys}
        output[variant] = row
    comparisons = {}
    for variant in variants:
        if variant == "baseline":
            continue
        target = output[variant]
        comparisons[variant] = {}
        for ref in references:
            if ref not in output or variant==ref:
                continue
            source = output[ref]
            ratios = {}
            for metric in ("model_load_s","launch_to_ready_s","launch_to_first_token_s",
                           "decode_tokens_per_s","peak_cuda_allocated_bytes_at_ready",
                           "peak_cuda_reserved_bytes_at_ready"):
                a,c = source.get(metric),target.get(metric)
                if a and c and a["median"] > 0:
                    ratios[metric+"_target_over_reference"] = c["median"]/a["median"]
            if "model_load_s_target_over_reference" in ratios:
                ratios["model_load_speedup"] = 1/ratios["model_load_s_target_over_reference"]
            matched = {t["round"]:t for t in by_mode[ref] if t["status"]=="success"}
            diffs = [load_time(matched[t["round"]])-load_time(t) for t in by_mode[variant]
                     if t["status"]=="success" and t["round"] in matched]
            ratios["paired_load_seconds_saved"] = b.summary(diffs)
            ratios["paired_load_faster_count"] = sum(x>0 for x in diffs)
            comparisons[variant][ref] = ratios
    return {"variants":output,"comparisons":comparisons}


def main(argv=None, *, experiment_id="003", variant_defaults=VARIANTS,
         descriptions=DESCRIPTIONS, references=("baseline","v0")):
    p = argparse.ArgumentParser(description=f"Experiment {experiment_id}: restore ablation")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--model-id",default=b.MODEL_ID)
    p.add_argument("--revision",default=r.REVISION)
    p.add_argument("--local-files-only",action="store_true")
    p.add_argument("--trials",type=int,default=5)
    p.add_argument("--chunk-mib",type=int,default=64)
    p.add_argument("--decode-tokens",type=int,default=128)
    p.add_argument("--timeout-s",type=int,default=600)
    p.add_argument("--variants",nargs="+",choices=variant_defaults,default=list(variant_defaults),
                   help="Subset for diagnostics; full ablation uses all five")
    if experiment_id == "004":
        p.add_argument("--staging-slots",type=int,default=4,
                       help="Bounded staging ring slots for stage1/2/4")
    p.add_argument("--image-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args(argv)
    variants = tuple(args.variants)
    if not b.DEVICE_RE.fullmatch(args.device):
        p.error("--device must be cuda:N")
    if not (1<=args.chunk_mib<=512 and args.trials>0 and args.timeout_s>0 and args.decode_tokens>0):
        p.error("invalid chunk size, trials, decode tokens or timeout")
    if experiment_id == "004" and not (
        2 <= args.staging_slots <= 8 and args.staging_slots * args.chunk_mib <= 512
    ):
        p.error("staging slots must be 2–8, with at most 512 MiB total staging")
    if len(set(variants))!=len(variants):
        p.error("duplicate variants")
    if args.image_dir.exists():
        p.error("--image-dir must not already exist")
    if args.model_id!=b.MODEL_ID or args.revision!=r.REVISION:
        p.error(f"Experiment {experiment_id} requires the same pinned baseline model")
    report = {
        "experiment_id":experiment_id,"schema_version":1,"status":"running",
        "environment":b.environment(),
        "configuration":{"device":args.device,"model_id":args.model_id,
            "requested_revision":args.revision,"dtype":"bfloat16","attention":"sdpa",
            "trials_per_variant":args.trials,"variants":list(variants),
            "variant_descriptions":descriptions,"chunk_mib":args.chunk_mib,
            "decode_additional_tokens":args.decode_tokens,"prompt":b.PROMPT,
            "cache_state":"pre_read_attempted","batch_size":1,"concurrency":1,
            "logit_atol":r.ATOL,"logit_rtol":r.RTOL,
            "telemetry_columns":"index,name,temperature.gpu,power.draw,utilization.gpu,clocks.sm,clocks.mem"},
        "limitations":[
            "Same v0 image format and separate allocations; no CUDA context or graph checkpoint.",
            "Serial reference is instrumented; instrumentation and final synchronization can add overhead.",
            "CPU read/hash/submit/wait durations are not GPU DMA durations; overlapping intervals must not be added to total.",
            "The v1/v3 reference uses two pinned buffers; its read and hash are serial on one producer.",
            "Meta skeleton and I/O overlap may contend for CPU/memory; timings are wall intervals, not exclusive CPU time.",
            "Pre-read attempted, cache residency/physical storage unverified; no global cache eviction.",
            "GPU readback and logit checks after inference excluded from ready/TTFT; integrity hashes during read included.",
            "Same-GPU Qwen2 fixed prompt and single-stream batch-one decode only; no optimized-loader comparison.",
            "Telemetry is sampled at process boundaries only, not sustained during execution.",
        ],
        "trials":[],
    }
    if experiment_id == "004":
        report["configuration"].update({
            "staging_slots":args.staging_slots,"profile_skeleton":True,
            "allocator_profile":True,"hash_algorithm":"SHA-256",
        })
        report["limitations"].extend([
            "stage1/2/4 split read, ordered per-block SHA-256 and copy into separate workers; consumer waits on each DMA event while other stages run.",
            "Hash worker times are summed wall intervals, not elapsed critical path or CPU time.",
            "All restore variants in Experiment 004 explicitly resolve the Qwen2 class inside the measured skeleton stage; historical Experiment 003 v3 is not an exact timing reproduction.",
            "Allocator counters describe PyTorch allocator state, not all CUDA context/driver memory.",
            "One allocation per original storage block; allocator and direct-class skeleton optimizations are deferred.",
        ])
    phase="resolve_model"
    try:
        with tempfile.TemporaryDirectory(prefix=f"kilovolt-{experiment_id}-") as tmp:
            folder,revision,weights=b.get_snapshot(args)
            report["model"]={"resolved_revision":revision,
                             "checkpoint_bytes":sum(x.stat().st_size for x in weights)}
            cfg={"device":args.device,"model_dir":str(folder.resolve()),
                 "model_id":args.model_id,"revision":revision,"decode_tokens":args.decode_tokens,
                 "image_dir":str(args.image_dir.resolve()),"chunk_mib":args.chunk_mib,
                 "reference_logits":str(Path(tmp)/"logits.f32")}
            if experiment_id == "004":
                cfg.update({"profile_skeleton":True,"staging_slots":args.staging_slots,
                            "allocator_profile":True})
            phase="capture"
            print("Capture: one shared reference image",flush=True)
            report["capture"]=b.run_worker("capture",cfg,args.timeout_s,module=r.MODULE)
            b.atomic_json(args.output,report)
            if report["capture"]["status"]!="success":
                raise RuntimeError("capture failed; see report")
            ref=report["capture"]["generated_token_ids"]
            phase="ablation"
            for i in range(args.trials):
                for position,variant in enumerate(round_order(i,variants),1):
                    print(f"Round {i+1}/{args.trials} {position}/{len(variants)}: {variant}",flush=True)
                    conventional=variant=="baseline"
                    paths=weights if conventional else [args.image_dir/"payload.bin",args.image_dir/"manifest.json"]
                    warm=b.read_files(paths)
                    before=telemetry()
                    trial=b.run_worker("baseline" if conventional else "restore",
                                       cfg if conventional else {**cfg,"restore_variant":variant},
                                       args.timeout_s,module=r.MODULE)
                    trial.update({"variant":variant,"round":i+1,"position":position,
                                  "prewarm":warm,"telemetry_before":before,"telemetry_after":telemetry(),
                                  "generated_ids_equal":trial.get("generated_token_ids")==ref})
                    if not trial["generated_ids_equal"]:
                        trial["status"]="failed"
                        trial.setdefault("error",{"type":"GreedyTokenMismatch"})
                    report["trials"].append(trial)
                    report["summary"]=summarize(report["trials"],variants,references)
                    b.atomic_json(args.output,report)
                    if trial["status"]!="success":
                        raise RuntimeError("trial failed; see report")
            report["status"]="success"
    except KeyboardInterrupt:
        report["status"]="interrupted"
        report["error"]={"type":"KeyboardInterrupt","stage":phase}
    except Exception as exc:
        report["status"]="failed"
        report["error"]={"type":type(exc).__name__,"stage":phase}
        traceback.print_exc()
    finally:
        report["summary"]=summarize(report["trials"],variants,references)
        b.atomic_json(args.output,report)
        print(f"Report: {args.output} ({report['status']})",flush=True)
    return 0 if report["status"]=="success" else 1


if __name__=="__main__":
    raise SystemExit(main())
