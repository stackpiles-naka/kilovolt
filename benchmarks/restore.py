"""Experiment 002: post-load GPU storage capture and fresh-process restore."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import traceback
from pathlib import Path

from benchmarks import baseline as b
from kilovolt import image

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODULE = "benchmarks.restore"
ATOL = 0.05
RTOL = 0.01


def source_metadata(cfg):
    return {"model_id": cfg["model_id"], "revision": cfg["revision"],
            "torch": b.version("torch"), "transformers": b.version("transformers"),
            "dtype": "bfloat16", "attention": "sdpa", "adapter": "qwen2-v0"}


def worker(mode, cfg_path, out_path):
    stages = b.Stages()
    result = {"mode": mode, "status": "failed",
              "events_ns": {"worker_started": stages.started_ns}}
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        directory = Path(cfg["image_dir"])
        chunk_size = cfg["chunk_mib"] * b.MIB
        manifest = None

        def on_loaded(model, device, stages, result):
            nonlocal manifest
            if getattr(model.config, "model_type", None) != "qwen2":
                raise ValueError("reference capture adapter supports Qwen2 only")
            with stages.stage("image_capture"):
                manifest = image.capture(model, directory, device, source_metadata(cfg), chunk_size)
            result["image"] = {"payload_bytes": manifest["payload_bytes"],
                               "block_count": len(manifest["blocks"]),
                               "tensor_count": len(manifest["tensors"]),
                               "cuda_storage_bytes": sum(x["nbytes"] for x in manifest["blocks"]
                                                         if x["device_kind"] == "cuda"),
                               "manifest_sha256": hashlib.sha256(
                                   (directory/"manifest.json").read_bytes()).hexdigest()}

        def loader(torch, device, stages, result):
            nonlocal manifest
            from transformers import AutoConfig, AutoModelForCausalLM
            start = b.now_ns()
            with stages.stage("image_manifest"):
                manifest = image.load_manifest(directory)
                if manifest["source"] != source_metadata(cfg):
                    raise ValueError("image provenance or adapter version mismatch")
            def skeleton():
                def get_config():
                    config = AutoConfig.from_pretrained(cfg["model_dir"], local_files_only=True,
                                                        trust_remote_code=False)
                    if config.model_type != "qwen2":
                        raise ValueError("reference restore adapter supports Qwen2 only")
                    return config

                def instantiate(config):
                    with torch.device("meta"):
                        return AutoModelForCausalLM.from_config(
                            config, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                            trust_remote_code=False)

                with stages.stage("model_meta_skeleton"):
                    if not cfg.get("profile_skeleton"):
                        model = instantiate(get_config())
                        image.check_skeleton(model, manifest)
                    else:
                        with stages.stage("skeleton_config"):
                            config = get_config()
                        with stages.stage("skeleton_class_import"):
                            # Resolve the same class inside the timed restore boundary.
                            from transformers import Qwen2ForCausalLM
                        with stages.stage("skeleton_instantiation"):
                            model = instantiate(config)
                            image.require(type(model) is Qwen2ForCausalLM,
                                          "unexpected model class")
                        with stages.stage("skeleton_slot_validation"):
                            image.check_skeleton(model, manifest)
                    return model

            variant = cfg.get("restore_variant")
            if variant is None:
                # Preserve the original Experiment 002 path.
                model = skeleton()
                blocks = image.load_blocks(directory, manifest, device, chunk_size, stages)
            else:
                from kilovolt import restore_pipeline
                staged = variant in ("stage1", "stage2", "stage4")
                if variant not in ("v0", "v1", "v2", "v3") and not staged:
                    raise ValueError("unknown restore variant")
                double = variant in ("v1", "v3")
                overlap = variant in ("v2", "v3") or staged
                result["restore_variant"] = variant
                metrics = result["io_metrics"] = {}
                # Independent recorder shares the worker's monotonic origin.
                # No writes to the main stage tracker from another thread.
                io_stages = b.Stages()
                io_stages.started_ns = stages.started_ns

                def load():
                    with torch.cuda.device(device):
                        if staged:
                            from kilovolt import stage_pipeline
                            return stage_pipeline.load_blocks(
                                directory, manifest, device, chunk_size, io_stages,
                                hash_workers=int(variant.removeprefix("stage")),
                                slots=cfg["staging_slots"], metrics=metrics)
                        return restore_pipeline.load_blocks(
                            directory, manifest, device, chunk_size, io_stages,
                            pipeline=double, metrics=metrics)

                try:
                    if overlap:
                        with stages.stage("overlapped_skeleton_and_io"):
                            model, blocks = restore_pipeline.overlapped(skeleton, load)
                    else:
                        model = skeleton()
                        blocks = load()
                finally:
                    stages.intervals.extend(io_stages.intervals)
                    stages.intervals.sort(key=lambda row: row["start_s"])
                    failed_io = [row["name"] for row in io_stages.intervals if row["status"]=="failed"]
                    if failed_io:
                        stages.current = failed_io[-1]
            with stages.stage("image_bind_and_validate"):
                image.bind(model, manifest, blocks)
                image.validate_bound(model, manifest, device)
                model.eval()
                torch.cuda.synchronize(device)
            result["image_restore_total_s"] = b.elapsed_s(start, b.now_ns())
            return model

        def on_logits(logits, stages, result):
            import torch
            with stages.stage("reference_logits"):
                cpu = logits.float().cpu().contiguous().view(-1)
                if not torch.isfinite(cpu).all().item():
                    raise ValueError("nonfinite logits")
                path = Path(cfg["reference_logits"])
                if mode == "capture":
                    path.write_bytes(cpu.numpy().tobytes())
                    result["logit_reference_count"] = cpu.numel()
                else:
                    ref = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32)
                    if ref.shape != cpu.shape:
                        raise ValueError("logit shape mismatch")
                    result["logits"] = {
                        "count": cpu.numel(), "max_abs_error": (cpu-ref).abs().max().item(),
                        "allclose": torch.allclose(cpu,ref,atol=ATOL,rtol=RTOL),
                        "atol": ATOL, "rtol": RTOL,
                    }
                    if not result["logits"]["allclose"]:
                        raise ValueError("first-token logits outside tolerance")

        def on_finished(model, device, stages, result):
            if mode == "restore":
                with stages.stage("image_gpu_readback_verification"):
                    result["verification"] = image.verify_readback(model, manifest, device, chunk_size)
            elif mode == "capture":
                # Confirm captured bytes against source after the fixed inference probe.
                with stages.stage("image_source_readback_verification"):
                    result["verification"] = image.verify_readback(model, manifest, device, chunk_size)
        b.model_worker(cfg, stages, result, loader=loader if mode=="restore" else None,
                       on_loaded=on_loaded if mode=="capture" else None,
                       on_logits=on_logits, on_finished=on_finished)
        result["status"] = "success"
    except Exception as exc:
        result["error"] = {"type": type(exc).__name__, "stage": stages.current}
        traceback.print_exc()
    finally:
        result["stages"] = stages.intervals
        b.atomic_json(out_path, result)
    return 0 if result["status"]=="success" else 1


def summarize(report):
    by_mode = {mode: [t for t in report["trials"] if t["mode"]==mode]
               for mode in ("baseline","restore")}
    summary = {mode: b.summarize_trials(ts) for mode,ts in by_mode.items()}
    summary["restore"]["image_restore_total_s"] = b.summary(
        t["image_restore_total_s"] for t in by_mode["restore"] if t["status"]=="success")
    a = summary["baseline"]["stage_seconds"].get("model_from_pretrained")
    r = summary["restore"]["image_restore_total_s"]
    if a and r:
        summary["model_load_speedup_ratio"] = a["median"]/r["median"]
        summary["model_load_seconds_saved"] = a["median"]-r["median"]
    for key in ("launch_to_ready_s","launch_to_first_token_s","decode_tokens_per_s"):
        a,r = summary["baseline"].get(key),summary["restore"].get(key)
        if a and r:
            summary[key+"_restore_over_baseline"] = r["median"]/a["median"]
    return summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv)==4 and argv[0]=="--worker" and argv[1] in ("capture","baseline","restore"):
        return worker(*argv[1:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--model-id",default=b.MODEL_ID)
    p.add_argument("--revision",default=REVISION)
    p.add_argument("--local-files-only",action="store_true")
    p.add_argument("--trials",type=int,default=5)
    p.add_argument("--chunk-mib",type=int,default=64)
    p.add_argument("--timeout-s",type=int,default=600)
    p.add_argument("--image-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args(argv)
    if not b.DEVICE_RE.fullmatch(args.device):
        p.error("--device must be cuda:N")
    if not (1<=args.chunk_mib<=512 and args.trials>0 and args.timeout_s>0):
        p.error("invalid chunk size, trials or timeout")
    if args.image_dir.exists():
        p.error("--image-dir must not already exist; use a fresh directory")
    if args.model_id != b.MODEL_ID:
        p.error("v0 experiment is scoped to the baseline Qwen2.5-1.5B-Instruct model")
    report = {"experiment_id":"002","schema_version":1,"status":"running",
              "environment":b.environment(),
              "configuration":{"device":args.device,"model_id":args.model_id,
                 "requested_revision":args.revision,"dtype":"bfloat16","attention":"sdpa",
                 "trials_per_mode":args.trials,"chunk_mib":args.chunk_mib,"cache_state":"pre_read_attempted",
                 "decode_additional_tokens":32,"prompt":b.PROMPT,"batch_size":1,"concurrency":1,
                 "logit_atol":ATOL,"logit_rtol":RTOL},
              "limitations":[
                  "Reference image contains model-owned storage only, not CUDA context/graph.",
                  "Qwen2 adapter, same software versions; GPU portability not validated.",
                  "One allocation per storage block, sequential verified read/copy; no pipelining yet.",
                  "Matched pre-read attempts, not verified cache residency or cold storage.",
                  "Capture and readback verification are outside restore readiness and first-token timings.",
                  "Capture worker prefill timing includes snapshot creation; not used as a baseline.",
                  "Fixed-prompt logits/greedy regression only; no broad quality or capacity evaluation.",
                  "Baseline is Transformers from_pretrained, not optimized-loader comparison.",
              ],"trials":[]}
    phase = "resolve_model"
    try:
        with tempfile.TemporaryDirectory(prefix="kilovolt-002-") as tmp:
            folder,revision,weights = b.get_snapshot(args)
            report["model"] = {"resolved_revision":revision,
                               "checkpoint_bytes":sum(x.stat().st_size for x in weights)}
            cfg={"device":args.device,"model_dir":str(folder.resolve()),
                 "model_id":args.model_id,"revision":revision,"decode_tokens":32,
                 "image_dir":str(args.image_dir.resolve()),"chunk_mib":args.chunk_mib,
                 "reference_logits":str(Path(tmp)/"logits.f32")}
            phase="capture"
            print("Capture: load conventional model, save image, exit",flush=True)
            report["capture"]=b.run_worker("capture",cfg,args.timeout_s,module=MODULE)
            b.atomic_json(args.output,report)
            if report["capture"]["status"]!="success":
                raise RuntimeError("capture failed; see capture worker report")
            reference = report["capture"]["generated_token_ids"]
            phase="paired_trials"
            for i in range(args.trials):
                order=("baseline","restore") if i%2==0 else ("restore","baseline")
                for mode in order:
                    print(f"{mode} {i+1}/{args.trials}",flush=True)
                    paths=weights if mode=="baseline" else [args.image_dir/"payload.bin",args.image_dir/"manifest.json"]
                    prewarm=b.read_files(paths)
                    trial=b.run_worker(mode,cfg,args.timeout_s,module=MODULE)
                    trial.update({"pair":i+1,"prewarm":prewarm,
                                  "generated_ids_equal":trial.get("generated_token_ids")==reference})
                    if not trial["generated_ids_equal"]:
                        trial["status"]="failed"
                        trial.setdefault("error",{"type":"GreedyTokenMismatch"})
                    report["trials"].append(trial)
                    report["summary"]=summarize(report)
                    b.atomic_json(args.output,report)
                    if trial["status"]!="success":
                        raise RuntimeError("trial failed; see worker report")
            report["status"]="success"
    except KeyboardInterrupt:
        report["status"]="interrupted"
        report["error"]={"type":"KeyboardInterrupt","stage":phase}
    except Exception as exc:
        report["status"]="failed"
        report["error"]={"type":type(exc).__name__,"stage":phase}
        traceback.print_exc()
    finally:
        report["summary"]=summarize(report)
        b.atomic_json(args.output,report)
        print(f"Report: {args.output} ({report['status']})",flush=True)
    return 0 if report["status"]=="success" else 1


if __name__=="__main__":
    raise SystemExit(main())
