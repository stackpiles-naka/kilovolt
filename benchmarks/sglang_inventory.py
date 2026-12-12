"""Experiment 006a: inspect post-load SGLang storage in an isolated Spark container.

Run on the DGX Spark host, not in the production server. Default mode is metadata only.
Explicit --sample-image captures a bounded, locally verified subset; no global
cache eviction, model file changes or production service changes.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
import time
import uuid

IMAGE = "sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec"
ROOT = "/sgl-workspace/sglang/python/sglang/srt"
SOURCES = {
    "model_loader/loader.py": "9bc3f333eac50f0baf7b34089e3e9b7d0a0b37da728293258b44391fe6e2a593",
    "model_executor/model_runner.py": "80b0d11deb77e3ae2d141f9e578e67d857392faa6cb1550261e2a863924ba013",
}
EXTRA = '{"enable_multithread_load":true,"num_threads":4,"max_inflight_bytes":4294967296}'


def docker(*args, check=True, timeout=120):
    p = subprocess.run(["docker", *args], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, errors="replace",
                       timeout=timeout)
    if check and p.returncode:
        raise RuntimeError(p.stdout)
    return p.stdout.strip()


def available_gib():
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576
    raise RuntimeError("MemAvailable unavailable")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def patch_loader(source):
    pattern = r"(?m)^([ \t]+)weight_loader_disable_mmap = get_model\(\)\.weight_loader_disable_mmap$"

    def replace(m):
        return "\n".join(m.group(1) + line for line in [
            "_role = _KILOVOLT_DRAFT_LOAD.get()",
            'assert _role is not None, "unknown loader role"',
            'if _role and __import__("os").environ.get("KILOVOLT_DRAFT_ROLE_SELECTIVE") == "1":',
            '    if source.prefix or self.load_config.draft_model_idx is not None:',
            '        raise RuntimeError("unsupported draft source prefix or model-index transform")',
            "weight_loader_disable_mmap = get_model().weight_loader_disable_mmap and not _role",
            'logger.info("KILOVOLT_LOAD_PATH draft=%s disable_mmap=%s", _role, weight_loader_disable_mmap)',
        ])

    source, n = re.subn(pattern, replace, source)
    if n != 1:
        raise ValueError("unexpected loader policy anchor")
    return source + """

from contextvars import ContextVar as _KVContextVar
_KILOVOLT_DRAFT_LOAD = _KVContextVar("kilovolt_draft", default=None)
"""


def patch_runner(source):
    tree = ast.parse(source)
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelRunner"]
    method, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_model"]
    helper = """
def _kilovolt_inventory_scope(fn):
    from functools import wraps

    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        import ctypes
        import gc
        import runpy
        import torch
        from importlib import import_module

        var = import_module("sglang.srt.model_loader.loader")._KILOVOLT_DRAFT_LOAD
        draft = bool(self.is_draft_worker)
        token = var.set(draft)
        try:
            result = fn(self, *args, **kwargs)
            torch.cuda.synchronize()
            gc.collect()
            trim = ctypes.CDLL(None).malloc_trim
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            trim(0)
            torch.cuda.empty_cache()
            capture = runpy.run_path("/kilovolt-probe/inventory.py")["capture"]
            role = "draft" if draft else "target"
            capture(self, role, "/kilovolt-report")
            if __import__("os").environ.get("KILOVOLT_STATE_AUDIT") == "1":
                audit = runpy.run_path("/kilovolt-probe/state_audit.py")
                audit["capture"](self, role, "/kilovolt-report")
                if role == "target" and __import__("os").environ.get("KILOVOLT_WIDE_MODE") == "rebind":
                    import json
                    from pathlib import Path
                    wide = runpy.run_path("/kilovolt-probe/inventory.py")
                    plan = audit["residual_source_plan"](wide)
                    path = Path("/kilovolt-report/residual-source-plan.json")
                    path.write_text(json.dumps(plan, indent=2) + "\\n")
                    path.chmod(0o644)
            return result
        finally:
            var.reset(token)
    return wrapped


"""
    lines = source.splitlines(keepends=True)
    lines.insert(method.lineno - 1, "    @_kilovolt_inventory_scope\n")
    start = min([cls.lineno] + [n.lineno for n in cls.decorator_list])
    lines.insert(start - 1, helper)
    return "".join(lines)


def prepare(image, directory, *, rebind=False, fast=False):
    cid = docker("create", "--pull=never", "--network", "none",
                 "--entrypoint", "python3", image, "-c", "pass")
    originals = {}
    try:
        for rel, expected in SOURCES.items():
            dest = directory / pathlib.Path(rel).name
            docker("cp", f"{cid}:{ROOT}/{rel}", str(dest))
            payload = dest.read_bytes()
            if digest(payload) != expected:
                raise RuntimeError("source hash mismatch: " + rel)
            originals[rel] = payload.decode("utf-8")
        if fast:
            rel = "model_loader/weight_utils.py"
            dest = directory / "weight_utils.py"
            docker("cp", f"{cid}:{ROOT}/{rel}", str(dest))
            originals[rel] = dest.read_text(encoding="utf-8")
    finally:
        docker("rm", "-f", cid)
    mounts, hashes = [], {}
    for rel, patch in zip(SOURCES, (patch_loader, patch_runner)):
        path = directory / pathlib.Path(rel).name
        source = patch(originals[rel])
        if rebind and rel == "model_loader/loader.py":
            from benchmarks.sglang_sample_rebind import patch_loader as patch_rebind
            source = patch_rebind(source)
        compile(source, str(path), "exec")
        path.write_text(source, encoding="utf-8")
        path.chmod(0o644)
        hashes[rel] = digest(path.read_bytes())
        mounts += ["--mount", f"type=bind,src={path},dst={ROOT}/{rel},readonly"]
    if fast:
        from benchmarks.sglang_wide_fast import patch_weight_utils
        rel = "model_loader/weight_utils.py"
        path = directory / "weight_utils.py"
        original_hash = digest(path.read_bytes())
        if original_hash != "45bf79e0c31c92439815b29c1f4bb568b4084390624619b8ecbf43cc0d146067":
            raise RuntimeError("weight_utils source hash mismatch")
        patched = patch_weight_utils(originals[rel])
        path.write_text(patched, encoding="utf-8")
        path.chmod(0o644)
        hashes[rel] = digest(path.read_bytes())
        mounts += ["--mount", f"type=bind,src={path},dst={ROOT}/{rel},readonly"]
    # Exact source locations and bounded excerpts for the next adapter step.
    notes = {}
    wanted = {"load_model", "_get_weights_iterator", "_initialize_model",
              "get_model", "process_weights_after_loading"}
    for rel, source in originals.items():
        lines = source.splitlines(keepends=True)
        snippets = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                stop = min(node.end_lineno, node.lineno + 399)
                snippets.append({"name": node.name, "start_line": node.lineno,
                                 "end_line": node.end_lineno,
                                 "truncated": stop < node.end_lineno,
                                 "source": "".join(lines[node.lineno-1:stop])})
        notes[rel] = snippets
    if fast:
        notes["weight_utils_original_sha256"] = original_hash
    return mounts, hashes, notes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-container", required=True)
    p.add_argument("--weights", type=pathlib.Path, required=True)
    p.add_argument("--output-dir", type=pathlib.Path, required=True)
    p.add_argument("--timeout", type=int, default=1200)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--sample-image", action="store_true", help="006b verified native-storage sample")
    modes.add_argument("--sample-rebind", type=pathlib.Path, help="006c: completed 006b-r2 report directory")
    modes.add_argument("--wide-capture", action="store_true", help="006c-wide: capture 40 MoE / 30 GDN layers")
    modes.add_argument("--wide-rebind", type=pathlib.Path, help="006c-wide: completed wide capture report")
    modes.add_argument("--mtp-capture",action="store_true",
                       help="006e: capture source-proven MTP expert storage")
    p.add_argument("--mtp-rebind",type=pathlib.Path,
                   help="006e: completed MTP capture directory; requires PLE direct")
    p.add_argument("--draft-role-selective",action="store_true",
                   help="006f: source-proven native MTP role filtering")
    p.add_argument("--wide-fast", action="store_true", help="006c: certified selective and pipelined wide restore")
    p.add_argument("--selective-reader", choices=("mmap","readinto"), default="mmap",
                   help="wide-fast mixed-shard reader; readinto verifies retained native-source digests")
    p.add_argument("--ple-direct",action="store_true",
                   help="006d: certified PLE logical image into native pinned storage")
    p.add_argument("--certification-cache",type=pathlib.Path,
                   help="006g: private, explicitly trusted local source certificate")
    p.add_argument("--require-certification-cache-hit",action="store_true")
    p.add_argument("--restore-io",choices=("legacy","direct4"),default="legacy",
                   help="006i opt-in bounded parallel direct restore for target wide and PLE")
    p.add_argument("--verify-workers",type=int,choices=(1,4),default=1,
                   help="006j: parallel full live byte verification")
    p.add_argument("--kv-budget-trace",choices=("observe","reclaim"),
                   help="006j-r5: trace native KV sizing, optionally reclaim idle memory before it")
    p.add_argument("--serving-compare",choices=("h4r","restore"),
                   help="006k: capacity-qualified H4R vs image restore serving comparison")
    p.add_argument("--state-audit",action="store_true",
                   help="006l: logical post-load state digest and residual source plan (no extended performance client)")
    p.add_argument("--residual-image",type=pathlib.Path,
                   help="006m/006n: exact source-proven target residual image; unaudited diagnostic runs require the qualified 006m pack")
    p.add_argument("--quality-diagnostics",action="store_true",
                   help="006o: repeated fixed-input and identical 11-way diagnostic requests after full-state audit")
    args = p.parse_args()
    if args.quality_diagnostics and (not args.state_audit or args.serving_compare!="restore"):
        p.error("quality diagnostics requires --serving-compare restore --state-audit")
    if args.quality_diagnostics and args.residual_image is not None and not args.require_certification_cache_hit:
        p.error("residual quality diagnostics requires a certified cache hit")
    if args.residual_image is not None and args.serving_compare!="restore":
        p.error("residual image requires --serving-compare restore")
    if args.residual_image is not None and not args.state_audit and not args.require_certification_cache_hit:
        p.error("qualified residual comparison requires a certification cache hit")
    if args.state_audit and args.serving_compare is None:
        p.error("state audit requires --serving-compare")
    h4r=args.serving_compare=="h4r"
    comparing=args.serving_compare is not None
    if comparing:
        if args.kv_budget_trace not in (None,"observe"):
            p.error("006k uses observe-only native sizing in both arms")
        args.kv_budget_trace="observe"
        if h4r:
            if (any((args.sample_image,args.sample_rebind,args.wide_capture,args.wide_rebind,
                     args.mtp_capture,args.mtp_rebind,args.wide_fast,args.ple_direct,
                     args.draft_role_selective,args.certification_cache)) or
                args.restore_io!="legacy" or args.verify_workers!=1 or
                args.selective_reader!="mmap"):
                p.error("H4R comparison must use the native loader without restore options")
        elif (args.restore_io!="direct4" or args.verify_workers!=4 or
              not args.draft_role_selective or args.certification_cache is None or
              args.wide_rebind is None or args.mtp_rebind is None):
            p.error("restore comparison requires full certified direct4 configuration")
    if args.kv_budget_trace is not None and not h4r and (args.restore_io!="direct4" or
        args.verify_workers!=4):
        p.error("KV budget trace requires direct4 and four-worker verification")
    if args.restore_io!="legacy" and (not args.draft_role_selective or
        args.certification_cache is None):
        p.error("direct4 requires complete 006g configuration and source certification")
    if args.verify_workers==4 and (args.restore_io!="direct4" or
        (not args.require_certification_cache_hit and args.kv_budget_trace is None)):
        p.error("parallel verification requires direct4 and a certified cache hit")
    # For the two trace arms only, a certificate miss performs the same full
    # source proof as a serial seed. Do not need an additional seed start.
    if args.certification_cache is not None and not args.draft_role_selective:
        p.error("--certification-cache requires --draft-role-selective")
    if args.require_certification_cache_hit and args.certification_cache is None:
        p.error("--require-certification-cache-hit requires --certification-cache")
    if args.draft_role_selective and args.mtp_rebind is None:
        p.error("--draft-role-selective requires --mtp-rebind")
    if args.mtp_rebind is not None and not args.ple_direct:
        p.error("--mtp-rebind requires --ple-direct")
    if args.ple_direct and (not args.wide_fast or args.selective_reader!="mmap"):
        p.error("--ple-direct requires --wide-fast and --selective-reader mmap")
    if args.selective_reader != "mmap" and not args.wide_fast:
        p.error("--selective-reader readinto requires --wide-fast")
    if args.wide_fast and args.wide_rebind is None:
        p.error("--wide-fast requires --wide-rebind")
    fast = args.wide_fast
    out = args.output_dir.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    wide = args.wide_capture or args.wide_rebind is not None
    rebind = args.sample_rebind is not None or args.wide_rebind is not None
    experiment = "006j-verify4" if args.verify_workers==4 else "006i-direct4" if args.restore_io=="direct4" else "006g-cert-reuse" if args.certification_cache is not None else "006f-draft-selective" if args.draft_role_selective else "006e-mtp-capture" if args.mtp_capture else "006e-mtp-rebind" if args.mtp_rebind is not None else "006d-ple-direct" if args.ple_direct else ("006c-wide-fast-readinto" if args.selective_reader=="readinto" else "006c-wide-fast") if fast else ("006c-wide-rebind" if rebind else "006c-wide-capture") if wide else "006c-pilot" if rebind else "006b-sample" if args.sample_image else "006a"
    if args.kv_budget_trace is not None:
        experiment="006j-r5-kv-"+args.kv_budget_trace
    role_schema = "kilovolt-sglang-mtp-image-1" if args.mtp_capture else "kilovolt-sglang-wide-1" if wide else "kilovolt-sglang-sample-rebind-1" if rebind else "kilovolt-sglang-storage-sample-1" if args.sample_image else "kilovolt-sglang-inventory-0"
    if comparing:
        from benchmarks import sglang_serving_compare as comparison
        experiment="006k-"+args.serving_compare
        if h4r:
            role_schema=comparison.SCHEMA
    status = {"experiment": experiment, "status": "failed", "capture_boundary": "ModelRunner.load_model return, after H4R reclaim, before subsequent runtime setup"}
    if comparing:
        status["comparison_arm"]=args.serving_compare
    if args.state_audit:
        status["experiment"]="006l-"+args.serving_compare
        experiment=status["experiment"]
        status["state_audit_enabled"]=True
    if args.residual_image is not None:
        experiment=status["experiment"]="006m-residual" if args.state_audit else "006n-residual"
    if args.quality_diagnostics:
        from benchmarks import sglang_quality_diagnostics as quality
        experiment=status["experiment"]="006o-"+("residual" if args.residual_image is not None else "baseline")
    cid = None
    experiment_start = time.monotonic()
    try:
        active = docker("ps", "--format", "{{.Names}}").splitlines()
        if any(n == "light-qwen4-35b-fp8" or n.startswith("kilovolt-00") for n in active):
            raise RuntimeError("Qwen4 or KILOVOLT experiment already running; stop it normally before running this probe")
        if available_gib() < 105:
            raise RuntimeError("need >=105 GiB MemAvailable; no workloads were stopped")
        ref = json.loads(docker("inspect", args.reference_container))[0]
        if ref["Image"] != IMAGE:
            raise RuntimeError("reference image mismatch")
        if comparing and ref["State"]["Running"]:
            raise RuntimeError("comparison requires stopped reference container")
        cmd = ref["Config"]["Cmd"]
        expected = {"--model-path": "/weights", "--context-length": "524288",
                    "--max-running-requests": "11", "--max-total-tokens": "5799936",
                    "--speculative-algorithm": "NEXTN", "--tp": "1",
                    "--mem-fraction-static": "0.875", "--port": "18977"}
        for key, val in expected.items():
            if cmd.count(key) != 1 or cmd[cmd.index(key)+1] != val:
                raise RuntimeError("reference command mismatch: " + key)
        for key in ("--weight-loader-disable-mmap", "--model-loader-extra-config", "--random-seed"):
            if key in cmd:
                raise RuntimeError("conflicting reference argument: " + key)
        weights = args.weights.resolve(strict=True)
        shards = sorted(weights.glob("*.safetensors"))
        if len(shards) != 33 or sum(x.stat().st_size for x in shards) != 60165780266 or not (weights / "config.json").is_file():
            raise RuntimeError("checkpoint structure mismatch")
        status.update(image=IMAGE, checkpoint_bytes=sum(x.stat().st_size for x in shards),
                      shard_count=len(shards), config_sha256=digest((weights / "config.json").read_bytes()))
        image_mounts = []
        residual_manifest=residual_sha=residual_before=residual_root=None
        if args.residual_image is not None:
            from benchmarks import sglang_residual_image as residual
            residual_root=args.residual_image.resolve(strict=True)
            residual_manifest,residual_sha,residual_before=residual.validate_pack(residual_root,weights)
            if not args.state_audit or args.quality_diagnostics:
                residual.qualified(residual_manifest,residual_sha)
            status["residual_image"]={k:residual_manifest[k] for k in (
                "selected_keys","selected_bytes","remaining_keys","remaining_bytes")}
            status["residual_image"].update(manifest_sha256=residual_sha,
                ignored_keys=residual.IGNORED_KEYS,ignored_bytes=residual.IGNORED_BYTES)
            image_mounts += ["--env","KILOVOLT_RESIDUAL_IMAGE=1",
                             "--env","KILOVOLT_RESIDUAL_SHA256="+residual_sha,
                             "--mount",f"type=bind,src={residual_root},dst=/kilovolt-residual,readonly"]
        status["restore_io"]=args.restore_io
        status["verify_workers"]=args.verify_workers
        cached=cache_identity=None
        if args.certification_cache is not None:
            from benchmarks import sglang_certification_cache as cert_cache
            cache_started=time.monotonic()
            cache_identity=cert_cache.identity(weights,args.wide_rebind,args.mtp_rebind,
                                               IMAGE,[*cmd,"--random-seed","42",
                                                      "--model-loader-extra-config",EXTRA,
                                                      "--weight-loader-disable-mmap"],docker=docker)
            cached=cert_cache.read(args.certification_cache,cache_identity)
            if args.require_certification_cache_hit and cached is None:
                raise RuntimeError("expected certification cache hit")
            status["certification_cache"]={
                "mode":"hit" if cached is not None else "miss",
                "identity_sha256":cert_cache.canonical(cache_identity),
                "scope":"trusted local files; stat guards plus unchanged restore/live-byte checks",
                "image_stat_method":cache_identity["image_stat_method"],
                "input_files":len(cache_identity["inputs"]),
                "lookup_seconds":time.monotonic()-cache_started}
            if cached is not None:
                status["certification_cache"]["original_seconds"]={
                    "fingerprint":cached["fingerprint"]["fingerprint_seconds"],
                    "wide_audit":cached["audit"]["audit_seconds"],
                    "ple_audit":cached["audit"]["ple_certification"]["seconds"]}
            print("KILOVOLT_CERTIFICATION_CACHE",json.dumps(status["certification_cache"]),flush=True)
        checkpoint_files = checkpoint_before = None
        mtp_manifest_sha=None
        if args.mtp_capture:
            import shutil
            from benchmarks.sglang_wide_fast import checkpoint_fingerprint
            if status["config_sha256"]!="fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f":
                raise RuntimeError("MTP checkpoint config mismatch")
            if shutil.disk_usage(out).free<3*1024**3:
                raise RuntimeError("MTP capture needs 3 GiB free")
            checkpoint_files,checkpoint_before,fingerprint=checkpoint_fingerprint(weights)
            status["checkpoint_preflight"]=fingerprint
        if wide:
            import shutil
            from benchmarks.sglang_wide_storage import validate_index, TOTAL_BYTES
            if status["config_sha256"] != "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f":
                raise RuntimeError("wide checkpoint config mismatch")
            if args.wide_capture:
                if shutil.disk_usage(out).free < 36 * 1024**3:
                    raise RuntimeError("wide capture needs at least 36 GiB free")
                image_mounts += ["--env", "KILOVOLT_WIDE_MODE=capture"]
            else:
                prior = args.wide_rebind.resolve(strict=True)
                report = json.loads((prior / "summary.json").read_text())
                target = report["target"]
                if (report["experiment"] != "006c-wide-capture" or
                    report["status"] != "completed" or target["status"] != "captured" or
                    report["image"] != IMAGE or report["config_sha256"] != status["config_sha256"] or
                    target["payload_bytes"] != TOTAL_BYTES):
                    raise RuntimeError("incompatible wide capture report")
                index_digest = validate_index(target["index"])
                if index_digest != target["index_sha256"]:
                    raise RuntimeError("wide capture index digest mismatch")
                image_mounts += ["--env", "KILOVOLT_WIDE_MODE=rebind",
                                 "--env", "KILOVOLT_WIDE_INDEX_SHA256=" + index_digest,
                                 "--mount", f"type=bind,src={prior / 'wide-image'},dst=/kilovolt-wide,readonly"]
                status["wide_index_sha256"] = index_digest
                if fast:
                    status["selective_reader"]=args.selective_reader
                    image_mounts += ["--env","KILOVOLT_SELECTIVE_READER="+args.selective_reader,
                                     "--env","KILOVOLT_PLE_DIRECT="+("1" if args.ple_direct else "0"),
                                     "--env","KILOVOLT_RESTORE_IO="+args.restore_io,
                                     "--env","KILOVOLT_VERIFY_WORKERS="+str(args.verify_workers)]
                    status["ple_direct"]=args.ple_direct
                    from benchmarks.sglang_wide_fast import INDEX_SHA256, checkpoint_fingerprint
                    if index_digest != INDEX_SHA256:
                        raise RuntimeError("fast experiment requires the exact verified 006c-wide image")
                    if cached is None:
                        print("KILOVOLT_FAST_CHECKPOINT_FINGERPRINT_BEGIN", flush=True)
                        checkpoint_files, checkpoint_before, fingerprint = checkpoint_fingerprint(weights)
                    else:
                        from benchmarks.sglang_wide_fast import file_signatures
                        checkpoint_files=[weights/"config.json",*shards]
                        checkpoint_before=file_signatures(checkpoint_files)
                        fingerprint,_,_=cert_cache.reused_proof(cached)
                    status["checkpoint_preflight"] = fingerprint
                    print("KILOVOLT_FAST_CHECKPOINT_FINGERPRINT", json.dumps(fingerprint), flush=True)
        if args.mtp_rebind is not None:
            from benchmarks.sglang_mtp_image import canonical, TOTAL_BYTES as MTP_BYTES, SOURCE_KEYS as MTP_KEYS
            prior=args.mtp_rebind.resolve(strict=True)
            old=json.loads((prior/"summary.json").read_text())
            draft=old["draft"]
            mtp_manifest_sha=canonical(draft["manifest"])
            if (old["experiment"]!="006e-mtp-capture" or old["status"]!="completed"
                or old["image"]!=IMAGE or old["config_sha256"]!=status["config_sha256"]
                or old["checkpoint_preflight"]["checkpoint_sha256"]!=status["checkpoint_preflight"]["checkpoint_sha256"]
                or not old["checkpoint_stat_guard_passed"]
                or draft["status"]!="captured" or draft["payload_bytes"]!=MTP_BYTES
                or draft["source_checks"]!=MTP_KEYS or mtp_manifest_sha!=draft["manifest_sha256"]):
                raise RuntimeError("incompatible MTP capture report")
            image_mounts += ["--env","KILOVOLT_MTP_MODE=rebind",
                             "--env","KILOVOLT_MTP_MANIFEST_SHA256="+mtp_manifest_sha,
                             "--mount",f"type=bind,src={prior / 'mtp-image'},dst=/kilovolt-mtp,readonly"]
            status["mtp_manifest_sha256"]=mtp_manifest_sha
            if args.draft_role_selective:
                image_mounts += ["--env","KILOVOLT_DRAFT_ROLE_SELECTIVE=1"]
                status["draft_role_selective"]=True
        if rebind and not wide:
            from benchmarks.sglang_sample_rebind import check_manifest
            prior = args.sample_rebind.resolve(strict=True)
            report = json.loads((prior / "summary.json").read_text())
            if (report["status"] != "completed" or report["image"] != IMAGE or
                report["config_sha256"] != status["config_sha256"] or
                report["restore"]["verified_bytes"] != 872939712 or
                report["restore"]["status"] != "completed"):
                raise RuntimeError("incompatible sample report")
            check_manifest(report["target"]["manifest"])
            image_mounts = ["--mount", f"type=bind,src={prior / 'sample-image'},dst=/kilovolt-sample,readonly"]
            status["sample_manifest_verified"] = True
        if args.sample_image:
            import shutil
            if shutil.disk_usage(out).free < 3 * 1024**3:
                raise RuntimeError("need 3 GiB free for bounded sample and safety margin")
            if status["config_sha256"] != "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f":
                raise RuntimeError("sample checkpoint config mismatch")
        with tempfile.TemporaryDirectory(prefix="kilovolt-" + experiment + "-") as tmp:
            tmp = pathlib.Path(tmp)
            mounts, hashes, notes = prepare(IMAGE, tmp, rebind=rebind, fast=fast)
            status["patched_source_sha256"] = hashes
            status["engine_source_notes"] = notes
            probe_dir = tmp / "probe"
            probe_dir.mkdir()
            if args.kv_budget_trace is not None:
                from benchmarks import sglang_kv_budget_trace as kv_trace
                extra_mounts,extra_hashes,source=kv_trace.prepare_native(
                    docker,IMAGE,ROOT,tmp/"kv-budget-native")
                mounts.extend(extra_mounts)
                hashes.update(extra_hashes)
                payload=pathlib.Path(kv_trace.__file__).read_bytes()
                (probe_dir/"kv_budget_trace.py").write_bytes(payload)
                status["kv_budget_trace_sha256"]=digest(payload)
                status["kv_budget_trace_mode"]=args.kv_budget_trace
                (out/"kv-budget-source.json").write_text(
                    json.dumps(source,indent=2)+"\n")
                image_mounts += ["--env","KILOVOLT_KV_BUDGET_TRACE="+args.kv_budget_trace]
            probe = pathlib.Path(__file__).with_name("sglang_mtp_image.py" if args.mtp_capture else "sglang_wide_fast.py" if fast else "sglang_wide_storage.py" if wide else "sglang_sample_rebind.py" if rebind else "sglang_storage_sample.py" if args.sample_image else "sglang_inventory_probe.py")
            if args.residual_image is not None:
                payload=pathlib.Path(residual.__file__).read_bytes()
                (probe_dir/"residual_image.py").write_bytes(payload)
                status["residual_image_source_sha256"]=digest(payload)
            if args.state_audit:
                from benchmarks import sglang_state_audit as state_audit
                payload=pathlib.Path(state_audit.__file__).read_bytes()
                (probe_dir/"state_audit.py").write_bytes(payload)
                status["state_audit_sha256"]=digest(payload)
                payload=pathlib.Path(__file__).with_name("sglang_inventory_probe.py").read_bytes()
                (probe_dir/"state_inventory.py").write_bytes(payload)
                status["state_inventory_sha256"]=digest(payload)
                image_mounts += ["--env","KILOVOLT_STATE_AUDIT=1"]
            if comparing:
                payload=pathlib.Path(comparison.__file__).read_bytes()
                (probe_dir/"serving_compare.py").write_bytes(payload)
                status["serving_comparison_sha256"]=digest(payload)
                if h4r:
                    probe=pathlib.Path(comparison.__file__)
            if args.quality_diagnostics:
                payload=pathlib.Path(quality.__file__).read_bytes()
                (probe_dir/"quality_diagnostics.py").write_bytes(payload)
                status["quality_diagnostics_sha256"]=digest(payload)
            if wide:
                pilot = pathlib.Path(__file__).with_name("sglang_sample_rebind.py")
                (probe_dir / "sample_rebind.py").write_bytes(pilot.read_bytes())
                status["sample_rebind_sha256"] = digest(pilot.read_bytes())
            if rebind or wide or args.mtp_capture:
                sample_file = pathlib.Path(__file__).with_name("sglang_storage_sample.py")
                (probe_dir / "storage_sample.py").write_bytes(sample_file.read_bytes())
                status["storage_sample_sha256"] = digest(sample_file.read_bytes())
            (probe_dir / "inventory.py").write_bytes(probe.read_bytes())
            status["probe_sha256"] = digest(probe.read_bytes())
            if args.mtp_rebind is not None:
                mtp_file=pathlib.Path(__file__).with_name("sglang_mtp_image.py")
                payload=mtp_file.read_bytes()
                (probe_dir/"mtp_image.py").write_bytes(payload)
                status["mtp_probe_sha256"]=digest(payload)
                if args.draft_role_selective:
                    payload=pathlib.Path(__file__).with_name("sglang_draft_role.py").read_bytes()
                    (probe_dir/"draft_role.py").write_bytes(payload)
                    status["draft_role_source_sha256"]=digest(payload)
            if fast:
                wide_file = pathlib.Path(__file__).with_name("sglang_wide_storage.py")
                (probe_dir / "wide_storage.py").write_bytes(wide_file.read_bytes())
                if args.ple_direct:
                    ple_file=pathlib.Path(__file__).with_name("sglang_ple_direct.py")
                    payload=ple_file.read_bytes()
                    (probe_dir/"ple_direct.py").write_bytes(payload)
                    status["ple_direct_source_sha256"]=digest(payload)
                if args.restore_io=="direct4":
                    for source,dest in (("sglang_parallel_restore.py","parallel_restore.py"),
                                        ("io_profile.py","io_profile.py")):
                        payload=pathlib.Path(__file__).with_name(source).read_bytes()
                        (probe_dir/dest).write_bytes(payload)
                        status[dest+"_sha256"]=digest(payload)
                if args.verify_workers==4:
                    payload=pathlib.Path(__file__).with_name("sglang_parallel_verify.py").read_bytes()
                    (probe_dir/"parallel_verify.py").write_bytes(payload)
                    status["parallel_verify_sha256"]=digest(payload)
                package = probe_dir / "kilovolt"
                package.mkdir()
                source_package = pathlib.Path(__file__).resolve().parent.parent / "kilovolt"
                status["pipeline_sources_sha256"] = {}
                for name in ("__init__.py", "image.py", "stage_pipeline.py"):
                    payload = (source_package / name).read_bytes()
                    (package / name).write_bytes(payload)
                    status["pipeline_sources_sha256"][name] = digest(payload)
            cache = tmp / "cache"
            cache.mkdir(mode=0o777)
            cache.chmod(0o777)
            name = "kilovolt-" + experiment + "-" + uuid.uuid4().hex[:10]
            # Output must be writable by the image's configured user. For the
            # pinned image, inspect User rather than change permissions broadly.
            user = docker("image", "inspect", "--format", "{{.Config.User}}", IMAGE)
            if user not in ("", "root", "0", "0:0"):
                raise RuntimeError("non-root image user: output mount needs explicit ownership setup")
            if fast:
                from benchmarks.sglang_wide_fast import file_signatures
                audit_name = name + "-audit"
                print("KILOVOLT_FAST_SOURCE_CERTIFICATION_BEGIN", flush=True)
                try:
                    if cached is None:
                        audit_log = docker(
                            "run", "--rm", "--name", audit_name, "--pull=never", "--network", "none",
                            "--env", "CUDA_VISIBLE_DEVICES=", "--env", "NVIDIA_VISIBLE_DEVICES=void",
                            "--entrypoint", "python3", *image_mounts,
                            "--mount", f"type=bind,src={out},dst=/kilovolt-report",
                            "--mount", f"type=bind,src={weights},dst=/weights,readonly",
                            "--mount", f"type=bind,src={probe_dir},dst=/kilovolt-probe,readonly",
                            IMAGE, "-u", "/kilovolt-probe/inventory.py", "audit", timeout=args.timeout)
                        (out / "audit.log").write_text(audit_log + "\n")
                        lines = [x for x in audit_log.splitlines() if x.startswith("KILOVOLT_FAST_AUDIT ")]
                        if len(lines) != 1:
                            raise RuntimeError("missing source certification result")
                        audit = json.loads(lines[0].split(" ", 1)[1])
                    else:
                        _,audit,ple_certificate=cert_cache.reused_proof(cached)
                        (out/"ple-certification.json").write_text(json.dumps(ple_certificate,indent=2)+"\n")
                        (out/"audit.log").write_text("KILOVOLT_FAST_AUDIT_REUSED "+json.dumps(audit)+"\n")
                    if audit["status"] != "certified" or audit["verified_bytes"] != TOTAL_BYTES or audit["index_sha256"] != index_digest:
                        raise RuntimeError("source certification incomplete")
                    status["source_certification"] = audit
                    if args.selective_reader=="readinto":
                        from benchmarks.sglang_wide_fast import canonical_digest
                        stats=audit["retained_certification"]
                        cert=json.loads((out/"retained-certification.json").read_text())
                        if (stats["status"]!="certified" or stats["sha256"]!=canonical_digest(cert)
                            or stats["keys"]!=2590 or stats["shards"]!=23):
                            raise RuntimeError("retained native-source certification mismatch")
                        image_mounts += ["--env","KILOVOLT_RETAINED_CERT_SHA256="+stats["sha256"]]
                    if args.ple_direct:
                        from benchmarks.sglang_wide_fast import canonical_digest
                        stats=audit["ple_certification"]
                        cert=json.loads((out/"ple-certification.json").read_text())
                        if (stats["status"]!="certified" or stats["sha256"]!=canonical_digest(cert)
                            or stats["source_keys"]!=len(cert["entries"]) or stats["source_bytes"]!=cert["source_bytes"]):
                            raise RuntimeError("PLE source certification mismatch")
                        image_mounts += ["--env","KILOVOLT_PLE_CERT_SHA256="+stats["sha256"]]
                    print("KILOVOLT_FAST_SOURCE_CERTIFIED" if cached is None else "KILOVOLT_FAST_SOURCE_CERT_REUSED",
                          audit["verified_bytes"], audit["audit_seconds"], flush=True)
                except Exception as exc:
                    if not (out / "audit.log").exists():
                        (out / "audit.log").write_text(type(exc).__name__ + ": " + str(exc) + "\n")
                    raise
                finally:
                    if cached is None:
                        docker("rm", "-f", audit_name, check=False)
                if file_signatures(checkpoint_files) != checkpoint_before:
                    raise RuntimeError("checkpoint changed during certification")
                if available_gib() < 105:
                    raise RuntimeError("insufficient host memory after certification")
                if cache_identity is not None:
                    if cert_cache.identity(weights,args.wide_rebind,args.mtp_rebind,
                                           IMAGE,cache_identity["command"],docker=docker)!=cache_identity:
                        raise RuntimeError("certified inputs changed before serving")
                    status["certification_cache"]["preflight_wall_seconds"]=time.monotonic()-cache_started
            if comparing:
                # Identical full checkpoint read immediately before both arms.
                # Keep this separately timed; not part of ready time or cert-hit benefit.
                from benchmarks.sglang_wide_fast import checkpoint_fingerprint,file_signatures
                print("KILOVOLT_COMPARISON_WARM_SCAN_BEGIN",flush=True)
                files,signatures,pre_read=checkpoint_fingerprint(weights)
                if checkpoint_before is not None and signatures!=checkpoint_before:
                    raise RuntimeError("checkpoint changed before comparison warm scan")
                checkpoint_files,checkpoint_before=files,signatures
                status["comparison_warm_scan"]=pre_read
                print("KILOVOLT_COMPARISON_WARM_SCAN",json.dumps(pre_read),flush=True)
                if available_gib()<105:
                    raise RuntimeError("insufficient host memory after comparison warm scan")
            if residual_root is not None and residual.signatures(residual_root)!=residual_before:
                raise RuntimeError("residual image changed before serving")
            t = time.monotonic()
            cid = docker(
                "create", "--name", name, "--pull=never", "--gpus", "all",
                "--network", "none", "--shm-size", "1g", *mounts, *image_mounts,
                "--mount", f"type=bind,src={weights},dst=/weights,readonly",
                "--mount", f"type=bind,src={cache},dst=/cache",
                "--mount", f"type=bind,src={probe_dir},dst=/kilovolt-probe,readonly",
                "--mount", f"type=bind,src={out},dst=/kilovolt-report",
                IMAGE, *cmd, "--random-seed", "42",
                "--model-loader-extra-config", EXTRA, "--weight-loader-disable-mmap",
            )
            try:
                docker("start", cid)
                last = -30
                while True:
                    elapsed = time.monotonic() - t
                    if all((out / (r + ".json")).is_file() for r in ("target", "draft")):
                        if not rebind and not comparing:
                            break
                        if "The server is fired up and ready to roll!" in docker("logs", cid):
                            status["server_ready_seconds"] = elapsed
                            break
                    if available_gib() < 3:
                        raise RuntimeError("low available host memory")
                    if elapsed > args.timeout:
                        raise RuntimeError("inventory timeout")
                    if docker("inspect", "--format", "{{.State.Running}}", cid) != "true":
                        raise RuntimeError("container exited before both inventories")
                    if elapsed - last >= 30:
                        print(experiment, round(elapsed, 1), "s; available GiB", round(available_gib(), 2), flush=True)
                        last = elapsed
                    time.sleep(1)
                for role in ("target", "draft"):
                    item = json.loads((out / (role + ".json")).read_text())
                    if item["role"] != role or item["schema"] != role_schema:
                        raise RuntimeError("invalid inventory role/schema")
                    status[role] = item["summary"]
                    print(role, json.dumps(item["summary"]), flush=True)
                status["capture_wall_seconds"] = time.monotonic()-t
                if rebind or comparing:
                    from benchmarks.sglang_sample_rebind import CLIENT
                    if status["target"]["status"] != ("native" if h4r else "verified"):
                        raise RuntimeError("target live verification incomplete")
                    log = docker("exec", cid, "python3", "-c", CLIENT, timeout=args.timeout)
                    (out / "client.log").write_text(log + "\n")
                    lines = [line for line in log.splitlines() if line.startswith("KILOVOLT_006C_CLIENT ")]
                    if len(lines) != 1:
                        raise RuntimeError("missing/duplicate pilot client result")
                    result = json.loads(lines[0].split(" ", 1)[1])
                    if result["status"] != "completed" or result["concurrent_requests"] != 11:
                        raise RuntimeError("incomplete smoke test")
                    status["client"] = result
                    (out / "client.json").write_text(json.dumps(result, indent=2) + "\n")
                    print(lines[0], flush=True)
                    if comparing and not args.state_audit and result["kv_capacity_gate"]:
                        print("KILOVOLT_SERVING_COMPARISON_BEGIN",flush=True)
                        log=docker("exec",cid,"python3","-u","/kilovolt-probe/serving_compare.py",
                                   timeout=args.timeout)
                        (out/"serving-comparison.log").write_text(log+"\n")
                        lines=[x for x in log.splitlines() if x.startswith(comparison.PREFIX)]
                        if len(lines)!=1:
                            raise RuntimeError("missing serving comparison result")
                        report=json.loads(lines[0][len(comparison.PREFIX):])
                        comparison.validate(report)
                        status["serving_comparison"]=report
                        (out/"serving-comparison.json").write_text(json.dumps(report,indent=2)+"\n")
                        print("KILOVOLT_SERVING_COMPARISON_COMPLETE",flush=True)
                    if args.quality_diagnostics and result["kv_capacity_gate"]:
                        print("KILOVOLT_QUALITY_DIAGNOSTICS_BEGIN",flush=True)
                        log=docker("exec",cid,"python3","-u","/kilovolt-probe/quality_diagnostics.py",
                                   timeout=args.timeout)
                        (out/"quality-diagnostics.log").write_text(log+"\n")
                        lines=[x for x in log.splitlines() if x.startswith(quality.PREFIX)]
                        if len(lines)!=1:
                            raise RuntimeError("missing quality diagnostic result")
                        report=json.loads(lines[0][len(quality.PREFIX):])
                        status["quality_diagnostics"]=report
                        (out/"quality-diagnostics.json").write_text(json.dumps(report,indent=2)+"\n")
                        quality.validate(report)
                        print("KILOVOLT_QUALITY_DIAGNOSTICS_COMPLETE",flush=True)
            finally:
                # Stop only our own container. Capture is intentionally not a
                # ready-server test; downstream initialization may have begun.
                try:
                    docker("stop", "-t", "2", cid, check=False, timeout=30)
                    logs = docker("logs", "--timestamps", cid, check=False, timeout=120)
                    (out / "server.log").write_text(logs + "\n", encoding="utf-8")
                finally:
                    docker("rm", "-f", cid)
                    cid = None
            if args.kv_budget_trace is not None:
                rows=kv_trace.collect((out/"server.log").read_text(encoding="utf-8"))
                status["kv_budget_trace"]=rows
                kv_trace.validate(rows,args.kv_budget_trace)
            if args.sample_image:
                # New CUDA process after removing the loading container; no
                # checkpoint mount or SGLang model is available to restore.
                name = "kilovolt-006b-restore-" + uuid.uuid4().hex[:10]
                if available_gib() < 5:
                    raise RuntimeError("insufficient available memory for sample restore")
                try:
                    log = docker(
                        "run", "--rm", "--name", name, "--pull=never", "--network", "none",
                        "--gpus", "all", "--entrypoint", "python3",
                        "--mount", f"type=bind,src={probe_dir},dst=/kilovolt-probe,readonly",
                        "--mount", f"type=bind,src={out / 'sample-image'},dst=/image,readonly",
                        IMAGE, "-u", "/kilovolt-probe/inventory.py", "restore", "/image",
                        timeout=args.timeout,
                    )
                    (out / "restore.log").write_text(log + "\n")
                    lines = [line for line in log.splitlines() if line.startswith("KILOVOLT_SAMPLE_RESTORE ")]
                    if len(lines) != 1:
                        raise RuntimeError("missing/duplicate restore result")
                    restored = json.loads(lines[0].split(" ", 1)[1])
                    if restored["status"] != "completed" or restored["verified_bytes"] != status["target"]["payload_bytes"]:
                        raise RuntimeError("incomplete restore")
                    (out / "restore.json").write_text(json.dumps(restored, indent=2) + "\n")
                    status["restore"] = restored
                    print(lines[0], flush=True)
                except Exception as exc:
                    if not (out / "restore.log").exists():
                        (out / "restore.log").write_text(type(exc).__name__ + ": " + str(exc) + "\n")
                    raise
                finally:
                    docker("rm", "-f", name, check=False)
            if fast:
                selective=status["target"]["selective"]
                if (selective["reader"]!=args.selective_reader or
                    len(selective["shard_materialization"])!=33):
                    raise RuntimeError("incomplete selective-reader profile")
                if args.selective_reader=="readinto":
                    retained=status["source_certification"]["retained_certification"]
                    if selective["direct_bytes_read"]!=retained["bytes"]:
                        raise RuntimeError("direct retained payload count mismatch")
                if args.ple_direct:
                    ple=status["target"]["ple"]
                    cert=status["source_certification"]["ple_certification"]
                    extra_keys=0 if residual_manifest is None else residual_manifest["selected_keys"]+residual.IGNORED_KEYS
                    extra_bytes=0 if residual_manifest is None else residual_manifest["selected_bytes"]+residual.IGNORED_BYTES
                    if (ple["status"]!="verified" or not ple["pinned"] or
                        not ple["native_storage_identity_preserved"] or
                        ple["logical_bytes_verified"]!=ple["binding"]["logical_bytes"] or
                        ple["binding"]["source_bytes_read"]!=cert["source_bytes"] or
                        ple["binding"]["source_keys"]!=cert["source_keys"] or
                        selective["omitted_keys"]!=61650+cert["source_keys"]+extra_keys or
                        selective["omitted_checkpoint_bytes"]!=33739902720+cert["source_bytes"]+extra_bytes):
                        raise RuntimeError("PLE restore verification incomplete")
                if args.restore_io=="direct4":
                    for metrics,size,n,edges in (
                        (status["target"]["binding"]["direct_io"],33739904640,280,497280),
                        (status["target"]["ple"]["binding"]["direct_io"],20480458752,128,540672),
                    ):
                        if (metrics["strategy"]!="direct4" or metrics["workers"]!=4 or
                            metrics["bytes"]!=size or metrics["checksums"]!=n or
                            metrics["direct_bytes"]!=size-edges or metrics["buffered_bytes"]!=edges):
                            raise RuntimeError("incomplete direct4 restore coverage")
                if args.restore_io=="direct4":
                    staging=status["target"]["verification_staging"]
                    if (staging["policy"]!="reuse-direct4-allocation-class" or
                        staging["workers"]!=args.verify_workers or
                        staging["logical_staging_bytes"]!=args.verify_workers*16777216 or
                        staging["request_bytes_per_worker"]!=
                            status["target"]["binding"]["direct_io"]["staging_limit_bytes"]//4):
                        raise RuntimeError("unexpected verification staging policy")
                if args.verify_workers==4:
                    for report,size,n in ((status["target"],33739904640,280),
                                          (status["target"]["ple"],20480458752,128)):
                        m=report["parallel_verification"]
                        if (report["verification_workers"]!=4 or m["strategy"]!="parallel4" or
                            m["workers"]!=4 or m["verified_bytes"]!=size or m["checksums"]!=n):
                            raise RuntimeError("incomplete parallel live verification")
                if file_signatures(checkpoint_files) != checkpoint_before:
                    raise RuntimeError("checkpoint changed during serving experiment")
                status["checkpoint_stat_guard_passed"] = True
            if args.mtp_capture:
                from benchmarks.sglang_wide_fast import file_signatures
                from benchmarks.sglang_mtp_image import TOTAL_BYTES as MTP_BYTES, SOURCE_KEYS as MTP_KEYS
                if file_signatures(checkpoint_files)!=checkpoint_before:
                    raise RuntimeError("checkpoint changed during MTP capture")
                if (status["draft"]["status"]!="captured" or
                    status["draft"]["payload_bytes"]!=MTP_BYTES or
                    status["draft"]["source_checks"]!=MTP_KEYS):
                    raise RuntimeError("incomplete MTP capture")
                status["checkpoint_stat_guard_passed"]=True
            if args.mtp_rebind is not None:
                from benchmarks.sglang_mtp_image import TOTAL_BYTES as MTP_BYTES, SOURCE_KEYS as MTP_KEYS
                d=status["draft"]
                expected_omission={"omitted_keys":MTP_KEYS,"omitted_checkpoint_bytes":MTP_BYTES}
                if args.draft_role_selective:
                    from benchmarks.sglang_draft_role import CHECKPOINT_KEYS, CHECKPOINT_PAYLOAD_BYTES, digest as role_digest
                    plan=d["role_plan"]
                    expected_omission={k:plan[k] for k in expected_omission}
                    if (not plan["mapper_equivalence"] or
                        plan["restored_expert_keys"]!=MTP_KEYS or plan["restored_expert_bytes"]!=MTP_BYTES or
                        plan["omitted_keys"]+plan["retained_keys"]!=CHECKPOINT_KEYS or
                        plan["omitted_checkpoint_bytes"]+plan["retained_bytes"]!=CHECKPOINT_PAYLOAD_BYTES or
                        plan["native_ignored_keys"]+MTP_KEYS!=plan["omitted_keys"] or
                        plan["native_ignored_bytes"]+MTP_BYTES!=plan["omitted_checkpoint_bytes"] or
                        d["role_stream"]!={"status":"verified","keys":plan["retained_keys"],
                                           "bytes":plan["retained_bytes"],"plan_sha256":role_digest(plan)} or
                        d["selective"]["materialized_bytes"]!=plan["retained_bytes"] or
                        len(d["selective"]["shard_materialization"])!=33):
                        raise RuntimeError("incomplete draft role selection")
                if (d["status"]!="verified" or d["verified_bytes"]!=MTP_BYTES
                    or d["source_checks"]!=MTP_KEYS or d["manifest_sha256"]!=mtp_manifest_sha
                    or not d["native_storage_identity_preserved"]
                    or d["omission"]!=expected_omission):
                    raise RuntimeError("incomplete MTP native restore")
            if comparing:
                if file_signatures(checkpoint_files)!=checkpoint_before:
                    raise RuntimeError("checkpoint changed during serving comparison")
                status["checkpoint_stat_guard_passed"]=True
                if not status["client"]["kv_capacity_gate"]:
                    raise RuntimeError("serving comparison failed full KV capacity gate")
                if args.state_audit:
                    status["state_audit"]={role:state_audit.read_report(out,role)["summary"]
                                           for role in ("target","draft")}
                    if not h4r:
                        plan=json.loads((out/"residual-source-plan.json").read_text())
                        expected_materialized=(plan["bytes"] if residual_manifest is None
                                               else residual_manifest["remaining_bytes"])
                        if (plan["status"]!="completed" or plan["keys"]!=2583 or
                            plan["bytes"]!=5936203514 or
                            expected_materialized!=status["target"]["selective"]["materialized_bytes"]):
                            raise RuntimeError("residual source plan incomplete")
                        if residual_manifest is not None:
                            if (sum(r["retained_keys"] for r in status["target"]["selective"]["shard_materialization"])
                                !=residual_manifest["remaining_keys"]):
                                raise RuntimeError("residual remaining key coverage")
                            if residual.signatures(residual_root)!=residual_before:
                                raise RuntimeError("residual image changed during serving")
                            status["residual_image"]["stat_guard_passed"]=True
                            status["residual_image"]["verification"]=residual.validate_final(
                                residual_root,out,residual_manifest,residual_sha)
                        status["residual_source_plan"]={k:plan[k] for k in ("status","keys","bytes","scope")}
                else:
                    comparison.validate(status["serving_comparison"])
                    if residual_manifest is not None:
                        selected=status["target"]["selective"]
                        if (selected["materialized_bytes"]!=residual_manifest["remaining_bytes"] or
                            sum(row["retained_keys"] for row in selected["shard_materialization"])
                                !=residual_manifest["remaining_keys"] or
                            residual.signatures(residual_root)!=residual_before):
                            raise RuntimeError("qualified residual coverage or input identity changed")
                        binding=residual.validate_binding(out,residual_manifest,residual_sha)
                        live=json.loads((out/"residual-live.json").read_text())
                        residual.validate_selected(live,residual_manifest,residual_sha)
                        if live!=status["target"]["residual_live"]:
                            raise RuntimeError("residual live report mismatch")
                        status["residual_image"]["stat_guard_passed"]=True
                        status["residual_image"]["verification"]={
                            "status":"verified","binding":binding,"live":live,
                            "qualification":"exact 006m full-observed-state pack"}
            if cache_identity is not None:
                if cert_cache.identity(weights,args.wide_rebind,args.mtp_rebind,
                                       IMAGE,cache_identity["command"],docker=docker)!=cache_identity:
                    raise RuntimeError("certified inputs changed during serving")
                if not status["client"]["kv_capacity_gate"]:
                    raise RuntimeError("certification-cache experiment failed full KV capacity gate")
                status["certification_cache"]["input_stat_guard_passed"]=True
                if cached is None:
                    cert_cache.write(args.certification_cache,cache_identity,
                                     status["checkpoint_preflight"],status["source_certification"],
                                     json.loads((out/"ple-certification.json").read_text()))
                    status["certification_cache"]["published"]=True
                else:
                    status["certification_cache"]["published"]=False
            status.update(status="completed", wall_seconds=status["capture_wall_seconds"],
                          experiment_wall_seconds=time.monotonic()-experiment_start)
    except Exception as exc:
        status["error"] = type(exc).__name__ + ": " + str(exc)
        error_path = out / ("mtp-error.json" if args.mtp_capture else "wide-error.json" if wide else "sample-error.json")
        if (args.sample_image or wide or args.mtp_capture) and error_path.is_file():
            status["probe_error"] = json.loads(error_path.read_text())
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(status, indent=2) + "\n")
    print("EXPERIMENT_006G_CERT_REUSE_COMPLETED" if args.certification_cache is not None else "EXPERIMENT_006F_DRAFT_SELECTIVE_COMPLETED" if args.draft_role_selective else "EXPERIMENT_006E_MTP_CAPTURE_COMPLETED" if args.mtp_capture else "EXPERIMENT_006E_MTP_REBIND_COMPLETED" if args.mtp_rebind is not None else "EXPERIMENT_006D_PLE_DIRECT_COMPLETED" if args.ple_direct else "EXPERIMENT_006C_WIDE_FAST_COMPLETED" if fast else ("EXPERIMENT_006C_WIDE_REBIND_COMPLETED" if rebind else "EXPERIMENT_006C_WIDE_CAPTURE_COMPLETED") if wide else "EXPERIMENT_006C_PILOT_COMPLETED" if rebind else "EXPERIMENT_006B_SAMPLE_COMPLETED" if args.sample_image else "EXPERIMENT_006A_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
