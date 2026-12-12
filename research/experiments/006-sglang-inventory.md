# Experiment 006 — SGLang post-load memory image

2026-12-11. Starting point: [005g optimized conventional loader](../results/005g-dgx-spark.md), 48.77 s combined target/draft median, 176.78 s readiness median. This is a stronger baseline than default mmap. Production smoke startup is separately recorded [here](../results/005g-production.md).

## 006a: inventory before capture

One isolated fresh-container H4R start on the exact previously measured DGX Spark image and checkpoint structure. Insert a metadata-only hook at return from ModelRunner.load_model after allocator reclamation for both target and MTP draft. Record registered parameters, buffers (including nonpersistent), direct Tensor attributes, bounded built-in containers and direct quant-method attributes, tensor subclass/dtype/shape/stride/offset, CPU pin status, unique storage bytes, per-role object/storage alias groups, module aliases, observed contiguous coverage, opaque object diagnostics and source excerpts. Do not copy, hash or serialize the actual weights in this step. Storage IDs are local to a role; later sharing or rebinding, nested opaque objects, uninitialized bytes, noncontiguous storage, packed dtypes and custom tensor classes require explicit analysis. A contiguous coverage count is not an initialization or completeness proof.

The existing v0 format is insufficient for FP8 and arbitrary SGLang-specific state. Do not simply add new dtypes and declare restoration safe. The probe deliberately does not infer missing initialization contracts. The original model loader remains active, and downstream initialization is not skipped inside the hook. The supervisor stops only its own container after both reports; this is not an inference-readiness measurement. Logs and source excerpts stay local, under a private output directory; publish only sanitized summaries. Full input checkpoint content identity is not rehashed in this step; size/count/config SHA256 are checked and logged.

## Follow-on experiments

- 006b: identify exact initialization vs checkpoint conversion boundary, immutable regions, FP8 scales and packed MoE layouts, PLE CPU/pinned memory and target/draft sharing; define a versioned engine-specific manifest and bounded exact-byte hashing, excluding uninitialized data and opaque runtime handles.
- 006c: capture target native storage and restore in a new process using a compatible skeleton and explicit adapter. Compare storage/dtype/alias/stride and bytes after rebinding. Normal loading is the fallback.
- 006d: extend to draft and CPU/pinned state; explicitly verify cross-role aliases at their final sharing boundary. Do not persist raw pointers, GPU contexts, or KV cache.
- 006e: repeated fresh starts vs H4R (and default baseline where useful), controlled warm/unknown cache regimes, capture cost and image size, load/ready/TTFT, full byte and layout checks, meaningful quality tests and sustained throughput, 11-way concurrency and 5,799,936 KV capacity. Never trade precision or serving limits for startup speed without explicit separate experimental labeling.

Exploratory combined weight restore target <=15 s, stretch <=5 s in a suitably resident/warm regime; not a guarantee. Compare total actual ready time and include integrity validation in restore timings. H4R's prior capacity variability and non-deterministic inference are unresolved. No complete SGLang adapter or GPU validation yet.

## Run 006a

On the DGX Spark host, from repository root (stop the usual model normally first; the script refuses to stop production workloads):

```sh
python3 -m benchmarks.sglang_inventory \
  --reference-container light-qwen4-abl1d \
  --weights "$HOME/project-light-llm/models/qwen4-35b-a3b-fp8/local-ja-r2-fp8" \
  --output-dir local-results/006a-new
```

The local directory must be new. The host runner needs Docker and Python 3; the pinned container provides PyTorch and SGLang. Production configuration is not changed. This diagnostic intentionally does not pre-read all shards or benchmark loading speed. CPU tests exercise metadata aliases and patch anchors; the first GPU run is required to verify the real hook and model structures.

## 006a result and 006b preflight

[006a measurements](../results/006a-dgx-spark.md) confirm FP8, CPU-pinned storage and shared views. Before capturing payloads, inspect the exact engine's full weight-postprocessing contract and PreshardedModelLoader as an existing optimized-loader baseline. Run the metadata/source-only preflight in the pinned image with no GPU, no network, and no model mount:

```sh
docker run --rm --pull=never --network none -i --entrypoint python3 \
  sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec - \
  < benchmarks/sglang_restore_contract.py > local-results/006b-contract.json
```

Source hashes are verified; the output stays local. This is the first part of 006b, not a capture or restoration success. Check the final sharing boundary and full initialization before writing any image. The original 006a CPU CI passed; the new preflight tests are separate.

[006b contract findings and bounded sample experiment](006b-native-storage-contract.md): source preflight completed; next validate actual bytes and view aliases in a fresh process before full-model restoration.

## 006c expansion

[006c native binding pilot result and 006c-wide protocol](../results/006c-pilot-dgx-spark.md). Run `--wide-capture` on the isolated host harness, then `--wide-rebind <capture-report-directory>` using a new output directory. Requires 36 GiB disk free, captures 33.74 GB selected GPU storage and validates exact source bytes. PLE and MTP remain native. No weight payload should leave the host. Full wide GPU validation is pending.

## 006c-wide result and fast path

[Measured results and fast-path protocol](../results/006c-wide-dgx-spark.md). Wide image capture and serving restoration succeeded; KV capacity was 5,673,024 versus 5,799,936 requested. Reuse the exact verified capture with `--wide-rebind <capture-directory> --wide-fast`. CPU certification and full source fingerprint are separated from measured startup, followed by selective native loading and bounded native destination restore. Preserve one final device hash check. No new payload image needed. Report capacity gate and memory diagnostics explicitly; full model coverage and strict performance equivalence remain open.

## 006c-wide-fast result and retained-extent reader

[Results and next protocol](../results/006c-wide-fast-dgx-spark.md). Use the existing exact wide image with `--wide-rebind <capture-directory> --wide-fast --selective-reader readinto`. Additional native-source certification for retained mixed-shard tensors happens before timed startup, and each directly read retained tensor is SHA-256 checked. No new image is needed. Other shards and draft unchanged. The new mode is an experimental opt-in; default mmap selective reader remains available for comparison.

## 006d PLE direct protocol

[Readinto negative result and PLE protocol](../results/006c-wide-fast-readinto-dgx-spark.md). Run the existing isolated host harness with `--wide-rebind <capture-directory> --wide-fast --ple-direct` (selective mmap reader). Existing wide image is reused. The CPU preflight certifies PLE source extents; the native allocation is filled directly and logically verified again after native postprocessing. No new 20 GB payload file. Report exact logical coverage and capacity, not full-model restore or speedup. If validation fails, discard the experimental container and keep the previous successful mode.

## 006e MTP pilot

[006d results and next protocol](../results/006d-ple-direct-dgx-spark.md). Run `--mtp-capture` with the isolated H4R harness, then `--wide-rebind <wide-capture-directory> --wide-fast --ple-direct --mtp-rebind <mtp-capture-directory>` with separate output directories. The 805.50 MB draft image contains four source-proven expert Parameters only. Every other draft input and native processing remains unchanged. First GPU test pending; this is not a full-model snapshot or timing improvement claim.

## 006f draft role selection

Reuse completed 006c wide capture and 006e MTP capture; add `--draft-role-selective` to the 006e rebind command. See [006e result and 006f protocol](../results/006e-mtp-dgx-spark.md). The new filter omits only keys ignored by the pinned native draft loader plus the certified expert image subset. Actual mapper and native input stream gates must pass. GPU test pending. Native embedding remains loaded; no later alias assumption.

## 006g source certificate reuse

Run the 006f command with `--certification-cache <new-private-directory>/certificate.json` and then repeat in a fresh output directory with `--require-certification-cache-hit`. The seed uses complete existing preflight, publishes only after successful full-capacity smoke, and the hit still performs all selected-byte and live verification. Trusted local file identity (not adversarial integrity); changed inputs require a new full certification. See [006f results and 006g protocol](../results/006f-draft-selective-dgx-spark.md).


### 006g-r2: root-private image metadata correction

The first 006g attempt (revision 2b830b1ac556a066bd9c31896b910700ff3008c4; CPU CI 48776897266 passed) stopped on the host before fingerprinting, source certification or GPU loading: PermissionError while resolving wide-image/index.json. The wide capture creates its image root and layer directories as root with mode 0700, intentionally private. Host-only stat traversal was an integration assumption error, not an image or model failure. No timing or certification result was obtained.

Keep all image ownership and permissions unchanged. Use the exact pinned Docker image to stat the 83 image inputs through two read-only bind mounts, with root as the existing image owner, no GPU, no network, read-only root filesystem and dropped capabilities. The helper uses only Python stdlib metadata operations and rejects symlinks inside the image tree. The host still stats config/33 checkpoint shards and two capture summaries; validate exact ordered coverage of all 119 files and stable mount-root identities. Use the same helper before certification, before serving and after serving; include its time in experiment overhead. Bump the certificate schema to v2. Preserve full certification on miss, all payload SHA256/live byte validation on hit, capacity gate and fail-closed identity checks. Tests cover the actual helper on a synthetic private tree, replacement detection, symlink rejection and incomplete stat output. Actual Docker bind mount behavior on Spark remains to be validated. Reuse the existing wide and MTP images; no chmod/chown, new payload or production changes. Repeat miss/hit with a new private certificate.

## 006g-r2 outcome and 006h protocol

[Measured miss/hit and I/O profile protocol](../results/006g-cert-reuse-r2-dgx-spark.md). Certificate reuse passed, no production change. New independent `benchmarks/io_profile.py` runs in the same image without GPU, using read-only wide image, checkpoint and private completed certificate mounts. It profiles exact read+hash for the two major target payloads with 1/4 file workers and buffered/direct I/O, measures residency and process read_bytes, and writes a JSON report to stdout. Direct unsupported cases are explicitly reported. No global cache eviction; no speedup claim for GPU restore.

## 006i live parallel direct restore

[006h measurements and 006i protocol](../results/006h-io-profile-dgx-spark.md). Seed a new certificate on this revision, then compare cache-hit legacy and `--restore-io direct4` using the 006g harness. No changes to MTP, final verification or serving configuration. All direct/edge byte counts and full KV capacity must pass. First GPU integration pending.

## 006j parallel live verification

[006i measurements and 006j protocol](../results/006i-direct4-dgx-spark.md). Seed a new certificate with `--restore-io direct4` (full source proof on miss), compare cache hits with `--verify-workers 1` and `--verify-workers 4`. The latter preserves every live SHA256/metadata check and uses four bounded GPU readback buffers and PLE CPU hash workers. MTP unchanged; actual GPU validation pending. No model data or serving settings changed.

### 006j-r2: resume after serial capacity gate

[Initial attempt and retry protocol](../results/006j-attempt-dgx-spark.md). Seed passed; serial cache hit verified selected bytes but failed strict capacity (5,765,248 rather than 5,799,936); parallel4 did not start. Reuse the completed certificate on the exact tested runtime revision. Run both comparison arms independently, retain exit status and server log, keep all gates. No code change pending the actual parallel test or a repeated native capacity shortfall.

### 006j-r3: reuse readback allocation size class

[006j-r2 measurements and protocol](../results/006j-r2-dgx-spark.md). All parallel live hashes passed, target verification 22.38 to 5.71 s. Native profiler allocated 5,793,024 instead of 5,799,936. Reuse direct4 aligned staging allocation class in both verification modes; record actual cache growth. Inspect exact installed sizing source in a read-only CPU-only container. Reseed certificate due to runtime code change. No capacity override or inference change.

### 006j-r4: source-only KV sizing diagnosis

[006j-r3 measurements and diagnostic protocol](../results/006j-r3-dgx-spark.md). Staging cache growth zero in every trial; both cache-hit arms still failed native full-capacity gate. Inspect actual installed sizing source with the revised independent AST scanner and retain the old partial source report if available. No model startup, runtime code change, new certificate, or capacity override.

### 006j-r5: native sizing trace and idle reclaim

[006j-r4 source findings and protocol](../results/006j-r4-dgx-spark.md). Integrated CUDA availability is psutil MemAvailable. Observe exact native budget arithmetic and try normal idle-memory reclamation at the sizing boundary via `--kv-budget-trace observe` and `--kv-budget-trace reclaim`, direct4 and four verification workers. Two independent arms, full source proof on miss, strict capacity unchanged. No production or inference setting change.

### 006k: H4R vs restored serving comparison

[006j-r5 results and 006k protocol](../results/006j-r5-dgx-spark.md). Both trace arms passed full KV capacity; extra reclaim had only 7.59 MiB within-run MemAvailable benefit. Move to counterbalanced H4R/restored serving comparison with identical warm scan, observe-only sizing, fixed-input logprob alignment, three warmed batches at 1/11 concurrency and longer-input smoke. Retain all integrity/capacity gates and failures. No production changes.

### 006l: observed post-load state audit and residual source plan

[006k results and audit protocol](../results/006k-dgx-spark.md). Four capacity-qualified starts; 11.69% lower combined weight timer and 6.75% lower readiness median, near-baseline measured throughput, two varying fixed-input probes. Compare role-local observed logical tensor bytes/alias metadata and enumerate retained target source extents before further image expansion. Audit-only timing; native capacity and selected-byte proof unchanged.

### 006m: source-proven residual native-storage image

[006l exact observed state and 006m protocol](../results/006l-dgx-spark.md). All 1,494 observed slots and 62.803 GB role-local storage equal. Build compact four-part private residual image for 864 metadata candidates (4.479 GB), prove source digest against 006l native data, retain rejected/fused/derived-loading inputs, skip pinned target MTP ignores, bind native destinations via existing direct4 workers. Require full original state comparison and full KV capacity in one diagnostic start before performance evaluation.

### 006n: qualified residual serving comparison

[006m results and 006n protocol](../results/006m-dgx-spark.md). All 864 candidates passed; 154 residual keys / 545 MB remain. Exact audited pack may use mandatory four-worker live residual SHA-256 instead of all-state diagnostic audit. Run B-R-R-B under 006k matched warm-scan protocol, first baseline certificate miss and all later hits; report ready/weight, graph, quality and throughput separately. No graph or production changes.

### 006o: focused serving quality / throughput diagnostic

[006n results and 006o protocol](../results/006n-dgx-spark.md). Full integrity and capacity passes; faster load but 11-way throughput lower and probe 1 arm-associated greedy divergence. Two full-state audited starts, original probes, explicit idle cache flush/replay of affected probes and control, output top-k margin, repeated identical 11-way batch with output digests and available speculative/cache counters. Diagnose before altering graph/kernel settings.

### 006p: read-only graph startup contract

[006o results and next protocol](../results/006o-dgx-spark.md). Both state audits equal; repeated focused greedy choices match 36/36 and prior throughput decline not reproduced. Original probe discrepancy persists; production qualification remains open. Inspect exact installed graph persistence, GDN warmup and JIT cache contracts without GPU/model access. No serving-code or certificate identity change.
