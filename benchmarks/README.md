# Experiment 001: reference baseline v0

This script is an initial measurement tool, not a complete Phase 1 result. It does not implement KILOVOLT restoration.

## Setup

Use Python 3.10+ with a working CUDA-enabled PyTorch installation suitable for your GPU/driver/OS. For DGX Spark use an NVIDIA-supported ARM64 environment; do not replace an existing working torch build. Install the benchmark dependencies in an isolated environment:

```sh
python -m pip install -r requirements-benchmark.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvidia-smi
```

The initial model is Qwen/Qwen2.5-1.5B-Instruct (BF16, approximately 3.09 GB of weights, Apache-2.0). Allow sufficient storage and free GPU memory. Do not run on an already serving GPU with insufficient headroom. No cache eviction, service restart, or driver configuration change is performed.

## Run

```sh
python -m benchmarks.baseline --device cuda:0 --trials 5 --cache-state warm --output local-results/experiment001.json
```

Select the desired CUDA-visible device; its index may differ from nvidia-smi under CUDA_VISIBLE_DEVICES. Download and revision resolution are outside startup timings. The report records the resolved model SHA and file SHA-256 digests. Replicate on other devices using `--revision <resolved SHA>`; use `--local-files-only` after the snapshot is cached.

For a first-start observation without explicit pre-reading:

```sh
python -m benchmarks.baseline --device cuda:0 --trials 1 --cache-state unknown --local-files-only --output local-results/experiment001-unknown.json
```

An unknown or newly downloaded cache state is **not cold storage**. A warm run explicitly reads the weight files before launching each fresh child; actual residency is not guaranteed. Linux process read_bytes deltas provide an additional indicator, not a full direct-I/O measurement. Genuine cold/direct storage measurement is deferred to an isolated follow-up (never flush system-wide caches on a production host).

## Measurements

- Process launch to model ready and first greedy token; startup stage wall times with CUDA synchronization.
- Transformers from_pretrained aggregate (not separate I/O, allocation, conversion and transfer timings).
- Fixed greedy prefill and 32 additional decode steps; record tokens/sec and generated IDs.
- Independent buffered file-read probe after the trials and pageable/pinned host-to-device copy probes using a bounded reused buffer.
- Device identity, CUDA/PyTorch/engine versions, model revision, hashes and allocator peak counters.
- Raw per-trial timings and median/range; partial reports survive worker failures and the command exits nonzero.

This is batch size one, not a server or CUDA graph benchmark. Full stage decomposition, controlled cold I/O, optimized-loader comparisons and concurrency tests remain to be implemented. Review reports for secrets before publishing; output files under local-results are ignored by Git.

## CPU-only tests

```sh
python -m unittest discover -s tests -v
```

No GPU or model download is required for these tests.

## Experiment 002 — capture / restore reference

Run in the same CUDA-enabled Python environment as Experiment 001. Use the original model revision (default), and enough free local disk for approximately 3.1 GB of image data in addition to the cached checkpoint. The image directory must be new on every run. CPU tests include the actual storage/view round trip using a meta-device skeleton, both in the benchmark environment and the single Ubuntu CPU-PyTorch CI job.

```sh
python -m unittest discover -s tests -v
python -m benchmarks.restore --device cuda:1 --local-files-only --trials 5 --image-dir artifacts/experiment002-rtx3080ti --output local-results/experiment002-rtx3080ti.json
```

Use the actual CUDA-visible device index. Omit --local-files-only only if the pinned model is not cached. On failure, retain the report and use a different image directory for a retry. The reference captures immutable model storage (including RoPE buffers), not process state, and restores without opening checkpoint weight files in the restore worker. The supervisor resolves the local checkpoint to run the conventional comparison. Full image hashes are checked during restore, and actual bound storage is checked after inference. Both conditions use fresh processes and alternating order with pre-read attempts; no system-wide cache eviction. Capture time is separate; verification after inference is not part of ready/TTFT. The image is local only and must not be committed.

See [Experiment 002](../research/experiments/002-restore-v0.md) for scope and limitations.

## Experiment 003 — pipeline ablation

Use the same CUDA Python environment and pinned model revision. A fresh image directory is required. The harness captures once, then rotates five variants through five positions per round: conventional, instrumented serial v0, double-buffered v1, overlapping skeleton v2, combined v3. The default is five rounds, with 128 additional greedy decode tokens per worker. Each trial is a fresh process; full hash validation and bound GPU readback remain mandatory.

```sh
python -m unittest discover -s tests -v
python -m benchmarks.pipeline --device cuda:1 --local-files-only --trials 5 --decode-tokens 128 --image-dir artifacts/experiment003-new --output local-results/experiment003-rtx3080ti.json
```

Use `--variants v0 v1 v2 v3` or `--trials 1` for diagnosis only, not the full comparison. CPU tests exercise both host paths and overlapping orchestration, but do not validate CUDA event/DMA behavior. The GPU run provides this validation. The report includes serial/overlapped stage intervals, CPU-side read/hash/submit/wait timing, actual bytes, bounded staging size, allocator peaks, endpoint GPU telemetry and matched-round comparisons. Do not add overlapping intervals or treat enqueue timing as DMA duration. The conventional and v0 comparison remains necessary because instrumentation itself may alter timing.

See [Experiment 003](../research/experiments/003-restore-pipeline.md).

## Experiment 004 — verified three-stage restore

Same pinned Qwen2 model and CUDA environment, one new shared image per run.

```sh
python -m unittest discover -s tests -v
python -m benchmarks.staged --device cuda:1 --local-files-only --trials 5 --decode-tokens 128 --chunk-mib 64 --staging-slots 4 --image-dir artifacts/experiment004-new --output local-results/experiment004-rtx3080ti.json
```

Five rotated rounds compare conventional Transformers, v3 (with the new skeleton profile), and independent reader/hash/DMA with one, two and four SHA-256 workers. The new paths use at most 4 x 64 MiB pinned staging by default (v3 uses 2 x 64 MiB); vary `--staging-slots` and `--chunk-mib` for separate diagnostics, with a 512 MiB maximum ring budget. Each original block's chunks are hashed in order by one worker. No skipped checks or changed image format. A transfer consumer waits for a CUDA event before releasing its slot; other host stages continue concurrently. Keep all failure reports.

Skeleton profiling separates configuration, lazy class import, meta-model construction and slot validation, within the timed load stage. Allocator profiles record aggregate current/small/large pool allocated/reserved/active/inactive-split bytes and segment counts. Hash-worker active/wait time sums may overlap and are not critical-path time. Endpoint GPU telemetry is not a sustained workload profile. No allocator repacking, skeleton bypass, serving-capacity or cold-storage claim in this experiment. CPU CI exercises round-trip, corruption and reader-failure cancellation, not actual CUDA DMA ordering.

[Experiment 004 design](../research/experiments/004-verified-stage-pipeline.md).

## Experiment 006a — SGLang metadata inventory (DGX Spark)

See [Experiment 006 plan and host command](../research/experiments/006-sglang-inventory.md). Uses a pinned image, temporary overlays and a fresh container; no weight payload is saved. Stop the normal Qwen4 model through its normal control path before running. The output directory must be new; raw local reports are not publication artifacts.
