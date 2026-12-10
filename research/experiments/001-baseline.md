# Experiment 001 — baseline and bottleneck decomposition

Status: initial reference harness implemented; GPU results pending (2026-12-10).

## Question
How much of startup time is actual storage I/O, transfer, weight conversion, or runtime initialization on the target systems?

## Reference v0
See [benchmark instructions](../../benchmarks/README.md). Qwen/Qwen2.5-1.5B-Instruct, BF16, batch one, Transformers, SDPA, fixed prompt. The default model fits the least-capacious target GPU if sufficient memory is free. Pin the resolved snapshot SHA across systems. Five fresh processes under explicitly pre-read (warm-attempted) conditions and independent buffered I/O / pageable / pinned transfer probes. No production cache eviction. Record the model-load aggregate, import and context initialization, launch-to-ready, first-token and decode throughput. The script reports failure status and keeps partial measurements.

## Follow-ups
The initial harness does not isolate allocation, file I/O, repacking, individual copies or CUDA Graph initialization inside an optimized inference engine; this requires instrumentation of its actual loader. Add controlled cold I/O on an isolated host, phase-level loader hooks, optimized-loader comparison, physical memory monitoring and serving capacity tests. Distinguish all cache regimes. Record unsupported paths instead of silently substituting them.

## Output
Sanitized JSON raw samples and summary with exact commands, environment and git SHA. Preserve failures. No GPU measurement has yet been performed.

## Exit gate
Reproducible decomposition and measured storage/device bandwidth ceiling on at least one target, followed by cross-platform replication before portability claims. Select Phase 2 implementation priorities from measured bottlenecks.
