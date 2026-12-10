# Experiment 003 — isolate and overlap restore bottlenecks

Status: RTX 3080 Ti GPU validation passed, all 25 trials. See [results](../results/003-rtx3080ti.md).

## Motivation

[Experiment 002](../results/002-rtx3080ti.md) established bit-exact same-GPU restoration. Median restore 5.920 s vs conventional 6.550 s. The combined read/hash/copy stage (2.992 s) and meta skeleton (2.758 s) dominate. Allocation is only 0.064 s. Prioritize latency reductions in the dominant stages, while investigating excess CUDA allocator reservation and decode variation.

## Implemented ablation

Use the same captured representation and model revision, the same device, settings, pre-read attempts and fresh processes. Compare at least five alternating/rotated trials per condition, with a conventional baseline and reference v0.

1. Instrument serial reference: time file reading, SHA-256, H2D enqueue and synchronization/wait separately; report bytes/chunks and timing semantics. Keep checksums.
2. Verified double-buffered pinned staging: queue H2D transfers on a dedicated CUDA stream with buffer lifetime protected by events. Read/hash the next buffer while the previous DMA runs; synchronize before binding/exposure. Preserve per-block hashes, reject corruption, bound staging memory.
3. Overlap independent CPU/meta skeleton construction with storage loading, using explicit per-thread device context and safe exception handling. Measure both intervals and actual elapsed time, not their sum. Profile lazy imports and model construction separately before attempting a more invasive skeleton optimization.
4. Combined path. Keep a serial fallback and compare with reference v0. If reserved memory or throughput deteriorates, inspect allocation size classes, storage layout and workload variability before proposing arena changes.

All variants must keep bitwise storage/alias checks and fixed-prompt logits/generation regression. Measure peak allocated/reserved GPU and pinned host memory, image creation, verified restore, launch-to-ready, first token, decode throughput and each stage. Keep failed samples. No skipping integrity verification for speed. Use longer repeated decode probes and record resource conditions before making noninferiority claims. The 2 s restore goal is aspirational, not an exit gate for this experiment.

## Exit evidence

A reproducible bottleneck breakdown and matched ablation demonstrating which optimizations improve latency without correctness loss. Report negative results, throughput uncertainty, and memory costs. More complete quality/capacity, optimized-loader and cold-I/O comparisons remain later gates.

## Run and interpretation

Entry point: [benchmarks.pipeline](../../benchmarks/pipeline.py). See [commands](../../benchmarks/README.md#experiment-003--pipeline-ablation). v0 preserves the v0 storage allocation/serial transfer design but adds timing instrumentation. v1 uses two bounded pinned buffers and CUDA events before buffer reuse; drains the stream even on checksum failure. v2 overlaps model skeleton construction with independent serial storage load on a separate host thread and explicit CUDA device context; v3 combines both. The original Experiment 002 driver remains available.

Five rotated rounds with conventional baseline and four restore variants, identical image and pre-read attempts, 128 additional greedy decode steps by default (129 tokens including prefill). Endpoint telemetry is not a thermal profile. The producer still reads and hashes serially, and wall intervals may overlap. CPU tests cover orchestration and CPU copy/checksum paths; CUDA DMA behavior requires real GPU results. See the measured results above; the combined v3 path was 1.796x faster in median model load than the matched conventional baseline.
