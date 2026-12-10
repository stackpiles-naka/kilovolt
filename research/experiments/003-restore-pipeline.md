# Experiment 003 — isolate and overlap restore bottlenecks

Status: proposed, not implemented or measured (2026-12-10).

## Motivation

[Experiment 002](../results/002-rtx3080ti.md) established bit-exact same-GPU restoration. Median restore 5.920 s vs conventional 6.550 s. The combined read/hash/copy stage (2.992 s) and meta skeleton (2.758 s) dominate. Allocation is only 0.064 s. Prioritize latency reductions in the dominant stages, while investigating excess CUDA allocator reservation and decode variation.

## Proposed ablation

Use the same captured representation and model revision, the same device, settings, pre-read attempts and fresh processes. Compare at least five alternating/rotated trials per condition, with a conventional baseline and reference v0.

1. Instrument serial reference: time file reading, SHA-256, H2D enqueue and synchronization/wait separately; report bytes/chunks and timing semantics. Keep checksums.
2. Verified double-buffered pinned staging: queue H2D transfers on a dedicated CUDA stream with buffer lifetime protected by events. Read/hash the next buffer while the previous DMA runs; synchronize before binding/exposure. Preserve per-block hashes, reject corruption, bound staging memory.
3. Overlap independent CPU/meta skeleton construction with storage loading, using explicit per-thread device context and safe exception handling. Measure both intervals and actual elapsed time, not their sum. Profile lazy imports and model construction separately before attempting a more invasive skeleton optimization.
4. Combined path. Keep a serial fallback and compare with reference v0. If reserved memory or throughput deteriorates, inspect allocation size classes, storage layout and workload variability before proposing arena changes.

All variants must keep bitwise storage/alias checks and fixed-prompt logits/generation regression. Measure peak allocated/reserved GPU and pinned host memory, image creation, verified restore, launch-to-ready, first token, decode throughput and each stage. Keep failed samples. No skipping integrity verification for speed. Use longer repeated decode probes and record resource conditions before making noninferiority claims. The 2 s restore goal is aspirational, not an exit gate for this experiment.

## Exit evidence

A reproducible bottleneck breakdown and matched ablation demonstrating which optimizations improve latency without correctness loss. Report negative results, throughput uncertainty, and memory costs. More complete quality/capacity, optimized-loader and cold-I/O comparisons remain later gates.
