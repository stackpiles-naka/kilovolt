# Benchmark protocol v0 (proposal)

## Measurement regimes

Measure independently: (A) cold local storage, (B) warm OS page cache, (C) explicit resident host cache, (D) GPU-resident weights. Cold means observed/controlled storage reads, not merely a new process. If the OS cannot safely establish cold state, label cache state unknown or use an isolated test environment. Do not evict global caches on a production host.

Compare within a regime using the same model revision, precision, hardware, engine/settings, requested context length, batch/concurrency, and input. Separate download/provisioning time. Record snapshot creation time, byte size, and amortization break-even.

## Time boundaries

Use monotonic wall-clock times from a supervising process. Record process launch, imports/context initialization, allocation, file read, transfers, conversions/repacking, binding, runtime/cache initialization, compilation/graph capture, API readiness, and first successful deterministic request/token. Some stages overlap: record durations and intervals, never sum overlapping intervals as total. Synchronize CUDA at necessary measurement boundaries and document synchronization overhead.

Primary outcomes: launch-to-ready, launch-to-first-token, weight-only load/restore, snapshot creation, observed bytes read and copied, peak host/device/physical memory, sustained prefill/decode tokens/s, and serving capacity.

## Experimental design

Record git SHA, model ID/revision and hashes, artifact digest/bytes, engine and flags, OS/kernel, CPU architecture, GPU identity/compute capability, driver/CUDA/toolkit, RAM/VRAM, storage/filesystem, cache-state procedure, thermal/power settings and run order. Remove usernames, private paths, serial numbers, credentials and network addresses from public reports.

At least five independent measured runs per condition for exploratory results (prefer 10 or more for publication); preserve every sample, median and range, and state uncertainty. Do not claim a precise p95 from five trials. Alternate order where practical. Report failures and OOMs without silently excluding them.

## Correctness and performance gates

For identical representations require byte-exact contents, expected aliasing, dtype, shape and strides. Compare logits with predeclared numeric tolerance, greedy outputs on fixed prompts, and a small task regression suite; hardware-dependent numeric differences must be distinguished from corruption. Check KV capacity, max context and concurrency under equivalent memory budgets. Declare a practical noninferiority margin for sustained throughput before comparison (initial proposed margin 2%, subject to baseline noise analysis).

## Reporting

Each run references experiment ID, configuration, raw timing samples and stage intervals; report status (success/failure/skipped), error, and caveats. Benchmark code and configuration are versioned. Store no weights or raw memory dumps in Git.
