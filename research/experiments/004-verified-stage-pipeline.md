# Experiment 004 — verified three-stage pipeline and skeleton profiling

Date: 2026-12-10. Status: first ablation implemented; GPU validation and measurements pending.

## Evidence and hypotheses

[Experiment 003](../results/003-rtx3080ti.md) measured 3.307 s median v3 restore against 5.940 s conventional load (1.796x). All 20 restores matched captured GPU storage and aliases. SHA-256 (1.790 s median) and file read (1.192 s) remain serial within the I/O producer; the overlapped meta skeleton takes 2.798 s. The data supports investigating both. One v3 run was below 3 s, but the median was not; the <=2 s median goal remains aspirational.

H1: independently scheduling reader, digest workers and transfer consumer can reduce the critical path, without removing any verified bytes. H2: the skeleton's cost is separable into config loading, lazy imports, instantiation and validation; identifying the dominant term permits targeted optimization. H3: reducing allocator reservation can improve memory headroom without compromising alias semantics or inference performance.

## Proposed ablations

- Reference: conventional Transformers and Experiment 003 v3, in fresh processes, same pinned Qwen2 revision, precision, prompt, decode length, cache regime and target GPU. Retain all variants and negative samples.
- Three-stage verified I/O: bounded ring of reusable pinned buffers; dedicated reader, digest worker and CUDA transfer consumer. Assign a block's ordered chunks to the same SHA-256 context; distinct blocks may be hashed concurrently, never combine independent chunk SHA-256 values as if they were the original digest. A block's verified digest must match before model exposure. All writes to a buffer wait until both digest access and DMA completion are finished; propagate failures, drain streams and join workers before release. If a buffer is transferred speculatively before its final block digest matches, never bind/expose on failure. Keep format v0 and full per-block digest checks.
- Sweep one/two/four hash workers and modest staging limits (e.g. 3–4 slots of 32–64 MiB, reporting actual bytes) as bounded diagnostic cases. Select promising configurations before full rotated trials. Account for shared bandwidth and diminishing returns, particularly when another GPU is active. No silent checksum skipping, weaker verification or wholesale unverified caching.
- Skeleton profile: measure config parse, lazy Qwen2 imports/class resolution, meta-device initialization and slot validation separately. Compare direct supported class construction versus AutoModel only if semantics and exact regression tests pass; do not move work outside the timed end-to-end boundary to claim a speedup.
- Allocator diagnosis: log allocated/reserved/live memory, allocation size classes and memory after loading. Arena packing is a separate candidate experiment; do not merge storage aliases or alter tensor offsets without updating compatibility and correctness checks. If needed, evaluate release of unused allocator caches separately, not as a hidden benchmark setting.
- Combine validated improvements only after measuring isolated effects. Use fresh processes and matched rounds, report full startup, first token, load time, checksummed bytes, memory peaks and sustained decode.

## Acceptance

Keep source/restore SHA-256 readback and alias/dtype/shape/stride checks, first-token logit tolerance and 129-token greedy regression, as in Experiment 003. Add concurrency/lifetime/corruption/failure-path tests. CPU CI cannot establish correctness of CUDA event ordering; require GPU validation. No measured performance result yet.

For a stronger performance assessment, use a controlled quiet-host run if feasible without disrupting ongoing work; otherwise preserve normal workload conditions, explicitly report other GPU/CPU activity and retain all trials. Add repeated longer decode probes, multiple prompts and capacity tests before claiming no regression. No stopping workloads or global cache eviction as part of the benchmark. The 2 s load target requires shortening or overlapping both I/O and skeleton construction; it is not a guaranteed outcome. Compare optimized loaders before asserting research novelty.

## Implementation and first run

Entry point: [benchmarks.staged](../../benchmarks/staged.py). Use [commands](../../benchmarks/README.md#experiment-004--verified-three-stage-restore). The first run compares baseline, profiled v3, stage1, stage2 and stage4 (five rotated rounds, 128 additional decode tokens). All restore variants profile the same Qwen2 lazy class import inside load time, then use the usual AutoModel constructor. No direct-class fast path yet.

One reader, one/two/four ordered SHA-256 workers, one transfer consumer, four reusable 64 MiB slots by default (v3 retains two slots); the consumer waits for its copy event while the other host stages run. Thread queues are bounded by acquired slots; on failure cancel, join and drain before releasing storage. Original format, byte verification and readback preserved. Hash-worker sums may overlap, and a single block remains sequential. Allocator counters diagnose the reserve overhead without changing the allocator. Separate ring-size sweeps, direct construction and allocator packing are deferred until measurements identify worthwhile changes.
