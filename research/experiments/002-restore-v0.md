# Experiment 002 — post-load storage capture and fresh-process restore

Status: reference implementation, same-GPU feasibility validated (2026-12-10). See [RTX 3080 Ti results](../results/002-rtx3080ti.md). Phase 1 remains partially open; this experiment overlaps the first Phase 2 feasibility study. [Experiment 001 result](../results/001-rtx3080ti.md).

## Question
Can an initialized Qwen2.5-1.5B BF16 model's actual GPU storage be restored in a new process, with unchanged bytes, aliases, logits and generation, more quickly than the conventional loader?

## Design
One capture worker loads the conventional model, enumerates model-owned parameters, persistent/nonpersistent buffers and direct tensor attributes, saves fully covered unique storage blocks to an aligned binary payload, and records relative offsets, dtype, shape, stride, storage and object aliases. No pointer addresses are serialized. Uncovered storage is rejected rather than exporting slack. Capture runs before inference and terminates before any restore.

Restore uses a local meta-device Qwen2 skeleton, validates a versioned manifest and provenance, allocates one device storage per captured block, reads and verifies SHA-256 using a bounded pinned host staging buffer, then binds tensor views with their original storage offsets. CPU buffers, if any, retain their placement. No model checkpoint weights are loaded on the restore path. Runtime initialization still occurs; no CUDA contexts, graphs, arbitrary attributes nested in containers or request caches are serialized. Exact PyTorch/Transformers version match is required for this narrow adapter.

Five alternating-order fresh-process baseline/restore pairs, with explicit pre-read of each respective weight or image file. Capture is separate and not a baseline trial. Report process launch-to-ready, launch-to-first-token, aggregate loader/restore time, stage intervals, generation speed, allocator peaks, image bytes and creation time. Hash validation during image reading is included in restore time. Full readback of bound storage and logit checks occur after inference and are excluded from readiness/TTFT. Fixed prompt and 33 greedy tokens must agree; first-token logits must be finite and allclose (atol 0.05, rtol 0.01). This is an exploratory, narrow regression test, not a quality benchmark. Failures retain partial JSON and halt the run.

## Targets
RTX 3080 Ti first, same resolved model revision as Experiment 001. Exploratory target: conventional 6.255 s median load vs 2 s or less, but report measured ratios and do not classify a correct, slower prototype as a failed correctness experiment. No latency promise. A strict byte/alias gate precedes optimization. Later: contiguous arena, pipelined I/O, stronger optimized-loader baseline, controlled cold storage, broader model and GPU validation.

## Reproduce
See [benchmark instructions](../../benchmarks/README.md). Do not publish images or reference logits; publish sanitized report data. The v0 manifest is an experimental internal format, not stable or production hardened.
