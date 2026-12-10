# Research roadmap

Status as of 2026-12-10: Phase 0 design recorded. Phase 1 reference harness implemented; GPU measurements and controlled storage/loader comparisons pending. Phases 2–8 are proposals. See [Experiment 001](research/experiments/001-baseline.md).

| Phase | Deliverable | Exit evidence |
| --- | --- | --- |
| 0 | Scope, prior art, hypotheses and measurement protocol | Public research plan |
| 1 | Baseline I/O and engine startup profiler | Repeated cold/warm measurements; stage breakdown; hardware/software metadata |
| 2 | Reference capture/restore of immutable GPU tensors | Fresh-process restoration; byte-exact round trip; alias/stride tests; timings |
| 3 | Relocatable image + compatibility manifest | Validated bounds; corruption rejection; correct tensor rebinding; fallback |
| 4 | Batched and pipelined loading | Compare against fast baseline; measure staging memory and bandwidth |
| 5 | Unified-memory backend | Confirm mapping support; measure physical memory, faults, TTFT and sustained throughput |
| 6 | Heterogeneous GPU portability | Same canonical image across target GPUs where semantically compatible; test native variant reuse/fallback |
| 7 | Inference adapter and runtime caches | End-to-end readiness/TTFT comparison; correctness and concurrency gates |
| 8 | Broader comparisons and reproducibility | Engine baselines, limitations, scripts, complete results, technical report |

Start with a small dense model that fits all target devices, then larger dense/MoE models as hardware allows. Do not require a specific engine or a specific model architecture for the core format. Full-process snapshots and compression are optional later investigations, not prerequisites.

No fixed speedup target is asserted before baselines. Select a quantitative performance target after Phase 1; retain all baseline results.
