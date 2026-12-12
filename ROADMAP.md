# Research roadmap

Status as of 2026-12-10: Phase 0 design recorded. Phase 1 initial [RTX 3080 Ti baseline](research/results/001-rtx3080ti.md) measured; controlled cold storage and optimized-loader comparisons remain open. Phase 2 initial [Experiment 002](research/results/002-rtx3080ti.md) same-GPU round trip passed; broader regression/performance/capacity and portability are open. [Experiment 003](research/results/003-rtx3080ti.md) optimization ablation passed all 25 trials, with 1.796x median model-load speedup in v3. [Experiment 004](research/experiments/004-verified-stage-pipeline.md) implements a verified read/hash/transfer pipeline with skeleton and allocator profiling; GPU validation pending, continuing early Phase 4 work. Phases 3–8 are not complete.

2026-12-11 update: [Experiment 005g](research/results/005g-dgx-spark.md) established a faster conventional SGLang baseline candidate on DGX Spark. Median target / combined weight loading speedups 7.07x / 5.14x; readiness 50.18% shorter. Strict serving-capacity and throughput/quality gates remain open. Use this comparison for upcoming engine-specific memory-image experiments; do not count it as completed Phase 5 or Phase 7 restoration work.

2026-12-11 follow-up: [production H4R startup](research/results/005g-production.md) succeeded with full reported KV capacity in one run; public announcement recorded. [Experiment 006](research/experiments/006-sglang-inventory.md) begins engine-specific storage inventory, not a restore implementation yet.

[006a inventory](research/results/006a-dgx-spark.md) completed: 62.80 GB per-role storage sum before cross-role deduplication, including 20.48 GB pinned host PLE. Native restore boundary, initialization and cross-role sharing remain open. Next: 006b exact installed-source contract preflight and a verified restore prototype.

[006b sample restore](research/results/006b-sample-r2-dgx-spark.md) completed: 872,939,712 bytes verified in 0.812 s timed standalone restore. Next: 006c native-model binding pilot; full SGLang restore not yet demonstrated.

[006c pilot](research/results/006c-pilot-dgx-spark.md) completed: 856.16 MB native CUDA binding, selected bytes and view graph verified, 14/14 inference requests completed and full reported KV capacity. Next expand to 40 MoE and 30 GDN layers; no full-image startup speed claim yet.

[006c wide](research/results/006c-wide-dgx-spark.md) verified 33.74 GB directly restored into SGLang, 14/14 smoke requests; KV capacity 97.81%, strict gate failed. Next optimize selective materialization, bounded I/O/hash/DMA pipeline, native destination reuse and final verification before expanding payload coverage.

[006c-wide-fast](research/results/006c-wide-fast-dgx-spark.md): 33.74 GB verified, restore/binding 18.75 s, full reported KV capacity restored in one smoke run. Combined weight timer 86.45 s; native loader remains a major measured stage. Next diagnostic: checked retained-extent reader and per-shard profile.

[006c readinto](research/results/006c-wide-fast-readinto-dgx-spark.md) verified selected bytes but slower startup and 99.75% capacity; do not adopt. Next: 006d logical PLE image into the native pinned allocation, retaining the prior successful selective mmap path.

[006d PLE direct](research/results/006d-ple-direct-dgx-spark.md) completed: 54.22 GB target directly verified including full pinned PLE, full KV capacity, 14/14 smoke requests; slower startup under different cache/swap conditions. Next: 006e verified native MTP expert capture/rebind, then remaining target and draft coverage.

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

After Experiment 001, an exploratory <=2 s weight-restore target was set for this small model. It is not yet achieved or guaranteed. Retain all baseline results.

[006e MTP expert pilot](research/results/006e-mtp-dgx-spark.md) completed: 55.03 GB cumulative direct restoration, full KV capacity and 14/14 smoke requests. Next: 006f exact native draft role selection; other residual weights and matched performance comparison remain open.

[006f draft role selection](research/results/006f-draft-selective-dgx-spark.md) passed: 98.11% less draft materialization, 1.22 s residual iterator, full KV capacity. Next: 006g explicit trusted-local certificate reuse, preserving restore/live byte checks, then remaining source/alias coverage and I/O optimization.

[006g-r2 certification reuse](research/results/006g-cert-reuse-r2-dgx-spark.md) completed: preflight 84.58 to 0.73 s, both full capacity and selected-byte verification. Next 006h: real-extent buffered/direct I/O profile; then optimize measured restore paths and complete remaining coverage.

[006h I/O profile](research/results/006h-io-profile-dgx-spark.md) passed all eight CPU-only cases; direct4 7.94 GB/s wide, 6.92 GB/s PLE with minimal new cache. Next 006i live integration with native destination writes, unchanged validation and capacity gates.

[006i direct4 live integration](research/results/006i-direct4-dgx-spark.md) passed: 38.62 s weight timer, 164.17 s ready, all selected bytes and full KV capacity. First run below historical H4R medians; comparative repeats pending. Next 006j: parallel full live verification, then residual coverage and performance/quality gates.

[006j-r5 native sizing trace](research/results/006j-r5-dgx-spark.md) completed: two four-worker restored starts at full KV capacity, ~5.7 s target verification and zero staging cache growth. Additional reclaim inconclusive. Next: 006k counterbalanced H4R vs image restore serving comparison; remaining residual weights, graph startup, broad accuracy and sustained throughput gates open.

[006k serving comparison](research/results/006k-dgx-spark.md) completed: all four starts at full KV capacity, observed median combined weight −11.69%, ready −6.75%, 11-way throughput +3.63%, single −1.64%; limited sample and differing cache states. Next 006l post-load state audit and residual source plan; no production adoption or quality equivalence claim.

[006l state audit](research/results/006l-dgx-spark.md) completed: target/draft 1,494 observed tensor slots, 62.803 GB role-local bytes, metadata/alias/digests all equal; full native KV. Next: 006m source-proven residual native-storage image pilot, then fused residual/graph startup optimization. No broad runtime equivalence or production adoption claim.

[006m residual image](research/results/006m-dgx-spark.md) passed: all 864 candidates / 4.479 GB, 0.765 s direct restore, 154 residual target keys / 545 MB, full 006l observed state equality and full KV. Next 006n qualified non-diagnostic baseline vs residual comparison (mandatory live verification); then graph/JIT startup profiling and remaining fused residual decisions.

[006n](research/results/006n-dgx-spark.md) completed four integrity/capacity-qualified starts; hit-only weight -35.21%, ready -7.12%, 11-way throughput -8.98% and one arm-associated greedy difference. Production qualification remains open. Next 006o focused quality/throughput diagnostic; then graph/JIT cache profiling if regression explained. No performance or quality equivalence claim.

[006o](research/results/006o-dgx-spark.md) completed: exact observed state equality, 36/36 focused greedy match, 11-way median +2.49% (not a repeat of 006n regression); original probe discrepancy and runtime variability remain, production gates open. Next 006p installed graph/JIT persistence source contract, independent of final quality qualification.
