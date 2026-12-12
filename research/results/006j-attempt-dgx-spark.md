# Experiment 006j — initial attempt, capacity gate stopped serial arm

2026-12-12. Revision `42dd8c9c8891428da227d4ac48c401cc5177419b`, CPU CI 48906147966 passed. [Curated data](006j-attempt-dgx-spark.json). Both target/draft/client JSON objects exactly match the corresponding execution log entries. The seed succeeded and published the private certificate. The serial cache-hit start reached readiness, verified all selected storage and completed 14/14 smoke requests, but the strict KV capacity gate rejected it. The enclosing shell stopped before the four-worker verification arm. Do not label this a parallel-verifier failure or a successful experiment.

| Metric | Seed (serial) | Cache-hit serial |
| --- | ---: | ---: |
| Full preflight | 110.293 s | 0.721 s |
| Wide bind | 4.880 s | 4.757 s |
| PLE restore | 3.213 s | 3.141 s |
| Wide live verification | 14.463 s | 14.180 s |
| PLE live verification | 8.238 s | 8.236 s |
| Native weight timer | 35.909 s | 34.432 s |
| Ready | 161.180 s | 158.363 s |
| KV capacity | 5,799,936 | 5,765,248 |
| Strict capacity gate | pass | fail |
| Host MemAvailable after draft reclaim (KiB) | 57,320,168 | 56,423,124 |

Capacity decreased 34,688 tokens (0.5981%). Both runs verified all 55,025,866,368 selected bytes with identical direct/edge coverage and native alias checks. They have identical final target/draft CUDA allocated/reserved/inactive counts and pinned allocator counters; both have zero sampled process swap. Draft-boundary MemAvailable is 876.02 MiB lower in the failed run. Host Cached and CUDA free bytes differ greatly due to reclaimable cache; do not identify the capacity cause from those values alone. The native allocator's exact limiting calculation needs its server log if the issue repeats. No evidence of a new persistent GPU allocation or a weight-integrity failure. Both use one verification worker, so the four-worker code has not run.

## 006j-r2: resume without re-certification

Keep the exact original runtime revision, pinned image, source images, existing completed seed certificate, serving arguments and full-capacity gate. Use new output directories; don't overwrite the seed or failed serial report. Run serial and parallel4 as independent phases, record each exit status and collect both summaries/logs even if either fails; a nonzero phase must remain a failed experiment. Log host memory and active container names before/after each run. No global cache eviction, no memory-fraction or token-limit adjustment, no automatic stopping of workloads. Full certification need not be repeated: the completed seed certificate is still subject to the existing identity and source guards and the resumed runs require a cache hit. If a guard fails, do not bypass it. Only compare capacity-qualified cache-hit trials as accepted results; diagnose any repeat shortfall using native server logs and memory snapshots. No production change, no new runtime code for this retry.
