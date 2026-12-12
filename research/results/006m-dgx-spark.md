# Experiment 006m — source-proven residual native image

2026-12-12, revision `98f8c5971d29214604684a5cac9832a12fd4502e`, CPU CI 48946948888 passed. [Curated JSON](006m-dgx-spark.json). Build, serving and full observed-state comparison completed. Verified the uploaded role manifests against the exact 006l native manifests: only summary.seconds differs; all tensor rows, digests, module/alias maps, opaque counts, null slots and issues match. Summary/binding and execution target/draft/client/build objects agree.

| Metric | 006l restore | 006m |
| --- | ---: | ---: |
| Target retained source keys | 2583 | 154 |
| Target retained source bytes | 5,936,203,514 | 545,275,162 |
| Target iterator elapsed (s) | 29.428 | 3.456 |
| Draft iterator elapsed (s) | 8.540 | 1.209 |
| Combined native weight timer (s) | 55.303 | 23.017 |
| Ready including diagnostic audit (s) | 194.811 | 200.952 |

All 864 candidate source extents (4,478,788,576 B) matched the native post-load digests; zero rejects. Target 1,565 MTP keys / 912,139,776 B omitted as native ignores. Remaining materialization 90.81% lower. Four compact parts 4,479,332,864 B on disk, build 46.739 s including 43.232 s fingerprint. Direct restore + SHA-256 + original GPU storage writes in 0.765 s, no change in allocated CUDA bytes; 864 checksums. Total direct restoration across role-local target wide, PLE, residual and draft MTP 59,504,654,944 B. All 1,494 observed slots / 62,803,266,002 B role-local storage match native (pre-sharing); target/draft final allocation identical to 006l. Both stat guards passed, certificate published, native sizing 5,892,480 before cap, actual 5,799,936 KV tokens / 11 slots / 524,288 context. 14/14 smoke requests.

The observed weight timer is encouraging but not a qualified speed comparison. Full diagnostic hash audit 26.806 s, cache conditions differ, first certificate preflight 73.191 s and warm scan 27.114 s outside ready timer. Ready was actually slower than 006l restore. Target verify CUDA graph 47.177 s, first graph tier ~38.87 s; FlashInfer GDN prewarm 10 s. TileLang compilation and data-race warnings appeared in the same stage in native 006l and restored runs; the warning is not established as the cause of any quality difference. Focus next on measuring ordinary startup, then JIT/graph stage profiling before attempting to optimize or persist graphs. Do not change graph tiers, KV capacity, quantization or engine kernels in the next comparison.

## 006n qualified residual A/B

Reuse the exact successful 006m pack (pinned manifest SHA, independently validated source signatures and metadata). No rebuild. Permit omission of the full diagnostic audit only for that exact qualified pack with a base source certificate hit. Add mandatory full live readback of all 864 new residual parameters after native postprocess: exact descriptors, whole unique native storage, SHA-256, per-group digest of canonical path/size/hash tuples, four bounded stages of the existing allocation class. No sampling or skipping restored-byte checks. Other wide/PLE/MTP proof and native sizing/smoke gates unchanged. Full observed-state audit remains available for new packs. Baseline: 006k restore path; residual: identical path plus 006m pack. Four starts B-R-R-B with 006k matched checkpoint warm scan and identical serving client. First baseline seeds a new code-bound certificate; three remaining starts require hits. Report all ready/weight medians and hit-only medians separately (only one baseline hit); no cold-start claim. Include preflight and warm scan separately, fixed-input logprobs, single/11-way throughput and long-input wall, graph and iterator timers. No production changes.
