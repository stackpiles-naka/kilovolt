# Experiment 006n — qualified residual serving comparison

2026-12-12, revision `fa14d319519865eccd6e8ca01d491ea288c511ef`; CPU CI 48958787166 success. [Curated JSON](006n-dgx-spark.json). All four starts completed, exact log/summary target/draft/client and standalone serving/binding/live report agreement; aggregate matches execution. Same source certificate identity. 340 smoke/benchmark requests completed (85 per start). All full KV gates and restored-byte integrity gates passed. No runtime quality or throughput equivalence established.

| Metric | Baseline all (2) | Residual (2 hits) | Baseline hit (1) |
| --- | ---: | ---: | ---: |
| Ready s | 157.245 | 135.449 | 145.827 |
| Weight s | 45.577 | 22.929 | 35.391 |
| Target residual iterator s | 23.465 | 4.102 | 17.496 |
| Single output tok/s | 60.986 | 60.941 | 61.890 |
| 11-way output tok/s | 272.758 | 240.954 | 264.718 |
| Long batch s | 25.528 | 26.905 | 25.332 |
| Target verify CUDA graph s | 42.513 | 42.356 | 42.154 |

Hit-only ready 7.12% shorter and weight 35.21% shorter, target iterator 76.55% shorter; 11-way throughput 8.98% lower, single 1.53% lower, long wall 6.21% longer. All-start medians show larger startup improvement (seed miss confound) and 11-way decline of 11.66%. Not a statistically sufficient equivalence test. Matched full checkpoint warm scan took 26.54 s after initial 107.13 s certification miss and 63.71–65.12 s on hits; scan is outside ready timer and not needed for ordinary certified startup. Hit preflight ~1 s. Residual live verification took 0.490–0.492 s for all 864 / 4,478,788,576 B, restore ~0.80 s; all four group proofs match both trials. Full 5,799,936 KV tokens, 11 slots, 524,288 context, identical observed final allocations and zero process swap at native sizing. Actual 11-way decode logs show variable speculative acceptance and throughput; they are periodic samples, not per-request measurements.

## Quality anomaly and next diagnostic

229/254 scored tokens bitwise equal across all four trials; differences confined to probe indices 1 and 10 (zero-based). Baseline1 vs baseline2 mean absolute logprob difference 0.01839, residual1 vs residual2 0.00705; cross-arm 0.00918–0.01586, within observed baseline variation. Nevertheless all four cross-arm comparisons have exactly the same single greedy disagreement: index 1, baseline token 73478 vs residual token 271. Both same-arm pairs agree on all 12. This repeatable association must not be dismissed as harmless noise. No evidence yet that restored weights differ (006m observed equality and 006n selected live proof), but runtime state, cache/scheduling, numerical sensitivity, and effects of omitted loader callbacks remain hypotheses.

Target graph ~42–43 s, first batch tier ~35 s, GDN prewarm 9.5–10 s. Each server logs four TileLang data-race warnings; do not suppress or infer causation. Repeated compilation suggests an opportunity for safe kernel artifact reuse, not yet demonstrated. Defer graph optimization until quality and throughput investigated.

## 006o focused diagnostic

Use identical native settings, exact qualified residual pack, existing restoration guards, and full post-load audit in both starts (baseline then residual). Seed new certificate in baseline, require hit in residual. Compare observed target/draft manifests with each other (residual also checks native 006l evidence). Run original 12 fixed probes after smoke, then six repeats of affected indices 1, 10 and control 0, reversing order on alternate repetitions. Each fresh probe requires acknowledged flush of only the isolated server's prefix cache; immediately replay identical request, recording actual reported cache tokens when available. Request output top 5 candidates and margin, do not infer margin if unavailable. Top-logprob instrumentation may change execution path; original probes remain unchanged. Repeat the exact same 11-way prompt workload once for warmup and five measurements, flush before every batch, record output token hashes and available speculative acceptance/cache counters per request. No output-based correctness judgment from token IDs alone. Aggregation records differences, not an automatic equivalence pass. Two audited starts cannot estimate between-start variability, audit changes startup timing, and within-start samples are correlated. If the flush endpoint or top-logprob response differs in this pinned build, report the missing/failed observation explicitly. No production changes.
