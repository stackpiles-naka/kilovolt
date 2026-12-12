# Experiment 006k — first matched-protocol serving comparison

2026-12-12. Revision `a261142d67187e430aac67b46df9aa58b03e23b0`; CPU CI 48929310863 passed. [Curated JSON](006k-dgx-spark.json). All four starts and aggregation exit 0. All target/draft/client records matched the execution log; recomputed the pairwise fixed-input statistics, and the aggregate JSON matches the log. Run order was restore1, h4r1, h4r2, restore2 (uploads were in a different order). Each qualified at 5,799,936 KV tokens, 11 slots, 524,288 context and FP4 KV. All 340 client requests completed (85/start).

| Metric | H4R median | Restore median | Restore vs H4R |
| --- | ---: | ---: | ---: |
| Native combined weight timer | 43.991 s | 38.846 s | −11.69% |
| Container create to ready | 179.456 s | 167.337 s | −6.75% |
| Single output throughput | 60.805 tok/s | 59.807 tok/s | −1.64% |
| 11-way output throughput | 254.912 tok/s | 264.167 tok/s | +3.63% |
| 11 × ~8.4k prompt wall | 29.432 s | 27.247 s | −7.43% |

| Order | Weight s | Ready s | Warm scan s | Certification s | Profiled tokens | 1 / 11 tok/s | Long wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| restore1 (miss) | 41.079 | 185.442 | 27.020 | 89.141 | 5,962,048 | 57.769 / 269.664 | 28.060 |
| h4r1 | 43.693 | 179.974 | 66.780 | — | 5,877,632 | 61.202 / 247.491 | 33.563 |
| h4r2 | 44.288 | 178.938 | 71.261 | — | 5,975,360 | 60.408 / 262.334 | 25.301 |
| restore2 (hit) | 36.614 | 149.233 | 75.522 | 1.055 | 5,990,848 | 61.844 / 258.671 | 26.433 |

Both restore starts passed all 55.03 GB selected-byte checks; 280 wide blocks, 128 PLE extents and 1536 MTP source checks. All four have identical post-load live CUDA allocation counts. Zero verification staging growth. H4R cached pinned allocator reports 9 B; restore 150,994,953 B (144 MiB plus 9 B); do not equate these counters with total pinned PLE. H4R2 had 202,300 KiB sampled process swap; other starts 0. Full native capacity achieved without overrides or extra reclaim. Prior failure observations remain relevant.

Readiness excludes certification and the deliberate warm scan. Warm scan varied by ~48.5 s and does not guarantee residency. First restore is slower to ready than both H4R starts; hit is 29–31 s faster. KV allocation varies 4.16–11.08 s and target verify graph 42.86–49.90 s. Do not attribute all delta to restoration, claim controlled cold-start performance, or pool a cache miss/hit as an estimate of routine production wall time. Two starts/arm with three warmed measured batches each are preliminary; no statistical noninferiority or broad accuracy claim.

## Fixed-input fidelity

All six pairwise comparisons match greedy next token on 12/12 probes; 229/254 scored tokens (90.16%) have exactly identical logprobs across all four starts. All variation is confined to probe indices 1 and 10, containing 12 and 13 scored tokens respectively. Native-native mean absolute delta 0.007671, restore-restore 0.012066, cross-arm 0.013611–0.018260 (P95 0.081525–0.154150; maxima 0.697739–0.775238). Cross-arm differences are somewhat larger than the observed native repeat. Mean NLL ranges 1.990925–1.995632; no systematic degradation evident in this small set. Identical greedy first token is not identical logits, full distribution or generated answer quality. Native scheduling and kernel numerical variation are plausible, but the cause has not been established. No confidence intervals from two starts per arm.

## Next: 006l full observed post-load state audit

The residual target native iterator is 21.88/18.88 s for 2583 retained keys, 5.936 GB of logical source payload; draft 1.58/1.21 s for 30 keys, 1.124 GB. Wide bind 4.91/4.84 s, PLE 3.19/3.18 s, target live verification 5.70/5.72 s. Graph capture remains a large common cost. Before extending the image or touching runtime graphs, directly compare native H4R and restored model state and enumerate exact residual target source keys.

Opt-in `--state-audit` with `--serving-compare h4r|restore` uses the established same warm-scan and native gate path, with one native and one restore start, unchanged source and selected-byte proofs and short 14-request smoke. It adds a post-load diagnostic after the original boundary capture: all inventory-visible parameter, buffer and tensor attribute slots; SHA-256 of logical contiguous byte extents with deduplicated identical extents, normalized tensor/storage alias groups, metadata, explicit unsupported noncontiguous/opaque scope, and role-local union byte coverage. One 16 MiB pageable CPU staging buffer (no new persistent pinned allocator class). No full weight copy or raw model data export. Require unchanged live CUDA allocation across the audit. Record raw manifests privately; compare by path, metadata and hash, partition differences by parameter/persistent buffer/other state. The draft boundary precedes native sharing of target embedding/head, so transient placeholders may differ; do not interpret arbitrary generated or uninitialized bytes as trained weights. The exact residual source header plan is recorded separately, and may contain keys ignored by the native loader. This is an audit, not a speed comparison: added readback changes startup time and potentially memory state. Skip the extended throughput client, retain native KV capacity and smoke gates. New revision requires one fresh certificate. If capacity fails, retain private diagnostic reports, do not relax the gate. No production change.
