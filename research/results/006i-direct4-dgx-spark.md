# Experiment 006i — bounded parallel direct live restoration

2026-12-12 (JST report timestamps). Revision ddfd85553c6fae8648c02d342f523d149f201afe; CPU CI 48896079821 passed. [Curated measurements](006i-direct4-dgx-spark.json). All three phases completed; target, draft and client JSON objects agree exactly with their execution log entries. All share the same 119-file certified identity.

| Metric | Seed legacy | Cache-hit legacy | Cache-hit direct4 |
| --- | ---: | ---: | ---: |
| Preflight | 87.696 s | 0.742 s | 0.751 s |
| Wide bind | 60.535 s | 32.651 s | 4.799 s |
| PLE restore | 15.165 s | 26.807 s | 3.168 s |
| Wide final verification | 14.466 s | 14.238 s | 14.175 s |
| PLE final verification | 8.227 s | 8.224 s | 8.229 s |
| MTP final verification | 1.145 s | 1.207 s | 0.798 s |
| Native weight timer | 105.792 s | 92.527 s | 38.622 s |
| Ready | 264.433 s | 221.317 s | 164.168 s |
| Whole experiment | 373.055 s | 241.412 s | 184.984 s |
| KV capacity | 5,799,936 | 5,799,936 | 5,799,936 |

Cache-hit direct4 reduces wide bind 85.30% (6.80x), PLE restore 88.18% (8.46x), their combined elapsed from 59.458 to 7.967 s (7.46x). The native weight timer falls 58.26%, ready 25.82%, whole experiment 23.37% versus cache-hit legacy. This first direct-image serving run is below the historical 005g H4R median of 48.77 s weight and 176.78 s ready (20.81% and 7.13% lower respectively). That comparison is descriptive, not a matched repeat or inclusive timing comparison: native weight timer excludes later live verification.

All selected storage (55,025,866,368 B) verified after native processing, including wide 280 blocks, PLE 128 full logical extents, draft 805,502,976 B/1,536 source keys. PLE and draft identities preserved. Direct4 aligned target bytes 54,219,325,440 with exactly 1,037,952 B buffered edges; all 408 checksums passed. Wide worker read/hash/copy sums 2.919/13.606/0.654 s; PLE 2.227/8.283/0.742 s (overlap across workers). Host Cached change during wide binding: +31.548 GiB legacy versus +0.126 GiB direct4. Final target free driver bytes 6.600 GB vs 51.469 GB; final MemAvailable much closer, because file cache is reclaimable. Do not interpret this as permanent additional KV space. Allocated/reserved/inactive split counts identical at final target and draft boundaries; no sampled process swap in either hit. Seed had swap and unusually slow reclaim. No changes to inference settings; full capacity, 11 concurrency, 524288 context, 14/14 smoke. All three greedy probes hit 64-token cap. Output token IDs match between direct4 and legacy for 2/3, between seed and legacy for 1/3. The latter already indicates variation within legacy; cannot attribute differences to new restoration or conclude quality equivalence. Eleven-request smoke batch 8.518 vs 9.027 s (not warmed sustained throughput). No production change.

## Next: 006j parallel live verification

The remaining target final live verification is 22.404 s. Keep direct4 restoration, native loading, complete source certification on miss, all per-block/row SHA256 digests, alias checks, full actual live coverage, and draft proof unchanged. Add opt-in four-worker verification. Gather the exact native descriptors and cross-layer alias identities on the scheduler thread; four fixed 16 MiB pinned buffers and four private CUDA streams read device bytes in groups of four layers, hash the same block extents, require full actual manifest equality including every SHA256, synchronize before reuse. PLE workers hash the same 128 disjoint actual native row views without staging or mutation; validate identical binding metadata and original storage identity. Fail on any digest/coverage difference. MTP unchanged. No sampling, new image or altered digest format. CPU regression verifies exact region hashes, no mutation, corruption and noncontiguity rejection. Actual GPU concurrency and capacity require real test.

Use a new certificate because runtime code changes. Allow direct4 on a miss only with complete source certification and existing gates; this reduces seed time while preserving the proof requirements. Compare direct4 serial live verify and direct4 four-worker live verify on cache hits (same revision, source identity and native options). The new mode requires explicit cache hit. This is an ordered diagnostic; repeated matched H4R/direct runs, full quality and steady-state performance comparisons, residual storage coverage and cross-role alias audit remain necessary. No production change.
