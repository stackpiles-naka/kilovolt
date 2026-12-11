# Experiment 006c-wide — 33.74 GB native serving restoration

Date 2026-12-11. Revision 5eece1751b84c3427323e0b4e09c14a2ae4e73ee; CPU CI 48753061176 passed. Capture and restore experiments completed, but strict KV capacity gate failed. [Curated data](006c-wide-dgx-spark.json).

| Metric | Result |
| --- | ---: |
| Directly rebound and live-verified bytes | 33,739,904,640 |
| Target MoE / GDN layers | 40 / 30 |
| Source keys / blocks / views / objects | 61,650 / 280 / 430 / 370 |
| Capture proof / write sums | 27.18 / 29.09 s |
| Capture including proof and fsync | 56.66 s |
| Restore read/hash/copy sum | 42.29 s |
| Immediate restored GPU readback sum | 14.19 s |
| Restore and native binding | 56.90 s |
| Post-native source proof and device hash | 36.83 s |
| Combined weight-load timer | 103.87 s |
| Ready polling time | 247.33 s |
| Client requests | 14/14 |
| KV capacity | 5,673,024 / 5,799,936 (97.81%) |
| Context / running-request limit | 524,288 / 11 |

All 40 layers passed the full source comparison and actual restored storage digests after native postprocessing. The captured index's canonical digest was recomputed and matches both reports. No retained live CUDA allocation increase at binding boundary (39,066,590,720 bytes before/after and every layer boundary); capture also unchanged at 39,140,939,264 bytes. The actual reserved-memory fragmentation, anonymous host memory, pinned cache and driver-free values at sizing were not logged in the provided reports. Hence the reduced capacity is a negative result, not yet an attributed allocator or quality regression.

This is 86.27% of enumerated target CUDA storage from 006a. PLE, remaining target state and draft still native. The native iterator materialized the omitted source tensors, and source comparisons reread them; this was an intentionally redundant correctness pilot. Aggregate smoke throughput was 704 tokens / 9.068 s, including prefill and possible JIT, not comparable to warmed 005g. The 64-token quality probes were truncated; no quality equivalence claim. Ready and load timings are descriptive, not matched-cache benchmarks. The 005g H4R reference medians were 48.77 s combined load and 176.78 s ready; wide is slower. No production changes or raw weights redistributed.

## Next: 006c-wide-fast

Reuse the exact successful image (index SHA-256 pinned in code). Before the timed server start, verify the full current checkpoint fingerprint against 005g, and in a CPU-only fresh container reprove every selected image byte against the current source checkpoint, including explicit A_log widening. Keep full source certification and its time separate from startup; record file stat identities across certification and server test, with read-only mounts. This is not a cold-cache test and certification must not be hidden in claims about first-use cost.

Patch only the pinned image's native buffered loader's per-file materialization function, preserving its original ordering, sliding window, native bulk reads for shards without omitted keys, and the native draft path. For mixed shards, only call safe_open.get_tensor on non-omitted names; check exact 61,650 omitted keys and 33,739,902,720 logical payload bytes against headers. This does not establish physical disk bytes saved (readahead/cache can read additional pages). No checkpoint rewrite.

Use the existing 004 reader/hash/DMA pipeline with two hash workers and four 32 MiB staging slots. Reuse matching existing native storage blocks in place (32,222,090,880 bytes expected) and allocate only the 30 fused projection blocks (1,517,813,760 bytes expected). Validate descriptors before writes; no serving on any failure. Retain native postprocess and runner initialization. Hash the complete image on read and perform one final actual device readback of all selected blocks after native postprocess; remove the redundant immediate readback and startup source reread, not integrity checks. Preserve and compare exact view/object alias metadata. Record CUDA allocated/reserved/inactive splits, driver free, host RSS/swap/cache and optional pinned allocator counters at target and draft boundaries, with reclaim, to diagnose KV capacity. No capacity/config reduction allowed as a workaround. 11 concurrent request smoke test with identical limits. First GPU run pending; optimize further only from measured data.
