# Experiment 006c-wide-fast — verified native selective and pipelined restore

2026-12-11. Revision 714caaca53394593a896cf9529173ae3c8bb67d0; CPU CI 48756975433 passed. Both supplied JSON/log reports agree. [Curated measurements](006c-wide-fast-dgx-spark.json).

| Metric | 006c-wide | Wide-fast |
| --- | ---: | ---: |
| Selected bytes, verified after native processing | 33,739,904,640 | 33,739,904,640 |
| Restore and binding | 56.896 s | 18.755 s |
| Post-load verification | 36.833 s | 14.173 s |
| Combined weight load | 103.871 s | 86.451 s |
| Ready polling | 247.334 s | 207.279 s |
| KV capacity | 5,673,024 | 5,799,936 |
| Smoke requests | 14/14 | 14/14 |

Restore/bind time decreased 67.0% (3.03x); final verification 61.5%. Full requested capacity recovered in this one run. The unchanged target and cumulative target+draft allocated bytes after final reclaim (39,140,939,264 and 42,087,341,568) match 005g; reserved bytes and inactive-split bytes also match the H4R recorded post-reclaim values. Reused 32,222,090,880 bytes of native destination storage. At the binding boundary allocated bytes are unchanged, but reserved memory rose 1,572,864,000 bytes; reclaim releases 1,358,954,496 reserved bytes. The pinned allocator reports 150,994,953 allocated bytes and zero active bytes at both final boundaries. These observations do not establish the cause of the prior capacity regression or guarantee future full capacity.

Native iterator omitted 61,650 keys (33,739,902,720 logical payload bytes) from materialization in 23 mixed shards, with 10 shards left on native buffered load. Iterator elapsed was 40.051 s including consumers and waiting, not isolated file I/O. The image pipeline verified 280 checksums and read/hashed/copied all 33.74 GB. File-read sum 10.633 s, hash workers total active 14.233 s, copy submission+wait 0.914 s, overlapping stages. For layers 0–12, file read 9.252 s for 10.978 GB; layers 13–39, 1.382 s for 22.762 GB with much more reader slot wait. This suggests different cache residency and later hash pressure; physical I/O and cache residency were not measured. Do not extrapolate these timings as a cold or resident benchmark.

Weight loading still exceeds H4R's 48.77 s median. Full checkpoint fingerprint 43.688 s and CPU source proof 33.934 s precede server start; complete experiment 307.868 s including certification and smoke. The timing comparison is descriptive, with different cache conditions, not an isolated causal effect. All 11 concurrent requests completed; short 64-token probes are not task accuracy and the batch includes prefill/JIT. Full model coverage and matched performance remain open.

## Next: 006c-wide-fast-readinto

Keep exact certified wide image, all inference settings, pipeline, final device hashes and native postprocessing. Replace only the target mixed-shard mmap materialization with an opt-in buffered extent reader into actual CPU tensor storage. Before startup, obtain per-retained-tensor native safetensors digests (23 mixed shards, 2,590 keys); every readinto tensor must match dtype, shape, exact byte extent and SHA-256 before entering the native loader. Reject unknown dtype, holes/overlap, truncated data and wrong digests. No checkpoint rewrite or duplicate full-shard payload buffer; original native order/sliding window and unchanged shards/draft remain. CPU preflight is separate and reported; it can warm caches. Record each of 33 target shard materialization durations, retained bytes, direct read/hash/allocation sums and overall iterator duration. Profile the mmap path too. First readinto GPU run is diagnostic, not a controlled A/B result; if promising compare matched starts later. No production changes. The local certificate is private and not redistributed. 
