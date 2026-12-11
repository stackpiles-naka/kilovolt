# Experiment 006d-ple-direct — verified full pinned PLE table restoration

2026-12-11. Code revision 4e4f11c4ec8daee595143c469fa73edd1c7bad9a; CPU CI 48762160485 passed. [Curated data](006d-ple-direct-dgx-spark.json). Both provided reports were parsed and their target, draft and client objects agree.

| Metric | Result |
| --- | ---: |
| Verified target GPU image | 33,739,904,640 B |
| PLE logical and native storage | 20,480,458,752 B |
| PLE source shards / rows | 128 / 160,003,584 |
| PLE excluded padding | 0 B |
| Total directly restored target storage | 54,220,363,392 B |
| Omitted source keys / bytes | 61,778 / 54,220,361,472 |
| Remaining native materialization | 2,583 keys / 5,936,203,514 B |
| Wide restore/bind including reclaim | 52.577 s |
| PLE restore / final verification | 28.032 / 8.249 s |
| Wide final verification | 14.572 s |
| Remaining native iterator elapsed | 17.748 s |
| Combined weight timer / ready | 123.691 / 276.210 s |
| KV capacity / running-request limit / context | 5,799,936 / 11 / 524,288 |
| Smoke requests | 14/14 |

The entire pinned FP8 PLE table was written directly into the engine-owned native allocation without a second 20 GB image. All 128 source digests matched, native padding was zero and Parameter/storage identity survived native load and postprocessing. Together with the existing source-proven wide image this covers 90.99% of the previously enumerated target CUDA+CPU storage, excluding MTP. All 33 native target shards now use selective mmap; retained materialization dropped from 26.417 GB to 5.936 GB. MTP remains native. Target/draft allocated/reserved/inactive split bytes match the previous fast path after reclaim. KV capacity gate passed on this one run.

Speed did not improve. Compared to prior wide-fast, residual iterator elapsed fell from 40.051 to 17.748 s, but GPU image read sum grew from 10.633 to 38.108 s and bind reclaim took 13.437 s. Wide per-layer restore/bind sum was 39.078 s. PLE restoration consisted of 18.831 s file-read and 9.153 s SHA256 sums; its final readback took another 8.249 s. Host swap free declined by 2,553,972 KiB during binding, and process VmSwap reached 885,648 KiB at its sampled boundary. Page reclamation, I/O/cache residency and allocator pressure are plausible contributors, not proven causes. Worker-duration sums overlap. Physical disk reads/residency were not measured. Full preflight 88.701 s, entire experiment 389.124 s. No matched-cache A/B or performance/quality equivalence claim; 64-token smoke probes truncated. No production change.

## Next: 006e MTP expert pilot

The 006a inventory found 3,214,834,952 B of draft storage, including two approximately 1.017 GB embedding/head allocations and a 268 MB nonpersistent RoPE cache. Later sharing must not be assumed at the load hook. The audited native draft uses the inherited qwen3_5_mtp load_weights method. First capture exactly four draft MoE Parameters (805,502,976 B), prove all 1,536 original mtp.layers.0.mlp.experts.* source tensors against native FP8/scales, serialize four disjoint fully covered storages only. Native H4R capture stops before readiness. Then in a new container restore into existing draft Parameter storages using the bounded pipeline, skip exactly those keys before native shard materialization, retain native draft loading of every other key and all postprocessing. Reprove all selected source bytes and image hashes after native load and confirm original Parameter identity. Use the existing wide+PLE target path unchanged; full checkpoint fingerprints and stat guards on both phases. Confirm server readiness, 14 smoke requests, full reported capacity. No general draft-ignored-key optimization yet, no capture of unproven embedding/head/generated buffers or arbitrary storage. This is a correctness pilot; the extra source proof is intentionally timed separately and can increase startup. Remaining target and MTP parameters and later cross-role sharing are open. Capture image stays on Spark.
