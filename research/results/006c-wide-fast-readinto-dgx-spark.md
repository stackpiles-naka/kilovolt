# Experiment 006c-wide-fast-readinto — negative speed and capacity result

2026-12-11. Code revision 640a145b45b87b80da019a101000c7cb1add7f91. Both supplied files agree on target, draft and client JSON. [Curated measurements](006c-wide-fast-readinto-dgx-spark.json).

| Quantity | Previous mmap | Readinto |
| --- | ---: | ---: |
| Verified wide image bytes | 33,739,904,640 | 33,739,904,640 |
| Restore and binding | 18.755 s | 31.742 s |
| Remaining native iterator | 40.051 s | 49.284 s |
| Final wide SHA-256 readback | 14.173 s | 14.214 s |
| Combined weight timer | 86.451 s | 118.259 s |
| Ready | 207.279 s | 239.457 s |
| KV capacity | 5,799,936 | 5,785,472 |
| Smoke requests | 14/14 | 14/14 |

Full selected-byte equality and all 2,590 retained mixed-shard native source checks passed. Requested context and 11 concurrency preserved, but actual KV capacity 99.7506% (14,464 tokens below requested) fails strict capacity gate. Final target and cumulative draft CUDA allocated/reserved/inactive-split bytes match prior mmap. Final target RssAnon rose from 1,390,392 KiB to 6,501,644 KiB (+4.874 GiB). This may be retained CPU allocator or live storage; cause and effect on KV sizing are not proven.

7,216,232,184 bytes were read directly in 23 filtered shards; 11 had no payload retained. The 10 unchanged buffered shards materialized 19,200,430,082 bytes (sum worker durations 26.384 s). Readinto worker durations total 37.626 s, with file-read 31.218 s, hash 2.996 s and allocation 2.678 s; shard 32 alone materialized 3.360 GB in 25.396 s, including 22.111 s file reads. These are overlapping worker-duration sums, not additive startup wall time. Native iterator 49.284 s includes consumer work. The unchanged image pipeline also read much more slowly: summed file read 30.560 s versus prior reported 10.633 s. No measured physical I/O/cache residency or matched repeats. Reject this reader as the next default; cannot attribute the entire regression to readinto itself. Full preflight 113.566 s (fingerprint, wide audit, retained certificate), total experiment 375.370 s. Smoke test is not quality or throughput equivalence.

CI 48759270614 failed with ModuleNotFoundError for safetensors in the newly added native-reader regression test (other tests ran). Add the missing dependency to the existing CPU workflow rather than skip the test. Real pinned-image execution succeeded as measured. No production changes.

## Next: 006d-ple-direct

Use the previous successful selective mmap mode for non-PLE residuals, same certified wide image, all native settings and strict full-byte checks. The original Qwen4-Exp PLE table is pinned host FP8 [160003584,128] (20,480,458,752 bytes including any native padding). The audited qwen4_exp.py load_weights computes logical row intersections from org_vocab_size and split_ngram_parts; for TP=1 and matching dtype, checkpoint rows already have the native representation. Build a **logical checkpoint-backed image**: independently certify all original PLE shard tensors with safetensors before startup, then read the certified extents directly into the existing pinned allocation. No second 20 GB image file or full intermediate tensor allocation. Validate exact model source hash, topology, native descriptor, row coverage and source SHA-256. Preserve native padding (do not read uninitialized padding); allow only a final source shard tail outside logical vocabulary and hash that source tail without copying into padding. Fail closed on unexpected layout, dtype, additional PLE tables or missing rows.

Extend omission plan to skip original PLE payloads at the low-level target iterator. Replay the original PLE keys with exact native destination row views so the engine's loaded-shard tracking and native copy path still run; retain Parameter identity, native scale/buffer loading, quantization postprocess and runner initialization. Verify actual logical table bytes again after native processing and confirm the original pinned allocation still owns them. Native draft and other residual weights remain unchanged. Report source certification, PLE restore/verification, image restore, shard profile, memory and client smoke separately. This is a correctness and optimization experiment, not a fully captured post-load PLE image, not a speedup claim. No extra disk payload and no production changes. First GPU test pending. The native no-op copy of an exact same-storage view is covered by CPU regression; actual native PLE constructor/row sizes are checked only on the pinned engine.
