# Experiment 006b-sample-r2 — first verified SGLang native-storage sample restore

2026-12-11; successful second attempt, code revision 6809240246ac0cc752d0dc7f0127aad07e4a39f2. [Curated data](006b-sample-r2-dgx-spark.json). The first attempt rejected an expected BF16-to-FP32 A_log widening; the corrected source proof allows that named widening only and checks exact bytes.

| Quantity | Observation |
| --- | ---: |
| Checkpoint proof | 1,544 comparisons, 872,939,712 runtime bytes |
| Unique blocks / views / objects | 9 / 14 / 12 |
| CUDA bytes | 856,162,496 |
| Pinned CPU PLE prefix | 16,777,216 (131,072 rows) |
| Source proof | 0.714718 s |
| Image capture including fsync | 0.779764 s |
| Restore allocation/read/hash/copy/sync | 0.445069 s |
| Binding and readback verification | 0.366849 s |
| Total timed standalone restore | 0.811918 s |
| Restored bytes verified | 872,939,712 (all captured bytes) |

All selected 256 experts in layer 0 were matched to original checkpoint gate/up/down weights and scales. All selected contiguous regions were covered by independently compared checkpoint bytes (A_log widened on the reference only). Fused GDN projections and convolution storage views, A_log and dt_bias object aliases, FP8/BF16/FP32 dtype, shape, stride, offsets, requires_grad and PLE pinned allocation survived the fresh-process standalone restoration. The restored actual storage SHA-256 matched every captured block. Capture did not change live CUDA allocated bytes (39,140,939,264 before/after). Target/draft native load times 37.35/7.61 s; host stops the capture container before readiness. Draft was not captured. Entire host experiment took 80.43 s, distinct from timed standalone restore.

Effective throughput was 1.961 GB/s for the read/hash/copy phase and 1.075 GB/s including full readback. This is one small, newly written sample, not a cold-cache benchmark or full-model serving result. No claim that 62.8 GB can be restored at the same rate, no quality/throughput/capacity equivalence claim, and no weight redistribution. The sample's raw bytes and detailed manifest remain local; the canonical sorted-key compact JSON SHA-256 is recorded to identify the exact successful image for 006c.

## Next: native binding pilot

Reuse the verified sample from its local report directory. Restore and bind 856,162,496 GPU bytes before the target's native load_weights_only stage, preserving native Parameter objects and loader attributes. Restore the BF16 fused tensor and width and use the native convolution refresh. Omit exactly 1,543 source keys (856,162,432 checkpoint bytes) for that subset from the yielded native iterator; this still reads/materializes those source tensors, so it tests replacing their load/packing, not eliminating disk I/O. Keep full PLE and all other target/draft loading native. Execute native quantization postprocess and all runner initialization. Fail before serving on any shape, dtype, identity, source coverage, block hash, or manifest mismatch. After load, recheck the actual model's selected storage/view metadata and bytes against the exact image and the current checkpoint, including the native-loaded PLE prefix. Verify readiness and 3 short quality probes plus an 11-request smoke test; report actual KV capacity and keep native settings. No production changes. Pilot targets correctness, not speed. A subsequent full adapter must establish coverage of all initialized weights, handle PLE padding, and validate cross-role sharing. The prior CPU CI 48747346547 succeeded; this new pilot is not yet GPU-tested.
