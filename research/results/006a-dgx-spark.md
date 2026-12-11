# Experiment 006a — post-load model inventory on DGX Spark

Date: 2026-12-11. Completed; both role reports generated in 71.25 s wall time (not readiness or a controlled load benchmark). [Curated measurements](006a-dgx-spark.json). Code revision df84aae6976be764cf2f96654148b171d7fa8c96. Same pinned 60.17 GB FP8 checkpoint structure and H4R experiment image as 005g.

| Quantity | Target | Draft |
| --- | ---: | ---: |
| Modules | 1430 | 44 |
| Module aliases | 19 | 1 |
| Tensor slots | 1452 | 42 |
| Unique tensor objects | 1392 | 42 |
| Unique storage blocks | 1302 | 42 |
| CUDA storage bytes | 39,107,972,298 | 3,214,834,952 |
| CPU storage bytes | 20,480,458,752 | 0 |
| Shared storage blocks | 120 | 0 |
| Noncontiguous slots / uncovered blocks / metadata errors | 0 / 0 / 0 | 0 / 0 / 0 |
| Inventory processing | 38.22 ms | 14.58 ms |

Both roles sum to 62,803,266,002 bytes before cross-role deduplication. The target contains one pinned host FP8 PLE embedding of shape [160003584,128], 20,480,458,752 bytes. Target CUDA allocations at the hook were 39,140,939,264 bytes and cumulative target+draft CUDA allocations 42,087,341,568 bytes, unchanged by the inventory. The per-role inventories are not allocator accounting and cannot be added to allocator totals.

All enumerated tensor objects are standard Parameter or Tensor; FP8 E4M3FN, BF16, FP32 and INT64. Target has 60 direct tensor attributes, 43 nonpersistent buffers and four persistent buffers. For the 30 linear-attention layers, each has four shared-storage groups: fused input projection (50,593,792 bytes shared among three slots, two parameter views and a tensor attribute), convolution weight/view, and two Parameter object aliases (A_log and dt_bias). Preserve these aliases and storage offsets; do not duplicate views. The target's ten full-attention layers and their indexers reference one rotary embedding module. Vision and nonpersistent state cannot be silently discarded.

Draft embedding and LM head are each 1,017,118,720 bytes, and the draft exposes set_embed_and_head for later sharing. Draft CUDA allocation delta is 2,946,402,304 bytes; the gap from enumerated draft storage (268,432,648 bytes) is consistent with a shared RoPE cache but does not prove cross-role sharing. The inventory is taken after ModelRunner.load_model and before subsequent worker setup; final sharing and rebinding need separate verification.

## Adapter implications and next step

DefaultModelLoader constructs a model on the real target device then calls load_weights_and_postprocess. ModelRunner performs additional platform/offloader/kernel setup, KV scales and RoPE cache expansion before returning. Fp8KVCacheMethod also sets Python float attributes from Tensor scales; Fp8MoEMethod configures the dispatcher. Restoring Tensor bytes alone cannot reproduce these effects. There are 19,237 and 591 opaque-value observations (including hooks and runtime objects), so the inventory is not complete serialization of executable state. All observed contiguous bytes are covered, not necessarily initialized; do not copy arbitrary allocations.

The existing PreshardedModelLoader path is also visible in the engine and must be assessed as a stronger native comparison. Inspect its real implementation, the full loader postprocess method, PLE pinned-host allocation/copy, fused linear-attention initialization, runtime sharing and quantization side effects before choosing the capture boundary. The next static source preflight uses the exact image, no GPU or model files. Preserve the normal loader/runtime initialization when required and never expose incomplete restores. Raw reports and source excerpts stay local; no weight data was saved or distributed. The first 006a CPU checks run (48734777775) succeeded.
