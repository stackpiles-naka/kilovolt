# ADR 0002 — Establish a faithful storage-image reference before optimization

Date: 2026-12-10
Status: implemented reference, validation pending

Experiment 001 (RTX 3080 Ti) measured 6.255 s median conventional model load and independent buffered-read / pinned-copy probes of 2.984 / 11.537 GB/s. Their illustrative combined time is 1.302 s, not a verified end-to-end floor. The exploratory weight-restore target is <=2 s with no quality/throughput/capacity compromise.

Choose a conservative v0: one storage allocation per original fully covered storage, with contiguous aligned payload on disk, explicit tensor descriptors, source metadata, per-block checksums and real readback. This avoids conflating original alias groups in a single GPU arena; arena packing and async pipelining are follow-up optimizations. Capture on RTX 3080 Ti and restore in a distinct process. Limit the adapter to Qwen2 and the exact originating software versions until tests justify widening compatibility.

A successful round trip alone is not evidence of novelty. Compare matched fresh-process baselines and preserve negative results. Controlled cold I/O and comparison against optimized loaders remain open Phase 1/4 tasks.
