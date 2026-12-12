# Experiment 006j-r2 — parallel verification successful, strict capacity not yet stable

2026-12-12. Same runtime revision 42dd8c9, existing 119-file certificate. [Curated results](006j-r2-dgx-spark.json). Both target/draft/client objects agree exactly with execution log. Serial exit 0; parallel4 exit 1 only because the strict full KV gate failed.

| Metric | Serial | Parallel4 |
| --- | ---: | ---: |
| Wide bind | 4.833 s | 4.797 s |
| PLE bind | 3.172 s | 3.172 s |
| Wide final verification | 14.159 s | 3.651 s |
| PLE final verification | 8.224 s | 2.063 s |
| Target verification sum | 22.383 s | 5.713 s |
| Native weight timer | 37.481 s | 31.044 s |
| Ready | 168.887 s | 138.898 s |
| KV tokens | 5,799,936 | 5,793,024 |
| Strict capacity gate | pass | fail |
| Pinned cache before verification | 134,217,737 B | 134,217,737 B |
| Pinned cache after draft | 150,994,953 B | 201,326,601 B |
| Host MemAvailable after draft (KiB) | 57,695,144 | 56,628,304 |

All 55,025,866,368 selected bytes verified, including all 280 wide block and 128 PLE logical extent digests; native MTP source and live proof unchanged, 14/14 smoke requests, identical final GPU allocated/reserved/inactive counts and no sampled process swap. Target verification was 3.918x faster (74.48% less elapsed). Ready decreased 29.989 s, but residual native iterator and graph times, memory/cache states, and KV capacities also differed; this is not a capacity-qualified whole-start speedup. The weight timer excludes subsequent live verification.

The parallel server log explicitly says requested max_total_tokens=5799936 exceeds profiled 5793024, so the native engine allocated the latter (6,912 short, 0.1192%). This is not a failed checksum, nor an OOM. Both use 11 slots, 524288 context and the same FP4 KV format. The parallel verifier allocates four new 16 MiB pinned readback buffers while the earlier aligned direct4 restore requested 16 MiB + alignment slack and the host allocator retains four larger cached blocks. In both arms the pre-verification cache is 128 MiB + 9 bytes. Final serial cache is 144 MiB + 9; parallel 192 MiB + 9; active bytes zero. Observed extra 48 MiB is a concrete removable overhead, not a proven sole cause: the failed initial serial start also had 144 MiB, and the r2 parallel draft-boundary MemAvailable is 1,066,840 KiB lower than serial. Engine-reported available memory at MTP weight end is 53.99 vs 54.62 GB. TileLang logits race warnings occur in both native runs; do not attribute them to the new verification or assume correctness. Formal output-quality and sustained throughput comparisons remain outstanding.

## 006j-r3: reuse pinned allocation class and inspect exact native sizing

Extract the exact same aligned staging allocation factory already used by direct4. Use it for both serial and parallel final GPU verification in direct4 mode, so idle cached restore allocations of the same requested size can be reused rather than requesting four separate 16 MiB blocks. Keep four independent views, private streams, synchronized readback and all existing hashes. Legacy reader behavior remains unchanged. Record actual host allocator before/after/reclaim, request size and cache growth; verify correct policy in the driver. Reuse is expected, not assumed or a guarantee: if the allocator does not reuse its cached blocks, report the measured growth. Do not require or claim zero growth independently of the observations, and do not relax the strict KV capacity gate. No changes to model weights, memory fraction, token limit, quantization, graph, or runtime inference configuration.

Run the independent read-only CPU-only `benchmarks/kv_budget_contract.py` inside the pinned image first. It extracts exact installed functions containing the capacity-clamp and multimodal reserve markers and memory-profiling functions, plus available host allocator source; no import of torch, model mounts, weight copying or GPU. Keep source excerpts local; only publish sanitized conclusions. Then use the new revision with a fresh private certificate (runtime code identity changed), direct4 serial seed, cache-hit parallel4 and cache-hit serial as independent phases. Compare measured cache growth, native profiling warnings, full capacity and selected-byte proofs. Collect both native logs even on failure. The initial test is not a guarantee of capacity stabilization; use actual sizing source to design the next correction if needed. CPU-only CI does not validate GPU allocator reuse.
