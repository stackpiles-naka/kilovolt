# Experiment 005g — DGX Spark: role-aware SGLang loading

Date: 2026-12-11. Status: six of six fresh-container runs completed. **This is an optimized existing loader baseline, not a KILOVOLT memory-image restore result.**

## Result

| Metric (median of 3 starts per arm) | A: default mmap | H4R: role-aware + reclaim | Change |
| --- | ---: | ---: | ---: |
| Target weight loading | 229.77 s | 32.49 s | 7.07x / 85.86% shorter |
| Target + MTP weight loading | 250.70 s | 48.77 s | 5.14x / 80.55% shorter |
| Container start to ready | 354.86 s | 176.78 s | 2.01x / 50.18% shorter |
| Checkpoint pre-read + ready | 400.16 s | 223.64 s | 1.79x / 44.11% shorter |
| Single-request output throughput | 61.55 tok/s | 59.34 tok/s | -3.59% |
| 11-concurrent output throughput | 250.73 tok/s | 245.05 tok/s | -2.26% |
| 11 x approximately 8.4k input tokens, wall time | 25.35 s | 26.94 s | +6.28% |
| Profiled KV token capacity | 5,799,936 | 5,799,936 | median unchanged |

All optimized starts were faster than every baseline start. The 50 s combined-weight exploratory goal was met in 2/3 optimized starts. Ready time includes normal engine warmup and is polled every ~2 s; excludes container creation, source preparation, initial checkpoint hashing and separately timed pre-read. Combined load time is the engine's `startup_time.load_weight` (target + draft only); reclaim and other setup are included in ready but not in this weight metric.

| Run order | Target s | MTP s | Total weight s | Ready s | KV tokens | 1 / 11 output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 229.77 | 20.94 | 250.70 | 397.32 | 5,799,936 | 62.39 / 246.53 |
| H4R1 | 43.24 | 12.65 | 55.89 | 192.95 | 5,799,936 | 58.80 / 233.10 |
| H4R2 | 31.16 | 13.94 | 45.11 | 150.14 | 5,799,936 | 61.16 / 245.05 |
| A2 | 236.86 | 14.39 | 251.24 | 354.86 | 5,799,936 | 61.55 / 250.73 |
| A3 | 215.25 | 14.75 | 229.99 | 336.27 | 5,799,936 | 61.53 / 253.15 |
| H4R3 | 32.49 | 16.27 | 48.77 | 176.78 | 5,727,936 | 59.34 / 266.03 |

Throughput is the median of five warmed end-to-end batches per start (includes prefill, decoding and local HTTP overhead), then median across three starts. [Curated measurements](005g-dgx-spark.json) retain each measured batch's throughput and all six startup results. The original log is not redistributed; its SHA-256 is recorded in the JSON. Source fingerprint identifies the local checkpoint variant, not a downloadable public model revision.

## Method and observations

The exploratory sequence (005a–f) investigated small vs large memory transfers, mmap vs buffered safetensors reads, thread counts, the MTP load path, and allocator reclamation. Applying buffered reads to both roles made draft loading slower and could reduce capacity. H4R separates target and draft mmap policies and releases unused host and CUDA allocator memory after each load. The final experiment compares the bundled policy against the existing default, not isolated effects of each change. See [protocol and implementation notes](../experiments/005g-role-aware-sglang.md).

The same 60.17 GB, 33-shard local FP8 checkpoint and image were used. SGLang 0.5.24.dev1+gcd1dc28, NVIDIA GB10; fixed TP1, 524,288 context, 11 running requests, FP4 KV, memory fraction 0.875, EAGLE (NEXTN resolved internally), CUDA Graph batch sizes 1/2/4/8/11. Both arms received the same instrumentation overlay. A uses default loader config; H4R sets four threads, requested 4 GiB inflight limit, target mmap disabled, draft mmap enabled, gc.collect + malloc_trim(0) + torch.cuda.empty_cache after each model load. Logs verify role-specific policy. No precision or checkpoint change.

Post-load PyTorch CUDA allocated bytes were exactly 39,140,939,264 after target and 42,087,341,568 after MTP in all six runs. Target reclaim reduced resident anonymous process memory by 2.14–2.73 GiB, and CUDA reserved bytes by 72 MiB, with no change in live CUDA allocation. The CPU and CUDA measurements are not additive on a shared-memory device. The evidence supports retained host allocation as a contributor to memory pressure; it does not identify every source of pressure or independently prove capacity recovery. Reclaim and snapshot time ranged from 0.63 to 4.78 s. The CUDA graph capture stage still took about 46 s at the median in H4R.

All 516 client requests completed (360 measured short-context performance requests, 72 warmup requests, 66 longer-input requests, 18 short quality probes). All starts retained the configured 11-request/524,288 context limits. Actual KV capacity hit the requested cap in 2/3 H4R runs, with 1.24% reduction in the third. Longer-input tests used approximately 8,415 tokens per request, not simultaneous full 524k contexts. No throughput noninferiority claim: both short-context medians declined slightly, and longer-input wall time increased. With three starts per arm and timing variability, neither equivalence nor a causal regression is established.

Greedy output IDs and logprobs are not invariant between starts even in A. The first 64 output tokens on the arithmetic probe match across all six runs, while science and coding prefixes vary within and between arms. This is a smoke test, not a task accuracy benchmark; the 64-token cutoff can truncate answers. No post-load weight digest was computed. Data-race warnings were observed in both arms (four per start), and post-warmup freeze_gc timeouts in A1, H4R1 and H4R3. Host-wide swap activity differed substantially; cache residency was not controlled or verified after pre-read. Retain all trials, including the reduced-capacity run. No claim of a controlled cold-cache result, general engine/hardware applicability, production readiness, or novelty.

## Decision

Use H4R as a stronger *candidate* baseline for subsequent memory-image restoration experiments, alongside A; repeat the comparison when establishing a strict capacity/throughput gate. Do not silently relax those gates. Publish the scoped startup improvement and the negative/uncertain observations together. Remaining work: direct post-load storage capture/restore on this engine, integrity checks, more robust memory sizing and throughput/accuracy validation. The result is not evidence that the memory-image approach already accelerates SGLang.
