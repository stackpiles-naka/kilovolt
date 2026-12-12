# Experiment 006j-r5 — two capacity-qualified parallel starts, native budget measured

2026-12-12. Revision `b50101a8e2ead5e2a5ade262afad04d99ca1785e`; CPU CI 48922538433 passed. [Curated results](006j-r5-dgx-spark.json). Both exit 0. Target/draft/client summaries exactly match execution logs, each native trace matches its server log, source contracts byte-identical.

| Metric | Observe (certificate miss) | Reclaim (certificate hit) |
| --- | ---: | ---: |
| Full certification preflight | 88.292 s | 0.994 s |
| Wide bind | 4.864 s | 4.843 s |
| PLE bind | 3.184 s | 3.177 s |
| Wide + PLE live verification | 5.694 s | 5.702 s |
| Native combined weight timer | 51.243 s | 36.187 s |
| Ready | 164.712 s | 149.245 s |
| Entire experiment (includes smoke/teardown) | 275.314 s | 169.862 s |
| Native available memory at sizing (GiB) | 55.229591 | 54.255611 |
| Pre-load baseline (GiB) | 115.336746 | 115.174923 |
| Runtime slack (GiB) | 14.417093 | 14.396865 |
| Multimodal reserve (MiB) | 100 | 100 |
| Profiled KV byte budget | 40,061,794,304 | 39,037,710,848 |
| Profiled token capacity | 5,990,080 | 5,836,928 |
| Allocated capacity | 5,799,936 | 5,799,936 |
| Strict capacity gate | pass | pass |

All 55,025,866,368 selected bytes, native storage/role guards, 14/14 smoke requests, certificate and checkpoint stat guards passed. Four-worker staging reuse again adds zero cached bytes. Integrated memory branch confirmed in vivo. Exact source at `kv_cache_configurator.py:3348–3419` subtracts slack = pre-load baseline × (1 − 0.875), multimodal reserve, Mamba reservation and any DFLASH ring. From measured values the Mamba/other reservation remainder is 3.404388427734375 GiB in both runs. DefaultPoolConfigurator then subtracts fixed overhead, divides by its cell size, floors to 64-token pages and applies user cap. The target cell is 6080 B including 320 B QSA; both budget/capacity pairs are consistent with combined 6688 B/token, including inferred 608 B draft increment. The latter is an inference, not a directly measured private attribute. At 6688 B/token the requested capacity costs 36.1259765625 GiB before fixed overhead, leaving about 1212.90 and 236.26 MiB of nominal budget respectively. The Mamba cache has 62 slots, 5 per request, giving a native bound of 12; both use the requested 11.

Additional reclaim took 0.240 s, reduced scheduler RssAnon by 16,088 KiB and increased MemAvailable by only 7,772 KiB (7.59 MiB) from before to before-native. All CUDA/pinned counters remained unchanged. Both arms passed; no evidence that extra reclamation caused capacity recovery. Native already runs GC and device cache cleanup. The between-run 0.95 GiB KV budget difference is much larger; exact cause of remaining host-availability variability remains unresolved. No memory fraction, reserve, quantization, capacity clamp or inference setting changes. Both had full capacity, but one pair cannot prove future stability.

Ready improved 15.47 s in the hit arm; target/draft residual iterator times were 25.64/8.62 vs 19.16/1.03 s, and the cache state differs. Do not attribute the difference to reclaim. 11-way smoke took 10.98/8.75 s for 704 output tokens; not a warmed throughput benchmark. Three greedy 64-token outputs differed between these two starts (common prefixes 22, 38, 20), consistent with previously observed native-start variation, not an accuracy result.

## Decision and next step: 006k

Do not spend another cycle on uninstrumented capacity-only restarts or adopt unconditional extra reclaim. Retain the native capacity gate and observe-only sizing trace. Both restored starts demonstrate full capacity with parallel verification; however, the small budget margin and earlier failures remain deployment risks. Compare against H4R now, the faster conventional loader from 005g.

Run four fresh isolated containers in counterbalanced order restore1, h4r1, h4r2, restore2. Both use H4R role-local loading and post-load reclaim, pinned image, identical native serving args, same fixed seed and observe-only native sizing. H4R uses original native tensor loader and lightweight boundary report (no storage capture). Restore uses direct4, four live hash workers, native PLE/MTP restoration and source proofs. Before each start, run the same full checkpoint fingerprint as a controlled warm scan; record its cost separately, verify identity and final stat guard. This is a warm-scan attempt, not proof of full residency or a cold-start comparison. The initial restore performs full certification, later restores reuse the certificate only if it was successfully published; retain miss/hit and preflight separately. Do not count the added deliberate warm scan as a normal production requirement.

Use existing short smoke plus 12 short fixed Japanese/English/code/logic inputs: request full input token logprobs, score aligned token IDs, compare per-token absolute logprob differences and greedy next-token matches across and within arms. This avoids treating autoregressive divergence as proof of degraded weights. Then one excluded warmup and three measured 256-output-token batches at concurrency 1 and 11, plus 11 concurrent longer-input prompts with 1200 repetitions and 64 output tokens. Record exact prompt/output counts and end-to-end throughput. Run the extra client only after full KV gate passes. No arbitrary equivalence threshold from this small sample; aggregate qualified starts and all pairwise fixed-input comparisons, keep all failures. No claim of full-context 11-way saturation or broad accuracy. No production changes. New code requires one new certificate; do not bypass proof. Compare graph and residual loader stages to direct next optimization after measuring serving regressions.
