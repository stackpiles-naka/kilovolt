# Experiment 006j-r3 — staging reuse verified, native capacity issue persists

2026-12-12. Revision `6542d4ff5b1c2a7ddcbb741c2103ca5eb9995e87`; CPU CI 48914030997 passed. [Curated data](006j-r3-dgx-spark.json). All three target/draft/client objects exactly agree with their execution log records; native logs agree on KV capacity and rounded timing. The seed published a new private certificate (119 inputs); both cache hits restored and verified the selected bytes and passed 14/14 smoke requests, but failed the strict KV capacity gate. The source-inspection command exited 2; its JSON was not supplied. Overall experiment is partial, not a passing serving comparison.

| Metric | Seed (serial) | Cache-hit parallel4 | Cache-hit serial |
| --- | ---: | ---: | ---: |
| Preflight | 86.864 s | 0.727 s | 0.762 s |
| Wide bind | 4.909 s | 4.780 s | 4.779 s |
| PLE bind | 3.152 s | 3.156 s | 3.152 s |
| Wide live verification | 14.165 s | 3.635 s | 14.166 s |
| PLE live verification | 8.237 s | 2.064 s | 8.232 s |
| Target verification sum | 22.403 s | 5.699 s | 22.397 s |
| Native weight timer | 39.971 s | 38.784 s | 35.562 s |
| Ready | 169.651 s | 148.993 s | 161.316 s |
| KV tokens | 5,799,936 | 5,785,600 | 5,773,696 |
| Strict KV capacity gate | pass | fail | fail |
| MemAvailable after draft (KiB) | 57,303,532 | 56,559,264 | 56,444,812 |
| Engine available memory at draft weight end | 54.63 GB | 53.86 GB | 53.85 GB |

Staging reuse confirmed: before/after/after-reclaim allocated host-cache bytes all 134,217,737 for every trial. Verification cache growth 0 B; final post-draft host cache 150,994,953 B, active 0 B in all three. Compared to r2 parallel4, the final cache is 48 MiB smaller. Target/draft CUDA allocator counters identical to previous runs and among all three arms. No sampled process swap. All 55,025,866,368 selected bytes verified; 280 wide block digests, 128 PLE logical extent digests and unchanged MTP proof. Both cache-hit verification times reproduce the previous ~3.9x improvement (22.397/5.699 = 3.93x). The weight timer excludes later verification; readiness is a diagnostic measurement because capacities, residual iterator time and cache conditions differ.

Native logs explicitly clamp 5,799,936 requested tokens to 5,785,600 and 5,773,696 in the two hits: deficits 14,336 (0.2472%) and 26,240 (0.4524%). Their draft-boundary MemAvailable is 726.82 and 838.59 MiB below the seed. Identical persistent allocator counters, zero staging growth, failure with both worker counts: excess parallel readback staging cannot explain the remaining variability. Native memory sizing and shared-memory accounting are the next investigation, not another uninstrumented restart. No exact cause yet; host MemAvailable and CUDA free are different quantities. The seed had substantially more reclaimable page cache. FP4, all 11 configured slots and 524288 context unchanged. Short smoke not evidence of full-context simultaneous service or quality equivalence.

## 006j-r4: source-only diagnosis before additional GPU experiments

Retrieve the prior source-inspection report if present; exact cause of exit 2 is unknown without it. Improve the independent diagnostic to scan the installed package root, inspect AST string literals including combined f-strings, search sizing functions across modules, retain excerpts near late matches, and report missing contracts explicitly. Always inspect installed PyTorch host allocator source even when SGLang marker coverage is incomplete. Tests cover split messages, partial results, and late hits. No GPU or model mount, no engine execution, no settings or weight change. Report raw source privately; publish only conclusions. This diagnostic file is outside the existing certificate code-identity set; no serving-code change or certificate regeneration is necessary. Use exact installed source to identify the sizing formula, measurement boundary and any reclaimable startup allocations before selecting the next intervention. Do not raise mem_fraction_static, bypass native sizing, or relax the capacity gate. No full model rerun in r4.
