# Experiment 006f — exact native draft role selection

2026-12-11. Code revision 1b17213f0df9d4f8ed9f7c51c84d5f392637c360. CPU CI 48772670504 passed. [Curated data](006f-draft-selective-dgx-spark.json). Both provided reports independently parsed; target, draft and client objects agree exactly.

| Metric | 006e | 006f |
| --- | ---: | ---: |
| Draft logical materialization | 59,351,062,010 B | 1,123,755,520 B |
| Draft residual iterator | 14.830 s | 1.222 s |
| Wide restore/bind | 51.244 s | 30.659 s |
| PLE restore | 18.585 s | 25.760 s |
| Target residual iterator | 17.229 s | 18.344 s |
| SGLang weight timer | 110.430 s | 85.648 s |
| Ready | 263.961 s | 215.422 s |
| Whole experiment (including certification/client/cleanup) | 389.042 s | 325.346 s |

Draft native mapper equivalence and actual ordered input verification passed: 64,361 original keys, 1,566 accepted, 62,795 ignored; 1,536 expert keys restored, 30 retained. 58,227,306,490 bytes of ignored tensor materialization avoided (98.11% of prior draft materialization). Retained embedding 1,017,118,720 bytes; other retained inputs 106,636,800 bytes. The iterator elapsed ratio is 12.14x, not a physical disk-bandwidth measurement. All 33 draft shards are selective; the 30 retained tensors occur in final three shards. No additional direct restoration coverage: existing target GPU 33.740 GB, PLE 20.480 GB and draft expert 0.806 GB all verified. Parameter identities and exact bytes passed. Final role CUDA allocated/reserved/inactive split counts match 006e. Process VmSwap zero at the sampled post-bind/final boundaries; host swap free declined only 25,276 KiB during wide binding. Full 5,799,936 token capacity, 11 running requests, 524,288 context, FP4 KV and 14/14 smoke requests.

Wide file read sum fell from 49.945 to 29.453 s; unchanged PLE read sum rose to 17.273 s. Therefore whole-start improvements cannot all be attributed to draft role selection. No controlled repeat, full model bitwise equivalence or throughput/quality equivalence claim. Current verified direct restore remains slower than the optimized H4R median. Preflight full fingerprint 44.809 s, wide audit 33.923 s and PLE audit 8.575 s (87.307 s combined). GPU image live verification 14.310 s, PLE live verification 8.234 s, MTP final proof 1.201 s. No production change.

## Next: 006g trusted local source certification reuse

Prioritize eliminating repeated source certification scans, not reducing restore-time integrity or changing tensor contents. In a private user-owned directory, explicitly request a new certificate file with --certification-cache. On a miss, run unchanged complete fingerprint and native CPU source proofs, serve and verify with 006f gates, and publish a small atomically created local certificate only after successful full-capacity smoke and input stat guards. In a fresh container with --require-certification-cache-hit, reuse those proofs only if the full input identity matches: exact image, native command, code SHA256s, checkpoint config and all 33 shards, both capture summaries, wide index and all 40 manifests/payloads, and draft manifest/payload. Each input has resolved path, device/inode, size, mtime and ctime nanoseconds. Check identities before and after serving. The cached PLE certificate retains all 128 source digests. Normal restore-time SHA256, final live-byte checks, native role filtering and draft source proof still run. Corruption, changed inputs, cache schema or permission mismatch fail closed; a new cache path requires complete recertification. Cache is a trust-local-filesystem optimization, not a cryptographic signature or defense against a malicious privileged host; residual native checkpoint bytes no longer receive a fresh whole-file hash on a hit. Do not publish certificate contents (private paths) or deploy until validated. Record both miss and hit timings, actual preflight wall time, all byte/capacity checks and cache/swap differences. Single A/B diagnostic, not definitive performance proof. No global page-cache manipulation. GPU test pending.
