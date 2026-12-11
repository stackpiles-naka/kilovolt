# Experiment 006g-r2 — verified local source certification reuse

2026-12-11. Code revision f67eec946a3548a939c440e0b694199a449f24a6. CPU CI 48780981559 passed. First attempt stopped before loading because the host could not traverse root-private wide-image directories; the corrected pinned read-only metadata helper successfully inspected all 119 files without changing permissions. Both uploaded summaries and the two target/draft/client objects in the execution log agree. [Curated data](006g-cert-reuse-r2-dgx-spark.json).

| Quantity | Miss | Hit |
| --- | ---: | ---: |
| Certificate lookup | 0.228 s | 0.224 s |
| Preflight wall | 84.575 s | 0.729 s |
| Wide bind | 31.127 s | 33.392 s |
| PLE bind | 25.604 s | 26.187 s |
| Draft expert bind | 0.876 s | 0.643 s |
| Weight timer | 90.782 s | 92.211 s |
| Server ready | 222.404 s | 222.096 s |
| Preflight + ready (derived) | 306.979 s | 222.825 s |
| Whole experiment including smoke/cleanup | 327.620 s | 244.294 s |
| Capacity | 5,799,936 | 5,799,936 |
| Smoke requests | 14/14 | 14/14 |

Preflight reduced 99.14%; whole experiment reduced 25.43% (83.326 s). The same input identity digest and all guards passed. The miss performed checkpoint fingerprint 39.147 s, wide native source proof 33.972 s and PLE proof 8.695 s; the hit reused those certificates and still checked the selected image read hashes, all final live SHA256s, native draft proof and role selection. All 55.026 GB of selected restoration verified in each run, same full capacity and final allocator metrics; no sampled process swap. No ownership or mode change. This is trusted-local-filesystem certification reuse, not a cryptographic signature or fresh whole-checkpoint hash on hit. Residual native weights, full quality and warmed throughput are not exhaustively verified.

The server weight timer did not improve; H4R remains faster at this stage. Hit wide file-read sum 32.230 s, hash-worker active sum 14.608 s, copy submit/wait sum 0.824 s, wide bind 33.392 s; PLE read 17.591 s plus SHA256 8.560 s. Final selected verification wide 14.209 s, PLE 8.224 s, draft 1.225 s; residual target iterator 22.959 s includes consumer time. These intervals overlap or sit outside the engine's weight timer; do not sum them as a startup breakdown. Host Cached before binding differs substantially (miss 81,168,000 KiB, hit 32,046,492 KiB); actual per-file residency was not measured. Single ordered pair, no cold-cache or causal whole-start comparison. Derived preflight+ready sum is not an independently measured end-to-end interval.

## Next: 006h full-extent I/O profile

The 55 GB restoration path is read-limited in several runs. Before further serving-code changes, measure the real 33.740 GB wide payload (280 block hashes) and 20.480 GB PLE source extents (128 source hashes) in the pinned CPU-only container. Reuse the verified 006g certificate only to identify the PLE extents and expected hashes; independently validate every payload hash on every successful scan. No full file hashing of unrelated extents, no payload duplication, no global cache eviction, and no GPU or production changes. Compare 1/4 file workers with buffered preadv and aligned O_DIRECT preadv. Use at most four 16 MiB mmap staging buffers; unaligned edges remain buffered and separately counted. Direct support is checked at runtime; unsupported mode is recorded, not silently mislabeled buffered. Read-only exact input mounts; reject wrong index, certificate, extents, checksums and changed file identities. Sample selected page-cache residency before/after with mincore (no payload access), process /proc/self/io read_bytes and host memory/swap counters. Worker sums are not wall time, and read_bytes is kernel process attribution, not a physical device counter. Four scans per group in fixed order, not matched-cache repeats; no artificially induced memory pressure. This measures read+hash throughput outside a live model, not end-to-end GPU restoration. Pick candidates for a subsequent matched serving experiment only from these measurements. The existing 006g certificate identity is unchanged by this independent new script (not a sglang_* runtime module). No raw certificate or weight redistribution.
