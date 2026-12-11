# Experiment 006h — exact real-payload I/O profile

2026-12-11. Revision 3ac5271fe694936e398c4dec4affa7a3cd36871d, CPU CI 48784473346 passed. [Curated measurements](006h-io-profile-dgx-spark.json). All eight cases verified; per-file byte and checksum sums and execution log agree. Full experiment 103.143 s. Input stat guard passed.

| Group | Reader | Workers | Read + SHA256 wall (s) | GB/s | Resident before / after |
| --- | --- | ---: | ---: | ---: | ---: |
| Wide | O_DIRECT | 1 | 16.233 | 2.079 | 2.63% / 2.63% |
| Wide | O_DIRECT | 4 | 4.250 | 7.939 | 2.63% / 2.63% |
| Wide | Buffered | 1 | 48.047 | 0.702 | 2.63% / 100% |
| Wide | Buffered | 4 | 3.903 | 8.645 | 100% / 100% |
| PLE | O_DIRECT | 1 | 10.026 | 2.043 | 100% / 100% |
| PLE | O_DIRECT | 4 | 2.960 | 6.919 | 100% / 100% |
| PLE | Buffered | 1 | 9.163 | 2.235 | 100% / 100% |
| PLE | Buffered | 4 | 2.660 | 7.700 | 100% / 100% |

Wide 33,739,904,640 B / 280 digests; PLE 20,480,458,752 B / 128 digests. Total logical bytes scanned 216,881,453,568; 1,632 checksums. Four-worker direct results total 7.210 s across sequential groups. Direct aligned bytes wide 33,739,407,360 and PLE 20,479,918,080; remaining 497,280 and 540,672 B buffered edges. Four-worker direct process read_bytes deltas exactly match direct aligned bytes. Wide buffered one-worker process read_bytes was 32,853,180,416 and host Cached increased 30.597 GiB; direct4 increased Cached by only 800 KiB. Wide buffered4 process read_bytes delta zero; PLE buffered cases also zero. No swap-out in any case; one host page swap-in in buffered PLE1. Direct1/4 wide started with comparable low residency (not a controlled repeated cold test); 3.82x speedup. PLE direct4 vs direct1 3.39x. Hash durations are worker sums; direct4 wide SHA256 13.598 s and read 3.252 s summed, overlapping four workers. The strong result is bounded parallel direct reads with little new page-cache residency. Warm buffered4 was slightly faster; not comparable to cold buffered1. No assertion about physical NVMe peak; read_bytes is kernel process attribution. No GPU transfer, no live model or realistic shared-memory pressure, no startup speed claim.

## Next: 006i direct4 live integration

Opt-in four-file workers on the exact certified wide payload and PLE source. Preserve the legacy 006g path and MTP unchanged. Wide restore uses existing validated native CUDA destinations, allocates at most four fused blocks at once (202,375,168 B), four page-aligned pinned 16 MiB staging buffers plus alignment slack, and a stream per active file with completion before buffer reuse. Main thread binds native views after each group completes; reject shared destinations and any mismatch. PLE uses four aligned 16 MiB anonymous staging buffers, writes only disjoint certified row extents into the existing native pinned table, retains native row replay/loaded markers; current exact no-padding contract only. SHA256 per block/row on read, exact direct/edge byte counts, all existing final live hashes and draft proof, native role selection, postprocessing and capacity gates remain. This is O_DIRECT through host staging, not GPUDirect Storage. Unsupported direct reads abort the experiment, not silently fall back. No global cache eviction, extra full image, production change, or quantization change.

For comparable first diagnostic, seed a new private certificate with legacy mode (code identity changed; old certificate is not reused across code revisions). Then run legacy cache hit and direct4 cache hit with same input identity, runtime code, native command and source proof. Restore-I/O mode differs explicitly, independent of source certification. The certificate binds the new reader code too. Keep final verification serial to isolate read-path changes. Compare binding, actual read/hash/copy counts, end-to-ready, allocator/host memory, KV capacity and smoke. Ordered single runs, not definitive matched-cache speed claims. GPU integration not yet validated; additional per-worker pinned allocations and fused group temporaries may affect allocator fragmentation/capacity. Discard failed experiments.
