# Experiment 006c-pilot — first native SGLang serving with directly restored storage

2026-12-11. Completed. Code revision 86f03138246bf8541c101727d378b938896c68ed; CPU CI 48749995743 passed. [Curated data](006c-pilot-dgx-spark.json).

| Quantity | Observed |
| --- | ---: |
| Directly rebound CUDA bytes | 856,162,496 |
| All sample bytes verified after native postprocessing | 872,939,712 |
| Source comparisons / blocks / views | 1544 / 9 / 14 |
| Omitted native checkpoint keys / bytes | 1543 / 856,162,432 |
| Restore and native binding | 0.801600 s |
| Post-load byte and metadata verification | 1.245836 s |
| CUDA allocated bytes before / after binding | 39,066,598,912 / 39,066,598,912 |
| Target / draft / combined weight load | 43.57 / 9.06 / 52.6293 s |
| Container creation-to-ready polling | 162.3647 s |
| Graph capture (target / draft decode / extend) | 43.345 / 2.745 / 0.467 s |
| Reported KV capacity | 5,799,936 (100% requested) |
| Running-request limit / context | 11 / 524,288 |
| Client requests completed | 14/14 |

Restored layer 0 GDN fusion, convolution view, A_log and dt_bias parameter aliases, and FP8 MoE data were bound into the live engine before loading the other native checkpoint tensors. Engine-native postprocessing ran and the selected block digests, view descriptors and 1,544 source comparisons passed again. Full PLE and draft remained native; the 16 MiB PLE prefix was verified but not rebound. All five target verification graph batch sizes and draft graphs were captured. The server completed startup, generated three short 64-token probes and 11 concurrent 64-token requests (704 output tokens in 9.3423 s including prefill/JIT/HTTP). The smoke batch is not comparable to the warmed 005g throughput benchmark. The 64-token probes are truncated, not task accuracy results. The four kernel data-race warnings and two FP4 KV warnings remain; freeze_gc succeeded, and the shutdown had a leaked-semaphore warning. No runtime errors in the measured requests.

The underlying iterator still read all 33 shards in each role; this experiment proves integration, not speedup. No full-model weight equality, sustained performance or long-context equivalence claim. The post-load sample check precedes final runtime setup; later unselected state was not exhaustively checked. All nine source files are represented by hashes in the curated report, not redistributed.

## Next: 006c-wide

Expand the source-proven subset to all 40 MoE blocks and 30 GDN layers, expected 33,739,904,640 bytes (86.27% of 006a enumerated target GPU storage) and 61,650 source keys. Keep PLE, full-attention projection data, vision and remaining target state and draft native. Use the same exact image/config and source comparison contract, including explicitly named A_log widening in GDN layers. Require all layer shapes, exact source key counts, disjoint per-layer selected storages, bytes, block/view counts, manifests and SHA256. Capture one layer at a time with fsync; store per-layer manifests and an index; refuse incomplete captures. Rebind in a new container, at most one additional layer resident during each restore; native Parameter objects stay intact. Re-run native postprocessing and verify every selected layer against the image and checkpoint before serving. Exercise the same client smoke test and report capacity. Original iterator still reads omitted source keys; source-proof rereads and per-layer hash/readback add time, so no speedup goal for this step. Later replace source I/O and optimize restoration; full PLE and draft are separate stages. At least 36 GiB free disk required for the wide capture; images remain on Spark, not uploaded. First full wide GPU test is pending.
