# Experiment 006e — native MTP expert image

2026-12-11. [Curated measurements](006e-mtp-dgx-spark.json). Code revision 6274ca64c526527ce53e464218ff69929436b37e. CPU PR CI 48768396663 and merged main CI 48772064624 passed. Capture, rebind and execution reports agree exactly for target/draft/client objects. Both checkpoint stat guards passed.

| Metric | Result |
| --- | ---: |
| Captured and restored MTP expert bytes | 805,502,976 |
| Distinct MTP expert blocks / original source tensors | 4 / 1,536 |
| Capture (excluding native load) | 1.244 s |
| Native storage restore/bind | 0.714 s |
| Final draft source and image verification | 1.217 s |
| Cumulative verified target+draft direct bytes | 55,025,866,368 |
| Observed role-local storage coverage (before cross-role deduplication) | 87.62% |
| Target residual native materialization | 5,936,203,514 B |
| Draft residual native materialization | 59,351,062,010 B |
| Target/draft iterator elapsed | 17.229 / 14.830 s |
| Server load_weight / ready | 110.430 / 263.961 s |
| Rebind entire experiment | 389.042 s |
| KV capacity / context / max running | 5,799,936 / 524,288 / 11 |
| Smoke test | 14/14 |

The four FP8/FP32 draft expert Parameters were restored in a fresh process, preserving original Parameter and storage identities and exact source bytes. Target wide and PLE checks also passed. The final allocated/reserved/inactive split counts match 006d for both roles. Capacity gate passed. Other draft parameters and generated buffers remain native; later cross-role aliases have not been established.

Compared with 006d, PLE restore fell from 28.032 to 18.585 s. Wide bind reclaim fell from 13.437 to 0.317 s, but wide payload read sum grew from 38.108 to 49.945 s; thus wide restore/bind remained 51.244 s. Cache residency/I/O and shared-memory pressure remain uncontrolled. SGLang's weight timer is not necessarily inclusive of post-load validation. 006e is still slower than the 005g H4R median; no speed, quality or throughput equivalence claim from these single-start runs.

## Next: 006f draft role selection

The inherited draft loader applies its native key mapper, handles either embedding name, skips rotary inv_freq and non-MTP names, then processes remaining MTP weights. The 006e expert-only selective filter still materializes 59.351 GB of checkpoint tensors, most ignored by that code. Add opt-in role filtering with exact pinned qwen3_5_mtp.py hash, checkpoint key/payload totals, actual mapper equivalence on the original and retained ordered header streams, and an observed native loader input key/order/extent gate. Preserve the embedding and every potentially accepted MTP key except the independently verified expert subset. Keep source prefix/model-index transforms unsupported (fail closed). No changes to quantization, postprocessing, target restore, verification, or production service. Reuse the existing wide and MTP images. Compare with 006e and then use matched repetitions for any speed claim. This optimization removes redundant source materialization; not a new image coverage claim. Full remaining target/draft coverage and shared aliases remain open.
