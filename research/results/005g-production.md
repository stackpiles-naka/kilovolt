# Experiment 005g — production startup follow-up

2026-12-11. User-reported production smoke startup on DGX Spark after H4R installation. The installed production Docker image ID matched the experimental image, and both source checksums matched the originals used for the study. The local sidecar command-generation dry run passed. The optimized configuration is selected only for the tested 524,288-context / 11-request profile, with existing production allocator settings preserved. The original sidecar is backed up; a disable marker or an image/overlay mismatch selects the original command at subsequent launches. No automatic retry after a runtime failure is implemented.

| Metric | Production observation |
| --- | ---: |
| Target weight load | 36.62 s |
| Draft weight load | 17.06 s |
| Sum of logged role load times | 53.68 s |
| Target allocator reclaim | 0.3603833619854413 s |
| Draft allocator reclaim | 0.2372708810144104 s |
| Target CUDA allocated bytes (before/after) | 39,129,216,512 / 39,129,216,512 |
| Target CUDA reserved bytes (before/after) | 39,852,179,456 / 39,705,378,816 |
| Draft CUDA allocated bytes (before/after) | 42,075,618,816 / 42,075,618,816 |
| Draft CUDA reserved bytes (before/after) | 42,578,477,056 / 42,578,477,056 |
| Actual KV token capacity | 5,799,936 |
| Configured running requests | 11 |
| Context limit | 524,288 |

Log confirms target mmap disabled, draft mmap enabled, both reclaim calls completed and server ready. Target reserved-memory reduction: 140 MiB; allocated bytes unchanged within both reclaim calls. Container creation-to-ready wall time and production inference benchmark were not recorded in the supplied excerpt. Production uses expandable CUDA allocator segments, so this is a separate observation, not a matched repeat of the six 005g experiment starts. No production throughput/quality equivalence claim.

User reports first public announcement posted: https://x.com/StackPilesKK/status/2131277556481749337 . Link supplied by user; content not independently verified in this record. This announcement concerns conventional-loader optimization, not direct memory-image restore.
