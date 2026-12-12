# Results

## Recorded results

- [Experiment 001: RTX 3080 Ti baseline](001-rtx3080ti.md)
- [Experiment 002: RTX 3080 Ti reference restoration](002-rtx3080ti.md) · [curated JSON measurements](002-rtx3080ti.json)
- [Experiment 003: RTX 3080 Ti pipeline ablation](003-rtx3080ti.md) · [curated JSON measurements](003-rtx3080ti.json)
- [Experiment 005g: DGX Spark optimized SGLang baseline](005g-dgx-spark.md) · [curated JSON measurements](005g-dgx-spark.json)
- [Experiment 005g: production startup follow-up](005g-production.md)
- [Experiment 006a: DGX Spark model inventory](006a-dgx-spark.md) · [curated JSON](006a-dgx-spark.json)
- [Experiment 006b sample: verified native storage restore](006b-sample-r2-dgx-spark.md) · [curated JSON](006b-sample-r2-dgx-spark.json)
- [Experiment 006c: first SGLang native binding pilot](006c-pilot-dgx-spark.md) · [curated JSON](006c-pilot-dgx-spark.json)
- [Experiment 006c: 33.74 GB wide restoration](006c-wide-dgx-spark.md) · [curated JSON](006c-wide-dgx-spark.json)
- [Experiment 006c: wide fast restoration](006c-wide-fast-dgx-spark.md) · [curated JSON](006c-wide-fast-dgx-spark.json)
- [Experiment 006c: readinto negative result](006c-wide-fast-readinto-dgx-spark.md) · [curated JSON](006c-wide-fast-readinto-dgx-spark.json)
- [Experiment 006d: verified full pinned PLE restoration](006d-ple-direct-dgx-spark.md) · [curated JSON](006d-ple-direct-dgx-spark.json)
- [Experiment 006e: native MTP expert restoration](006e-mtp-dgx-spark.md) · [curated JSON](006e-mtp-dgx-spark.json)
- [Experiment 006f: exact draft role selection](006f-draft-selective-dgx-spark.md) · [curated JSON](006f-draft-selective-dgx-spark.json)
- [Experiment 006g-r2: verified certification reuse](006g-cert-reuse-r2-dgx-spark.md) · [curated JSON](006g-cert-reuse-r2-dgx-spark.json)
- [Experiment 006h: exact real-payload I/O profile](006h-io-profile-dgx-spark.md) · [curated JSON](006h-io-profile-dgx-spark.json)
- [Experiment 006i: verified parallel direct native restoration](006i-direct4-dgx-spark.md) · [curated JSON](006i-direct4-dgx-spark.json)
- [Experiment 006j: initial attempt, capacity gate](006j-attempt-dgx-spark.md) · [curated JSON](006j-attempt-dgx-spark.json)
- [Experiment 006j-r2: parallel verification and capacity shortfall](006j-r2-dgx-spark.md) · [curated JSON](006j-r2-dgx-spark.json)
- [Experiment 006j-r3: staging reuse and remaining native capacity issue](006j-r3-dgx-spark.md) · [curated JSON](006j-r3-dgx-spark.json)
- [Experiment 006j-r4: native KV memory query contract](006j-r4-dgx-spark.md) · [curated JSON](006j-r4-dgx-spark.json)
- [Experiment 006j-r5: native budget trace and two full-capacity starts](006j-r5-dgx-spark.md) · [curated JSON](006j-r5-dgx-spark.json)
- [Experiment 006k: matched-protocol H4R vs restored serving](006k-dgx-spark.md) · [curated JSON](006k-dgx-spark.json)
- [Experiment 006l: exact observed post-load state](006l-dgx-spark.md) · [curated JSON](006l-dgx-spark.json)
- [Experiment 006m: source-proven residual image](006m-dgx-spark.md) · [curated JSON](006m-dgx-spark.json)
- [Experiment 006n: qualified residual serving comparison](006n-dgx-spark.md) · [curated JSON](006n-dgx-spark.json)
- [Experiment 006o: focused quality and throughput diagnostics](006o-dgx-spark.md) · [curated JSON](006o-dgx-spark.json)

Publish sanitized machine-readable data and a short interpretation under each experiment ID. Keep failed runs and negative results; link exact code revision, commands and benchmark configuration. Distinguish local storage cold starts, warm page cache, host-resident and device-resident conditions.

Do not commit model checkpoints, snapshots, credentials, private prompts, hostnames, private paths, serial numbers or raw system dumps. Check model redistribution licenses before publishing any derived artifact.
