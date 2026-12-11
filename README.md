# KILOVOLT

**Portable, relocatable GPU memory images for faster LLM inference startup.**

KILOVOLT is an open research project exploring how to persist the *result* of model loading, rather than repeatedly reconstruct an inference-ready model from its distribution checkpoint.

**Status: Phase 1/2 with early Phase 4 optimization.** Experiment 003 on RTX 3080 Ti: median model load 5.940 s (Transformers) vs 3.307 s (KILOVOLT v3), **1.796x faster** (44.33% shorter). All 20 restore trials verified every captured storage byte and alias; first-token logits and 129 greedy tokens matched the fixed-prompt reference in all 25 comparison trials. Decode medians were similar, but memory overhead and throughput noninferiority, optimized-loader comparisons, cross-GPU portability and novelty remain open. [Results and limitations](research/results/003-rtx3080ti.md).

**DGX Spark baseline study (005g):** conventional SGLang role-aware loading reduced median target load from 229.77 s to 32.49 s (7.07x), combined weight loading from 250.70 s to 48.77 s (5.14x), and server readiness from 354.86 s to 176.78 s (50.18% shorter). Three starts per arm; 11 concurrent requests verified, KV capacity 98.76–100%, throughput medians slightly lower; formal equivalence not established. This is not memory-image restoration. [Results and limitations](research/results/005g-dgx-spark.md).

[日本語](README.ja.md) · [Roadmap](ROADMAP.md) · [Architecture](docs/architecture.md) · [Related work](docs/related-work.md) · [Benchmark protocol](research/benchmark-protocol.md) · [Run experiments](benchmarks/README.md)

## Research questions

- Can a relocatable image of initialized, immutable model storage avoid repeated allocation, conversion and layout work without changing model weights or inference quality?
- Can one portable payload be reused across different GPU architectures, with explicitly versioned hardware/engine-specific variants and safe fallback?
- Can a capability-aware restore path reduce redundant memory copies on unified-memory systems while preserving steady-state inference throughput?
- How close can file-backed restoration approach the measured storage-to-device bandwidth ceiling?

## Approach

```text
Distribution checkpoint --> conventional loader (one-time)
                         --> capture immutable post-load storage
                         --> portable payload + layout descriptors + optional native variants
                         --> validate compatibility / select restore backend
                         --> allocate or map --> bind tensors --> initialize remaining runtime
                         --> inference
```

We distinguish portable tensor semantics from native kernel-specific layouts. We do not assume that opaque GPU pointers, CUDA contexts, executable graphs, or arbitrary process memory are portable. A separate optional full-runtime checkpoint can be investigated after the core format is validated.

## Scope and constraints

Initial targets: NVIDIA CUDA, discrete RTX 3080 Ti and 4090, and unified-memory DGX Spark. Initial validation used Windows on RTX 3080 Ti; Linux and wider Windows compatibility remain goals. PyTorch is a proposed reference adapter, followed by engine adapters where justified. Other GPU vendors are not a current compatibility claim.

Preserve weight bits and storage aliasing where applicable, numerical behavior within declared tolerances, steady-state throughput, and available serving capacity. Do not silently reduce precision or context/concurrency to obtain a startup speedup.

Compare against optimized existing loaders and, where supported, NVIDIA Snapshot. Record cold-storage, warm-page-cache and resident-memory results separately. Publish negative results and complete measurement conditions.

## Research record

- [Hypotheses](research/hypotheses.md)
- [Experiment 001 plan](research/experiments/001-baseline.md) and [RTX 3080 Ti results](research/results/001-rtx3080ti.md)
- [Experiment 002: reference restore](research/experiments/002-restore-v0.md) and [RTX 3080 Ti results](research/results/002-rtx3080ti.md)
- [Experiment 003: restore pipeline](research/experiments/003-restore-pipeline.md) and [RTX 3080 Ti results](research/results/003-rtx3080ti.md)
- [Experiment 004: verified three-stage pipeline plan](research/experiments/004-verified-stage-pipeline.md)
- [Experiment 005g: role-aware SGLang baseline](research/experiments/005g-role-aware-sglang.md) and [DGX Spark results](research/results/005g-dgx-spark.md)
- [Decision log](research/decisions/0001-scope.md)
- [Results policy](research/results/README.md)

No model weights, memory dumps, credentials, private prompts or machine-specific secrets belong in this public repository. Users must obtain model files under their original licenses.

## License

Apache-2.0. See [LICENSE](LICENSE).
