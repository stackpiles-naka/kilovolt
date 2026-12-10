# KILOVOLT

**Portable, relocatable GPU memory images for faster LLM inference startup.**

KILOVOLT is an open research project exploring how to persist the *result* of model loading, rather than repeatedly reconstruct an inference-ready model from its distribution checkpoint.

**Status: Phase 1/2 — RTX 3080 Ti reference capture/restore validated.** Five restores verified all captured GPU storage bytes and aliases; fixed-prompt first-token logits matched exactly. Median model load: 6.550 s conventional vs 5.920 s KILOVOLT v0 (1.106x). Throughput/memory preservation, cross-GPU compatibility and novelty remain unvalidated. [Results and limitations](research/results/002-rtx3080ti.md).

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
- [Experiment 003: restore pipeline plan](research/experiments/003-restore-pipeline.md)
- [Decision log](research/decisions/0001-scope.md)
- [Results policy](research/results/README.md)

No model weights, memory dumps, credentials, private prompts or machine-specific secrets belong in this public repository. Users must obtain model files under their original licenses.

## License

Apache-2.0. See [LICENSE](LICENSE).
