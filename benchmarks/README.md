# Experiment 001: reference baseline v0

This script is an initial measurement tool, not a complete Phase 1 result. It does not implement KILOVOLT restoration.

## Setup

Use Python 3.10+ with a working CUDA-enabled PyTorch installation suitable for your GPU/driver/OS. For DGX Spark use an NVIDIA-supported ARM64 environment; do not replace an existing working torch build. Install the benchmark dependencies in an isolated environment:

```sh
python -m pip install -r requirements-benchmark.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvidia-smi
```

The initial model is Qwen/Qwen2.5-1.5B-Instruct (BF16, approximately 3.09 GB of weights, Apache-2.0). Allow sufficient storage and free GPU memory. Do not run on an already serving GPU with insufficient headroom. No cache eviction, service restart, or driver configuration change is performed.

## Run

```sh
python -m benchmarks.baseline --device cuda:0 --trials 5 --cache-state warm --output local-results/experiment001.json
```

Select the desired CUDA-visible device; its index may differ from nvidia-smi under CUDA_VISIBLE_DEVICES. Download and revision resolution are outside startup timings. The report records the resolved model SHA and file SHA-256 digests. Replicate on other devices using `--revision <resolved SHA>`; use `--local-files-only` after the snapshot is cached.

For a first-start observation without explicit pre-reading:

```sh
python -m benchmarks.baseline --device cuda:0 --trials 1 --cache-state unknown --local-files-only --output local-results/experiment001-unknown.json
```

An unknown or newly downloaded cache state is **not cold storage**. A warm run explicitly reads the weight files before launching each fresh child; actual residency is not guaranteed. Linux process read_bytes deltas provide an additional indicator, not a full direct-I/O measurement. Genuine cold/direct storage measurement is deferred to an isolated follow-up (never flush system-wide caches on a production host).

## Measurements

- Process launch to model ready and first greedy token; startup stage wall times with CUDA synchronization.
- Transformers from_pretrained aggregate (not separate I/O, allocation, conversion and transfer timings).
- Fixed greedy prefill and 32 additional decode steps; record tokens/sec and generated IDs.
- Independent buffered file-read probe after the trials and pageable/pinned host-to-device copy probes using a bounded reused buffer.
- Device identity, CUDA/PyTorch/engine versions, model revision, hashes and allocator peak counters.
- Raw per-trial timings and median/range; partial reports survive worker failures and the command exits nonzero.

This is batch size one, not a server or CUDA graph benchmark. Full stage decomposition, controlled cold I/O, optimized-loader comparisons and concurrency tests remain to be implemented. Review reports for secrets before publishing; output files under local-results are ignored by Git.

## CPU-only tests

```sh
python -m unittest discover -s tests -v
```

No GPU or model download is required for these tests.
