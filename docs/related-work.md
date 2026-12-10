# Related work and differentiation

Initial literature review, 2026-12-10. The proposed direction is a research hypothesis, not a claim of first invention. Links describe upstream approaches; their reported performance is not a KILOVOLT result.

| Work | Relevant capabilities | KILOVOLT comparison |
| --- | --- | --- |
| [ServerlessLLM (OSDI 2024)](https://www.usenix.org/conference/osdi24/presentation/fu) | Loading-oriented checkpoints and multi-tier bandwidth utilization | Strong direct baseline; optimized format and contiguous transfers alone are not novel |
| [NVIDIA Snapshot, Nov 2026](https://developer.nvidia.com/blog/start-and-restore-gpu-workloads-in-seconds-with-nvidia-snapshot/) | Initialized CPU/GPU workload checkpoints and restore on compatible nodes; described same GPU model and driver requirement | Compare runtime restoration separately; investigate portability of model-owned storage across GPU architectures rather than process images |
| [Dynamo Snapshot](https://docs.nvidia.com/dynamo/v1.6.1/kubernetes/operations/cold-start-optimizations/dynamo-snapshot) | Kubernetes GPU-worker checkpointing via CRIU and CUDA checkpoint | Compare deployment scope, compatibility, and readiness time where supported |
| [CUDA Checkpointing API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CHECKPOINT.html) | Driver-managed GPU state checkpoint/restore on Linux | Optional full-runtime comparison; not the foundation of portable core format |
| [vLLM loaders](https://docs.vllm.ai/en/stable/api/vllm/config/load/) | Safetensors, InstantTensor, Tensorizer, sharded state, Run:ai, ModelExpress, IPC cache | Compare applicable optimized loaders; IPC resident-cache results are a separate residency regime |
| [Poppins (arXiv:2612.15109, Dec 2026 preprint)](https://arxiv.org/abs/2612.15109) | Lossless compression with GPU decompression and multi-tier loading | Compression is complementary and already prior art; compare if implemented |
| [GPUDirect Storage](https://docs.nvidia.com/gpudirect-storage/overview-guide/functional-overview.html) | Direct storage/device path subject to platform support | Candidate I/O backend, not novel by itself |
| [DGX Spark CUDA porting guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/porting/cuda.html) | Unified physical memory with CPU/peripheral accessibility constraints for device allocations | Test rather than assume zero-copy and record allocation type/actual access path |

## Working contribution hypothesis

The candidate contribution is a compatibility-aware, relocatable representation of *post-load model storage*, with reusable canonical blocks and optional native variants, and selection of the fastest compatible restore path across discrete and unified-memory hardware.

Optimized serialization, tensor offsets, pre-sharding, native weight caching, GPU checkpointing, zero-copy and direct I/O all have prior art. The combination is not sufficient evidence of novelty. Before making publication claims, investigate implementation overlap, add further literature and establish a reproducible improvement or clearly demonstrated portability advantage.

Report full startup versus weight-only measurements separately, and avoid comparing a RAM-resident cache with a cold SSD baseline as though they had identical resource costs.
