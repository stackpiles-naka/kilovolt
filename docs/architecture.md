# Proposed architecture (draft)

## Object of capture

Capture model-owned, immutable storage after load-time conversion and validation, excluding allocator slack, uninitialized buffers, request KV caches, credentials and process memory. Shared or tied tensors must refer to the same storage object. Never serialize arbitrary pointer-bearing memory as if it were portable.

The portable artifact is not a CUDA checkpoint and is not guaranteed to be smaller than the original model. Capture must quiesce writes and synchronize relevant streams.

## Image layers

1. **Canonical payload**: logical tensor storage preserving the chosen checkpoint precision; portable where dtype semantics and adapter support agree.
2. **Native variants**: optional kernel-ready packed/fused layouts with explicit layout ABI identifiers and compatibility requirements. Avoid duplicating canonical bytes unless needed; deduplicate identical blocks.
3. **Manifest**: version, model revision, quantization schema, source hashes, tensor IDs, shapes, dtype, strides, storage IDs, relative byte offsets, sizes, alignment, integrity digests, variants and required features.
4. **Optional runtime caches**: separately keyed compiled artifacts, tuning metadata or graph-related state; never treated as a cross-GPU guarantee.

## Restoration

Select exact native variant only when compatibility is proven (engine adapter/layout ABI, quantization and required CUDA capabilities). Otherwise select canonical payload and perform required conversions or fall back to normal loading. Reject invalid versions, unsupported features, out-of-bounds references, inconsistent aliases or corrupt data before exposing tensors.

Allocate appropriately aligned device arenas or supported shared-memory regions, transfer/map blocks, reconstruct views via relative offsets, then build remaining runtime state. The runtime may choose different addresses in every process. Reconstruct rather than reuse raw CUDA handles and pointers.

Proposed backends:
- reference staged reads and host-to-device copy;
- bounded pinned staging with asynchronous double buffering;
- GDS/cuFile on supported configurations, with actual direct/fallback path recorded;
- unified memory mapping on supported configurations; capability probes and sustained kernel bandwidth tests are required.

The format is backend-independent in principle, not automatically kernel- or engine-independent. Different quantization formats may require distinct representations. Full-process checkpoint is a separate optional comparison.

## Threat and failure model

Treat artifacts as untrusted bytes; no pickle, executable code, or arbitrary pointer dereference in the core reader. Check arithmetic overflow, ranges, alignment, shape/stride and allocation limits; validate checksums. Integrity hashes alone do not authenticate the publisher. Write via temporary files and atomic publication where supported; incomplete snapshots must not be restored. Capture only model-owned data; never publish actual memory snapshots by default.
