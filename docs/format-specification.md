# KILOVOLT image format — design notes (not yet normative)

A candidate format consists of a versioned manifest plus aligned immutable binary storage blocks. Phase 2 will first prove capture/restore; exact wire layout is intentionally deferred until measurements.

Manifest fields under consideration:

- format major/minor, endianness, model/revision and source digest
- storage block ID, byte offset, byte length, alignment, digest
- tensor ID/name, shape, dtype, strides, storage ID, byte offset
- canonical representation ID and quantization metadata
- native representation/layout ABI ID, adapter and required device capabilities
- provenance (capture software, engine configuration, transformations)

No absolute virtual addresses or executable serialization. Storage aliases must survive restoration. Native variants must not be silently interpreted as canonical data. Unknown required features or incompatible major versions fail closed. Validation occurs before allocation or GPU access, using declared resource limits.

Open questions: block size, hash verification cost, manifest encoding, exact strides/packed dtype support, compression, deduplication and atomic multi-file publication. Each format choice requires an experiment or recorded rationale.
