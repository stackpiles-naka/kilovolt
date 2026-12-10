# Research hypotheses

- H1: Capturing immutable post-load storage reduces repeat initialization overhead versus optimized engine-specific model loading under matched cache states. Falsified if matched restore time is not lower or repeated conversion remains.
- H2: Explicit canonical/native layout separation enables reuse of one artifact across compatible GPU architectures with less conversion work than the original loader, without weight or inference changes. Falsified if native ABI differences force equivalent reconstruction on every target or the artifact cannot safely bind tensors.
- H3: Capability-aware shared-memory restoration removes a measurable copy on DGX Spark without reducing sustained inference throughput beyond a predeclared margin. Falsified if the mapping is unsupported or slower overall.
- H4: Bounded asynchronous staging approaches the empirically measured I/O ceiling while reducing peak staging memory compared with unbounded eager loading. Falsified if synchronization and allocation overhead dominate.
- H5: The same restore core can serve multiple adapters with only explicit binding/layout logic. Falsified if core storage format requires incompatible per-engine redesigns.

All hypotheses untested. A rejected hypothesis is a valid research outcome. Revise claims only through a dated decision record and linked experiment.
