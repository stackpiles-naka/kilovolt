# Experiment 001 — baseline and bottleneck decomposition

Status: planned (2026-12-10).

## Question
How much of startup time is actual storage I/O, transfer, weight conversion, or runtime initialization on the target systems?

## Procedure
1. Measure sequential read bandwidth from the target local SSD and host/device transfer bandwidth with bounded buffers; record exact methods and cache state.
2. Use one small dense checkpoint that fits the least-capacious target GPU; hold model revision, precision and engine settings fixed.
3. Start a fresh process for each trial and instrument storage reads, allocation, weight loading, repacking and readiness. Measure both cold and warm regimes separately.
4. Measure first token and sustained inference under matched settings.
5. Where supported, compare an optimized loader; document unsupported paths rather than silently substituting them.

## Output
Sanitized JSON raw samples and summary with exact commands, environment and git SHA. Include baseline measurement errors as results. No experiment has yet been run.

## Exit gate
A reproducible decomposition and measured bandwidth ceiling on at least one target platform, followed by cross-platform replication before portability claims. Select Phase 2 implementation priorities from the measured bottleneck.
