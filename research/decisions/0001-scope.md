# ADR 0001 — Separate portable model images from runtime checkpoints

Date: 2026-12-10
Status: proposed research direction

## Context
The originating idea is to save a model's loaded GPU memory state to a file and restore it on subsequent runs. Full process checkpoint systems already exist and are valuable comparisons, but opaque execution state is not generally portable across GPU generations or software stacks.

## Decision
Start with immutable model-owned storage, relocatable references, explicit compatibility descriptors, and a reference restore path. Treat hardware-specific optimizations and runtime checkpoints as optional layers. Start Linux-first, with Windows and multiple inference engines as goals. Preserve inference quality and performance; prioritize honest matched-baseline results and public reproducibility over premature novelty claims.

## Consequences
Some model construction, runtime initialization and graph capture will still be needed. Native variants may require extra storage or conversion on another device. Unified memory needs capability and performance validation. If optimized existing loaders perform equally well, publish the negative result and reconsider the direction.
