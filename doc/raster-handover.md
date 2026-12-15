# Foerster compiler checkpoint before the Raster consolidation

The reproducible code snapshot is Foerster `168f883` on
[design/ordered-model-ir](https://github.com/replikativ/foerster/tree/168f883).
Use this branch for research only. Start release changes from main.
The research snapshot predates review fixes and includes a second interpreter,
an experimental scoring emitter and changes to HMC. Do not merge it wholesale.

## Release boundary

* [#154](https://github.com/replikativ/foerster/pull/154) limits folding to
  inert inputs and closed operations. Unsupported work, including discarded
  callbacks and nested sites that could move law validation, can prevent
  compilation. The explicit API reports a static refusal.
* [#155](https://github.com/replikativ/foerster/pull/155) preserves shared
  expression identity when embedding the graph and computing affine summaries.
  The existing emitter has a per-output guard against excessive duplication.
  This guard cannot guarantee a JVM method fits the bytecode limit.

Treat these PRs as the source for the reviewed changes. The archived emitter
moved an exception ahead of an earlier arithmetic overflow when normalizing
operands of a variadic call. A broad lowering also exceeded the JVM method
limit in a 127-observation pointwise scorer. Keep both controls when resuming
work on code generation. Check direct and let-bound law validation order,
including intervening effects, against ordinary execution.

## Why the Spindel integration is separate

[Spindel #507](https://github.com/replikativ/spindel/pull/507) shipped the
inspection frontend. This experiment consumes version 0.2.223. The
[Foerster adapter](../src/org/replikativ/foerster/analysis/ir.clj) projects
resolved calls and effects into distribution constructors, Math operations
and sites. It also chooses which wrapper macros to inspect. In this snapshot
the definition walker in src already uses that adapter. The ordered-ir alias
adds the experimental transforms and tests. Removing the alias does not
restore the old definition walker.

A future frontend PR can be developed independently of Raster. Compare
graphs, addresses, refusal reasons, lexical resolution, macro expansion
counts, observed callback effects and exception order before replacing
the walker. Include custom effects, async tasks, tracked reads, dynamic
control flow and forks. Inspecting a task confers no authority to execute
a callback, bypass a checkpoint or replay a live effect. Keep the ordinary
Spindel task as the reference and fallback. Do not expose a user switch
for a second incomplete compiler.

## Evidence and reproduction

Use JDK 25. The [migration audit](ordered-migration.md) describes the
ordered shadow interpreter, numerical residuals, local forces and retained
results. The [cross-system ladder](../experiments/comparison/ladder/README.md)
is a separate inference comparison. For numerical scaling, follow the
[pinned drivers](https://github.com/replikativ/foerster-raster/tree/def11ea/experiments/foerster_raster/numerical/scale)
on Foerster-Raster branch experiment/ordered-numeric at `def11ea`.

The scale run used Raster `bd8d04ed` and Marketing `6214db9`. Raster
`d027b6a1` includes the subsequent region-copy improvement. The allocation
proposal is at `593086c3` on the local Raster experiment/loop-adjoint-liveness
branch. These commits extend the original branch behind Raster #1577.
An incremental backup called `raster-loop-adjoint.bundle` requires Raster
`26e3a571` in the receiving repository. Verify it with git bundle verify
before fetching its branch. Marketing main includes the release upgrade
through a squash. Recheck the workload against current dependencies before
using timings as a new baseline.

The three ordered kernels and two Marketing models passed 38 fixed-point
comparisons. At 608 golf observations, the experimental fused gradient
reduced warm time from about 79 to 40 microseconds, close to PyMC at 39.
The flat Marketing gradient at 100k synthetic rows allocated about 951 MB
on the caller. The eight-panel hierarchical gradient took 2.92 seconds.
A separate integer-indexed version took 43 ms versus 6.15 ms in PyMC.
The indexed version changed both the data layout and amplitude evaluation.
It only covers the tested panel cases. The short sampling pilots missed
convergence gates. Kernel timings cannot establish sampling efficiency.

## Resume with Raster

1. Trace allocation and fallback decisions through product lowering,
   optional cotangents and helper extraction. Keep one unrelated escape,
   wide continuations and mixed precision as adversarial controls.
2. Keep derivative selection separate from storage and scheduling.
   Preserve absent versus zero seeds, replay and mutation checks, arithmetic
   order and physical precision. Verify zero trips and repeated gathers.
3. Re-run the original fixtures before modifying model code. Measure
   compilation, allocation slope, latency, gradient parity and qualified
   sampling separately. Use the experimental fused lowering as a diagnostic.
4. Revisit the Spindel adapter and ordered compiler in small changes.
   Keep the bridge until its AOT, block and downstream callers have proven
   replacements. Recheck the full trace acceptance rule for local HMC forces
   before changing any replay boundary.
