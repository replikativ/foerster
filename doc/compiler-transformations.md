# Transformation contracts for Foerster

Design proposal following the [compiler review](compiler-review.md). The running
baseline is `6fccf60`. The numerical provider and the Raster consumer are
experiments on separate branches. None of the interfaces below are public APIs.

## One ordered program, several interpretations

Keep ModelCore as the lexically resolved definition. Normalize it once into a
structured, ordered program. Specialization produces the same language with
fewer unknowns. Introduce a derived Pattern dialect only when a pass actually
eliminates syntax or restricts operands. A proof of fixed site structure, for
example, is a semantic check even when the syntax stays the same.

A block has explicit inputs, ordered bindings and a terminator. Each binding
defines unique value IDs from atomic operands. Branches and loops own nested
blocks. Keep lexical IDs, source occurrences, runtime addresses and dense
buffer indices separate. A single source occurrence can create many addresses.
Represent law construction, validation, sampling, observing and adding a factor
as distinct operations where they have distinct evaluation points. Opaque
operations conservatively limit analysis. Execution can cross an opaque
boundary only via a supported handoff to the original runtime.

Use Pattern for grammars and guarded local rewrites. Verify scope, dominating
definitions, loop-carried arity, effect order and captures separately. Check
preservation against a reference interpreter and ordinary task execution.
A well-formed output can still compute the wrong measure.

### Example that the first pass must preserve

```clojure
(observe (normal 0 -1)
         (do (sample (normal 0 -2) :id :aux) 0.0)
         :id :y)
```

On the baseline the task rejects scale -1 first. Automatic joint scoring
rejects -2 first. Both agree on the exception class. Record the construction
of the outer law before evaluating the observed value, even though the
nested sample occurs before the outer observation. Until this works, decline
such lowering. Compare exception data and the ordered event prefix in tests.

## Derived views

| View | Inputs and output | Required evidence |
| --- | --- | --- |
| Score | Bound choices and data to ordered contributions and total | Every target factor accounted for exactly once, including support checks and any change-of-variables terms |
| Draw | Data and explicit stream to choices | Correct draw order, address layout and consumption for the specified sampling policy |
| Trace edit | Prior trace, constraints or selection, changed inputs and caller requirements to an edit schedule | Retention policy, control and address dependencies, score changes, discard and weight accounting, runtime authority |
| Numeric region | Typed captures and active coordinates to requested values or derivatives | Closed inputs, representation, shape, effect and reduction contracts, plus differentiability for gradient requests |
| Reconstruction | Internal coordinates and any conditional randomness to public values | Original addresses, support, model result and promised diagnostics |

A score view can be a factor graph. It cannot establish the order in which
a model evaluates a law, arguments and nested sites. Preserve a mapping to
the ordered program for strict computations and diagnostics.

### Change propagation example

```clojure
(let [mu (sample (normal 0 1) :id :mu)
      x  (sample (normal mu 1) :id :x)
      s  (simulate x)]
  (observe (sensor s) y :id :y)
  s)
```

For an update of mu retaining x, the law and score of x change. Its value
does not. If simulate depends only on x and the unchanged environment and
the runtime permits reuse, the simulator result can survive. The same
reasoning fails if the proposal regenerates x, a captured input changes,
control changes an address, or an effect handler requires execution.

Propagate possible changes forward, distinguishing value, law, score and
structural changes. Propagate demand backward from the requested outputs.
Reuse needs a valid cached value and a runtime contract for skipping the
work. Initially compute this schedule in shadow mode. Compare it to the
existing [GFI](../src/org/replikativ/foerster/runtime/gfi.cljc) for update
and regenerate, including changed support, added and removed sites, weights,
cancellation and world ownership. Keep ordinary replay for unknown cases.

## What to borrow

* [Gen static update](https://github.com/probcomp/Gen.jl/blob/c9409324/src/static_ir/update.jl)
  separates changes to inputs from changes to values, then determines needed
  computations backward. Compile selected operations of Foerster's existing
  interface. Preserve its trace semantics and Spindel lifecycle.
* [PyMC measurable rewriting](https://github.com/pymc-devs/pymc/blob/2175bce56/pymc/logprob/rewriting.py)
  marks conditioning points before deriving probabilities. Keep factor
  identities and measure information through mixtures, transforms and
  marginalization. A gradient up to a constant cannot stand in for evidence
  or pointwise likelihood. A removed latent may require conditional sampling
  to restore public draws.
* [NumPyro handlers](https://num.pyro.ai/en/stable/handlers.html) motivate
  separate interpretations for seed, substitute, condition, replay and trace.
  Specify their composition order in tests. A fixed parameter supplied for
  scoring and an observation can share a numerical value but have different
  proposal semantics. [Reparameterization](https://num.pyro.ai/en/stable/reparam.html)
  should carry a reconstruction map. Keep it distinct from unconstraining
  support in [block](../src/org/replikativ/foerster/block.cljc).
* [Jaxpr](https://docs.jax.dev/en/latest/601/jaxpr.html) motivates explicit
  typed inputs, constants, equations and results inside closed regions.
  Preserve [scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html)
  for sequential state and independent axes for batching. Keep chains,
  particles, observations, event dimensions and enumeration axes distinct.
  A loop with a known length is insufficient evidence of independence.

## Raster boundary and migration

The numerical contract should distinguish static structure, rebindable input
buffers, latent coordinates, active derivative inputs and requested outputs.
Include precision, ordered accumulation, validation requirements and an
explicit score convention. Derivative-only providers can pair with reference
scoring. Require complete incident-factor coverage for a conditional gradient.
Coordinate transforms and Jacobians must have exactly one owner.

1. Feed the existing JVM emitter and an interpreter from the ordered program.
   Verify scores, failure prefixes, seed consumption, traces and results
   before removing the old scheduling machinery.
2. Adapt the experimental foerster-raster CPU provider to the numerical view.
   Start with the existing generated deftm path. Compare constrained gradients
   to finite differences, and rebind same-layout datasets without stale captures.
3. Add a supported Raster input before AD if it removes duplicate resolution.
   Keep a thin adapter for layout, capability checking, compiled artifact
   lifetime and data binding. Move compiler-specific arity limits into Raster.
4. Migrate foerster-marketing's raster-block and AOT callers before removing
   compatibility wrappers. Preserve the explicit density path for external
   models. Expose inferred blocks to ordinary users through planning.
5. Test compact scans, independent plate batching, and exact elimination of
   a finite latent on separate models. Compare a small state-space model
   against enumeration and verify reconstruction of retained trajectories.
   Measure compile time, retained memory and execution separately.
