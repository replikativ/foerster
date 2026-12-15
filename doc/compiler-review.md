# Compiler review and proposed boundaries

Phase A, based on Foerster `61770db`, Spindel `0.2.214` and partial-CPS
`0.1.77`. The numerical provider in Foerster `604fcdd` and the CPU
experiment in foerster-raster `078e7cb` are separate prototypes.

**Decision proposed for review.** Preserve ordinary task execution as the
reference. Give Foerster one representation of ordered model computations
and derive smaller views for probability, replay and numerical code. Keep
Spindel responsible for effect execution and Raster responsible for numeric
optimization. Start with two defects on main before changing the compiler
interface or enabling more automatic paths.

## Implementation update after Phase A

The measurements below under “Evidence on main” describe the original
revision. The audit now reports emitted additions as well. It computes
the size of the equivalent tree from the recurrence so the probe itself
does bounded work.

* **Constant folding.** [fold](../src/org/replikativ/foerster/analysis/fold.clj)
  evaluates a closed set of Clojure intrinsics over inert values. The
  symbolic interpreter distinguishes a constant (including false or nil),
  a residual expression and a failed fold. Calls such as `lgamma` and
  distribution constructors stay in the generated program. With the
  replacement in the audit, explanation makes zero calls and selects
  trace execution. Ordinary Clojure core semantics are assumed. This
  does not sandbox macro expansion or freeze Vars after planning.
  A residual call in a position requiring a constant can reduce coverage.
  Narrow integer and float constants retain casts in emitted expressions.
  Closed calls with a NaN or negative zero operand decline static execution
  because boxed operations can disagree with primitive host operations.
* **Expression sharing.** [dag](../src/org/replikativ/foerster/analysis/dag.clj)
  preserves identity when embedding graph data, memoizes affine analysis
  and lowers shared computations to lexical bindings. Two independent
  calls with equal syntax remain independent. A branch sees definitions
  that dominate it. Its local definitions cannot escape into a sibling.
  The doubling models through 128 bindings now compile with one emitted
  addition per binding. Tests execute the joint, pointwise and result
  functions. The graph still exposes nested forms, so external tree
  walkers and printers can revisit the same node exponentially often.
* **Limits.** Scoring and drawing split methods at site boundaries.
  Each chunk starts with at most 128 sites. A chunk whose scheduled
  expressions exceed 640 nodes splits in half until it fits or contains
  one site. Draw chunks fill one latent buffer in order. Separate chunks,
  draws and result functions can recompute expressions.
  The 512-node expansion budget per site expression or result limits
  duplication across branches. It is a conservative planning heuristic,
  with no guarantee on JVM bytecode size. It does not limit the number
  of observations. Compiler-specific ordering information stays out of
  the public dependency graph.

A local JDK 25 probe compared warmed density functions with eight
doublings and with 128 ordinary observations. The shared case was faster
with matching checksums. Separate JVMs showed higher allocation in the
ordinary case with the patch. JFR attributed the difference mainly to
boxed arithmetic in Normal scoring. Loading both emitters against the
same analyzer in one JVM gave equal steady-state allocation for that
case. The process-level difference remains unexplained. These microbenchmarks
do not establish an end-to-end inference speedup.

### From a definition to an executable

The JVM static path has five stages. The user still writes `analysis/model`.
The ordinary task remains available to tracing and continues to own effects.

1. **Resolve the definition.** [ir/resolve-form](../src/org/replikativ/foerster/analysis/ir.clj)
   produces nested operations with ordered operands. Each lexical binding
   has a definition-local integer ID. Branch arms and loop bodies remain
   separate blocks. A call through a local cannot accidentally resolve to
   an effect or distribution with the same spelling. The model retains
   this immutable program and the original source for existing consumers.
   The resolver leaves user macros opaque, including in dead branches.
   Reaching one during specialization prevents static execution. Public
   graphs mark it unknown and may omit sites created by expansion. Selected
   framework macros such as `with-path` expand for graph inspection only.
   Automatic inspection declines legacy definitions without a program.
2. **Interpret a particular input.** [analysis/walk](../src/org/replikativ/foerster/analysis.clj)
   propagates constants, dependencies and residual expressions. A concrete
   loop can carry symbolic samples if its control is known. It records
   each iteration once. On ambiguous control or budget exhaustion the
   interpreter restores its local graph snapshot and derives the symbolic
   loop summary. This rollback only affects analysis data. No model effect
   has run. Public plate discovery still uses the dependency fixed point.
3. **Project dependencies and validate strict uses.** An eager operation
   that might throw gets an instruction ID, a branch scope and its position
   among the sites. The compiler projection stores the instruction table
   once. Sites retain the IDs they need. The public graph omits this
   compiler state. Discarded checks and unconsumed constructors still
   prevent emission. An unsupported operation also blocks explicit
   compilation, including a discarded callback. Explicit requests can
   still accept supplied distributions and implicit site addresses.
4. **Choose an execution strategy.** [planning](../src/org/replikativ/foerster/inference/planning.clj)
   checks capabilities and graph eligibility. The builder captures that
   specific graph. Materializing the plan twice gives fresh scorer state
   without repeating resolution, interpretation or validation. Direct
   compilation checks its own input. Independent calls to explanation
   and planning still specialize separately.
5. **Emit the requested outputs.** [compiled](../src/org/replikativ/foerster/inference/compiled.clj)
   schedules all top-level strict instructions for joint and full
   pointwise scores, including checks used only by the result. A check
   after the last site runs after computing its score. Draws, isolated
   priors and observation diagnostics select their own dependencies.
   The scheduler restores definition order before splitting methods.
   Branch-local steps stay inside their own arm. A density-only request
   skips generating draw and result functions.
   The expression budget reports the first oversized root. Small roots
   share a traversal while their union fits. When the union exceeds the
   limit the current root gets its own check.

For example, if `a` and `b` can both throw, a model that binds `a` before
`b` and returns `[b a]` must report a failure in `a` first. Reconstructing
only the final vector loses that information. The scheduled form visits
`a`, then `b`, then builds the vector from the two saved values. The same
rule applies when the two uses are in different observation chunks.

**Evidence.** [Interpreter tests](../test/org/replikativ/foerster/ir_test.clj)
compare the result, addresses, per-site scores and summed density with
ordinary Spindel traces at the same sampled coordinates. The comparison
covers zero, one and three observations with two dependent latents and
a branch in the initial state. The audit exercises larger instances.
A local comparison with Foerster `f2ea009` on 216 task bodies (508 sites)
found no differences in site counts, fact-kind frequencies, site kinds,
reads, control, address dependencies, loop membership or escapes. This
checks graph compatibility on that corpus. It does not certify the
semantics of every Clojure construct.

**Remaining boundaries.** This is a Foerster front end for structured
static models. Spindel still expands its task independently. An
environment-sensitive macro may see a different expansion and is ineligible
for automatic compilation. Host effects, exception regions, closures,
dynamic control over sites and asynchronous work remain on the ordinary
path. There is no shared CPS export or new scheduling authority here.
The experimental terminal compiler still has its own analyzer.
The graph, stored program and source all contribute to definition size.
Expression reuse is scoped to an output and generated method. This work
does not implement a cross-method value cache or eliminate all repeated
set operations on long recurrences.

## Evidence on main

Run [the audit](../experiments/compiler_audit.clj) in a dedicated JVM.
It temporarily instruments Vars and installs the experimental terminal
compiler last. The inputs are synthetic. No external datasets are needed.

```sh
clojure -M:effect-compiler experiments/compiler_audit.clj
```

On JDK 25, a model with one latent Normal and one observed Normal took
the following paths. Counts cover the instrumented entry points only.
The outer eval used to define the test model belongs to the harness.

| Stage | Measured work | Implication |
| --- | --- | --- |
| Definition | 1 analyze-form, 14 walk calls, 2 prepared sites | The public graph is built eagerly. |
| Explain | 1 analyze-form, 14 walk calls | Specializes the application. |
| Plan after explain | 1 analyze-form, 14 walk calls | A separate request repeats specialization. |
| Materialize the plan | 1 compile-graph, 4 eval calls, no source walk | The existing plan already passes the graph through. The mode emits several functions. |
| 100 joint scores | No instrumented calls | No evidence of per-score source analysis here. |
| Definition with experimental terminal lowering | 1 analyze-form, 14 walk calls, 2 analyze-in calls, 4 preparations | Definition export and suffix analysis each build an AST. Generated paths can have distinct preparations. |

These counts measure compiler activity. They do not measure elapsed time. Separate score, draw, result and
pointwise entry points have different clients. Combining them into a
single eager computation could make a score-only call more expensive.

### A small program can fail before inference

Use a latent `v0` and bind each successive `vi` to the previous value
added to itself. Return the last binding. In [analysis/model](../src/org/replikativ/foerster/analysis.clj)
the analyzer holds shared expression objects. Quoting the entire graph
into the model exposes the same expression through every reference.

| Additions in source | Distinct addition objects | Addition occurrences in tree | Model definition |
| ---: | ---: | ---: | --- |
| 2 | 2 | 3 | succeeds |
| 4 | 4 | 15 | succeeds |
| 8 | 8 | 255 | succeeds |
| 12 | 12 | 4,095 | JVM method too large |

The plain task and the model with only the graph replaced by an empty
map both compiled at every size. The latter is an isolation control,
never a valid execution strategy. The recurrence is T(n) = 2T(n−1) + 1.
A larger unroll allowance cannot fix this. Also audit
[compiled/code](../src/org/replikativ/foerster/inference/compiled.clj),
which walks expression trees, and the prototype's scalar/template
lowerings. The measured failure occurs before those downstream passes.

### Inspection can invoke application code

With a Normal mean of `(d/lgamma 2.0)`, replace the Var root after model
definition with a counting delegate. Public `explain-inference` calls
the replacement once and chooses `:compiled`. The source walker recognizes
a qualified name in `pure-fns`, then `invoke` dereferences the current
Var. This demonstrates an observable effect during inspection. It does
not by itself demonstrate a biased chain. Check the definition-time walk
and explicit compilation as well as automatic inspection.

### Macro expansion already has multiple owners

A counting macro in the same body expanded twice under a plain Spindel
task and three times under `analysis/model` with terminal lowering off.
This isolates one additional expansion. It does not assign the other two
to particular partial-CPS passes. A macro may consult its lexical
environment or generate fresh identities. Re-expanding it independently
can change the program the optimizer thinks it saw.

## Which work belongs where?

| Layer | Keep | Change |
| --- | --- | --- |
| partial-CPS and Spindel | Lexical breakpoint resolution, eager argument order, task captures, continuations, world ownership and suspension | Investigate a scoped export of resolved occurrences and control flow. Reuse the existing expansion context. |
| Foerster definition | Model identity, source locations and ordinary task | Record ordered operations once. Project public graphs and compiler input from the same bindings. |
| Beichte | Effect summaries over resolved ASTs and explicit callback contracts | Consume summaries where available. Keep throwing, allocation identity, nondeterminism and suspension separate. |
| Foerster planning | Algorithm requirements and existing plan-to-materialize handoff | Specialize inputs once per prepared application. Describe local refusals and dependencies. |
| Foerster replay | Addresses, proposal accounting, barriers, score notes, trace edits | Derive eligibility from the same operation evidence. Recheck current handler authority at execution. |
| Raster | Typed scalar and array code, differentiation, loop fusion, CPU and eventually GPU | Consume closed regions with explicit inputs, ordered reductions, outputs and derivative contracts. |

[The terminal compiler](../experiments/org/replikativ/foerster/terminal_compiler.clj)
uses tools.analyzer.jvm, a custom expander, task markers, Beichte and
hygienic emission. It refuses unknown user macros. Its `compile-tail`
can retry successively smaller forms. Compute feasible entry points by a
backwards analysis of one resolved body instead. Keep its checks for
captures, original targets, submodels, replay authority and isolation.
A successful proof of purity cannot replace those checks.

Spindel's published `bp-custom` already supplies the resolved effect,
source site, form and lexical environment to a preparer, then dispatches
the evaluated arguments normally. That hook describes one occurrence.
It lacks neighboring control flow, exception edges and live values. Do
not stretch it into a region compiler. Partial-CPS also has a statement
offer, but local synchronous completion alone cannot authorize skipping
a world transition.

### Front-end options

1. **Keep a Foerster source walker for every optimization.** Smallest
   immediate diff, but every new consumer risks another interpretation of
   lexical binding, macros and exceptional control flow. Retain it only
   as a compatibility oracle during migration.
2. **Make tools.analyzer.jvm the sole front end.** Attractive for JVM
   interop, lexical identity and Beichte. It would need to reproduce
   Spindel's breakpoint precedence, macros that are effects, captures and
   ClojureScript semantics. A parallel analysis of original forms also
   repeats macro effects. Use it on already delimited JVM fragments.
3. **Recommended staged handoff.** First preserve bindings inside Foerster.
   Then prototype a read-only export during the existing Spindel task
   compilation. Record resolved nodes before CPS introduces generated
   callbacks, correlating them with the final effect sites. Keep any
   expansion cache scoped to that compilation and lexical environment.
   If an export cannot cover a form, mark that region opaque and emit
   ordinary task code. Prove the export adds no expansion relative to a
   task before making it a dependency. Keep CLJS on its tested path until
   its own resolved adapter passes equivalent tests.

There is a staging constraint. Today `analysis/model` computes a graph
before the inner task macro runs. A hook inside that later expansion
cannot retroactively populate the outer macro. A future task compiler
entry point must return the ordinary task expression and optional
description together, with the correct parameter and lexical environment.
Do not shuttle data between macro calls through a process-wide registry.
Keep a local compilation without the description valid.

## Representation and proof obligations

A definition is an immutable table of operations in basic blocks. Each
binding has a local ID. Each use references an ID. Block arguments carry
loop values and branch joins. An ordered list within each block records
strict evaluation, even for unused values. Branches, returns, exceptional
exits and suspension/resumption have explicit successors. A runtime
address includes dynamic path and occurrence information. Neither a node
index nor a source hash alone is that address.

For example, given a latent x, an eager check and a conditional observation,
a schematic block looks like this.

```text
entry
  v0 = sample(normal(0, 1), :x)
  v1 = nth(input, int(v0))      may throw, even on the false branch
  v2 = add(v0, v0)
  v3 = add(v2, v2)              two references to one binding
  branch flag then observed else done
observed
  observe(normal(v3, 1), v1, :y)
  jump done
done
  return v3
```

Do not sink v1 into the observation, execute the observation on the other
branch, or recompute v2 twice. A backend unable to preserve the eager
check must leave it in ordinary execution or refuse the region. If the
check depends on a proposed value, evaluating it once on the old trace is
insufficient. A dynamic flag may change the trace layout. Specializing on
it needs a verified guard and an invalidation path.

**Completeness means every input gets a sound disposition.** For each
front-end version enumerate its node kinds and emitted special forms.
Give each a transfer rule, an opaque boundary, or a diagnostic refusing an
optional optimization. Unknown future tags default to opaque. CI should
flag unclassified tags when upgrading the front end. A legal task must
still run when analysis declines. Full static inference for arbitrary
Clojure, host code and macros is outside the contract.

| Family | Minimum treatment |
| --- | --- |
| Literals, quote, Var, locals, captures | Distinguish absent values, nil and false. Resolve locals by binding identity. Never traverse quoted data as executable syntax. |
| let, do, collections, calls | Preserve evaluation count, order, validation, allocation identity and duplicate-key errors. |
| if, case, short circuit | Track control dependencies. Intersect guarantees at joins. Never speculate an untaken arm. |
| loop, recur, recursion | Model simultaneous carries and back edges. Compute a bounded fixed point, widen to unknown, retain zero-trip behavior. |
| fn, letfn, dynamic calls, callbacks | Separate creating a closure from invoking it. Require known callees, captures, invocation and escape contracts. |
| try, catch, finally, throw, binding, locks | Keep cleanup and dynamic scope intact. Initially prohibit region cuts through protected extents. |
| Host interop, mutation, reflection, custom types | Opaque unless exact target, value domain and evaluation behavior are established. |
| Probabilistic effects, await, fork, tracked and external work | Keep runtime authority, site order, barriers, world dependencies and ownership. Unknown effects block movement across them. |

The table defines obligations. An exhaustive
adapter and proof remain future work. A summary needs independent facts about
data reads, control reads, world reads/writes, throws, divergence, effects,
purity assumptions, argument domains and representation. Missing evidence
never authorizes moving, deleting or replaying an operation.

## Execution contracts

**Inspection.** Public explanation may inspect immutable inputs and
trusted descriptors. Never run the model, an arbitrary Var root, a
callback, a distribution constructor for validation or a backend. Define
folding rules beside trusted implementations with exact arity, inert
argument types, exception behavior and target identity. A replacement
already present when analysis loads must not be blessed by taking a
snapshot of whatever happens to be installed. Where necessary eliminate
folding, record a residual call, or refuse compilation. Avoid an open
category like every method on Math except random. Validate the operation
and overload. Unknown bindings or mutable captures stay dynamic.

**Trace.** The reference is the selected algorithm's ordinary execution
under the same policy. Preserve required results, addresses and order,
draws and RNG consumption, pointwise and total scores, barriers, hooks,
failures and cleanup. Preserve the proposal's old and removed choices,
reverse probabilities and accepted state. The active policy owns any
permission to skip invocation. A copied metadata map grants no such
permission. A handler that can observe a savepoint requires publication.
Never reuse a decision across turns. Async completion, cancellation,
pending work, fork ownership, paths and tracked dependencies remain
Spindel concerns. A later independent region may still qualify.

**Fallback.** Check guards before the first observable action. A pure
candidate may be abandoned only while no effects, random draws or
trace writes have escaped. After commit resume at the next valid
continuation or propagate the failure. Never restart an already executed
simulator prefix. Arbitrary external actions require an explicit replay
contract, recorded response or a boundary outside replay. An opaque
simulator can still generate training pairs for amortized inference.

**Numerics.** Separate distribution construction and validation, sampling,
support and transforms, full density, derivative-only terms, pointwise
diagnostics and exact ordered scores. A coordinate can move numerically
only if every incident target factor participates, including frozen
children of the coordinate. Include transform Jacobians exactly once.
A derivative expression may omit constants that the target density must
retain. Preserve domain exceptions, nonfinite handling and source order
for exact scores. Expose approximate arithmetic separately. Recheck
projection layout and scores when writing proposals back. No numerical
kernel owns suspension or acceptance. Keep the prototype's explicit
backend while coverage and failure behavior mature.

## Avoiding duplicate work and unbounded retention

* **Definition.** Allocate stable IDs once per original binding or
  occurrence. At first, serialize the analyzer's already shared expression
  objects as a flat table by identity. Rebuild public graph views with
  sharing and preserve metadata, quoting, record types and user data.
  Do not merge structurally equal source calls. Later assign IDs directly
  at binding creation. Measure the whole pipeline, since a downstream
  postwalk, equality check, hash or printer can expand sharing again.
* **Application.** Keep one immutable specialization shared by inspection,
  execution and diagnostics where the application and dependencies are
  stable. Distinguish data used for branch decisions, addresses, validation
  or unrolling from numeric columns that can be rebound. Same shape alone
  cannot justify reuse. A separate explain call need not populate a
  process-wide cache. Prefer application-owned lazy preparation with
  explicit lifetime. Never cache a world, handler, continuation or particle.
* **Code.** Emit lexical bindings in dominance order within the valid
  control region. Preserve observable evaluation across output projections.
  Share code templates across runs only after separating parameters from
  embedded constants. Key on the resolved program and dependencies,
  specialization facts, outputs required, numeric semantics, layout,
  compiler/backend versions and device. Keep current data and workspace
  local to a run. Track size, concurrent builders, eviction and classloader
  lifetime. A changed root, dynamic binding or input must invalidate any
  dependent proof. A check followed by a fresh Var dereference can race.
  Invoke the validated implementation under an explicit stable-definition
  contract or keep late-bound behavior on the trace.
* **Evaluation.** Use worklists over changed dependencies. Distinguish
  changed input from changed output. Bound unrolling, analysis time, emitted
  method size, live temporaries and kernel launches. For straight-line
  shared expressions aim for work proportional to nodes plus uses per
  pass, excluding explicitly requested expanded output. Account separately
  for loop specialization, set propagation and fixpoint iterations.
  A budget refusal must precede code generation that could fail a valid
  task. Record the first limiting operation and reason in explanation.

## Lessons from other systems

* [Gen's generative function interface](https://www.gen.dev/docs/stable/ref/core/gfi/)
  makes the update weight and discarded choices explicit. Its
  [dynamic implementation](https://github.com/probcomp/Gen.jl/blob/c940932406842291b33d4326d54bd856ad660328/src/dynamic/update.jl#L188)
  and [static marking pass](https://github.com/probcomp/Gen.jl/blob/c940932406842291b33d4326d54bd856ad660328/src/static_ir/update.jl#L20)
  illustrate how one contract can support different amounts of recomputation.
  Specify Foerster's replay edits independently of the executor.
* PyMC builds a [measurable representation](https://github.com/pymc-devs/pymc/blob/2175bce566b50d3a451e542505103f4e1fb97102/pymc/logprob/rewriting.py#L235)
  before [deriving conditional log probabilities](https://github.com/pymc-devs/pymc/blob/2175bce566b50d3a451e542505103f4e1fb97102/pymc/logprob/basic.py#L522).
  [PyTensor's graph rewrites](https://pytensor.readthedocs.io/en/latest/extending/graph_rewriting.html)
  operate on explicit graph dependencies. Keep probability-specific
  rewrites in Foerster and share the resulting numeric graph with Raster.
* [Effekt](https://effekt-lang.org/docs/concepts/effect-safety) describes
  effects as requirements on a calling context. [Koka's evidence passing](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/03/multip-tr-v2.pdf)
  explains when tail-resumptive operations can execute locally. Both help
  separate static eligibility from handler behavior. Their guarantees
  do not establish world ownership, fairness or fork safety for Spindel.

## Migration and acceptance gates

1. **Close inspection holes first.** Add the replaced-lgamma regression
   for definition, explanation, preparation and reuse. Test replacement
   before and after plan construction, aliases, shadowing, changed
   scorers, inaccessible callbacks and throwing constructors. Require zero
   calls to replacements during inspection. Record a local refusal when
   evidence is unavailable. Review the full fold registry together.
2. **Preserve sharing end to end.** Add doubling chains in the result,
   distribution parameters and indexed loops. Test shared and equal but
   independent expressions, exception order and discarded eager values.
   Check 12, 32 and 128 bindings using a bounded graph traversal. Do not
   run an exponential tree counter on large cases. Require successful
   definition, bounded emission and reference-equivalent results and scores
   or a controlled refusal. Keep the public graph API working.
3. **Prototype a shared definition in shadow mode.** Compare source site
   IDs, local resolution, expanded macro counts, control and dependencies
   against normal execution and the current analyzer. Run the existing
   [corpus tool](../experiments/analysis_corpus.clj) for discovery, then
   add generated cases by node family. Include CLJS, aliased effects,
   nested model calls, loops, exception scopes, async boundaries, macro
   environments and unsupported forms. No new execution path until
   differences are understood. If a scoped export cannot preserve lexical
   or expansion semantics, keep the narrower representation in Foerster.
4. **Migrate one consumer at a time.** Start with fixed RMH score and
   result, then pointwise and tempered population scoring. Compare all
   required outputs including failures. Next test the experimental
   terminal region using structural branch changes, removed choices,
   wrapped policies, cancellation, pending frontiers and retained worlds.
   Keep the old implementation available as an oracle until each gate
   passes, then remove its redundant walk.
5. **Resume the numerical series.** Split backend contracts, law rules,
   conditional extraction, mixed write-back and simulator proposals.
   Check analytic gradients and finite differences, validation failures,
   rebinding across datasets, correlated states, exact discrete marginals
   and mixed traces. The prototype's limit of twice the template count for
   ordered runs is a cost heuristic. Benchmark and tune it separately from
   the semantic requirement of ordered scoring.
6. **Measure before enabling by default.** Use the [ten-family ladder](../experiments/comparison/ladder/README.md)
   at three scales plus held-out shared expressions, expensive simulator
   prefixes, opaque calls and async models. Track definition time,
   specialization, emitted bytes, backend compilation, first draw, warm
   score and replay, allocation, retained memory, reexecuted sites,
   fallbacks and ESS/s at adequate convergence. Require the same seeded
   trace where the algorithm and streams are identical. Otherwise compare
   exact references and statistical diagnostics. Keep performance tuning
   separate from semantic eligibility.

Phase A changes no runtime behavior. The probes establish concrete failure
modes and a baseline. The proposed passes still require implementation,
differential testing and independent review.
