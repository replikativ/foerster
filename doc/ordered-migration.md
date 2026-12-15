# Which parts of the ordered compiler can replace existing code?

This is a local design checkpoint. Ordinary inference still uses the
existing planner. The [experiment](ordered-model-ir.md) runs on the JVM
with the ordered IR alias.

## One definition, separate outputs

```text
analysis/model
  resolve-form                       lexical IDs, effect sites, static Math targets
  closed-definition                  identity, source, arity, closure checks
    |
    +-- existing abstract interpreter -> dependency graph + schedule -> JVM functions
    |
    +-- ordered.plan/prepare          straight-line blocks, fences, captures
          |                           verified ModelANF and sample index
          +-- proposal groups         structural information only
          +-- score/lower             lazy per block, preserves order and control
                +-- score/evaluate    supplied choices, results, events, joint
                +-- local force      recorded prefix inputs, full replay
                +-- complete score   whole definition and fixed input checks
                      +-- residual/specialize -> numerical reductions -> Raster
```

The [structural pass](../experiments/org/replikativ/foerster/ordered/plan.clj)
retains each block's actual result and records samples before score lowering
replaces their binders. Group discovery, prefix force planning, numerical
regions and whole-model planning now read this structure. A block containing
only a loop can have a complete score even if no sample dominates its exit.
A single eligible block surrounded by unknown code can provide a local force
but cannot become the complete target.

The pass is reusable explicitly inside the experiment. Existing call sites
passing a raw application still prepare on each independent planning call.
A production planner would create a single plan per inference request and
pass it to the consumers it selects.

```clojure
(require '[org.replikativ.foerster.ordered.plan :as plan]
         '[org.replikativ.foerster.ordered.regions :as regions]
         '[org.replikativ.foerster.ordered.joint :as joint])

(def prepared (plan/prepare app))
(plan/explain prepared)
(joint/groups prepared)
(regions/bind prepared)
(def second-plan (plan/rebind prepared another-application-of-the-same-model))
```

The original application still goes to Spindel. Rebinding requires the
identical original model function. It shares structure and delayed score
programs. It replaces the arguments and leaves data specialization, mutable
columns, backend executables and recorded trace inputs outside the shared
definition. The prepared application holds its own arguments while live.
There is no global cache. As in the existing compiler, redefinition of
dependency Vars during execution is outside the assumed semantics.

The arguments of each ordered block follow first capture order, which can
differ from parameter declaration order. Use the inputs returned with the
program. Whole-model planning validates even unused arguments. Local
planning checks only the required captures and never runs a prefix to
recover a missing local.

## Differential audit

Run from this checkout, with JDK 25 and the dependencies described in the
[ladder](../experiments/comparison/ladder/README.md).

```sh
mkdir -p target
python3 experiments/comparison/ladder/fixtures.py target/ordered-inputs.json
clojure -J-Xmx3g -M:ordered-ir:changepoint-bench \
  -i experiments/comparison/ladder/ordered.clj \
  -m comparison.ladder-ordered target/ordered-inputs.json
```

The [audit](../experiments/comparison/ladder/ordered.clj) prepares each
definition once, rebinds three data sizes and checks three seeded Spindel
runs per fixture. The ordered score matched the result, sequence of
addresses, individual log probabilities and joint for all 90 runs.
The automatic JVM planner chose compilation on seven families and trace
execution on three. For the seven small compiled fixtures, generated JVM
results and joint scores were checked against the same traces.
The audit does not compare runtimes or draw streams.

| Models | JVM planner | Numerical score specialization |
|---|---|---|
| Tracking with missing measurements | Compiled | Matched on all three sizes |
| Radon | Compiled | Symbolic vector construction and fixed-data indexing |
| Golf | Compiled | Binomial-logit observation with a data-only trial count |
| Volatility and decay | Compiled | Exponential transforms in scales and means |
| Counts | Compiled | Zero-inflated Poisson, including observed zeros |
| Survival | Compiled | Censored Weibull needs a consistent tail convention |
| Outliers, regime, pulse | Trace | Discrete choices require a different inference strategy |

The audit requires all six supported families to produce whole numerical
plans. It compares scores, executed coordinate order and reconstructed
scalar returns against 54 seeded Spindel traces. The other 36 runs check
ordered execution and require dense inference to decline. The tests keep
score specialization and result reconstruction separate so that partial
numerical regions remain usable when a full chain is unavailable.

The [residual pass](../experiments/org/replikativ/foerster/ordered/residual.clj)
also supports log-normal and exponential observations, sine, cosine and
hyperbolic tangent. A vector may hold symbolic elements, but its shape
and indices must be concrete. A discrete or constrained observation law
does not establish real-valued sampling coordinates. Unsupported mixtures,
invalid observations and unconsumed dynamic constructors decline the
region. Noncentering can retire a matched Gaussian only when its original
law has no remaining users. The reference program retains validation.

A boundary worth preserving is right censoring at 1.5 for a Weibull with
shape 2 and log-scale −2. The current CDF rounds to 1, so the reference
log mass is negative infinity. Evaluating the analytic log survival
directly would give about −122.846. Establish the survival API and test
the reference distribution before introducing this rewrite.

These experiments assume finite coordinates, intermediate calculations
and valid distribution parameters. Mathematical positivity of an exponential
does not rule out floating-point underflow. Production selection needs
consistent rejection of out-of-domain proposals across backends.

## Proposed migration order

1. Keep the existing resolver, definition ownership checks and JVM
   execution planner. Land their independent fixes with compatibility
   tests. A resolved Math operation names the declaring class. The JVM
   compiler still handles overloads. Ordered interpretation admits only
   allowlisted public static methods with one unambiguous double signature.
   It uses reflection in the reference interpreter only.
2. Introduce the verified ordered program and differential tests behind a
   development alias. Preserve the current Spindel implementation as the
   authority for effects, continuations, interventions and replay.
3. Derive the existing JVM scoring schedule from ordered blocks first.
   Compare scalar and pointwise scores, validation failures and evaluation
   order. Preserve the public dependency graph and its escape and loop
   analyses. They also support amortized inference and graph inspection.
4. Extend the retained-result projection to the JVM path and give prior
   sampling its own projection.
   Verify return values, draw order, random stream consumption and exception
   prefixes before replacing the existing emitter. Keep conditionals,
   diagnostics and static refusals as explicit planner capabilities.
5. Let a backend consume verified numerical regions with separate evidence
   for result reconstruction, gradients, complete targets and local forces.
   A fast force alone cannot authorize skipping replay. Keep the current
   bridge until its block, AOT and downstream callers have replacements.

The ordered code still adds a second interpreter. The source resolver is
shared, but the existing JVM graph walker and the ordered normalizer are
parallel implementations. Deleting the graph walker or automatically
dispatching to the dense sampler now would lose functionality.

## Task structure and simulator effects

The JVM experiment consumes Spindel 0.2.223’s `compiler.frontend/resolve-form`
at definition time. The [Foerster adapter](../src/org/replikativ/foerster/analysis/ir.clj)
projects resolved effects and calls onto sites, constructors and supported
Math operations. Both consumers use Spindel's `compiler.control`. The control pass owns binding order, branching, loop
parameters, SSA scope checks and partitioning at refusals. It has no inference
dependencies. [EffectANF](../experiments/org/replikativ/foerster/ordered/effect.clj)
describes ordinary first-order task fragments for inspection. Its calls can
throw, do IO or invoke arbitrary code. ModelANF has a narrower call vocabulary
and adds laws and probabilistic operations. ScoreANF has separate pairing
and integration checks. The dialects share structural rules. A model need
not be materialized in all three forms to plan a single inference.

The prototype snapshots Spindel's breakpoint vocabulary during source
resolution. A resolved custom operation becomes an effect boundary even
when its handler can return a value immediately. The model planner discards
the tentative lowering of the enclosing expression on refusal, including
its captures. A branch or loop with such a refusal stays intact. The next
straight-line region can use a previously bound local only if its value
is supplied. An ordinary trace can expose a recorded immutable input
through a dominating deterministic site. An arbitrary result from a handler
does not automatically count as recorded. See the [sensor regression](../experiments/org/replikativ/foerster/ordered_force_test.clj)
for the same local force with immediate and external delivery.

The installed Spindel frontend owns the breakpoint snapshot. This is still
a source inspection pass separate from partial-cps inversion. It supports
the same restricted source fragment as the previous model resolver.
A production interface should expose occurrences from the task compiler in
the actual lexical environment, including scope boundaries. Partial-cps
already caches expansions and lexical extensions within one inversion and
can emit breakpoint-free forms directly. A second independent macro walk
cannot reproduce that context. Keep unsupported forms opaque. A future
compiler extension should consume the resolved occurrence and ordered
operands. Any permission to complete an operation inline must also hold
for the active handler, world and inference policy.

## Page folds for a simulator

From the Spindel chunk experiment checkout at f41f3d25, run the following
with the path to this checkout.

```sh
clojure -J-Xmx2g -M:chunk-experiment ../foerster-compiler-review/experiments/chunk_simulation.clj
```

The [workload](../experiments/chunk_simulation.clj) consumes 5,000 immutable
forcing values with one or 64 nonlinear transitions per input. Every trial
checks both final state and accumulated error against a serial fold. Each
uses a fresh world with default scheduling. Timings exclude setup, validation
and teardown. Medians in ms from one local run after 12 warmups and 15 trials:

| Substeps | Host | Spindel positions | Page 8 | Page 32 | Page 128 | Page 128 exposed as positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.20 | 15.48 | 5.32 | 1.86 | 0.66 | 19.58 |
| 64 | 11.38 | 32.09 | 12.77 | 11.39 | 10.40 | 26.46 |

This is manual page consumption on resident data. It measures neither
automatic compilation nor end-to-end inference. In the heavier case the
page and host measurements are close enough to warrant repeated JVM runs
before ranking them. Pages amortize scheduling while preserving the serial
recurrence, so no associativity or parallel reduction is required.

The first optimization worth trying is a terminal fold over a source with
explicit bulk-read semantics. Preserve early termination and exception order.
Keep reads, sharing and outstanding work under Spindel. Bound work within
a page for fairness and cancellation. A cursor that escapes, an observable
intermediate position, a reactive dependency, a random choice, a resampling
frontier or an unknown callback can require finer granularity. Never fetch
the next page speculatively or restart an executed prefix on suspension.
For stochastic simulation, start with a deterministic microstep loop between
observable events. Compare the complete event trace as well as terminal state.

## Simulation folds and observation scans

The experimental `residual/specialize-folds` target accepts an ordered
score and a bounded iteration count. A deterministic loop with one real
carry can yield a transition such as

```clojure
[:fold 0 [:states [:column 0]]
 [:states [:add [:multiply [:theta 0] [:carry 0]] [:input 0]]] 0]
```

The fold reads the initial state from the outer score row. Each step sees
the previous state and one row from the fold's own input columns. The first
operand identifies that series in the region's `:folds` map. The transition
can read coordinates. It cannot read the outer columns or another fold.
State slots advance simultaneously. The last index selects the result.
A loop can also return a ground value. Zero steps preserve the initial state.

An observation scan adds a final state slot. Each iteration adds its
log-density terms to this slot in program order. The verifier checks that
the previous score occurs once, as the leftmost summand, and cannot affect
the dynamics. Use `numeric/interpret-series` to preserve summation order
across segments. Binding still checks every executed observation address.
These are numerical operations on a supplied score. They do not remove
the original task's savepoints or authorize skipping a resampling barrier.

Binding still visits each iteration and compares the transition structure
after separating data. It costs linear time and stores the input columns.
Varying transition shapes, symbolic control and incompatible carries can
decline. Loops containing fresh samples use ordinary interpretation.
The experimental Raster series adapter consumes verified folds and scans.
Reduction-only consumers continue to use `numeric/verify!` and decline
fold inputs.
