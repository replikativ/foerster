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
| Radon | Compiled | Needs symbolic vector construction and indexing |
| Golf | Compiled | Needs a binomial-logit score |
| Volatility, decay, survival, counts | Compiled | Active exponential is the first unsupported call |
| Outliers, regime, pulse | Trace | Discrete choices require a different inference strategy |

All ten models return scalars. The dense chain requires an ordered vector
of all root choices and declines every fixture. Tracking also samples in
a loop. Score coverage and result reconstruction are independent.
The first refusal is only the first missing capability. For example,
support for exponentials alone would still leave censored and mixture
laws outside the current numerical dialect.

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
4. Give result reconstruction and prior sampling their own projections.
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
