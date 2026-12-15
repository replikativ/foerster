# Ordered model IR experiment

This first implementation of the [transformation design](compiler-transformations.md)
runs alongside the JVM compiler. The inference planner does not select it.
Pattern is loaded only with the `:ordered-ir` alias.
See [migration and coverage](ordered-migration.md) for the shared plan,
the differential audit and which passes still run independently.

Run the suite from the repository root with JDK 25.

```sh
clojure -M:ordered-ir:test -d experiments -n org.replikativ.foerster.ordered-test
```

## Inspect a program

Start `clojure -M:ordered-ir` and evaluate the following forms.

```clojure
(require '[org.replikativ.foerster.analysis :as a]
         '[org.replikativ.foerster.dist :as d]
         '[org.replikativ.foerster.effects :refer [sample observe]]
         '[org.replikativ.foerster.ordered.anf :as anf]
         '[org.replikativ.foerster.ordered.interpreter :as ir]
         '[org.replikativ.foerster.ordered.conjugacy :as conjugacy])

(def coins
  (a/model [ys]
    (let [p (sample (d/beta 2 3) :id :p)]
      (loop [i 0]
        (when (< i (count ys))
          (observe (d/bernoulli p) (nth ys i) :id [:y i])
          (recur (inc i))))
      p)))

(def program (anf/prepare coins))
(def data [[0 1 1 1]])
(:body program)
(ir/run program data {:choices {:p 0.45}})
(def target (conjugacy/target program data))
(:posterior target)                     ; Beta(5,4)
(:log-evidence target)                  ; log(3/70)
((:log-joint target) 0.45)              ; approximately -2.502635
```

## What each pass guarantees

1. [ModelCore](../experiments/org/replikativ/foerster/ordered/language.clj)
   checks the supported fragment of the already resolved definition. No
   second macro expansion occurs. This experiment accepts closed, fixed-arity
   models with inert inputs, explicit sample and observation IDs, simple
   factors, vector construction, supported calls and laws, conditionals,
   local bindings and structured loops. Unsupported syntax rejects the
   whole definition, including dead arms.
2. [Normalization](../experiments/org/replikativ/foerster/ordered/anf.clj)
   names computations in evaluation order. A law binding precedes the
   evaluation of later arguments, including any sites inside those arguments.
   Loop initializers are sequential and recurrence transfers all values
   simultaneously. Nested branches retain their own blocks. The ModelANF
   grammar admits atomic operands only. A separate verifier checks definition
   uniqueness, dominance, parameter bounds, operation vocabulary, tail
   position and recurrence arity. This verifier does not prove value types.
3. [Interpretation](../experiments/org/replikativ/foerster/ordered/interpreter.clj)
   executes the verified blocks. Ordinary scoring reads a supplied choice
   map or draws from the caller's stream. Completed events preserve their
   order. The evaluator is a boxed Clojure reference for this subset. It
   rejects known representation-sensitive calls, including negative zero,
   NaN and division by zero. It assumes standard implementations of the
   selected primitives and constructors. It does not model arbitrary JVM
   overloads, world effects, interventions, replay or scheduling.
4. [Conjugate reduction](../experiments/org/replikativ/foerster/ordered/conjugacy.clj)
   replaces the single latent with a symbolic value. Only a recognized
   likelihood may consume that value, and the model must return it directly.
   Branch tests, arithmetic, extra factors, other sampled variables and
   collection construction requiring the latent cause refusal. Data-dependent
   branches and loops execute normally. Rules share the existing
   [conjugate updates](../src/org/replikativ/foerster/model/conjugate.cljc).

## Choose the transformation by requested output

The experiment implements Beta with Bernoulli observations and Normal mean
with Normal observations of known, possibly different, scales. One traversal
computes the posterior and log evidence. Observation IDs are retained for
coverage inspection, so preparation still uses memory linear in their count.
Repeated joint evaluation uses constant work for these families.

* To draw the sole parameter directly, sample the posterior law.
* To remove the parameter, keep the log evidence. Reconstruct the parameter
  with a conditional draw if a caller needs it.
* To retain a continuous coordinate, use the reduced joint in natural
  coordinates. For a Beta(a,b) prior, s successes and f failures it is
  `(a+s-1) log(p) + (b+f-1) log(1-p) - log B(a,b)` on the open interval.
  For a Normal mean, use log posterior plus log evidence. The Foerster block
  transform owns the Jacobian when switching coordinates. The tests check
  the derivative on logit coordinates using finite differences.
* For pointwise likelihood, original draw order, intermediate failures or
  trace updates, retain the ordered program. The statistical identity may
  change rounding and does not promise event-by-event equivalence.

For a fully conjugate scalar example, direct posterior sampling is simpler
than HMC. The motivation for reducing a target before AD is a larger model
with remaining nonconjugate parameters. Such a pass must keep all dependence
on those parameters, including normalization and marginal evidence terms.
The full-elimination entry point above accepts fixed data only. The partial
pass below can retain parameters. Neither entry point differentiates through
the reduction, compiles a Raster kernel or automatically chooses an algorithm.

The [tests](../experiments/org/replikativ/foerster/ordered_test.clj) compare
against ordinary Spindel results, traces, constructor errors, generated
strict expressions, predictive probabilities and posterior identities.
Further work includes a typed primitive contract and independent checks of
every requested output before any migration of the JVM emitter.

## Lower to a score program with live coordinates

The experimental [score pass](../experiments/org/replikativ/foerster/ordered/score.clj)
transforms the supported ModelANF fragment to ScoreANF. The two dialects
share expressions, ordered blocks, loops and branches. Every retained sample
becomes an address lookup followed immediately by a log density. Observations
become log densities that return the observed value. Factors retain their
position. The verifier checks the lookup and contribution agree on address
and value, and that a selected integration point occurs once at the top level.

Continuing the REPL example with the same namespace aliases:

```clojure
(require '[org.replikativ.foerster.ordered.score :as score])

(def local-mean
  (a/model [ys]
    (let [mu (sample (d/normal 0 10) :id :mu)
          x  (sample (d/normal mu 1) :id :x)]
      (loop [i 0]
        (when (< i (count ys))
          (observe (d/normal x 2) (nth ys i) :id [:y i])
          (recur (inc i))))
      [mu x])))

(def ordered (anf/prepare local-mean))
(def full (score/lower ordered))
(def marginal-program (score/lower ordered :x))
(def args [[1.0 0.2]])
(def retained {:mu 0.5})
(score/joint marginal-program args retained)
(def evaluated (score/evaluate marginal-program args retained))
(:posterior evaluated)
(score/reconstruct evaluated) ; one draw of x, original choices and result
(let [x 0.75
      restored ((:reconstruct evaluated) x)]
  (- (score/joint full args (:choices restored))
     (:joint evaluated)
     (d/logpdf (:posterior evaluated) x))) ; approximately zero
```

For one observation, integrating x gives a Normal likelihood with mean mu
and standard deviation sqrt(5). For multiple observations, the shared x
induces correlation. Each predictive score conditions on earlier data and
updates the posterior. Retained child choices can also supply data for this
update. The same mechanism supports a retained Beta hyperparameter and
Bernoulli observations. Unrelated score terms remain in order.

* Supply exactly the retained choices reached on this path in natural
  coordinates. Reuse the lowered program with fresh arguments and choices.
  No sampling occurs until reconstruction. A scalar joint request skips
  event collection, though address validation still uses space per site.
* A predictive term retains its address and original kind for inspection.
  It is **not** an original pointwise likelihood for LOO. To recover those
  likelihoods, evaluate the full program with reconstructed choices.
* One literal, unconditional sample can be selected for integration.
  Conjugacy is checked during interpretation on the executed path. The
  prior and known observation scales can depend on retained variables.
  The eliminated value can appear in the result directly or inside vectors.
  Unsupported uses such as a branch test, arbitrary arithmetic, a scale or
  a factor depending on that value cause refusal. A successful evaluation
  at one point does not certify a fixed layout or differentiability for HMC.
* The interpreter traverses the structured loop on each score call. This
  prototype checks probability semantics. Numeric lowering, differentiation,
  data-only preprocessing and backend selection remain separate work.

## Numerical residualization

[NumericRegion](../experiments/org/replikativ/foerster/ordered/numeric.clj)
is the first numerical consumer of ScoreANF. It runs under the same
`:ordered-ir` alias without any Raster dependency.

```clojure
(require '[org.replikativ.foerster.ordered.numeric :as numeric])
(def region (numeric/specialize marginal-program args))
(:addresses region)               ; [:mu]
(:size region)                    ; 3, the prior and two predictive terms
(numeric/interpret region [0.5])  ; compare with (score/joint marginal-program args retained)
```

The pass interprets data-dependent control once per binding. Retained
Normal choices become symbolic coordinates. Means can contain affine
sums, differences, products by constants and division by a constant.
Scales must be fixed by the data. Constant factors retain their position.
A latent-dependent test, address, scale or unsupported arithmetic refuses
specialization. This is a deliberately narrow, opt-in experiment.

Every row contributes `c - 0.5 * ((offset + dot(w, theta)) / sd)^2`.
The residual has one ordered sum. A prior contributes a row just like an
observation. Constants include the full normalization. For one integrated
Normal mean with current conditional mean m and deviation s, a child with
deviation r contributes a predictive row with mean m and deviation
`t = hypot(s, r)`. The next conditional has mean
`(r/t)^2 m + (s/t)^2 y` and deviation `s (r/t)`. Both m and the child value
y may be affine in retained coordinates. This keeps the dependence between
children while removing posterior updates from repeated score calls.
The original score program still owns reconstruction and diagnostics.

Only the row expression and dimensions determine code shape. Column buffers
are owned by the binding and must be treated as read-only. Their lengths and
values can change on rebinding. Preparing rows takes a pass over the model
and materializes dense columns, with space proportional to rows times
coordinates. The experiment caps this at 64 coordinates and ten million
column elements. It targets small parameter vectors and large datasets.
The CPU bridge has a tighter argument limit.

This transformation preserves a mathematical density in natural coordinates.
Affine reassociation, conditioning formulas and backend arithmetic can change
rounding and exceptional behavior, especially for ill-conditioned inputs.
The numerical checks exercise finite, well-scaled data. They do not establish
IEEE equivalence or automatic eligibility. Coordinate transformations,
algorithm selection and any fallback remain outside this experiment.

### Residual score series

`ordered.residual/specialize` interprets a full ScoreANF program with
symbolic real coordinates. It emits the same NumericRegion language as
the affine Gaussian specializer. Consecutive terms of equal structure
become one reduction with data columns. A change of structure ends that
reduction. For example a Normal prior, a loop over Cauchy measurements
and a loop over binary labels produce three reductions. The backend must
thread the running sum through them in order. This recovers regular
loops after traversing the data once at binding time. It still allocates
row expressions during binding and alternating shapes can fragment a loop.

Symbolic arithmetic supports binary addition, subtraction and multiplication,
unary negation and division by a known finite nonzero scalar. A small sign
analysis proves scales such as `(+ 0.4 (* x x))` positive. A square alone
can be zero and is refused. The distribution rules cover Normal, Cauchy
and observed Bernoulli-logit. The latter uses softplus for either label.
Discrete choices, latent-driven control flow and uncertain scale domains
are outside this pass. The affine pass still owns Gaussian integration.
Both passes assume ordinary finite double arithmetic. They do not prove
equivalence in the presence of overflow or exceptions in dead computations.

### Continuations and ownership

A numerical region has no continuation or world operations. A caller can
bind a data snapshot and expose its density as one explicitly initialized
block site in a Spindel task. HMC sees that site through the ordinary sample
handler. Replay starts at its checkpoint, and downstream tasks, effects
and scores retain the normal trace semantics. The block contains its own
observations. Do not emit them again in the surrounding trace. The block
does not provide the original per-observation savepoints or pointwise
diagnostics. It cannot replace an observable sequence of SMC barriers.

The existing effect preparer supplies site metadata. It does not authorize
moving an expression across await, a signal read, a callback or a choice.
Inference creates its own world family. Resolve caller-owned reactive
dependencies in the caller and start a new inference run on a changed
snapshot. Do not dereference a live handle in a gradient or mutate bound
columns during a chain. Automatic replacement would require proving the
region's input dependencies, ownership and effect boundaries for the
specific inference algorithm. Neither experimental pass installs a hook.

### Discovering local scores in a mixed task

`ordered.regions/discover` works on the resolved definition attached to a
closed, fixed-arity `analysis/model`. It flattens straight-line `let` and
`do` in evaluation order. Local IDs come from the original lexical resolver.
Whole-model and local planning share the verified structure through
`ordered.plan/prepare`. Score lowering is delayed until a consumer asks
for it.

An operation outside ModelCore or its primitive vocabulary ends the current
candidate. This includes awaits, nested tasks, unknown calls and opaque
macros. A branch or loop with an unsupported operation anywhere inside is
one boundary. Neither arm is lifted out of its control context. An eligible
local force needs at least one direct sample. The shared representation
preserves the result. The local force uses only the score, and the original
task still produces all return values and runs every effect.

```clojure
(require '[org.replikativ.foerster.ordered.regions :as regions]
         '[org.replikativ.foerster.ordered-test :as examples])
(def calls (atom 0))
(def app (a/application examples/mixed-task calls [2.0 1.0]))
(mapv :kind (regions/bind app))
;; [:boundary :numerical :boundary :numerical :boundary]
@calls ;; 0
```

A free reference becomes an input at its first use. Only used arguments
are read from the application. A local crossing a boundary has a
`[:local id name]` slot. Missing slots yield `:missing-snapshot`. For
experiments a second argument to `bind` supplies a map of slot to inert
value. The caller must establish that these are the values of this
particular execution. The compiler cannot recover them from a continuation
or verify their freshness. A speculative binding is limited to 100,000
loop body entries per candidate, shared across nested loops.

A local numerical score may exclude dependencies on both sides of the
region. Even if two local gradients agree with a particular trace, that
does not establish coverage for all paths. The pass never installs a
sampler, writes to a world or erases an observation. An inference consumer
would need an explicit contract for partial forces and a full-trace
acceptance test, or proof that all relevant factors are present. A live
capture would also need to associate actual inputs with the correct
world and checkpoint, and invalidate them on replay.

### Using a local force with full-trace HMC

`ordered.force` implements the partial-force contract for a single
explicitly addressed, unconstrained continuous scalar. The model runs as
an ordinary Spindel task. An existing deterministic site can publish an
async result to the trace, for example

```clojure
(let [y (deterministic (sp/await (sp/task reading)) :id :input)
      x (sample (d/normal 0 1) :id :x)]
  (observe (d/normal x 1) y :id :local)
  (let [v (sp/await (sp/task x))]
    (observe (d/normal v 1) 2.0 :id :remote)
    x))
```

This is an explicit trace entry. Its value is visible to trace consumers
and has no probability weight. The resolved effect and literal keyword ID
identify the local. The compiler never evaluates the expression inside
the deterministic site. An unrecorded async result is still unavailable.

For each trajectory the move requires a live anchor at the selected site.
Every recorded input must occur strictly earlier in this trace and be a
deterministic entry. Application parameters are fixed for the kernel.
The numerical pass accepts inert inputs only. A single binding cache keeps
the last immutable inputs and executable. It compares input identities,
never addresses alone. A new input rebinds the columns. Incompatible
layouts fail. The cache does not hold a world, session or continuation.
A concurrent chain retains its own immutable executable for its trajectory.

The force depends on the proposed coordinate and the retained prefix.
Replaying from the sample preserves that prefix, so the reverse move uses
the same force function. Each fixed-step momentum or position update is a
shear with unit Jacobian. Reversing momentum reverses the trajectory.
The existing HMC driver replays the original suffix and uses the ordinary
trace MH ratio plus the change in kinetic energy. Missing likelihood terms
can reduce acceptance. They still enter the target through replay.

This opt-in kernel has the evidence status of a custom transition. Use the
same application for planning and inference, with fixed site addresses
and a replayable suffix. Compose moves for other latents. The prototype
does not infer coverage of arbitrary models, cross a stopped frontier,
handle tempering or silently switch to another proposal on a bind error.
The built-in HMC kernel retains its existing block-only selection policy.

Run the scalar and regression tests with JDK 25.

```sh
clojure -M:ordered-ir:test -d experiments -d test \
  -n org.replikativ.foerster.ordered-force-test \
  -n org.replikativ.foerster.ordered-test \
  -n org.replikativ.foerster.hmc-test
```

## Discarded pilots for kernel selection

The experimental `org.replikativ.foerster.ordered.warmup/select-kernel`
runs a vector of named candidates in rotating order on independent starts.
Each callback must start a fresh chain and return elapsed seconds and a
matrix of finite scalar draws in a common coordinate order. Use stateless
kernels with the same target and complete latent coverage. The caller
remains responsible for those properties and for replay safety.

For each coordinate and its centered square, estimate ESS by dividing
the draw count by the variance inflation from nonoverlapping batch means,
capped at the draw count. Rank by the lowest estimated ESS per second.
A constant chain in any monitored statistic disqualifies the candidate.
The returned kernel is the original candidate. Start fresh chains with
new seeds and freeze that kernel throughout retained sampling.

Short pilots can miss modes, misrank trajectories and cost more than
sampling. Check convergence separately. This helper is outside automatic
inference and requires no changes to effect preparation or replay.

```sh
clojure -M:ordered-ir:test -d experiments -n org.replikativ.foerster.ordered-warmup-test
```

### Screening and fitting

`warmup/shortlist` applies the same selector twice. Give each round a
separate [seeds batch-size run!] triple. Candidates with positive scores
advance in descending order up to the supplied limit. Only second-round
scores choose the fixed kernel. The first round can eliminate a good
candidate, so measure this on held-out runs of *all* candidates.

`warmup/walk-covariance` estimates a proposal covariance from independent
discarded training runs. It multiplies the sample covariance by 2.38²/d
after shrinking off-diagonal entries by 5%. These are heuristics. The
caller must use the same coordinate order during training and replay.
Freeze the covariance before screening. A centered Gaussian displacement
then has the same density as its negative. This argument covers a fixed
block of unconstrained real sites where every proposal updates the entire
block. It does not justify skipping a missing target, clamping coordinates,
or choosing a different covariance based on the current trace.

### Where dual-mode emission fits

The partial-cps dual emitter chooses an execution mode at the entrance to
a body. A direct read must already produce its value. A CPS read supplies
a continuation and may resume it more than once. A probe with two reads
returned the same score for direct inputs and the first CPS completion,
then a second score on a second resume. This tests the emitter alone.

In this experiment recorded inputs already come from the retained prefix
and the numerical force already runs directly. The first useful boundary
to investigate is an interpreter with two implementations of the same
read operation. A complete immutable snapshot could supply direct reads.
A live effect must still use its ordinary handler. Do not strip awaits
around Spindel tasks or retry an already executed prefix after discovering
a suspension. In particular the MH chain driver awaits a custom step that
can fork and replay, so a synchronous numerical force alone does not
justify lowering the driver.

### Inferring fixed random-walk groups

`org.replikativ.foerster.ordered.joint/groups` returns vectors of addresses
in execution order. The analysis follows SSA references from sample
scores to verified distribution constructors. It queries the existing
support table for scalar real support. It accepts shared laws and laws
whose parameters depend on earlier samples. It never executes a law or
requires a simulator snapshot.

Only root instructions in one straight-line region qualify. Loops,
branches, opaque boundaries and other samples separate runs. A group
needs at least two literal keyword addresses, each counted once among
the root lookups. No inference is made about sites inside opaque code.
A model with two draws, a task await, then two more draws can therefore
offer two groups. A model with just one draw on each side offers none.

```clojure
;; pilot-rows are discarded, ordered as the addresses in the group.
(let [group (first (joint/groups app))]
  (when group
    (joint/kernel app group (warmup/walk-covariance pilot-rows))))
```

Use this experimental kernel on the same application, in an ordinary
unconstrained chain. Schedule other kernels for all remaining latents.
The caller still owns coverage, pilot ordering and replay safety. Kernel
construction rechecks the group. A complete starting trace must have
anchored, continuous, unconstrained scalar values in the inferred order.
A transition draws one correlated displacement with a dedicated seeded
stream, then uses ordinary multi-target MH. The reverse selection score
is negative infinity if the proposed trace lacks an ordered group or a
member failed to receive its proposed symmetric draw. The original MH
driver retains responsibility for acceptance and world disposal.

The analysis establishes reachability on normal region completion.
It does not prove termination, numerical validity or uninterrupted
execution of arbitrary effects. Tests include actual replay on a
deliberately mismatched conditional trace that loses its second address.
The runtime check scans trace order, so measure this cost for large
traces before considering default use. Group eligibility says nothing
about the quality of a Gaussian approximation.

### Joint HMC with a fixed numerical force

`joint/trajectory` takes the application, a binding with `:addresses`
and `:value+grad`, a positive step size and a positive step count. It
checks group membership at construction and trace eligibility at each
move. The binding must be immutable and deterministic in the ordered
position vector alone. No mutable trajectory history, live reads or
gradients conditioned on the previous endpoint are permitted. As with
the scalar force, a custom binding is a caller obligation.

The existing HMC driver accepts an optional group descriptor from its
internal site adapter. It still draws independent standard Gaussian
momenta and uses the same identity-mass leapfrog integrator. The decoder
maps the endpoint back to site values. Ordinary multi-target replay
starts from the first target. A reverse move requires the complete
proposed group in order with every expected draw present. A missing site
forces rejection. Otherwise the acceptance statistic uses the full trace
MH ratio and kinetic energy difference. A grouped force is conservatively
marked incomplete because the adapter cannot prove full score coverage.

This allows a local differentiable subprogram to propose changes to all
its latents even if a downstream task awaits external input. The suffix
must be replayable and runs once per finite endpoint. A separate fixed
surrogate may include additional likelihood terms. Neither option needs
to differentiate the live task. The prototype does not adapt step size,
learn a mass matrix, or implement NUTS.

## Whole-score specialization and HMC

The experiment exposes two different contracts. A region may provide a
deterministic force for a proposal. Its missing contributions are corrected
by replay. A whole-score plan can instead advance the chain numerically,
with no Spindel world or trace. Using a region as the complete target
would generally sample the wrong posterior.

`ordered.complete/plan` starts from an inspectable application and goes
through ModelANF, Score and residual specialization over **the whole
model**. It requires exactly one uninterrupted verified block with no
boundaries, including before and after the samples. Each binding records the unique addresses of all executed
Normal and Cauchy samples in source order, including samples inside
fixed-data loops and branches. The application must have at least one
coordinate. A latent-dependent branch, address, index or loop count
declines, as do unsupported laws, unknown scales, opaque data and
asynchronous tasks. Rebind when inputs change. The iteration budget
applies even if the backend can reuse the compiled kernels.

The same symbolic execution builds a separate result program. For
example, a model sampling `x` and then `y` can return `[y [x y] (+ x y)]`.
The score still uses coordinates `[x y]`. The chain calls
`((:result plan) ((:decode plan) q))` only for retained draws. Decoding
copies the private position into natural coordinates. The result program
reads those coordinates, inert constants, nested vectors and earlier
scalar calls. It supports addition, subtraction, multiplication, division
by a nonzero ground scalar, negation, exp, sin, cos and tanh. The verifier
checks references, operands and supported operations. Only reachable
nodes execute, with a single slot per shared expression or vector.
Score terms and constructor checks remain independent of result liveness.
Escaping laws and unrepresentable returns decline whole-chain planning.

The optional noncentering pass works on verified sample definitions
before score lowering. It requires direct root samples with literal
keyword addresses and resolves their indices after binding. For a Gaussian child with an earlier sampled
parent as its mean and a finite, strictly positive literal scale, it
introduces a fresh standard normal and reconstructs the child in the
original binding. The triangular map has determinant equal to the
product of the replaced scales. Each standard normal term already
accounts for its log scale adjustment. The original constructor remains
in evaluation order and the transformed program is verified again.
Retained positions are decoded in parent order. This changes geometry
and can reduce effective sample size for a given integrator. The pass
is explicit and disabled by default.

`ordered.dense/prepare` supplies only verified segments to a trusted
value-and-gradient backend. The backend must evaluate the entire score,
be deterministic, return a stable gradient in address order and never
retain or mutate the input array. Layout checks cannot prove an arbitrary
callback implements this contract. `dense/chain` takes an initial point
in internal coordinates, a seed, a positive step size and step count,
burn-in and draw count. It uses identity mass and refreshes momentum at
each transition. One initial force and one force per leapfrog step
suffice. Trial and current arrays are separate, so rejection retains
the old score and gradient. The output contains decoded draws and an
acceptance count including burn-in. Invalid backend evaluations abort.
There is no automatic fallback during a chain.

These experiments do not implement arbitrary host return values, trace
inspection, conditioning by an external replay policy, constrained
coordinates, or adaptation. In particular the numerical chain cannot
skip callbacks, materialize a trace on demand, or change the execution
of an ordinary `infer` call.
