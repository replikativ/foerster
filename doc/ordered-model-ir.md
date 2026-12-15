# Ordered model IR experiment

This first implementation of the [transformation design](compiler-transformations.md)
runs alongside the JVM compiler. The inference planner does not select it.
Pattern is loaded only with the `:ordered-ir` alias.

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
The present rules accept fixed data only. They do not differentiate through
the reduction, compile a Raster kernel or automatically choose an algorithm.

The [tests](../experiments/org/replikativ/foerster/ordered_test.clj) compare
against ordinary Spindel results, traces, constructor errors, generated
strict expressions, predictive probabilities and posterior identities.
Further work includes a typed primitive contract, residual programs for
multiple live coordinates, and independent checks of every requested output
before any migration of the JVM emitter.
