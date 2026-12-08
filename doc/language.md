# Language

A foerster model is a [spindel](https://github.com/replikativ/spindel) task
that calls three effects: `sample`, `observe` and `factor` (and, to record
what it computes, `deterministic`). Everything else is ordinary Clojure.

```clojure
(require '[org.replikativ.foerster.effects :refer [sample observe factor]]
         '[org.replikativ.foerster.dist :as dist]
         '[org.replikativ.spindel.core :refer [task]])

(defn model []
  (task
   (let [mu (sample (dist/normal 0.0 10.0) :id :mu)]
     (observe (dist/normal mu 1.0) 1.3)
     (factor (if (pos? mu) 0.0 -1.0))
     mu)))
```

The value of the task — here `mu` — is what the posterior is over.

## Sites

| Effect | Meaning |
|---|---|
| `(sample d & opts)` | a latent value drawn from distribution `d` |
| `(observe d v & opts)` | the data `v`, scored under `d` (`log d(v)` enters the weight); evaluates to `v` |
| `(factor w)` | multiplies the weight by `exp(w)`: a score that is not the density of a value (a soft constraint, a reward, a likelihood computed elsewhere) |
| `(factor w :barrier true)` | the same, and ordinary SMC checks its ESS resampling threshold there as at an observation (scored steps; see [algorithms](algorithms.md#steering-a-process-scored-steps)) |
| `(deterministic v :id a)` | records `v`, a value computed from the choices, in the trace under `a`; no randomness, no weight; evaluates to `v` |

A `deterministic` site makes a derived quantity part of every particle's
trace, so its posterior can be read without returning it from the model:
`(m/measure-stats measure #(m/site-value % :bmi))` (see
[posteriors](posteriors.md)). Traces that carry what a model computed are also
the training data of learned proposals (`foerster.amortized.learn`).

Options of `sample` and `observe`:

| Option | Meaning |
|---|---|
| `:id` | the site's name, its address (see below) |
| `:init v` | the first state of a Markov chain starts the site at `v` (a block that cannot be drawn from needs it) |
| `:proposal q` | `sample` only: under inference a fresh value is drawn from the distribution `q` instead of `d`, and the weight takes log d(v) − log q(v) |
| `:stream true` | the site's value arrives from outside, pushed by `smc/stream` |

Any other option is refused (`::effects/invalid-site-options`): a misspelt
one would otherwise be ignored silently.

A `:proposal` is a guide the program names: a distribution it computes, from
its data for instance, which is how an amortized guide plugs in. The target
stays the program's posterior; a good guide only raises the effective sample
size. It applies to fresh draws: a replayed or kept value, a Markov chain's
move, a constraint, `:init` and a policy's `:draw` take precedence.

```clojure
(sample (dist/normal 0.0 1.0) :id :mu :proposal (dist/normal 0.8 0.6))
```

`gfi/simulate` and importance sampling record traces. Fresh latent draws
use the prior in a guide-free model and the site's `:proposal` where supplied.
Importance weights correct for those guide draws. See the
[programmable inference notebook](https://replikativ.github.io/foerster/foerster.programmable.html). A model run with no
inference at all — its value read in a bare world — simulates forward too: every
site draws afresh, observations add to the world's `[:inference :log-weight]`,
and nothing is recorded.

Distributions are in [`foerster.dist`](distributions.md).

## Addresses

Every site has an **address**, the name under which its value is recorded in
the trace, constrained (`gfi/generate`), intervened on or proposed. The rules
below hold under inference (every algorithm, `gfi`, `counterfactual`) and in
a bare forward run alike.

- A site with `:id` is addressed by it. A vector id is a hierarchical name:
  `:id [:step 3 :x]`.
- Without `:id`, the address is **structural**: the site's source location,
  how often it was reached in the current run of its task, and the
  surrounding scope. It does not depend on which *other* sites ran before, so
  a site keeps its address when control flow upstream changes — which MCMC
  over programs with branches needs.
- `with-path` (`org.replikativ.spindel.core`) prefixes the names of the sites
  inside it: in a loop, `(with-path [:step i] (sample d :id :x))` addresses
  `[:step 0 :x]`, `[:step 1 :x]`, … — Gen's `:step => i => :x`.

When recording or replaying a trace, site addresses must be unique within a
run. A bare forward run still computes addresses for interventions. In a loop, use a vector id that
includes the loop index, `:id [:y i]`, or `with-path`.

Name the sites you will refer to — to constrain, intervene on or read from a
trace. Naming matters for reproducibility too: an unnamed site's address
includes the identity of its task, and a task created again in the same world
gets a new one, so its random stream changes (see
[reproducibility](distributions.md#reproducibility)).

## Memoization and random processes

`org.replikativ.foerster.model.process` keeps state in the particle's world, so
it forks with the particle (Anglican's `mem` and Chinese restaurant
process):

```clojure
(let [mean-of (process/mem (fn [k] (task (sample (dist/normal 0 10) :id [:mean k]))))]
  (task
   (let [k (await (process/crp-draw :clusters 1.0 :id [:z i]))   ; a table index
         mu (await (mean-of k))]                                ; drawn once per table
     (observe (dist/normal mu 1.0) y :id [:y i]))))
```

`mem` computes each argument list once per world: later calls, in the same
particle and in particles forked after it, return the first value. Name the
sites inside a memoized function by its arguments. `crp-draw` seats a
customer at an existing table ∝ its customers or a new one ∝ α; it is an
ordinary sample site over finitely many tables, so exact enumeration
handles it too.

## Nested inference

`(infer/conditional model opts)` runs an inner inference (any `infer/infer`
method) in fresh worlds by default. It also accepts `:world-policy :fork`
for the methods listed in the [worlds guide](worlds.md#inference-in-forks).
It resolves the posterior over the inner
program's value as a distribution, which the outer program samples from or
observes against — reasoning about another agent's reasoning, as Anglican's
`conditional` did:

```clojure
(let [their-belief (await (infer/conditional #(inner-model evidence) {:method :enumerate}))
      x (sample their-belief :id :their-guess)]
  …)
```

Under exact enumeration the inner distribution is exact, and so the whole
nested model can be enumerated exactly; otherwise it is the inner measure's
weighted atoms. Wrap it in `process/mem` when the same question recurs.

## Selectors

Operations that act on a set of sites — `gfi/regenerate`, `gfi/mh`,
interventions — take a set of addresses or a **selector**
(`org.replikativ.foerster.select`): `(select/id :x)`, `(select/path [:step :* :x])`,
`(select/prefix [:step])`, `(select/site :inference/choose)`, combined with
`union`, `intersection` and `complement*`.

## The rules of the task macro

A task body is transformed into continuation-passing style, so that an
inference algorithm can suspend it at a site, fork the world it runs in, and
resume it — any number of times. The transformation only sees code that is
lexically inside the `task`:

- **Keep effects inside an explicit `task` scope.** Native `doseq` and
  `loop`/`recur` expand within that scope, including nested `doseq` bindings
  and modifiers:

  ```clojure
  (task (doseq [y ys] (observe (dist/normal mu 1.0) y)))
  ```

  Ordinary `map`, `filter`, `reduce` and lazy `for` keep Clojure's function
  and realization boundaries. They do not acquire suspension semantics.
  Visible bare effects in unsupported closures are rejected during
  transformation; an opaque function call cannot be checked this way.
  A callback that performs effects must return its own `task`, and its
  caller must explicitly await the returned tasks. For sequential processing:

  ```clojure
  (defn score [mu y] (task (observe (dist/normal mu 1.0) y)))
  (task (doseq [y ys] (await (score mu y))))
  ```

  Use `loop`/`recur` when accumulating a result between effectful steps.
  Pure higher-order functions and lazy sequences retain their host semantics.

- **Use `await` for task handles and `track` for reactive signal reads.**
  Ordinary dereferences of supported values, such as Spindel-managed atoms,
  work inside a task.
- A model's randomness must come from its sites (or `foerster.random`), not
  from `rand`: only site draws are recorded, keyed and reproducible.

A model can call functions that build tasks — a sub-model is a function
returning a `task`, awaited from the parent:

```clojure
(defn noisy [mu] (task (sample (dist/normal mu 1.0))))
(task (let [x (await (noisy 0.0))] …))
```

foerster's operations come in two shapes. `infer/infer`, `infer/conditional`
and the models are **tasks**; the `-op` drivers, `infer/predictive` and the
trace operations (`gfi/simulate`, `gfi/update`, `involutive/step`,
`smc/stream`, …) are **CPS operations**, functions of `resolve` and
`reject` that run as host code. Inside a task, `await` a task and `await-op`
(`org.replikativ.foerster.runtime.async`) a CPS operation. Only
`gfi/run-policy*`, which hands back its session before the run ends, makes
its world when called, so call it as host code (a driver), not in a task
body. At the REPL (JVM), bind a world you own, read a task's value, and make
a CPS operation a task first (`async/as-task`):

```clojure
(require '[org.replikativ.foerster.core :as infer]
         '[org.replikativ.foerster.runtime.async :as async]
         '[org.replikativ.foerster.runtime.gfi :as gfi]
         '[org.replikativ.foerster.runtime.trace :as trace]
         '[org.replikativ.spindel.core :as sp])

(let [world (sp/world)]
  (try
    (sp/with-world world
      (let [posterior (sp/value (infer/infer model {:method :smc :particles 1000}))
            t (sp/value (async/as-task (gfi/simulate model)))]
        (try
          [posterior (trace/choices t)]
          (finally
            (sp/value (async/as-task (gfi/close! t)))))))
    (finally
      (sp/release-world! world)
      (when-not (sp/await-complete world 10000 false)
        (throw (ex-info "World shutdown timed out" {}))))))
```

## Interventions from inside

`(intervene! address value)` sets a site's value for the rest of the run,
Pearl's do-operator applied by the program itself; the site draws and scores
nothing. From outside a model, pass interventions to a trace policy instead
(see the [counterfactuals notebook](https://replikativ.github.io/foerster/foerster.counterfactuals.html)).
