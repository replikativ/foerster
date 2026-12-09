# foerster

[![Clojars Project](https://img.shields.io/clojars/v/org.replikativ/foerster.svg)](https://clojars.org/org.replikativ/foerster)
[![CircleCI](https://circleci.com/gh/replikativ/foerster.svg?style=shield)](https://circleci.com/gh/replikativ/foerster)
[![cljdoc](https://cljdoc.org/badge/org.replikativ/foerster)](https://cljdoc.org/d/org.replikativ/foerster)
[![Slack](https://img.shields.io/badge/slack-join_chat-brightgreen.svg)](https://clojurians.slack.com/archives/CB7GJAN0L)

Probabilistic inference in forkable worlds, for Clojure and ClojureScript.

We built Foerster to reuse stochastic Clojure application code for inference.
A model can call ordinary application functions and inspect managed state
that already exists. On [Spindel](https://github.com/replikativ/spindel), a
forkable functional reactive runtime, supported particle methods can explore
copies of that state without committing their speculative writes to the caller.

Foerster follows [Anglican](https://github.com/probprog/anglican)'s tradition
of interpreting `sample` and `observe` checkpoints. Spindel and Partial-CPS
supply explicit suspension scopes, rather than a separate modeling language.
Native Clojure control flow works inside a `task`; effectful helpers return
their own tasks and callers explicitly await them. In this release,
forked inference isolates only Spindel-managed state.

## What it does

A probabilistic program is a Spindel `task` with `sample`, `observe` and
`factor` sites. Inference interprets these sites as savepoints: points where
execution can be scored, resumed or forked. Numerical methods additionally
require explicit block densities and, for gradient methods, gradients.

```clojure
(require '[org.replikativ.foerster.core :as infer :refer [sample observe factor]]
         '[org.replikativ.foerster.dist :as dist]
         '[org.replikativ.spindel.core :as sp :refer [task]])

(defn model []
  (task
   (let [mu (sample (dist/normal 0.0 1.0) :id :mu)]
     (observe (dist/normal mu 1.0) 1.0 :id :y)
     mu)))

;; programs run in a spindel world; the host owns it and joins its release
(def world (sp/world))

;; inference returns a task; at the REPL, read its value
(def posterior
  (sp/with-world world
    (sp/value (infer/infer model {:method :smc :particles 1000}))))

(:mean (infer/query posterior identity))   ; ≈ 0.5, the posterior is N(0.5, 0.707²)

(sp/release-world! world)
(sp/await-complete world 10000 false)
```

Inside another task, `await` it instead (`org.replikativ.spindel.core/await`).

## Where to start

- **New to probabilistic programming:** [Getting Started](notebooks/foerster/getting_started.clj)
  and [Choosing an Inference Algorithm](notebooks/foerster/algorithms.clj).
- **Inference inside an application:** [the queue example](notebooks/foerster/queue.clj)
  reuses a scheduler, conditions on completion reports and checks that the
  live queue stays unchanged. [Models in Worlds](notebooks/foerster/worlds.clj)
  shows isolation of a Spindel-managed atom across host forks and how to
  shut down the worlds.
- **Programmable inference:** [population programs](doc/inference-programs.org)
  compose weighting, resampling, Markov moves and transport;
  [trace programming](notebooks/foerster/programmable.clj) covers custom proposals.
- **Numerical inference:** [Blocks and HMC](notebooks/foerster/blocks.clj),
  then [models from the PyMC gallery](notebooks/foerster/pymc_gallery.clj).

The [concepts guide](doc/concepts.md) distinguishes worlds, traces, measures,
populations and numerical blocks. See [checking a model](doc/workflow.md)
for posterior diagnostics and validation; a successful run alone is not a fit check.

## Documentation

- **Causal inference** — [queries and identifiability](doc/causal.md):
  native mechanism fitting and held-out checks, shared-noise counterfactual
  worlds, graphical ID/IDC, attribution and finite actual-cause search.
  [From data to repairs](notebooks/foerster/causal_workflow.clj) runs the
  workflow against known truth, including bootstrap uncertainty and a
  misspecified model.

- **GSDM research experiment** — [native amortized abduction](experiments/gsdm.md):
  Raster graph attention, DDPM training and counterfactual replay, checked
  against an analytic posterior; CPU numerical and checkpoint checks for
  future backend qualification.

- **Amortized inference** — [simulator-to-artifact integration](doc/amortized.md):
  derive RV schemas and attention masks from simulator source, train conditional
  samplers, and reconstruct causal noise. Includes finite RVs, observation
  encoders and data checkpoints; current Raster backend is CPU/JVM.

- **Tutorials** — runnable notebooks, rendered at
  [replikativ.github.io/foerster](https://replikativ.github.io/foerster/):
  getting started, choosing an algorithm, a survey of inference methods
  and their papers, models in worlds, blocks and HMC,
  streaming SMC, trace programming, interventions and counterfactuals,
  steering a process, a gallery of classic models, models from the PyMC
  gallery, and marketing mix modeling — each checked against an exact
  answer or a known truth.
- **Guides** — [doc/](doc/README.md): the language, the algorithms,
  posteriors, [checking a model and its inference](doc/workflow.md),
  [coming from Stan, PyMC, Turing, Gen, Anglican or WebPPL](doc/coming-from.md),
  extending, worlds, distributions and reproducibility, the design, the
  literature.
- **API reference** — [cljdoc](https://cljdoc.org/d/org.replikativ/foerster).

## Inference and capabilities

- **a common entry point** for built-in batch inference methods: `(infer/infer model {:method :smc
  :particles 1000})`
- **[programmable populations](doc/inference-programs.org)**: scoped initialization,
  target advancement, resampling, invariant moves and scored transport over traces or numerical
  values, composed using ordinary `task` control flow
- **exact enumeration** of finite discrete models over forked worlds
- **SMC** and streaming SMC, importance sampling, tempered SMC (also
  waste-free, and on numerical blocks), resample-move and SMCP3;
  arrival-batched SMC and the **particle cascade**, which do not wait for
  the slowest particle; **sequential core-set Monte Carlo** with GIGA for
  streams in bounded memory
- **particle MCMC**: PIMH, particle Gibbs (with exact resample-move), PGAS,
  IPMCMC; **PMMH** and **SMC²** for static parameters
- **MCMC over traces**: single-site and random-walk Metropolis–Hastings,
  block Gibbs, involutive MCMC with reversible jump, custom proposal
  programs, **delayed acceptance** with a cheap coarse density; **NUTS**
  (Stan's adaptation, or nutpie's Fisher-divergence metric) and HMC on
  numerical blocks, with constrained latents; **non-reversible parallel
  tempering**; kernels composed by `k/cycle` and `k/mixture`
- **MAP** (L-BFGS), the **Laplace approximation** and **Pathfinder** on
  blocks; **BBVI** (black-box variational inference); evidence maximization
  for a model's parameters (`foerster.amortized.learn`)
- **Anglican's toolkit**: `mem`, Chinese restaurant processes, nested
  inference (`infer/conditional`)
- **checking**: R-hat, bulk and tail ESS and MCSE as ArviZ computes them,
  PSIS-LOO, WAIC and model comparison, posterior predictive checks
  (also on new inputs and under interventions), export to ArviZ;
  simulation-based calibration and a posteriordb profile (ten reference
  posteriors, accuracy and speed of NUTS, tempered SMC and parallel
  tempering)
- **steering** a process — a language model's turns, a simulator — by SMC
  over scored steps, twisted by a value estimate (`foerster.inference.steer`), with
  the trajectories as training data (`foerster.amortized.learn`)
- **guides**: a sample site's `:proposal` draws from a distribution the
  program computes, weighted by log p − log q
- **counterfactuals** and interventions (Pearl's `do`), selectors over sites
- a Gen-style generative function interface
- **seeded inference**, with a portable random generator. Arrival-batched
  SMC and the cascade can vary with parallel scheduling.
- **sandboxed use** (`foerster.sandbox`): namespaces for an interpreter
  sandbox such as dvergr's agent sandbox, with plain-data results, work
  limits, per-session seeds and background jobs

## Worlds

Pure models run in fresh worlds (`:world-policy :fresh`, the default). Methods listed in the [worlds guide](doc/worlds.md#inference-in-forks)
also support **canonical forks** (`:world-policy :fork`) for models that
use the caller's managed state. Repeated runs fork from a single frozen
snapshot of that world:

- every particle starts from a frozen copy of the caller's Spindel-managed
  state and runs the whole model. Writes to that state stay in the particle's
  world. Registered systems, ordinary Clojure atoms and external I/O are
  outside forked inference's isolation boundary.
- host forks inherit the source world's executor and reject `:world-opts`
  keys, including `:systems`, `:rights` and `:snapshots`. The `:executor`
  option configures fresh JVM roots.
- on the JVM canonical SMC uses consuming savepoint copies.
  A live publication must be armed and its run must hold no other resource.
  ClojureScript uses savepoint forks. Resource-authority grants and budget
  splitting are unavailable in this release.
- inference discards its worlds before delivering the result. The posterior
  exposes settled values and traces.

See [the worlds guide](doc/worlds.md).

## Numerical blocks

A block is a group of latents sampled at one site, with a log density and its
gradient. HMC moves blocks jointly. [foerster-raster] compiles block densities
with raster (JVM, WASM, GPU) and reverse-mode AD. The published adapter
0.1.14 and its linked HMC example use the Foerster 0.1 API.

## Platforms

The sources are `.cljc`, and inference runs on the JVM and in JavaScript.
Distributions (`foerster.dist`) are portable Clojure, named and
parameterized like raster's, and the random generator draws the same
numbers for a seed on both platforms. Copying worlds for canonical particles is
JVM-only; in ClojureScript canonical particles are forks.

## History

> A "bit" of information is definable as a difference that makes a
> difference. — Gregory Bateson, *Steps to an Ecology of Mind*

> Act always so as to increase the number of choices. — Heinz von Foerster

A *Förster* is a forester: someone who tends a forest, grows branches, prunes
them, and decides which trees continue. That is what inference over
[spindel](https://github.com/replikativ/spindel) worlds does. Particles branch
from a world, resampling prunes the unlikely ones and copies the likely ones,
and Markov chains walk the tree of worlds. The name also honours
Heinz von Foerster, whose cybernetics put the observer inside the system it
observes, as agents inferring inside the worlds they act in are here.

Monte Carlo began on ENIAC: Stanisław Ulam's idea (1946), John von Neumann's
design, Klára Dán von Neumann's code for the first runs (1948), and Nicholas
Metropolis's name for it. The Metropolis algorithm followed in 1953.

> The idea was to try out thousands of such possibilities and, at each stage,
> to select by chance, by means of a "random number" with suitable
> probability, the fate or kind of event, to follow it in a line, so to speak,
> instead of considering all branches. — Stanisław Ulam

## Lineage

foerster stands on earlier probabilistic programming systems:

- [Anglican](https://github.com/probprog/anglican), probabilistic
  programming in Clojure: a model is a program whose `sample` and
  `observe` are checkpoints, and inference is a continuation-passing
  interpreter over them (SMC, PIMH, PGibbs, PGAS, IPMCMC, LMH, BBVI).
  foerster's sites are those checkpoints as spindel savepoints, and its
  benchmarks reuse Anglican's ground truths.
- [Daphne](https://github.com/plai-group/daphne), a probabilistic
  programming compiler in Clojure, following
  [An Introduction to Probabilistic Programming](https://arxiv.org/abs/1809.10756):
  first-order programs compiled to graphical models, and those to amortized
  inference networks.
- [Gen](https://www.gen.dev/) ([Gen.jl](https://github.com/probcomp/Gen.jl)),
  programmable inference through the generative function interface —
  `simulate`, `generate`, `assess`, `update`, `regenerate` over traces — which
  foerster implements (`foerster.runtime.gfi`), and involutive MCMC.

foerster grew inside spindel and was split out with its history.

## License

Copyright © 2026 Christian Weilbach. MIT License.  Releases up to and including 0.1.104 were published under the Apache License 2.0.

[foerster-raster]: https://github.com/replikativ/foerster-raster
