# Worlds

A Spindel world owns managed state and tasks. Foerster can run inference
in isolated forks of an application world. Each particle sees a snapshot of
the caller's managed state and its own writes. The
[worlds notebook](https://replikativ.github.io/foerster/foerster.worlds.html)
demonstrates child-local writes and joined release.

## World policies

| `:world-policy` | Where the model runs |
|---|---|
| `:fresh` (default) | In fresh worlds for models that compute from their inputs |
| `:fork` | In canonical forks of the caller's world |

Use a function that starts a `task` as the model. Foerster calls it in the
world where it should run. For example, with `queue-model` from the
[queue notebook](https://replikativ.github.io/foerster/foerster.queue.html):

```clojure
(require '[org.replikativ.foerster.core :as infer]
         '[org.replikativ.spindel.core :as sp])

(let [world (sp/world)]
  (try
    (sp/with-world world
      (let [queue (sp/atom initial-state)]
        (sp/value (infer/smc-infer (fn [] (queue-model queue readings))
                                  500 {:world-policy :fork :seed 17})
                  60000 ::timed-out)))
    (finally
      (sp/release-world! world)
      (when-not (sp/await-complete world 10000 false)
        (throw (ex-info "World shutdown timed out" {}))))))
```

The caller owns this world. `release-world!` requests shutdown.
`await-complete` is the host join for the world's work and owned children.

## Inference in forks

With `:fork`, the initial state is frozen when inference starts. Each
particle runs the model from its start. At an observation, resampling can
continue a selected ancestor in several independently writable worlds. An
empirical measure exposes settled values and traces. For durable storage,
keep the values the application needs.

| Methods | Availability of `:fork` |
|---|---|
| SMC and importance sampling | Available, including batched SMC. Anchored replay with `:anchors`, `:rejuvenate` or `:smcp3` requires fresh worlds. |
| Particle MCMC, IPMCMC, BBVI | Available. Sweeps start from one frozen snapshot for the inference. |
| Exact enumeration | Available. Each branch has its own world. |
| World-backed Markov chains, tempered SMC and parallel tempering | Available. Compiled random-walk MH runs without worlds. |
| PMMH | Available through `infer/infer` with `:method :pmmh`. Direct `smc2/pmmh` requires fresh worlds. |
| Inference programs with trace targets | Set `:world-policy :fork` on the program and its trace target. |
| SMC², particle cascade and streaming SMC | Use fresh worlds. |

## State and lifecycle

Forked inference in this release isolates only Spindel-managed state, such
as `sp/atom`. Registered-system forks are unavailable. Ordinary Clojure
atoms, foreign buffers and external I/O are shared with the host. Host forks
use the source world's snapshot behavior and executor. Foerster rejects
every key in `:world-opts`, including `:systems`, `:rights` and
`:snapshots`, and rejects `:executor` with `:world-policy :fork`.
The `:executor` option configures fresh JVM roots. ClojureScript
uses its own scheduler. Foerster rejects resource authorities and grants. JVM consuming savepoint copies require an armed live publication
whose run holds no other resource, under Spindel's S6/S8 rules.

Inference releases and joins the roots it creates before delivering a
result or model failure. The caller owns any world it supplies. Streaming
callers can await the current step's `:close-operation` to close a stream
early and join its cleanup.

Forking cost depends on retained state, mutations, particle count and
trace retention. Measure the workload and dependency revisions you intend
to use.

## Programs outside the process

A world forks what Spindel manages. A program in another language, with its
processes and files, cannot be forked this way.
[Ableger](https://github.com/replikativ/ableger) (experimental, Linux on
x86-64) runs such a program in a gVisor sandbox, asks it for its next `sample`,
`observe` or `factor`, and makes a Foerster model of it:

```clojure
(infer/smc-infer (ableger.foerster/model q) 100)
```

A frozen sandbox is an immutable value that worlds share. It is copied when a
world goes on with the program, not when the world forks. Foerster itself does
not depend on Ableger.

A copy of a sandbox costs far more than a fork of a world. Keep in Clojure what
can be there, and use a sandbox for programs that nobody wants to port, or for
single steps such as running tests. The program decides at which addresses its
choices are, there are no gradients through it, and what it draws without
`sample` belongs to its own law and is not in the trace. Where the steps come
from a language model and only a score is known, see
[steering](algorithms.md#steering-a-process-scored-steps).
