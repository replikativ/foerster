# Distributions and Reproducibility

## Distributions

`org.replikativ.foerster.dist` has the distributions models sample from and
observe under. They are portable Clojure — the same on the JVM and in
JavaScript — and named and parameterized like
[raster](https://github.com/replikativ/raster)'s, so a model's site
distributions and a compiled block's densities mean the same thing. (Close to
[Distributions.jl](https://juliastats.org/Distributions.jl/) too, except that
the exponential takes a rate and `discrete` counts from 0.)

| Constructor | Support | Parameters |
|---|---|---|
| `(normal mu sigma)` | reals | mean, **standard deviation** |
| `(uniform a b)` | [a, b] | bounds |
| `(exponential lambda)` | x ≥ 0 | **rate** (mean 1/λ) |
| `(gamma alpha beta)` | x > 0 | shape, **scale** (mean αβ) |
| `(beta alpha beta)` | [0, 1] | shapes |
| `(poisson lambda)` | 0, 1, 2, … | mean |
| `(negative-binomial r p)` | 0, 1, 2, … | failures before the r-th success, success probability p |
| `(bernoulli p)` | 0 or 1 | P(1) |
| `(flip p)` | `true`/`false` | P(true) |
| `(discrete weights)` | indices 0 … n−1 | weights, normalized |
| `(categorical outcomes)` | any values | `{value weight}` or `[[value weight] …]` |
| `(dirichlet alpha)` | the simplex | concentrations |
| `(mvn mean cov)` | vectors | mean vector, covariance matrix |
| `(student-t nu)`, `(student-t nu mu sigma)` | reals | degrees of freedom, location, scale |
| `(chi-squared k)` | x > 0 | degrees of freedom |
| `(binomial n p)` | 0 … n | trials, success probability |
| `(uniform-discrete a b)` | a, a+1, …, b−1 | bounds (upper exclusive) |
| `(log-normal mu sigma)` | x > 0 | mean and sd of log x |
| `(half-normal sigma)` | x ≥ 0 | scale of the normal it folds |
| `(cauchy x0 gamma)` | reals | location, scale |
| `(half-cauchy gamma)` | x ≥ 0 | scale |
| `(half-student-t nu sigma)` | x ≥ 0 | degrees of freedom, scale |
| `(weibull k lambda)` | x ≥ 0 | shape, scale |
| `(laplace mu b)` | reals | location, scale |
| `(inverse-gamma alpha beta)` | x > 0 | shape, scale (mean β/(α − 1) for α > 1, infinite otherwise) |
| `(gumbel mu beta)` | reals | location, scale |
| `(gamma-mean-sd m sd)` | x > 0 | the gamma with that mean and standard deviation |
| `(beta-binomial n alpha beta)` | 0 … n | trials, shapes of the success probability's Beta |
| `(bernoulli-logit logit-p)` | 0 or 1 | log-odds of 1 |
| `(binomial-logit n logit-p)` | 0 … n | trials, log-odds of success |
| `(zero-sum-normal sigma n)` | n-vectors summing to 0 | scale, length (PyMC's ZeroSumNormal) |

Laws built from others:

| Constructor | Meaning |
|---|---|
| `(truncated d lo hi)` | d restricted to [lo, hi] and renormalized (d needs a `cdf`; a discrete d lives on the integers) |
| `(censored d lo hi)` | d seen through a clamp to [lo, hi]: an observation at a bound has the probability of lying beyond it (detection limits, saturated sensors) |
| `(zero-inflated p-zero d)` | 0 with probability p-zero, otherwise d (whose own zeros remain) |
| `(hurdle p-zero d)` | 0 with probability p-zero, otherwise d conditioned to be nonzero |

Note the gamma's second parameter: it is the **scale**, as in raster,
Distributions.jl, NumPy and SciPy — not the rate, as in Anglican and PyTorch.

Every distribution supports

```clojure
(dist/draw d)        ; a sample, from the current generator (below)
(dist/logpdf d x)    ; log density — log mass for a discrete law; ##-Inf outside the support
```

and some of

```clojure
(dist/cdf d x) (dist/quantile d p) (dist/mean d) (dist/variance d)
```

| Distribution | `cdf` | `quantile` | `mean`, `variance` |
|---|---|---|---|
| normal, uniform, exponential, Poisson | ✓ | ✓ | ✓ |
| log-normal, half-normal, uniform-discrete | ✓ | ✓ | ✓ |
| Cauchy, half-Cauchy | ✓ | ✓ | — (no moments) |
| binomial, beta-binomial, binomial-logit | ✓ | ✓ | ✓ |
| Weibull, Laplace, Gumbel | ✓ | ✓ | ✓ |
| inverse gamma | ✓ | — (throws) | ✓ |
| truncated | ✓ | ✓ (when d has one) | — |
| half-Student-t, zero-inflated | — | — | ✓ |
| gamma, χ² | ✓ | — (throws) | ✓ |
| discrete | ✓ | ✓ | — |
| beta, Bernoulli, Bernoulli-logit, Dirichlet, Student-t | — | — | ✓ |
| mvn | — | — | ✓ (`variance`: the diagonal) |
| flip, categorical | — | — | — |

An operation a distribution does not have throws. A count may be passed as
`3` or `3.0` alike.

The special functions behind them — `lgamma` (Lanczos), the normal CDF
(through the incomplete gamma function, precise far into the tail),
`normal-quantile` (Wichura's AS241), `regularized-gamma-p` and `-q` — are
public in the same namespace. They are checked against Apache Commons Math.

### Your own distribution

A distribution is anything implementing the `dist/Distribution` protocol:

```clojure
(defrecord Laplace [mu b]
  dist/Distribution
  (-draw [_]
    (let [u (- (random/uniform01) 0.5)]
      (- mu (* b (if (neg? u) -1.0 1.0) (Math/log (- 1.0 (* 2.0 (Math/abs u))))))))
  (-logpdf [_ x]
    (- (/ (- (Math/abs (- x mu))) b) (Math/log (* 2.0 b)))))
```

Draw from `random/uniform01` (or another distribution's `draw`), never from
`rand`, so that seeded runs stay reproducible. `dist/Univariate` adds `-cdf`
and `-quantile`, `dist/Moments` `-mean` and `-variance`.

For counterfactuals a distribution must also be readable as a *mechanism*
(`foerster.model.mechanism/PMechanism`: `noise`, `push`, `abduct`): the normal,
uniform, exponential, flip, Bernoulli, discrete, categorical, log-normal,
half-normal, Cauchy, half-Cauchy, Weibull, Laplace and Gumbel are.
`mechanism/mechanism` declares a custom noise/forward/abduction interpretation;
`mechanism/inverse-cdf` explicitly selects quantile coupling for a law with
working CDF and quantile. See [causal queries](causal.md) for coupling contracts.
For BBVI, a site's
distribution needs gradients (`foerster.inference.gradient/PDistGradient`): the
normal, gamma, beta, flip, exponential, Dirichlet, discrete and uniform have
them.

### A law with no density

Some steps can be sampled but have no density: a language model's answer,
an agent's turn, a simulator. `dist/generative` makes such a law from an
identity and a sampler:

```clojure
(defn turn [model prompt]
  (dist/generative [model prompt] #(llm/complete model prompt)))

(task
  (let [plan   (sample (turn :small "Plan the task.") :id :plan)
        review (sample (turn :large (str "Review this plan: " plan)) :id :review)]
    (factor (if (approved? review) 0.0 -3.0))
    plan))
```

Its `logpdf` is 0 everywhere (the base measure), so the density ratio, which
rescores a kept value of an ordinary law, cannot tell two such laws apart.
Instead a Markov move or an incremental re-run keeps a site's value only while
its law's identity (`dist/LawIdentity`, `-law-id`) is unchanged, and draws it
again otherwise. Above, a new plan changes the review's law, so the review is
drawn again; a move elsewhere keeps both answers and calls neither model.

The identity must cover everything the sampler reads: the prompt, the model,
and the version of any state it sees (files, a store). A sampler that reads a
file another site may write, under an identity that omits the file's version,
keeps an answer drawn from a different law.

A slow law, such as a model call, is made with `{:external? true}` (JVM):
`(dist/generative [model prompt] #(llm/complete model prompt) {:external? true})`.
Outside inference its draw runs as a Spindel external operation on a virtual
thread of its own, so the world goes on meanwhile, and cancelling the site's
task interrupts the draw: a best effort, as only a sampler that responds to
interruption stops (`dist/ExternalDraw` for a record of your own:
`-draw-external` starts the draw and calls back). The sampler runs with no
world bound; one that needs a world binds it itself. A world forked while
the draw runs does not inherit it: the fork's copy of the site fails with
`::spindel/forked` (Spindel's rule for every external wait), and a caller
that wants the fork to draw too runs the site again there. Under inference the
inference draws, as for any law; a
Markov move or a re-run reuses the value while the law is unchanged, so a
model is called again only when its law changed. Inside a tracked region the
draw runs in the slice, as every tracked site does. Such a sampler must not
draw from `foerster.random`.

A seed reproduces such a site only as far as its sampler draws from
`foerster.random` (through `dist/draw`); a model call's own randomness is not
reproduced, so a rerun with the same seed may give a different answer there.

Its log density 0 is not an unnormalized log probability: it is the density
of the law with respect to itself (dP/dP = 1). It means something only where
both sides of a ratio take the same law, as when every method that samples
such a site from its own law cancels it. So a trace's `log-joint` leaves such
sites out: ratios between traces that share their laws stay exact, an
absolute log-joint does not include them, and a constraint on such a site
gives the right posterior but an evidence estimate without its probability.

Such a site is only sampled. Observing it, giving it a `:proposal`, exact
enumeration (no finite support), an exact Gibbs move whose candidates would
draw it again and an involutive move that changes it are refused; a judge's verdict enters as a `factor`
instead. NUTS moves it by single-site MH, as any latent outside a block, and
BBVI draws it from its law. A record of your own implements
`dist/LawIdentity` inline, as `dist/Generative` does.

### Preparing an observation on the JVM

The static compiler in `org.replikativ.foerster.inference.compiled` can
reuse work for a fixed observation. A distribution may implement
`dist/PreparedObservation`. Its `-prepare-observation` method receives
the first actual law and the observed value. Return nil to use ordinary
scoring, or return a function of a subsequent law of the same class.
Only the observation is fixed. The scorer must match `dist/logpdf`,
including normalization and values outside the support.

For example, a Binomial scorer can reuse the log binomial coefficient
while the number of trials stays fixed. It must read the current success
probability on every call and fall back to `dist/logpdf` if the number
of trials changes. A change of law class automatically uses ordinary
scoring. Preparation and scoring must be pure and thread-safe. Chains
share a scorer per site and compiled instance, and simultaneous first
calls may prepare independently. Avoid capturing the first law or model
state in the scorer.

A custom law can be passed as a model argument. A supplied scalar prior
also needs `dist/Continuous` for compiled random walks. The analyzer still
needs a static site graph and expressions it can reconstruct. An opaque
helper constructing a law can therefore prevent compilation even if the
law implements this protocol. Use public factories such as `dist/normal`.
Generated record constructors such as `dist/->Normal` are outside the
compiler's declared constructors and may be refused. A factor must be
a reconstructible weight expression. Calls that draw a random value
belong at a sample site.

The static compiler rejects duplicate explicit choice addresses and loops
whose iterations the analyzer cannot resolve within its unrolling budget.
For those models use the ordinary interpreter. Structural addresses in the
graph describe source locations and may repeat across iterations. Use
explicit per-iteration choice IDs when you need unique labels.

`compile-pointwise` uses the same site expressions as `compile-density`.
Its `:score!` takes a latent double array in `:addresses` order and a
separate output double array of length `:size`. Entries 0 and 1 contain
the log prior and log likelihood, including factors in the latter.
The remaining entries follow `:sites` order. Give each chain private
output storage and copy any scores you want to retain before reusing it.

## Reproducibility

Every draw comes from `org.replikativ.foerster.random`: a xoshiro128**
generator on 32-bit words, so **the same seed draws the same numbers on the
JVM and in JavaScript**.

```clojure
(random/set-seed! 42)   ; seeds the process generator
```

Seeded inference can use several threads while keeping its random draws
keyed to individual decisions. Arrival-batched SMC and the particle cascade
use arrival order, so parallel scheduling can change their results. Every
draw made while deciding something in a world — a sample site, the site an
MH move picks, its acceptance — reads a **stream keyed by that world's seed
and what is being decided**:

    stream(world, key) = generator seeded by hash(seed(world), key)

World seeds are derived per fork from the parent's seed, the site's address
and the fork's index, so a given fork's draws are independent of when it
runs. A proposal draws from a fresh stream. SMC's resampling at a
barrier draws from a stream of its run's seed and the barrier's index; the
seeds themselves (one per SMC run, BBVI iteration or chain) come from the
process generator in program order — IPMCMC draws its nodes' seeds before
running them in parallel.

Streams are keyed by **address**. A named site (`:id`) is addressed by its
name, so a seeded run draws the same numbers wherever and however often the
model is created. An unnamed site's address includes the identity of its
task, and a task created again in the same world gets a new identity: run
such a model twice in one world with the same seed and it draws differently.
Name the sites of a model you want to reproduce, or create it in a fresh
world (`sp/world`) for each run.

The moves draw from streams too: the accept steps of MH, `gfi/mh`,
`involutive/step` (and its auxiliary draw) from the worlds they decide, PIMH's
from a stream per iteration, and a counterfactual's abducted noise from the
factual world's. What breaks reproducibility: randomness from `rand` or
`Math/random`, effects whose results vary (a language model's answer), and
iteration over unordered collections that feeds sites.

## Validation

A constructor refuses parameters outside their domain (a negative standard
deviation, a probability above 1, weights that are all zero) with
`::dist/invalid-parameters`; `quantile` refuses a probability outside
[0, 1]. `logpdf` is `##-Inf` outside the support, which for the Dirichlet is
the simplex. A categorical outcome listed twice carries both weights.
