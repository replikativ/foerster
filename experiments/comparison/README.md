# foerster against PyMC, Gen.jl and raster

See the [multi-model benchmark suite](ladder/README.md) for shared Foerster, Gen and PyMC workloads at three sizes, posterior reference checks and reproducible commands.

Matched models, the same data (`data/`, made by `make_data.py`), and exact
answers to check against. Machine: 8 cores, 31 GB, JVM 25 (GraalVM), Julia
1.11.6, PyMC 5.28.4. Run order and commands are at the top of each script.

| | workload | exact reference |
|---|---|---|
| W1 | bootstrap particle filter, Gaussian random walk, T = 300 | Kalman log evidence |
| W2 | NUTS, radon varying intercepts (89 parameters), 4 × 1000 draws after 1000 warm-up | 2-D grid over the scales, the rest in closed form |
| W3 | random-walk MH (sd 0.02, one site per move), golf logistic, 4 chains × 22 000 moves | 2-D grid |
| W4 | tempered SMC, golf logistic, 2000 particles | 2-D grid evidence (−191.932) |

## Results (2026-10-05, foerster main with spindel 0.1.103)

W1 particle filter — particle-steps/s (N = 100 / N = 1000), log-evidence error (mean ± sd over seeds, N = 1000):

| system | N = 100 | N = 1000 | logZ error |
|---|---|---|---|
| numpy, vectorized (`pymc/pf_numpy.py`) | 2.4 M | 11.3 M | −0.07 ± 0.13 |
| raster `deftm` (`raster/pf.clj`) | 2.9 M | 6.9 M | −0.01 ± 0.19 |
| Gen static `Unfold` | 73 k | 66 k | −0.01 ± 0.41 |
| foerster `:smc` | 16.5 k | 15.7 k | +0.06 ± 0.18 |
| Gen dynamic DSL (re-executes per step) | 2.1 k | — | — |

W2 NUTS radon — time (warm / first run incl. compilation), ESS/s:

| system | warm | first | β ESS/s | σ_a ESS/s | β mean (exact −0.663) |
|---|---|---|---|---|---|
| PyMC | 4.1 s | 25.4 s | 737 | 276 | −0.661 |
| foerster (block, hand gradient) | 2.8 s | 3.2 s | 1516 | 544 | −0.663 |
| foerster + raster autodiff (`defdensity`) | 4.4 s | 8.5 s | 1150 | 361 | −0.664 |

The hand-gradient row is after foerster #52 (primitive arrays in the NUTS
transition; draws bit-identical, so the ESS is the earlier run's). The
`defdensity` row writes only the log density; raster's reverse mode supplies
the gradient (raster 0.2.1257, foerster-raster `bench/radon.clj`). Its
compiled gradient costs ~15 µs against ~4 µs for the forward pass: the
likelihood is an additive reduction, differentiated without a carry tape.

W3 random-walk MH golf — time, ESS of a, ESS/s (exact a = 2.2247 ± 0.0583):

| system | time | ESS(a) | ESS/s | mean a |
|---|---|---|---|---|
| Gen (same proposal) | 3.2 s | 653 | 207 | 2.228 |
| PyMC Metropolis (tuned proposal) | 10.0 s | 2277 | 227 | 2.224 |
| foerster `:rmh` | 37.2 s | 483 | 13 | 2.228 |

W4 tempered SMC golf — time, log evidence (exact −191.932):

| system | time | log evidence |
|---|---|---|
| PyMC `sample_smc` (4 runs × 2000) | 1.4 s | −191.94 … −192.03 |
| foerster `:tempered` (1 run × 2000) | 8.3 s | −192.19 |

## Reading

- raster alone runs a compiled filter at numpy speed, ~40× Gen.
- foerster's particle filter is 4.5× slower than Gen's incremental Unfold
  and 7× faster than Gen's dynamic DSL; per-site world bookkeeping.
- foerster's MH is 12× slower per move than Gen: every move replays the
  program suffix through savepoints. The largest gap, and structural.
- foerster's NUTS with a hand gradient is 1.5× faster than PyMC warm and 8×
  cold. With the gradient from raster's autodiff it is on par warm (4.4 s vs
  4.1 s, with higher ESS/s) and 3× faster cold.

## Recursive changepoints

[Foerster](clj/changepoint.clj) and [Gen](gen/changepoint.jl) use the same
[observations and priors](data/changepoint.json). This is a bounded adaptation
of the [Gen recursive changepoint example](https://www.gen.dev/docs/stable/tutorials/modeling_in_gen/).
An interval either splits at its midpoint or draws an independent Gaussian
leaf mean. A split adds random choices and a merge removes them. The report
standard deviation is fixed. This makes Gaussian integration of every leaf
possible. A convolution over child changepoint counts gives the exact
posterior, with a separate tree enumeration check at eight observations.

Both arms run four serial chains of lightweight single-site MH, drawing the
selected site's value from its conditional prior. The proposal density corrects
for choices born or removed on the new execution path and for uniform
selection among a changing number of latent sites. Gen uses its dynamic DSL
with flat, unique addresses through recursive splices. Foerster uses addressed
tasks and savepoint replay. Both time their inference driver and draw
collection after warm-up. The diagnostics are applied to both raw draw arrays
by the same Clojure code. Bulk and tail ESS and rank-normalized split R-hat
refer to the **changepoint count**.

From the Foerster root with Java 25 and Julia 1.11.6:

```sh
mkdir -p target/changepoint
julia --project=experiments/comparison/gen -e 'using Pkg; Pkg.instantiate()'
clojure -J-Xmx2g -J-XX:ActiveProcessorCount=1 -M:changepoint-bench \\
  -i experiments/comparison/clj/changepoint.clj -m comparison.changepoint \\
  target/changepoint/foerster.json
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=experiments/comparison/gen \\
  experiments/comparison/gen/changepoint.jl target/changepoint/gen.json
clojure -M:changepoint-bench -i experiments/comparison/clj/changepoint.clj \\
  -e '(comparison.changepoint/compare! "target/changepoint/foerster.json" "target/changepoint/gen.json" "target/changepoint/summary.json")'
```

Each runner accepts an optional comma-separated size list, then retained
draws and burn-in moves per chain, then the kernel. The defaults are
`8,32,128 1500 500 prior`. Pass `split-merge` to both runners for the
data-guided kernel.

The data-guided kernel spends half its iterations attempting a topology
change and half refreshing one leaf mean. It selects uniformly among leaf
nodes that can split and split nodes whose two children are leaves. A split
installs the two child means and any applicable child flags, initially set
to false. A merge restores a single parent mean. Each new mean is drawn
from the conditional Normal for the observations in its interval. The
reverse proposal scores the discarded means under the corresponding
conditionals. The acceptance ratio includes the change in eligible move
counts and the full trace joint. Exchanging the old means with the
auxiliary draws has unit absolute Jacobian.

Foerster uses its public involutive MCMC kernel. Gen applies the same
proposal through `update`, with all newly reached choices specified. In
warmup both drivers check the reversal, and Gen also checks its update
weight against the change in log joint.

The [pilot results](results/changepoint/README.md) include the fixed-budget
sweep and a longer run at eight observations.

### Certified replay

Foerster registers choice preparation with Spindel when the JVM loads the
effects. Ordinary task bodies with literal option keys get precomputed
argument offsets. The handler still receives all arguments in source order.
On eligible MH replay, an ordinary double-valued Normal
observation with only an optional ID can be scored and recorded in the
current world turn. Spindel must admit the turn and the active policy must
allow it. A wrapped policy, frontier, custom anchor, intervention, unsupported law or
replaced scorer keeps ordinary publication. The next observation is assessed
independently, even after an await. Unhandled and tracked sites retain their
own semantics. This requires no installation or model annotation.

Detached replay remains a separate JVM experiment available with
`:effect-compiler`. Call `org.replikativ.foerster.terminal-compiler/install!`
before compiling an `analysis/model`. Involutive and random-walk MH can
use detached replay. The compiler checks the terminal region and its
runtime inputs. Mixed
models can keep an async prefix in the world and replay an eligible suffix
locally. Unsupported calls and data use ordinary world replay.
The detached region also requires an isolated task turn. With
`:world-policy :fork`, another live run in the caller's world can cause the
compiler to use ordinary replay.

For ordinary `:rmh`, no per-inference flag is required. The driver still
selects sites and decides acceptance. A symmetric walk with unchanged
structure can score the suffix from the proposed site. A discrete proposal,
redraw or changed structure uses the general MH ratio. Cycles and mixtures
of built-in random walks also qualify. A custom kernel or another sibling
that may require individual savepoints keeps the whole composition on the
ordinary path.

The golf comparison alternates six pairs of runs, checking every seeded
draw and complete trace. The separate four-chain run includes the explicit
`:compiled? true` driver, which returns latent-only traces and uses different
random streams. Compare its posterior estimates and throughput. The static
compiler also offers `inference.compiled/compile-density` for applications
that only need a log joint and its coordinate order.

```sh
clojure -J-XX:ActiveProcessorCount=1 -J-Xmx3g -M:effect-compiler \
  -i experiments/comparison/clj/walk_regions.clj -e '(comparison.walk-regions/-main "1000")'
clojure -J-XX:ActiveProcessorCount=1 -J-Xmx5g -M:effect-compiler \
  -i experiments/comparison/clj/walk_regions.clj -e '(comparison.walk-regions/full-golf)'
```

The recursive study compares ordinary, world-backed, detached, and selective
replay, including a model with helpers in another namespace. It verifies
identical seeded changepoint chains across the compiled arms. The mixed study
also checks world effects and draws when async work occurs before or inside
the candidate region.

```sh
mkdir -p target
clojure -M:effect-compiler:changepoint-bench \
  -i experiments/comparison/clj/changepoint_regions.clj \
  -e '(comparison.changepoint-regions/-main "target/certified-changepoint.edn" "smoke")'
clojure -M:effect-compiler -i experiments/comparison/clj/mixed_regions.clj \
  -e '(comparison.mixed-regions/-main "target/certified-mixed.edn")'
```

## Foerster inference regression panel

Run from the repository root with a Clojure CLI and a JVM.

```sh
clojure -J-Xmx3g -J-XX:ActiveProcessorCount=4 -Sdeps '{:paths ["src" "test"]}' \
  -M -i experiments/comparison/clj/generalization.clj \
  -e '(try (comparison.generalization/-main "target/generalization.edn") (finally (shutdown-agents)))'
```

This is a within-Foerster check. It uses different workloads from W1–W4.

| Model | Monitored output | Posterior mean and log evidence reference |
|---|---|---|
| Balanced Gaussian regression | slope | Gaussian conjugacy |
| Two-group logistic regression | slope | quadrature in two independent logits |
| Poisson counts | log rate | one-dimensional quadrature |
| Hierarchical Gaussian | population mean | marginalize children, then quadrature |
| Gaussian state space | final state | Kalman filter |
| Branching simulator with an optional latent | branch probability | analytic mixture |

Quadrature uses a 0.005 grid on [−12, 12]. References reuse Foerster log
densities, so they check inference and leave distribution validation to unit
tests. Each trial must have finite statistics and absolute errors below 0.35
for the mean and 0.75 for SMC log evidence. These loose checks catch large
regressions. They do not establish calibration.

* For the first five models, run four compiled random-walk MH chains with
  5,000 steps each, dropping the first 1,000. Check equality of all retained
  results and latent coordinates across both precompiled modes and two public
  RMH calls. The public calls include planning and compilation in each timed
  trial. `:auto-rmh` supports deferred diagnostics. `:explicit-rmh` forces
  scalar compilation without a diagnostic scorer. The panel checks automatic
  eligibility for all five models and trace selection for branching.
  The fixed step size of 0.5 deliberately exposes mixing problems. Read
  bulk ESS/s alongside R-hat. The raw rows flag R-hat above 1.01 or bulk
  ESS below 400 for the monitored scalar only.
* Run compiled tempered SMC with 2,000 particles and each Gaussian proposal.
  Move counts are adaptive. Distinct output counts describe duplication.
  Resampled particles can share ancestors, so we omit SMC ESS/s.
* Check that the compiler refuses value-dependent structure, then explicitly
  run the branching model through ordinary trace tempering with 256 particles.
  This checks the general path separately from compiled throughput.

The EDN file contains one map per trial. Methods rotate within a model and
use matching seeds per repetition. The printed summary drops repetition 0,
reports medians across the three remaining seeds for time, allocated bytes,
ESS/s, moves and distinct values, and gives worst absolute errors and maximum
R-hat. It rejects incomplete runs. The timer includes the inference harness
and sample construction and excludes diagnostics and equality checks. Static
runs use a synchronous executor. Allocation covers all JVM threads when
available and measures cumulative allocation, not retained memory.
Each low-level plan is compiled once per model. Its timing is repeated on every row
that uses it. Both SMC proposals reuse the pointwise RMH plan. Compilation
excludes JVM startup and can include first-use costs.

## Planning and conditional execution

Run from the repository root. For the paired source comparison set
`BASE` to the commit before shared capability planning (the tree of #146).
The same benchmark script runs on both classpaths.

```sh
mkdir -p target/planning/base
git archive "$BASE" src | tar -x -C target/planning/base
for mode in base auto auto base; do
  root=src
  if [ "$mode" = base ]; then root=target/planning/base/src; fi
  clojure -J-XX:ActiveProcessorCount=3 -J-Xmx2g \
    -Sdeps "{:paths [\"$root\" \"test\"]}" -M -i experiments/comparison/clj/planning.clj \
    -e "(try (comparison.planning/-main \"$mode\") (finally (shutdown-agents)))"
done
clojure -J-XX:ActiveProcessorCount=3 -J-Xmx2g -Sdeps '{:paths ["src" "test"]}' \
  -M -i experiments/comparison/clj/conditional.clj \
  -e '(try (comparison.conditional/-main) (finally (shutdown-agents)))'
```

The first script reports public inference latency in milliseconds including
planning and compilation. Both versions run automatic RMH. For tempered
SMC the baseline forces the independent Gaussian backend and the new code
selects it from the proposal. Compare fingerprints by method and seed, then
drop seeds 0–2 per process and compare medians. Fingerprints are a quick
check. Unit tests compare complete measures for the two proposal families.

The second script times generation of a conditional block separately,
then alternates compiled and handwritten implementations within the same
JVM. Each trial runs 250 outer iterations with a binary branch, a forecast,
and one local bias coordinate. It checks every returned draw, visits to
both branches and simulator calls. Drop the first pair for timing. This is
a check of integration cost and replay boundaries, not a convergence study.
