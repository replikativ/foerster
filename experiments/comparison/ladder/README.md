# Cross-system inference benchmarks

Ten models share one JSON fixture file across Foerster, Gen and PyMC. Start
with the small panel. Increase sampling effort independently of model size.
The large panel deliberately exercises compilation limits and difficult
posterior geometry. An execution failure, an unavailable proposal and a
chain that failed to mix are different results.

## Models and quantities under test

The first three families use data already in this repository. The others use
seeded synthetic data. The models adapt ideas from the linked examples and
simplify some priors so that we can check answers independently of any sampler.

| Name | What grows from small to medium to large | Reported quantity and reference |
|---|---|---|
| radon | Minnesota homes in 3, 20, 85 counties (59, 224, 919 homes) | Floor coefficient after integrating Gaussian county effects analytically |
| volatility | Last 8, 48, 256 daily S&P 500 changes in percent | Final log volatility by forward quadrature |
| golf | 19, 76, 608 binomial observations of the same putts | Intercept by existing two-dimensional grid |
| tracking | 8, 48, 256 states, every fifth observation missing | Last position by Kalman filtering |
| decay | 8, 48, 256 nonlinear measurements | Log decay rate by quadrature |
| survival | 8, 48, 256 Weibull lifetimes censored at 1.5 | Log scale by quadrature using event count and exposure |
| counts | 8, 48, 256 overdispersed counts with excess zeros | Log Poisson rate by quadrature under a zero-inflated model |
| outliers | 8, 48, 256 local binary noise indicators plus a slope | Slope by integrating indicators and quadrature |
| regime | 8, 48, 256 hidden Markov states | Probability of ending in the upper regime by forward recursion |
| pulse | 8, 48, 256 measurements, one or two latent choices | Probability of an optional pulse by Gaussian marginal likelihood ratio |

[PyMC multilevel modeling](https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/multilevel_modeling.html)
motivates radon. We center log levels at 1.4 and fix county and residual
standard deviations at 0.4 and 0.75. This differs from the 89-parameter
W2 NUTS study. [PyMC stochastic volatility](https://www.pymc.io/projects/examples/en/latest/time_series/stochastic_volatility.html)
motivates the random walk on log scale. Here emissions are Gaussian and the
innovation scale is fixed. [PyMC survival analysis](https://www.pymc.io/projects/examples/en/latest/survival_analysis/weibull_aft.html)
motivates the censored Weibull case. The counts generator deliberately uses
a geometric component to test inference under model misspecification. Its
reference is the fitted model's posterior.

[Gen tracking](https://www.gen.dev/docs/stable/tutorials/smc/) motivates
the partially observed trajectory. [Gen outlier regression](https://www.gen.dev/docs/stable/tutorials/mcmc_map/)
motivates explicit indicators. The pulse case changes trace dimension in
Gen and Foerster. PyMC keeps an independent amplitude in the inactive arm
that integrates to one. The marginal model for presence is identical.

For regime switching, PyMC samples the initial bit and independent switch
bits with probability 0.1, then takes cumulative parity. This represents
the same symmetric Markov chain with one discrete coordinate per time
step. Changing one switch can flip every subsequent state, so proposal
geometry differs from sampling the states directly in Foerster and Gen.

## Run from the repository root

Use the repository's Clojure dependencies, a JDK, Python 3.11+ and Julia.
The fixture generator and population report use the Python standard library.
Tested with JDK 27, Julia 1.11.6, Gen 0.4.8 and two Python 3.13 environments
for PyMC 6.4.0 and ArviZ 0.23.4. Set PYMC and STATS to the corresponding
Python executables. The Julia environment is the one used by the other
comparisons. Run without Python optimization so numerical checks execute.

```sh
b=experiments/comparison/ladder
d=target/ladder
mkdir -p "$d"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 "$b/fixtures.py" "$d/cases.json"
python3 -B -m unittest discover -s "$b" -p test_ladder.py
julia --project=experiments/comparison/gen -e 'using Pkg; Pkg.instantiate()'

# MH. Four serial chains, 6,000 moves per chain, two repetitions.
bash "$b/foerster.sh" "$d/cases.json" "$d/mh.jsonl" small rmh 6000 2
julia --project=experiments/comparison/gen "$b/gen.jl" "$d/cases.json" "$d/gen.jsonl" small 6000 2
"$STATS" "$b/report.py" "$d/cases.json" small 2 "$d/mh.jsonl" "$d/gen.jsonl"

# Tempered SMC. One population of 512 per repetition.
bash "$b/foerster.sh" "$d/cases.json" "$d/fpop.jsonl" small population 512 3
"$PYMC" "$b/pymc_runner.py" "$d/cases.json" "$d/pm.jsonl" small 512 3
python3 "$b/report.py" "$d/cases.json" small 3 "$d/fpop.jsonl" "$d/pm.jsonl"

# Explicit trace sweeps cover cases outside the independent Gaussian proposal.
bash "$b/foerster.sh" "$d/cases.json" "$d/trace.jsonl" small trace 64 1 survival counts outliers regime pulse
python3 "$b/report.py" "$d/cases.json" small 1 "$d/trace.jsonl" --names survival counts outliers regime pulse
```

All runners accept trailing model names. Use matching `--names` in the report.
Change `small` to `medium` or `large` and choose new output files. A useful
first pass for execution coverage is 64 MH moves or 128 particles and one
repetition. Before #148, medium and large radon exceeded the JVM method size limit.
Keep these cases in coverage runs to detect regressions in indexed plates. The
Foerster runner logs exceptions, writes error rows, continues, and exits
nonzero after the panel. Its harness has a 120 s inference timeout per run.
The planner's `unsupported` rows preserve the requested kernel. Use `trace`
as a separate experiment. It has different moves and can be expensive.

## Interpreting a report

- MH discards the first quarter of each chain. The proposal step belongs
  to the fixture. Site choice is random. Gen redraws discrete choices from
  their conditional prior and reserves an amplitude slot even when absent
  (a self-loop). Gen initializes golf at zero to avoid sigmoid saturation.
  Foerster uses its public defaults and an inspectable application. No
  experimental terminal compiler is installed. The trace driver retains
  richer execution data than Gen's scalar chain export.
- Population runs compare Foerster's independent Gaussian rejuvenation
  and PyMC's default sample_smc. They can choose different temperature
  schedules and move counts. Equal particle counts do not imply equal work.
- Timings include per-run inference setup and posterior construction.
  Foerster times a fresh inference world through release including automatic
  compilation. Its separate explanation query runs before the timer.
  PyMC includes graph construction and inference data conversion. Gen
  includes initialization and scalar draw collection. Process startup,
  fixture loading, export and the common report are outside the timer.
- Replicate zero is the first call for that model in the process. Other
  models may already have warmed shared code. Warm columns use medians
  over subsequent seeds. Use at least four repetitions for comparisons,
  run systems sequentially on idle CPUs and record versions and machine load.
- The report checks completeness, fixture metadata and the SHA-256 digest of
  the exact fixture file. Use the same file for every runner. It flags absolute
  mean error greater than 0.25 reference SD or relative SD error greater
  than 25%. For MH, it recomputes rank R-hat and bulk ESS from the exported
  chains using ArviZ, flagging R-hat above 1.01 or ESS below 400. It
  suppresses warm rates for a group if any repetition fails, including
  the first. The error and mixing columns describe subsequent repetitions
  when available. A single repetition reports its own diagnostics.
  `--strict` also exits nonzero on quality flags and unsupported cases.
  These are screening thresholds for one scalar. They do not establish
  calibration of the entire posterior.
- `warm_alloc_MB` reports the median allocated megabytes per warm trial
  when available. Foerster uses the JVM-wide HotSpot thread allocation
  counter, including other JVM threads. Gen uses Julia's `@timed` bytes.
  Neither measures retained memory. PyMC leaves this blank because Python
  heap tracing would miss native allocations.
- For further Raster work, use golf to isolate observation count
  at fixed posterior geometry. Then compare indexed gathers in radon,
  sequential dependencies in tracking and volatility, and conditional
  execution in the pulse model. Keep the same inputs, target quantity and
  quality checks. A separate kernel-only timer can isolate launch, transfer
  and scoring costs.

## Focused replay comparison

For a shorter diagnostic comparison, run three continuous models and
one transdimensional model on the same CPUs. The three single-latent models (decay, counts and
survival) remove site selection and dimension changes as explanations for
a throughput gap. Pulse adds dimension changes. The implementations
retain different amounts of information per draw. Profile before attributing
the difference to a particular part of the runtime.

```sh
set -- decay survival counts pulse
julia --project=experiments/comparison/gen "$b/gen.jl" "$d/cases.json" "$d/g-focus.jsonl" small 3000 4 "$@"
bash "$b/foerster.sh" "$d/cases.json" "$d/f-focus.jsonl" small rmh 3000 4 "$@"
"$STATS" "$b/report.py" "$d/cases.json" small 4 "$d/g-focus.jsonl" "$d/f-focus.jsonl" --names "$@" --strict
```

## Sequential inference and replay

For the final state of a Markov model the filtering distribution is the
posterior of interest. The ordinary Foerster bootstrap filter uses prior
transitions and resampling at observation barriers. Its particles are
weighted, so use the measure's weighted summary. This comparison says
nothing about smoothing the entire path.

```sh
bash "$b/foerster.sh" "$d/cases.json" "$d/filter.jsonl" large filter 256 2 tracking volatility regime
python3 "$b/report.py" "$d/cases.json" large 2 "$d/filter.jsonl" --names tracking volatility regime
```

The separate replay experiment loads the same model definitions before
and after installing the experimental terminal compiler in a fresh JVM.
It checks that the planner stays on trace execution, counts detached
proposals outside the timed region, alternates execution order, and compares
every seeded draw of the reported quantity. The paired JSON rows measure
execution cost only. Agreement of the reported draws does not prove equality
of unreported trace fields or convergence.

```sh
clojure -J-Xmx3g -J-XX:ActiveProcessorCount=4 -Sdeps '{:paths ["src" "test"]}' \
  -M:changepoint-bench:effect-compiler -i "$b/regions.clj" -m comparison.ladder-regions \
  "$d/cases.json" "$d/pair.jsonl" small 600 4
```

## Raster CPU gradients and Foerster NUTS

Use JDK 25 with the published foerster-raster 0.1.15 dependency. Its Raster
0.2.1674 dependency failed to load a generated value class under JDK 27
without preview support. The launcher excludes the published Foerster so
inference always comes from this checkout. No GPU is required.

```sh
bash "$b/raster.sh" "$d/cases.json" "$d/raster.jsonl" large 1000 3
"$STATS" "$b/report.py" "$d/cases.json" large 3 "$d/raster.jsonl" --names radon --strict
```

The block uses the same fixed scales, centered data and floor coefficient
as the other radon implementations. It omits parameter-independent constants
and is unsuitable for evidence comparisons. Raster supplies reverse-mode
derivatives. Each process checks the gradient against central differences
for every coordinate at a nonzero point before inference. The setup time
in the raw output includes that check and first gradient construction,
excluding JVM startup and namespace loading. Sampling times include four
parallel chains, with the first quarter of each chain discarded. Compare
Monte Carlo accuracy before comparing time with a particle estimate.

One performance sensitivity is worth reproducing when changing Raster.
Both loops accumulate log terms directly as `acc - 0.5 * z²`, starting
at `-0.5 * b²`, and return the accumulator. The algebraically equivalent
version starts at `b²`, adds squares in both loops and returns
`-0.5 * acc` in the final loop's exit branch. Both passed the gradient
check. The latter spent much more time in reverse mode on Raster 0.2.1674.
To test the second shape, append `exit` to the Raster command and use a
separate destination. Run the report separately for each shape. Both
variants check all coordinates against central differences.

Both forms explicitly use int-sized trip counts because the counts come
from JVM arrays. Raster's parallel reduction uses this same domain.
An unconstrained long or fractional bound needs separate treatment.
