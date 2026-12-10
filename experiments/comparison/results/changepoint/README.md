# Recursive changepoint pilot

[Model and commands](../../README.md#recursive-changepoints) ·
[Raw JVM draws](foerster.json) · [Raw Gen draws](gen.json) · [Summary](summary.json)

The harness was revision `9a97f68`, Foerster on Spindel 0.2.203 with
OpenJDK 25.0.5.1, and Gen 0.4.8 with Julia 1.11.6. Each system ran four
serial chains pinned to logical CPU 4 of an Intel i7-8700K. The main runs
kept 1,500 draws after 500 burn-in moves per chain, with a separate warm-up.
The posteriordb suite was running on the same machine. The times are
single-process pilot measurements.

| Observations | Foerster elapsed | Gen elapsed | Foerster R-hat | Gen R-hat | Foerster count TV | Gen count TV |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8.84 s | 0.186 s | 1.025 | 1.166 | 0.045 | 0.104 |
| 32 | 13.57 s | 0.375 s | 1.597 | 1.273 | 0.142 | 0.283 |
| 128 | 45.57 s | 1.028 s | 1.488 | 1.900 | 0.121 | 0.263 |

Both implementations produced and sampled structure-changing traces. At 128
observations, the changepoint count changed on about 0.3% of retained
transitions in each system. These chains missed a count R-hat of 1.01
throughout the fixed-budget sweep, so lower observed count TV in this
particular run is insufficient for ranking sampler accuracy.

A second run of the eight-observation case kept 6,000 draws after 2,000
burn-in moves per chain. Count R-hat was 1.011 for Foerster and 1.004 for
Gen. Count TV fell to 0.012 and 0.034, respectively. Elapsed times were
24.92 s and 0.467 s. [Long-run summary](summary-long.json) ·
[Foerster draws](foerster-long.json) · [Gen draws](gen-long.json)

## Data-guided split/merge

The two drivers use the same kernel on the same branching program and data.
Each iteration attempts one topology move or refreshes one leaf mean. See
[the proposal and run commands](../../README.md#recursive-changepoints).

An exhaustive [balance check](split-merge/balance.json) covered 233 move
locations across the 26 possible eight-observation trees, with representative
values for the continuous means. Each reverse operation restored the
original state. The largest discrepancy between the
continuous-state log MH ratio and the analytically marginalized tree ratio
was 1.2e−14. Each benchmark driver also ran its reversal checks during warmup.

The short run uses four chains of 1,500 retained draws after 500 burn-in
moves. Both systems ran on CPU 4, one worker, with OpenJDK 25.0.5.1,
Spindel 0.2.203, Julia 1.11.6 and Gen 0.4.8. The separate extended run used
CPU 5 and 6,000 retained draws after 2,000 burn-in moves per chain. Times
exclude warmup and include inference and draw collection.

| Observations | Kernel | Foerster seconds | Gen seconds | Foerster count TV | Gen count TV | Foerster count R-hat | Gen count R-hat |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | Prior | 7.97 | 0.172 | 0.045 | 0.104 | 1.025 | 1.166 |
| 8 | Split/merge | 9.97 | 0.233 | 0.051 | 0.068 | 1.030 | 1.023 |
| 32 | Prior | 12.74 | 0.357 | 0.142 | 0.283 | 1.597 | 1.273 |
| 32 | Split/merge | 15.21 | 0.501 | 0.180 | 0.225 | 1.415 | 1.016 |
| 128 | Prior | 43.77 | 0.978 | 0.121 | 0.263 | 1.488 | 1.900 |
| 128 | Split/merge | 48.74 | 1.374 | 0.016 | 0.164 | 1.036 | 1.165 |
| 32 | Split/merge, extended | 59.14 | 2.154 | 0.084 | 0.073 | 1.089 | 1.166 |

At 128 observations, Foerster's count changes rose from 0.28% to 5.07%
of retained transitions, and bulk count ESS per second rose from 0.18 to
2.05. In the extended 32-observation trial, the count changed on about
9% of transitions in both systems. The R-hat values show that transitions
between neighboring counts still leave convergence unresolved. These runs
do not establish a ranking by time to a converged posterior.

An [instrumented replay run](split-merge/replay-probe.json) scored every
observation on every attempted move, even a leaf refresh. In this model
all observations are downstream of the recursive task. A second variant
moves observation scoring into the affected leaf task and preserves
the seed-by-seed count chains. In the [paired layout probe](split-merge/leaf-layout.json)
the number of observed site decisions, including each chain's initial
trace, fell from 83,328 to 53,442 at 32 observations and from 333,312 to
207,872 at 128. Reversing the [run order](split-merge/leaf-layout-reverse.json)
changed the relative timings. The call reduction does not establish a
wall-time speedup.

From the Foerster checkout, with Java 25:

```sh
clojure -M:changepoint-bench experiments/comparison/clj/changepoint_balance.clj
clojure -J-Xmx2g -J-XX:ActiveProcessorCount=1 -M:changepoint-bench experiments/comparison/clj/changepoint_leaf_layout.clj target/leaf-layout.json
clojure -J-Xmx2g -J-XX:ActiveProcessorCount=1 -M:changepoint-bench experiments/comparison/clj/changepoint_leaf_layout.clj target/leaf-layout-reverse.json reverse
```

The [prior summary](split-merge/summary-prior.json),
[split/merge summary](split-merge/summary-split-merge.json), and
[extended summary](split-merge/summary-split-merge-long-32.json) include
raw count diagnostics. Both drivers' recorded chains are in the same directory.
