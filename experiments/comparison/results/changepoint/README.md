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
