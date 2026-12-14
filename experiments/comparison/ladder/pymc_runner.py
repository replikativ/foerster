"""PyMC population baseline, one independent population per replicate."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymc as pm
import pytensor.tensor as pt


def build(name, args):
    y = np.asarray(args[-1])
    n = len(y)
    with pm.Model() as model:
        if name == "radon":
            groups, counties, floors, _ = args
            q = pm.Normal("floor")
            offsets = pm.Normal("offsets", sigma=0.4, shape=groups)
            pm.Normal("y", offsets[counties] + q * np.asarray(floors), 0.75, observed=y)
        elif name == "golf":
            xs, totals, _ = args
            q = pm.Normal("a")
            b = pm.Normal("b")
            pm.Binomial("y", n=totals, logit_p=q + b * np.asarray(xs), observed=y)
        elif name in ("tracking", "volatility"):
            tracking = name == "tracking"
            start, step = (1.0, 0.1) if tracking else (0.35, 0.15)
            path = pm.GaussianRandomWalk(
                "path", sigma=step, init_dist=pm.Normal.dist(0, start), shape=n
            )
            q = path[-1]
            if tracking:
                mask = np.asarray(args[0])
                pm.Normal("y", path[mask], 1.0, observed=y[mask])
            else:
                pm.Normal("y", 0.0, pt.exp(path), observed=y)
        elif name == "decay":
            q = pm.Normal("log_rate")
            pm.Normal("y", pt.exp(-pt.exp(q) * np.asarray(args[0])), 0.12, observed=y)
        elif name == "survival":
            q = pm.Normal("log_scale")
            pm.Censored(
                "y", pm.Weibull.dist(2, pt.exp(q)), lower=None, upper=1.5, observed=y
            )
        elif name == "counts":
            q = pm.Normal("log_rate")
            pm.ZeroInflatedPoisson("y", psi=0.65, mu=pt.exp(q), observed=y)
        elif name == "outliers":
            q = pm.Normal("slope")
            bad = pm.Bernoulli("bad", 0.12, shape=n)
            pm.Normal(
                "y", q * np.asarray(args[0]), pt.switch(bad, 3.0, 0.3), observed=y
            )
        elif name == "regime":
            # The symmetric chain changes state independently at each step.
            # Vectorizing its innovations avoids an O(n) chain of graph nodes.
            bits = pm.Bernoulli("initial_and_switches", np.r_[0.5, np.full(n - 1, 0.1)])
            states = pt.cumsum(bits) % 2
            pm.Normal("y", pt.switch(states, 0.6, -0.6), 1.0, observed=y)
            q = states[-1]
        elif name == "pulse":
            q = pm.Bernoulli("present", 0.4)
            # The inactive amplitude integrates to one in the absent arm.
            amp = pm.Normal("amplitude")
            pm.Normal("y", q * amp * np.asarray(args[0]), 1.0, observed=y)
        else:
            raise ValueError(name)
        pm.Deterministic("quantity", q)
    return model


def main(src, dst, level, budget, repeats, *names):
    data = Path(src).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    cases = [
        r
        for r in json.loads(data)
        if r["level"] == level and (not names or r["name"] in names)
    ]
    if (
        not cases
        or set(names) - {r["name"] for r in cases}
        or min(int(repeats), int(budget)) < 1
    ):
        raise ValueError("Invalid selection or budget")
    with open(dst, "w") as out:
        for rep in range(int(repeats)):
            for case in cases:
                print(rep, case["name"], flush=True)
                start = time.perf_counter()
                model = build(case["name"], case["args"])
                result = pm.sample_smc(
                    int(budget),
                    chains=1,
                    cores=1,
                    progressbar=False,
                    random_seed=41 + rep,
                    model=model,
                )
                seconds = time.perf_counter() - start
                draws = result.posterior.quantity.values.astype(float)
                if draws.size != int(budget) or not np.isfinite(draws).all():
                    raise ValueError("Invalid posterior")
                row = {k: v for k, v in case.items() if k != "args"}
                row.update(
                    fixture_sha256=digest,
                    system="pymc",
                    version=pm.__version__,
                    method="population",
                    rep=rep,
                    budget=int(budget),
                    draws=draws.size,
                    seconds=seconds,
                    status="ok",
                    mean=float(draws.mean()),
                    sd=float(draws.std()),
                    backend="sample_smc",
                )
                print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
