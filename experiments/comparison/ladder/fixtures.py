"""Generate shared model inputs and independent posterior references. Python 3.11+."""

import csv
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LOG2PI = math.log(2 * math.pi)


def normal(x, mu, sd):
    return -0.5 * (LOG2PI + ((x - mu) / sd) ** 2) - math.log(sd)


def moments(xs, weights):
    z = math.fsum(weights)
    m = math.fsum(x * w for x, w in zip(xs, weights)) / z
    return [m, math.sqrt(math.fsum(w * (x - m) ** 2 for x, w in zip(xs, weights)) / z)]


def grid(ll, mu=0, sd=1):
    def integrate(n):
        xs = [mu + sd * i / n for i in range(-9 * n, 9 * n + 1)]
        lp = [normal(x, mu, sd) + ll(x) for x in xs]
        peak = max(lp)
        return moments(xs, [math.exp(p - peak) for p in lp])

    a, b = integrate(64), integrate(128)
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6
    return b


def radon(groups):
    # Integrate N(0, .4^2) county effects by a rank-one covariance update.
    with (DATA / "radon.csv").open() as f:
        rows = [
            (int(c), float(x), float(y) - 1.4)
            for c, x, y in list(csv.reader(f))[1:]
            if int(c) < groups
        ]
    c, x, y = zip(*rows)
    prec, rhs = 1.0, 0.0
    for g in range(groups):
        pairs = [(u, v) for j, u, v in rows if j == g]
        sx, sy = map(sum, zip(*pairs))
        k = 1 / (len(pairs) + (0.75 / 0.4) ** 2)
        prec += (sx - k * sx**2) / 0.75**2  # binary floor
        rhs += (sum(u * v for u, v in pairs) - k * sx * sy) / 0.75**2
    return [groups, c, x, y], [rhs / prec, prec**-0.5]


def volatility(returns):
    # Forward quadrature for h[0] ~ N(0,.35), increments N(0,.15).
    def solve(n):
        xs = [i / n for i in range(-5 * n, 5 * n + 1)]
        kernel = [math.exp(normal(i / n, 0, 0.15)) for i in range(-n, n + 1)]
        mass = [math.exp(normal(x, 0, 0.35)) for x in xs]
        for i, y in enumerate(returns):
            if i:
                padded = [0.0] * n + mass + [0.0] * n
                mass = [
                    sum(map(math.prod, zip(kernel, padded[j : j + len(kernel)])))
                    for j in range(len(xs))
                ]
            mass = [p * math.exp(normal(y, 0, math.exp(h))) for p, h in zip(mass, xs)]
            z = sum(mass)
            mass = [p / z for p in mass]
        return moments(xs, mass)

    a, b = solve(10), solve(20)
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-5
    return b


def panel(level, i):
    n = [8, 48, 256][i]
    rng = random.Random(417)
    rows = []

    def emit(name, args, ref, sites, step):
        assert math.isfinite(ref[0]) and ref[1] > 0
        rows.append(
            {
                "name": name,
                "level": level,
                "args": args,
                "reference": ref,
                "latents": sites,
                "observations": len(args[-1]),
                "step": step,
            }
        )

    args, ref = radon([3, 20, 85][i])
    emit("radon", args, ref, args[0] + 1, 0.2)

    with (HERE.parents[2] / "notebooks/data/sp500.csv").open() as f:
        returns = [100 * float(row["change"]) for row in csv.DictReader(f)][-n:]
    emit("volatility", [returns], volatility(returns), n, 0.18)

    golf = json.loads((DATA / "workloads.json").read_text())["golf"]
    # Split counts into batches, preserving sufficient statistics exactly.
    parts = [1, 4, 32][i]
    batches = []
    for x, total, k in zip(golf["x"], golf["n"], golf["y"]):
        for j in range(parts):
            hits = (k + j) // parts
            misses = (total - k + j) // parts
            batches.append((x, hits + misses, hits))
    emit("golf", list(zip(*batches)), golf["exact"]["a"], 2, 0.02)

    ys = json.loads((DATA / "workloads.json").read_text())["rw"]["y"][:n]
    seen = [j % 5 != 3 for j in range(n)]
    m, p = 0, 1
    for j, y in enumerate(ys):
        p += 0.01 if j else 0
        if seen[j]:
            m += p / (1 + p) * (y - m)
            p /= 1 + p
    emit("tracking", [seen, ys], [m, math.sqrt(p)], n, 0.14)
    rows[-1]["observations"] = sum(seen)

    ts = [0.1 + 0.05 * (j % 60) for j in range(n)]
    ys = [rng.gauss(math.exp(-0.65 * t), 0.12) for t in ts]
    emit(
        "decay",
        [ts, ys],
        grid(
            lambda x: sum(
                normal(y, math.exp(-math.exp(x) * t), 0.12) for t, y in zip(ts, ys)
            )
        ),
        1,
        0.8 / math.sqrt(n),
    )

    times = [min(1.5, rng.weibullvariate(1.2, 2)) for _ in range(n)]
    events = sum(t < 1.5 for t in times)
    exposure = sum(t * t for t in times)
    emit(
        "survival",
        [times],
        grid(lambda x: -2 * events * x - exposure * math.exp(-2 * x)),
        1,
        1 / math.sqrt(n),
    )

    counts = [
        0 if rng.random() < 0.35 else int(rng.expovariate(0.45)) for _ in range(n)
    ]
    zeros = counts.count(0)
    emit(
        "counts",
        [counts],
        grid(
            lambda x: (
                zeros * math.log(0.35 + 0.65 * math.exp(-math.exp(x)))
                + sum(counts) * x
                - (n - zeros) * math.exp(x)
            )
        ),
        1,
        1 / math.sqrt(n),
    )

    xs = [rng.uniform(-1, 1) for _ in range(n)]
    ys = [rng.gauss(0.8 * x, 3 if rng.random() < 0.12 else 0.3) for x in xs]

    def robust(b):
        return sum(
            math.log(
                0.88 * math.exp(normal(y, b * x, 0.3))
                + 0.12 * math.exp(normal(y, b * x, 3))
            )
            for x, y in zip(xs, ys)
        )

    emit("outliers", [xs, ys], grid(robust), n + 1, 0.3)

    ys = [rng.gauss(0.6 * (-1) ** (j // 7), 1) for j in range(n)]
    p = 0.5
    for j, y in enumerate(ys):
        if j:
            p = 0.1 + 0.8 * p
        a = p * math.exp(normal(y, 0.6, 1))
        p = a / (a + (1 - p) * math.exp(normal(y, -0.6, 1)))
    emit("regime", [ys], [p, math.sqrt(p * (1 - p))], n, 0.3)

    # A pulse may be absent. When present, its amplitude is a new latent.
    xs = [math.exp(-0.1 * (j % 20)) for j in range(n)]
    ys = [rng.gauss(0.35 * x, 1) for x in xs]
    v = 1 + sum(x * x for x in xs)
    log_odds = math.log(0.4 / 0.6) + 0.5 * (
        sum(x * y for x, y in zip(xs, ys)) ** 2 / v - math.log(v)
    )
    p = 1 / (1 + math.exp(-log_odds))
    emit("pulse", [xs, ys], [p, math.sqrt(p * (1 - p))], [1, 2], 0.3)
    return rows


if __name__ == "__main__":
    cases = [
        r
        for i, level in enumerate(["small", "medium", "large"])
        for r in panel(level, i)
    ]
    Path(sys.argv[1]).write_text(json.dumps(cases, allow_nan=False, indent=1) + "\n")
