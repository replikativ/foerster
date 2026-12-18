"""Audit a complete panel before interpreting timings. ArviZ is only needed for MCMC."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def audit(data, paths, level, rounds, names):
    digest = hashlib.sha256(data).hexdigest()
    cases = json.loads(data)
    expected = {
        r["name"]: r
        for r in cases
        if r["level"] == level and (not names or r["name"] in names)
    }
    if not expected or set(names) - expected.keys() or rounds < 1:
        raise ValueError("Invalid selection")
    for path in paths:
        seen = set()
        signature = None
        with path.open() as src:
            for line in src:
                row = json.loads(line)
                if row.get("fixture_sha256") != digest:
                    raise ValueError(f"{path}: fixture digest mismatch")
                if row["method"] not in {"population", "filter", "trace", "rmh", "nuts"}:
                    raise ValueError(f"{path}: unsupported inference method")
                for key in ("ess", "rhat"):
                    row.pop(key, None)
                key = row["name"], row["rep"]
                sig = row["system"], row["method"], row["budget"]
                if key in seen or (signature and sig != signature):
                    raise ValueError(
                        f"{path}: duplicate trial or mixed settings at {key}"
                    )
                seen.add(key)
                signature = sig
                fixture = expected[row["name"]]
                if any(row[k] != v for k, v in fixture.items() if k != "args"):
                    raise ValueError(f"{path}: fixture mismatch at {key}")
                if row["status"] == "ok":
                    check(row)
                elif row["status"] not in ("unsupported", "error"):
                    raise ValueError(f"Unknown trial status at {key}")
                yield row
        required = {(name, i) for name in expected for i in range(rounds)}
        if required != seen:
            raise ValueError(f"{path}: unexpected or missing trials {required ^ seen}")


def check(row):
    mean, sd = row["reference"]
    n = row["budget"]
    if (
        row["seconds"] <= 0
        or row["sd"] < 0
        or not all(math.isfinite(row[k]) for k in ("mean", "sd", "seconds"))
    ):
        raise ValueError("Invalid result")
    row["bias_sd"] = abs(row["mean"] - mean) / sd
    row["spread_error"] = abs(row["sd"] / sd - 1)
    flags = []
    if row["bias_sd"] > 0.25 or row["spread_error"] > 0.25:
        flags.append("moments")
    if row["method"] in ("rmh", "nuts"):
        import arviz as az
        import numpy as np

        draws = np.asarray(row.pop("chains"))
        if draws.shape != (4, n - n // 4) or not np.isfinite(draws).all():
            raise ValueError("Invalid chains")
        if draws.size != row["draws"] or abs(draws.mean() - row["mean"]) > 1e-7:
            raise ValueError("Inconsistent draws")
        if not math.isclose(draws.std(), row["sd"], rel_tol=1e-3, abs_tol=1e-7):
            raise ValueError("Inconsistent spread")
        row["ess"] = float(az.ess(draws, method="bulk"))
        row["rhat"] = float(az.rhat(draws, method="rank"))
        if not (
            row["rhat"] <= 1.01 and row["ess"] >= 400 and math.isfinite(row["ess"])
        ):
            flags.append("mixing")
    elif row["draws"] != n:
        raise ValueError("Wrong population size")
    row["status"] = "+".join(flags) or "ok"


def panel_status(rows):
    backends = {r.get("backend") for r in rows if r["status"] != "error"}
    if len(backends) > 1:
        raise ValueError("Mixed backends in one comparison group")
    return sorted({r["status"] for r in rows} - {"ok"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("level")
    p.add_argument("rounds", type=int)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--names", nargs="+", default=[])
    p.add_argument(
        "--strict",
        action="store_true",
        help="also fail on quality flags or unsupported rows",
    )
    args = p.parse_args()
    data = args.cases.read_bytes()
    groups = {}
    failed = False
    for row in audit(data, args.files, args.level, args.rounds, args.names):
        key = tuple(row[k] for k in ("name", "system", "method", "budget"))
        group = groups.setdefault(key, {})
        if row["rep"] in group:
            raise ValueError(f"Repeated result {key}")
        group[row["rep"]] = row
        failed |= row["status"] == "error"
    print(
        "model system method budget backend first_s warm_s max_abs_error_sd max_sd_error max_rhat min_ess warm_ess/s warm_alloc_MB status"
    )
    for key, group in sorted(groups.items()):
        rows = [group[i] for i in range(1, args.rounds)] or [group[0]]
        status = panel_status(group.values())
        failed |= args.strict and bool(status)
        cold = group[0]
        warm = args.rounds > 1 and not status
        vals = []
        for k, fn in [
            ("seconds", statistics.median),
            ("bias_sd", max),
            ("spread_error", max),
            ("rhat", max),
            ("ess", min),
        ]:
            vals.append(fn(r[k] for r in rows) if all(k in r for r in rows) else None)
        rate = (
            statistics.median(r["ess"] / r["seconds"] for r in rows)
            if warm and vals[-1]
            else None
        )
        allocated = (
            statistics.median(r["allocated_bytes"] for r in rows) / 1e6
            if warm and all("allocated_bytes" in r for r in rows)
            else None
        )
        metrics = [cold.get("seconds"), vals[0] if warm else None, *vals[1:], rate, allocated]
        print(
            *key,
            cold.get("backend", "-"),
            *("-" if v is None else f"{v:.4g}" for v in metrics),
            ",".join(status) or "ok",
        )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
