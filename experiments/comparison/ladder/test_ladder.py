"""Deterministic checks on the shared inputs, analytic references and audit."""

import hashlib
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

import fixtures
import report


class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [
            fixtures.panel(level, i)
            for i, level in enumerate(["small", "medium", "large"])
        ]

    def test_shape_and_golf_sufficient_statistics(self):
        original = json.loads((fixtures.DATA / "workloads.json").read_text())["golf"]
        for panel in self.cases:
            self.assertEqual(len({r["name"] for r in panel}), 10)
            for r in panel:
                self.assertGreater(r["reference"][1], 0)
                self.assertTrue(all(math.isfinite(x) for x in r["reference"]))
                self.assertGreater(r["observations"], 0)
            xs, ns, ks = next(r["args"] for r in panel if r["name"] == "golf")
            for x, n, k in zip(original["x"], original["n"], original["y"]):
                self.assertEqual(sum(v for i, v in zip(xs, ns) if i == x), n)
                self.assertEqual(sum(v for i, v in zip(xs, ks) if i == x), k)

    def test_enumerate_regimes(self):
        row = next(r for r in self.cases[0] if r["name"] == "regime")
        (ys,) = row["args"]
        prob = [0.0, 0.0]
        for states in itertools.product([0, 1], repeat=len(ys)):
            p = 0.5
            for i, (state, y) in enumerate(zip(states, ys)):
                if i:
                    p *= 0.9 if state == states[i - 1] else 0.1
                p *= math.exp(fixtures.normal(y, 0.6 if state else -0.6, 1))
            bits = [states[0]] + [a ^ b for a, b in zip(states, states[1:])]
            decoded = tuple(i % 2 for i in itertools.accumulate(bits))
            self.assertEqual(states, decoded)
            prior = 0.5 * math.prod(0.1 if b else 0.9 for b in bits[1:])
            likelihood = math.prod(
                math.exp(fixtures.normal(y, 0.6 if state else -0.6, 1))
                for state, y in zip(decoded, ys)
            )
            self.assertAlmostEqual(p, prior * likelihood, delta=1e-12 * p)
            prob[states[-1]] += p
        self.assertAlmostEqual(prob[1] / sum(prob), row["reference"][0])

    def test_integrate_optional_amplitude(self):
        row = next(r for r in self.cases[0] if r["name"] == "pulse")
        xs, ys = row["args"]
        bf = (
            sum(
                math.exp(
                    fixtures.normal(a, 0, 1)
                    + sum(
                        fixtures.normal(y, a * x, 1) - fixtures.normal(y, 0, 1)
                        for x, y in zip(xs, ys)
                    )
                )
                for a in (i / 100 for i in range(-900, 901))
            )
            / 100
        )
        self.assertAlmostEqual(0.4 * bf / (0.6 + 0.4 * bf), row["reference"][0])

    def test_quality_gate_includes_first_trial(self):
        warm = {"status": "ok", "backend": "compiled"}
        self.assertEqual(report.panel_status([dict(warm, status="mixing"), warm]), ["mixing"])
        self.assertEqual(report.panel_status([{"status": "error"}, warm]), ["error"])
        with self.assertRaises(ValueError):
            report.panel_status([dict(warm, backend="trace"), warm])

    def test_audit(self):
        case = self.cases[0][0]
        mean, sd = case["reference"]
        data = json.dumps([case]).encode()
        row = dict(
            case,
            fixture_sha256=hashlib.sha256(data).hexdigest(),
            system="test",
            method="population",
            budget=64,
            rep=0,
            draws=64,
            status="ok",
            seconds=1,
            mean=mean,
            sd=sd,
        )
        del row["args"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial"

            def audit(*rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return list(report.audit(data, [path], "small", 1, []))

            self.assertEqual(audit(row)[0]["status"], "ok")
            self.assertEqual(audit(dict(row, mean=mean + sd))[0]["status"], "moments")
            stripped = audit(dict(row, rhat=3.0, ess=10000))[0]
            self.assertNotIn("rhat", stripped)
            self.assertNotIn("ess", stripped)
            for bad in [[], [row, row], [dict(row, draws=0)], [dict(row, step=123)],
                        [dict(row, method="rhm")], [dict(row, fixture_sha256="invalid")]]:
                with self.assertRaises(ValueError):
                    audit(*bad)
            data = json.dumps([dict(case, args=["changed observation"])]).encode()
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                audit(row)


if __name__ == "__main__":
    unittest.main()
