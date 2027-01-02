"""Offline checks for the Track E pilot plus optional native MLX checks."""

import csv
import json
import math
import unittest
from unittest.mock import patch

from scripts.track_e_mlx import report, sensitivity

try:
    import mlx.core as mx
except ImportError:
    mx = None


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.errors = report.records(report.RECORDED / "errors.csv.gz")
        cls.times = [
            r
            for r in report.records(report.RECORDED / "timings.csv.gz")
            if r["run"] == "first"
        ]

    def test_rebuild_pilot(self):
        result = report.audit(report.RECORDED)
        self.assertEqual(len(result["cost"]), 4)
        self.assertEqual(result["max_abs"]["future_jvp"], 0)
        self.assertLess(result["max_abs"]["jvp"], 4e-8)
        self.assertLess(max(result["fd_abs"]["math-1-r"]["max_by_seed"]), 6.47e-4)

    def test_against_published_cpu_trajectory(self):
        # This independent check also includes free-running state drift.
        table = report.RECORDED.parents[1] / "track_e_m3_sweep" / "L256" / "errors.csv"
        with table.open(newline="") as file:
            cpu = {
                (r["seed"], r["step"], r["token"]): r
                for r in csv.DictReader(file)
                if (r["backend"], r["reference"], r["cadence"])
                == ("cpu", "native_exact", "1")
            }
        self.assertEqual(len(cpu), 3840)
        for r in self.errors:
            ref = cpu[r["seed"], r["step"], r["token"]]
            for k, label in (("k", "kappa"), ("r", "rho")):
                self.assertAlmostEqual(
                    float(r["exact_" + k]), float(ref[label + "_jvp"]), delta=1e-6
                )

    def test_median_p95_and_matched_baselines(self):
        # Unusually slow warmups must not affect either estimator.
        rows = []
        for r in self.times:
            base = (int(r["round"]) + 1) * int(r["seed"])
            ratio = 2 if r["mode"] == "fd" else 1
            ms = 999 if r["phase"] == "warmup" else base * ratio
            rows.append(dict(r, ns=str(ms * 1000000)))
        result = report.timing(rows)["math-fd-2"]
        self.assertEqual(result["p95_ms"]["by_seed"], [38, 76, 114])
        self.assertEqual(result["median_ms"]["by_seed"], [21, 42, 63])
        self.assertEqual(result["extra_ms"]["sample_sd"], 10.5)
        self.assertEqual(result["extra_pct"]["mean"], 100)

    def test_reject_bad_trials(self):
        for key, value in (("ns", "0"), ("probes", "9"), ("final_hash", "0" * 64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.timing([dict(self.times[0], **{key: value}), *self.times[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report.timing([self.times[1], *self.times[1:]])

    def test_reject_corrupt_statistics(self):
        for rows in (
            self.errors[:-1],
            [self.errors[1], *self.errors[1:]],
            [dict(self.errors[0], fd_r="nan"), *self.errors[1:]],
        ):
            with self.assertRaises(ValueError):
                report.numeric(rows)
        checks = json.loads((report.RECORDED / "parity.json").read_text())
        checks[0]["jvp"] = 0.1
        with self.assertRaisesRegex(ValueError, "parity failure"):
            report.check_parity(checks)

    def test_threshold_ties_and_reversals(self):
        vectors = [[4, 2, 2, 3, 1], [5, 1, 2, 3, 4], [4, 2, 1, 0, 0]]
        possible = [math.nextafter(0, -math.inf), 0, 1, 2, 3, 4, 5]
        for t in range(2, 6):
            brute = min(
                (abs(sum(sensitivity.stop(v, x) for v in vectors) - t * 3), x)
                for x in possible
            )
            self.assertEqual(sensitivity.threshold(vectors, t), brute[1])

    def test_held_out_replay(self):
        rows = sensitivity.replay(self.errors)
        self.assertEqual(len(rows), 48)
        held = [r for r in rows if r["path"] == "math" and r["target"] == 3]
        self.assertEqual(sum(r["mismatch"] for r in held if r["score"] == "kappa"), 6)
        rho = [r for r in held if r["score"] == "abs_rho"]
        self.assertEqual(
            (sum(r["earlier"] for r in rho), sum(r["later"] for r in rho)), (28, 31)
        )


@unittest.skipIf(mx is None, "optional MLX backend")
class ProbeTests(unittest.TestCase):
    def test_signed_derivative_with_fixed_anchor(self):
        from scripts.track_e_mlx import backend

        class Affine:
            def residual(self, h, a):
                return a - 0.25 * h

            def forward(self, h, a):
                return 0.75 * h + a

        h = mx.array([[[1.0, 0.0], [0.0, 0.0]]])
        core = Affine()
        for mode in ("fd", "jvp"):
            k, r = backend.probe(mode, core, h, h, core.residual(h, h))
            self.assertAlmostEqual(k[0, 0].item(), 0.25, delta=2e-4)
            self.assertAlmostEqual(r[0, 0].item(), -0.25, delta=2e-4)
            self.assertEqual((k[0, 1].item(), r[0, 1].item()), (0, 0))

    def test_cadences_never_probe_step_six(self):
        from scripts.track_e_mlx import backend

        class AddOne:
            w = {"anchor": mx.zeros((1, 1, 1))}

            def residual(self, h, a):
                return mx.ones_like(h)

        for cadence, steps in ((1, [1, 2, 3, 4, 5]), (2, [1, 3, 5])):
            with patch.object(backend, "probe", return_value=()) as spy:
                result = backend.trial(AddOne(), "jvp", cadence)
                self.assertEqual(
                    [c.args[3].item() + 1 for c in spy.call_args_list], steps
                )
                self.assertEqual(result[0].item(), 6)


if __name__ == "__main__":
    unittest.main()
