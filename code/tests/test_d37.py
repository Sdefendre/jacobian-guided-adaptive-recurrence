"""Balance, assignment, charge and replay checks for D3.7."""

from itertools import permutations
import unittest

try:
    import torch
    import numpy as np
except ImportError:
    torch = None
else:
    from scripts.d36.design import decide
    from scripts.d36.dispatch import select
    from scripts.d37.design import (
        MIXES,
        SEEDS,
        SESSIONS,
        COUNT,
        POLICIES,
        schedule,
        fit_order,
        pass_order,
        calibration_order,
        score,
        slots,
        quality,
    )
    from scripts.d37.measure import assignments, route_for
    from scripts.d37.metrics import shorter, compare


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ProtocolTests(unittest.TestCase):
    def test_order_and_balance(self):
        self.assertEqual(COUNT, 528)
        self.assertEqual([fit_order(s)[0] for s in SESSIONS], [110204, 110203])
        for session in SESSIONS:
            blocks = list(schedule(session))
            self.assertEqual(len(blocks), 704)
            for i, seed in enumerate(fit_order(session)):
                before, after = pass_order(session, seed)
                left, right = (
                    blocks[i * 88 : i * 88 + 44],
                    blocks[i * 88 + 44 : (i + 1) * 88],
                )
                self.assertCountEqual([r[2] for r in left], MIXES)
                for (s, m, n, rounds), other in zip(left, right, strict=True):
                    self.assertEqual((s, m), (seed, before))
                    self.assertEqual(other, (seed, after, n, rounds))
                    for row in rounds:
                        self.assertCountEqual(row, POLICIES)
                    for col in zip(*rounds, strict=True):
                        self.assertCountEqual(col, POLICIES)
                    self.assertCountEqual(
                        [(a, b) for row in rounds for a, b in zip(row, row[1:])],
                        permutations(POLICIES, 2),
                    )

    def test_calibration_lengths_and_order(self):
        for seed in SEEDS:
            self.assertNotEqual(pass_order("first", seed), pass_order("second", seed))
            starts = []
            for s in SESSIONS:
                pair = calibration_order(s, seed, "short")
                self.assertCountEqual(pair, ["fixed128", "fixedaxes"])
                self.assertEqual(
                    calibration_order(s, seed, "long"), pair + pair[::-1] + pair
                )
                starts.append(pair[0])
            self.assertNotEqual(*starts)

    def test_static_switch(self):
        for q, broad, want in (
            (0, 640, 0),
            (127, 639, 64),
            (127, 640, 256),
            (128, 767, 256),
            (128, 768, 256),
            (320, 768, 320),
        ):
            x = np.ones((2048, 33, 33), np.uint8)
            x[q:broad, 4:10, :] = 0
            x[broad:, 4:20, :] = 0
            groups, scores, info, cpu = assignments(x, 128)
            self.assertEqual((info["eligible"], info["broad"]), (q, broad))
            self.assertEqual(len(groups["switch640"]), want)
            for k in POLICIES[2:]:
                arm, choice = route_for(k, 128)
                keep, gpu = select(x, scores, arm, choice)
                np.testing.assert_array_equal(groups[k], gpu)
                np.testing.assert_array_equal(cpu[k], keep)
            if 0 < q < 256 and 640 <= broad < 768:
                self.assertEqual(len(groups["calibrated"]), 128)

    def test_prices_and_inclusive_limit(self):
        trials = {k: dict(wall_ns=[100] * 12) for k in POLICIES}
        for price, expected in ((5280, True), (5281, False)):
            r = score(decide(slots(trials), price))
            self.assertEqual(set(r["units"]), set(POLICIES))
            self.assertEqual(r["within"]["calibrated"], expected)
            self.assertEqual(r["units"]["calrepeat"], 105600 + 2 * price)
            self.assertEqual(r["units"]["switch640"], 105600)
            self.assertTrue(r["within"]["switch640"])

    def test_pass_normalization_and_batch_majority(self):
        def row(method, a, d):
            return dict(
                method=method,
                seed=1,
                batch="S512",
                units=dict(calibrated=a, direct256=d, calrepeat=a, directrepeat=d),
            )

        rows = [row("short", 90, 100), row("long", 91, 110)]
        self.assertFalse(shorter(rows)["original"]["passed"])
        rows[1] = row("long", 92, 100)
        self.assertTrue(shorter(rows)["repeat"]["passed"])
        with self.assertRaises(ValueError):
            shorter(rows[:1])
        rows[1] = dict(row("long", 101, 100), batch="S128")
        self.assertFalse(compare(rows, "calibrated", "direct256")["passed"])
        self.assertFalse(compare([], "calibrated", "direct256")["passed"])

    def test_quality_keeps_gaps(self):
        samples = [[i * 5, 30] for i in range(3)]
        blocks = [
            dict(elapsed_wall_ns=i * 10**9, elapsed_ns=i * 10**9, load=30)
            for i in range(1, 705)
        ]
        for b in blocks[:70]:
            b["load"] = 33
        self.assertTrue(quality(samples, blocks)["clean"])
        blocks[70]["load"] = 33
        self.assertFalse(quality(samples, blocks)["clean"])
        blocks[-1]["elapsed_wall_ns"] += 6_000_000_000
        self.assertEqual(quality(samples, blocks)["gaps"][0]["index"], 703)


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.d37 import report
        from scripts.d37.data import exclusions

        _, seen = exclusions()

        def inputs():
            for i, data in enumerate(report.regenerate(seen)):
                if i == 0:
                    cls.cal = data[2]["cal-110204"]
                    cls.cal_labels = data[3]["cal-110204"]
                    cls.x = data[2]["S512"][0][0]
                    cls.labels = data[3]["S512"]
                yield data

        cls.study = report.audit(inputs())
        cls.size = len(seen)

    def test_full_replay(self):
        from scripts.d37 import report
        from scripts.d37.design import ROOT

        self.assertEqual(self.size, 1423488)
        for name, data in self.study["sessions"].items():
            self.assertEqual(data["calls"], 101376)
            self.assertEqual(data["predictions"], 101376 * 2176)
            self.assertEqual(data["calibration_calls"], 64)
            self.assertEqual(data["calibration_predictions"], 64 * 2176)
            self.assertEqual(len(data["rows"]), 704)
            s = report.session_summary(name, data)
            for method in ("short", "long"):
                self.assertEqual(s[method]["main"]["n"], 96)
                self.assertEqual(s[method]["controlled"]["n"], 32)
            for r in data["rows"]:
                q, l_count = r["eligible"], r["broad"]
                n = min(q // 64 * 64, 512)
                if not q:
                    n = 256 if l_count >= 1024 else 192 if l_count >= 896 else 0
                if 0 < q < 256 and l_count >= 768:
                    n = 256
                applies = 0 < q < 256 and 640 <= l_count < 768
                self.assertEqual(r["quota"]["direct256"], n)
                self.assertEqual(r["quota"]["switch640"], 256 if applies else n)
                self.assertEqual(
                    r["quota"]["calibrated"], r["choice"] if applies else n
                )
        for filename, body in report.artifacts(self.study).items():
            self.assertEqual(body.encode(), (ROOT / filename).read_bytes(), filename)

    def test_changed_calibration_rejected(self):
        from scripts.d37.design import ROOT
        from scripts.d37.measure import check_calibration
        import json
        from copy import deepcopy

        records = json.loads((ROOT / "first.json").read_bytes())["calibrations"]
        for method in ("short", "long"):
            for key in ("count", "order", "price", "choice", "work", "clock", "method"):
                r = deepcopy(records["110204-" + method])
                if key == "count":
                    r["calls"].pop()
                if key == "order":
                    r["calls"].reverse()
                if key == "price":
                    r["price_ns"] += 1
                if key == "choice":
                    r["decision"]["choice"] = 384 - r["decision"]["choice"]
                if key == "work":
                    r["work"]["fixed128"][0][0] += 1
                if key == "clock":
                    r["calls"][0]["finish_ns"][0] = 0
                if key == "method":
                    r["method"] = "other"
                with self.assertRaises(ValueError):
                    check_calibration(
                        r, "first", 110204, self.cal, self.cal_labels, method
                    )

    def test_switch_repeat_must_match(self):
        from scripts.d37.design import ROOT
        from scripts.d37.measure import check_trials
        from copy import deepcopy
        import json

        doc = json.loads((ROOT / "first.json").read_bytes())
        b = next(
            b for b in doc["blocks"] if b["batch"] == "S512" and b["method"] == "short"
        )
        c = doc["calibrations"][str(b["seed"]) + "-short"]
        groups, _, _, _ = assignments(self.x, c["decision"]["choice"])
        for key in ("order", "finish", "count", "columns"):
            rows = deepcopy(b["trials"])
            t = rows["switchrepeat"]
            if key == "order":
                t["gpu_small"]["order"] = "changed"
            if key == "finish":
                t["finish_ns"][0][0] = 0
            if key == "count":
                t["wall_ns"].pop()
            if key == "columns":
                t["sides"][0]["columns"] += 1
            with self.assertRaises(ValueError):
                check_trials(rows, b["refs"], groups, self.labels, c["price_ns"])
