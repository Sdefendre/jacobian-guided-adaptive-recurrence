"""Audit D3.6 predictions, time charges and interruption flags."""

from itertools import permutations
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from scripts.d36.design import (
        COHORTS,
        MIXES,
        POLICIES,
        SEEDS,
        SESSIONS,
        decide,
        schedule,
        COUNT,
        choose,
        quality,
        calibration_order,
    )
    from scripts.d36.dispatch import select
    from scripts.d36.measure import assignments


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_registered_schedule(self):
        self.assertEqual(tuple(map(len, COHORTS.values())), (12, 16, 8, 8))
        self.assertEqual(
            tuple(k for cohort in COHORTS.values() for k in cohort), tuple(MIXES)
        )
        self.assertTrue(all(sum(v) == 2048 for v in MIXES.values()))
        for session in SESSIONS:
            blocks = list(schedule(session))
            self.assertCountEqual(
                [(s, n) for s, n, _ in blocks],
                [(s, n) for s in SEEDS for n in MIXES],
            )
            for _, _, rounds in blocks:
                for row in rounds:
                    self.assertCountEqual(row, POLICIES)
                for col in zip(*rounds, strict=True):
                    self.assertCountEqual(col, POLICIES)
                self.assertCountEqual(
                    [(a, b) for row in rounds for a, b in zip(row, row[1:])],
                    permutations(POLICIES, 2),
                )

    def test_quotas_and_matched_pairs(self):
        x = np.ones((2048, 33, 33), np.uint8)
        for q, broad, flex, direct, switch in (
            (0, 0, 0, 0, 0),
            (0, 768, 0, 0, 0),
            (0, 896, 0, 192, 192),
            (0, 1024, 0, 256, 256),
            (1, 639, 0, 0, 0),
            (1, 640, 0, 0, 256),
            (127, 639, 64, 64, 64),
            (128, 639, 128, 128, 128),
            (127, 640, 64, 64, 256),
            (128, 640, 128, 128, 256),
            (128, 767, 128, 128, 256),
            (128, 768, 128, 256, 256),
            (255, 767, 192, 192, 256),
            (256, 1024, 256, 256, 256),
            (448, 1024, 448, 448, 448),
            (2048, 2048, 512, 512, 512),
        ):
            scores = np.full(2048, 16, np.uint8)
            scores[:broad] = 15
            scores[:q] = 5
            np.random.default_rng(q).shuffle(scores)
            for arm, n in zip(
                POLICIES[2:],
                (flex, 256, flex, 256, direct, direct, 128, 128, switch, switch),
                strict=True,
            ):
                keep, chosen = select(x, scores, arm, 256)
                gpu = sorted(range(len(scores)), key=scores.__getitem__)[:n]
                cpu = np.setdiff1d(np.arange(2048), gpu)
                np.testing.assert_array_equal(chosen, gpu)
                np.testing.assert_array_equal(
                    keep,
                    sorted(
                        cpu,
                        key=lambda i: 0
                        if 6 <= scores[i] <= 15
                        else 1
                        if scores[i] <= 5
                        else 2,
                    ),
                )
        with self.assertRaises(ValueError):
            select(x, scores, "bad", 256)

    def test_stable_ties_and_group_boundary(self):
        x = np.ones((2048, 33, 33), np.uint8)
        x[127:1024, 4:10, :] = 0
        x[1024:, 4:20, :] = 0
        for i in (131, 160, 250, 259):
            x[i] = 1
            x[i, 4:7, :] = 0
            x[i, :, 4:7] = 0
        groups, scores, info, cpu = assignments(x, 256)
        self.assertEqual((info["eligible"], info["broad"]), (127, 1024))
        for k in POLICIES[2:]:
            keep, gpu = select(x, scores, k, 256)
            np.testing.assert_array_equal(keep, cpu[k])
            np.testing.assert_array_equal(gpu, groups[k])
        self.assertEqual(
            groups["direct256"][127:132].tolist(), [131, 160, 250, 127, 128]
        )
        self.assertEqual(groups["calibrated"][127], 131)
        self.assertEqual(groups["flex8"].size, 64)
        self.assertNotIn(259, groups["fixedaxes"])
        np.testing.assert_array_equal(groups["fixedaxes"], groups["fixedrepeat"])
        np.testing.assert_array_equal(groups["direct256"], groups["directrepeat"])
        self.assertEqual(groups["fixed128"][127], 127)

    def test_128_applies_inside_only(self):
        x = np.ones((2048, 33, 33), np.uint8)
        for q, broad, want in (
            (0, 640, 0),
            (127, 639, 64),
            (127, 640, 128),
            (255, 767, 128),
            (255, 768, 256),
            (256, 640, 256),
        ):
            scores = np.full(2048, 16, np.uint8)
            scores[:broad] = 15
            scores[:q] = 5
            for arm in ("calibrated", "calrepeat"):
                self.assertEqual(len(select(x, scores, arm, 128)[1]), want)

    def test_full_charge_and_exact_ceiling(self):
        self.assertEqual(COUNT, 528)
        t = {k: dict(wall_ns=[100] * 12) for k in POLICIES}
        t["fixedaxes"]["wall_ns"] = [101] * 12
        t["flexrepeat"]["wall_ns"] = [50] * 12
        for price, want in ((5280, True), (5281, False)):
            r = decide(t, price)
            self.assertEqual(r["within"]["calibrated"], want)
            self.assertEqual(r["units"]["calibrated"], r["units"]["calrepeat"])
            self.assertEqual(r["units"]["direct256"], 105600)
        t["calrepeat"]["wall_ns"].pop()
        with self.assertRaises(ValueError):
            decide(t, 1)

    def test_decision(self):
        for i, session in enumerate(SESSIONS):
            for j, seed in enumerate(SEEDS[:: 1 - 2 * i]):
                order = calibration_order(session, seed)
                self.assertEqual(
                    order[::2],
                    [("fixed128", "fixedaxes")[(i + j + r) % 2] for r in range(3)],
                )
                self.assertEqual(
                    order[1::2],
                    [("fixedaxes", "fixed128")[(i + j + r) % 2] for r in range(3)],
                )
                for t, want in ((10, 128), (9, 256), (11, 128)):
                    rows = [
                        dict(
                            arm=k,
                            finish_ns=[
                                10 if k == "fixed128" else 50,
                                1,
                                t if k == "fixedaxes" else 99,
                            ],
                        )
                        for k in order
                    ]
                    rows[0]["finish_ns"] = [99, 1, 100]
                    self.assertEqual(choose(rows)["choice"], want)

    def test_interruptions(self):
        samples = [[5 * j, 31] for j in range(3)]
        blocks = [
            dict(load=32, elapsed_ns=i * 10**9, elapsed_wall_ns=i * 10**9)
            for i in range(1, 11)
        ]
        blocks[0]["load"] = 33
        self.assertTrue(quality(samples, blocks)["clean"])
        self.assertFalse(quality(samples[:-1], blocks)["clean"])
        blocks[1]["load"] = 33
        self.assertFalse(quality(samples, blocks)["clean"])
        blocks[1]["load"] = 30
        blocks[-1]["elapsed_wall_ns"] += 5_000_000_001
        self.assertFalse(quality(samples, blocks)["clean"])
        blocks[-1].update(elapsed_ns=70_000_000_000, elapsed_wall_ns=70_000_000_000)
        self.assertEqual(quality(samples, blocks)["gaps"][0]["index"], 9)

    def test_paying_and_predicting_are_different(self):
        from scripts.d36.report import compare

        rows = []
        for winner in (128, 256, 128):
            t = {k: dict(wall_ns=[110] * 12) for k in POLICIES}
            t["fixed128" if winner == 128 else "fixedaxes"]["wall_ns"] = [99] * 12
            t["calibrated"]["wall_ns"] = [109] * 12
            rows.append(
                dict(
                    batch=str(len(rows)), price_ns=529, choice=winner, **decide(t, 529)
                )
            )
        p = compare(rows, "original")
        self.assertTrue(p["predicted"])
        self.assertFalse(p["paid"])
        self.assertEqual(p["recover_requests"], 529)
        for row in rows:
            row["choice"] = 128
        self.assertFalse(compare(rows, "original")["predicted"])
        self.assertFalse(compare([], "repeat")["paid"])
        self.assertFalse(compare([], "original")["predicted"])
        self.assertEqual(compare(rows, "repeat")["ties"], 3)


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.d36 import report
        from scripts.d36.data import exclusions

        _, seen = exclusions()

        def inputs():
            for i, data in enumerate(report.regenerate(seen)):
                if i == 0:
                    cls.x = data[2]["S512"][0][0]
                    cls.labels = data[3]["S512"]
                    cls.batch = data[2]["cal-110201"]
                    cls.cal_labels = data[3]["cal-110201"]
                yield data

        cls.study = report.audit(inputs())
        cls.size = len(seen)

    def test_full_replay(self):
        from scripts.d36.design import ROOT
        from scripts.d36 import report

        self.assertEqual(self.size, 1208192)
        for session in self.study["sessions"].values():
            self.assertEqual(
                (session["calls"], session["predictions"]), (50688, 50688 * 2176)
            )
            self.assertEqual(
                (session["calibration_calls"], session["calibration_predictions"]),
                (48, 48 * 2176),
            )
            self.assertEqual(len(session["rows"]), 352)
            for r in session["rows"]:
                q, broad = r["eligible"], r["broad"]
                n = min(q // 64 * 64, 512)
                if not q:
                    n = 256 if broad >= 1024 else 192 if broad >= 896 else 0
                if 0 < q < 256 and broad >= 768:
                    n = 256
                self.assertEqual(r["quota"]["direct256"], n)
                want = r["choice"] if 0 < q < 256 and 640 <= broad < 768 else n
                self.assertEqual(r["quota"]["calibrated"], want)
                self.assertEqual(r["quota"]["calrepeat"], want)
                name = r["batch"]
                if name.startswith("Q"):
                    self.assertEqual((q, broad), (int(name[1:4]), 128 + int(name[5:8])))
        for s in report.summary(self.study)["sessions"].values():
            self.assertEqual(s["groups"]["controlled"]["original"]["batches"], 4)
            self.assertEqual(s["groups"]["controlled"]["repeat"]["n"], 32)
        for name, body in report.artifacts(self.study).items():
            self.assertEqual(body.encode(), (ROOT / name).read_bytes(), name)

    def test_modified_calibration_rejected(self):
        from scripts.d36.design import ROOT
        from scripts.d36.measure import check_calibration
        import json
        from copy import deepcopy

        original = json.loads((ROOT / "first.json").read_bytes())["calibrations"][
            "110201"
        ]
        for key in ("price", "choice", "order", "clock", "work"):
            c = deepcopy(original)
            if key == "price":
                c["price_ns"] += 1
            elif key == "choice":
                c["decision"]["choice"] = 384 - c["decision"]["choice"]
            elif key == "order":
                c["calls"].reverse()
            elif key == "clock":
                c["calls"][0]["finish_ns"][0] = 0
            else:
                c["work"]["fixed128"][0][0] += 1
            with self.assertRaises(ValueError):
                check_calibration(c, "first", 110201, self.batch, self.cal_labels)

    def test_modified_repeat_rejected(self):
        from scripts.d36.design import ROOT
        from scripts.d36.measure import check_trials
        import json
        from copy import deepcopy

        doc = json.loads((ROOT / "first.json").read_bytes())
        b = next(b for b in doc["blocks"] if b["batch"] == "S512")
        c = doc["calibrations"][str(b["seed"])]
        groups, _, info, _ = assignments(self.x, c["decision"]["choice"])
        self.assertEqual(info, b["scores"])
        for key in ("order", "work", "clock", "finish"):
            trials = deepcopy(b["trials"])
            repeat = trials["calrepeat"]
            if key == "order":
                repeat["gpu_small"]["order"] = "bad"
            elif key == "work":
                repeat["sides"][0]["columns"] += 1
            elif key == "finish":
                repeat["finish_ns"][0][0] = repeat["wall_ns"][0] + 1
            else:
                repeat["wall_ns"][0] = 0
            with self.assertRaises(ValueError):
                check_trials(trials, b["refs"], groups, self.labels, c["price_ns"])
