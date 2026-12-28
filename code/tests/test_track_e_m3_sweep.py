import collections
import unittest
from scripts import run_track_e_m3_sweep as sweep

class SweepTests(unittest.TestCase):
    def test_complete_counterbalance(self):
        for length in (256,512,1024):
            for seed in (1,2,3):
                for backend in ("cpu","mps"):
                    orders=[sweep.config_order(seed,length,backend,"timed",r) for r in range(20)]
                    self.assertEqual(orders,[sweep.config_order(seed,length,backend,"timed",r) for r in range(20)])
                    for order in orders:self.assertCountEqual(order,sweep.CONFIGS)
                    for position in range(9):
                        counts=collections.Counter(order[position] for order in orders)
                        self.assertEqual(sorted(counts.values()),[2]*7+[3]*2)
                    self.assertNotEqual(orders[0],sweep.config_order(seed,length,backend,"warmup",0))
    def test_guard(self):
        snapshot=dict(memory_free_pct=50,rss_peak_bytes=1,loadavg=[4,3,2],logical_cores=12,mps_driver_allocated_bytes=1)
        self.assertIsNone(sweep.guard_snapshot(snapshot,None))
        self.assertIsNotNone(sweep.guard_snapshot(dict(snapshot,memory_free_pct=14),None))
        self.assertIsNotNone(sweep.guard_snapshot(dict(snapshot,rss_peak_bytes=9*1024**3),None))
        self.assertIsNotNone(sweep.guard_snapshot(dict(snapshot,mps_driver_allocated_bytes=13*1024**3),None))
        high=dict(snapshot,loadavg=[13,3,2])
        self.assertIsNone(sweep.guard_snapshot(high,snapshot))
        self.assertIsNotNone(sweep.guard_snapshot(high,high))
    def test_schedule(self):
        self.assertEqual([t+1 for t in range(6) if sweep.scheduled(t,1)],[1,2,3,4,5])
        self.assertEqual([t+1 for t in range(6) if sweep.scheduled(t,2)],[1,3,5])

if __name__ == "__main__":unittest.main()
