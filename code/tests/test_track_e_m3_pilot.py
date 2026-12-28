import ast,csv,json,tempfile,unittest
from pathlib import Path
from scripts import run_track_e_m3_pilot as pilot
class PilotTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual([t+1 for t in range(6) if pilot.scheduled(t,1)],[1,2,3,4,5]);self.assertEqual([t+1 for t in range(6) if pilot.scheduled(t,2)],[1,3,5]);self.assertFalse(any(pilot.scheduled(t,0) for t in range(6)));self.assertEqual(len(pilot.CONFIGS),9)
    def test_source_hash(self):
        try:
            hashes=pilot.verify_sources()
        except RuntimeError as exc:
            self.skipTest(f'This frozen pilot needs the original pin: {exc}')
        self.assertEqual(set(hashes),set(pilot.BLOBS))
    def test_syntax_and_imports(self):
        try:
            pilot.verify_sources()
        except RuntimeError as exc:
            self.skipTest(f'This frozen pilot needs the original pin: {exc}')
        for f in pilot.BLOBS:
            code=ast.parse((pilot.ROOT/'jgar'/f).read_text());names=[]
            for node in ast.walk(code):
                if isinstance(node,ast.Import):names += [x.name for x in node.names]
                if isinstance(node,ast.ImportFrom) and node.level==0:names.append(node.module)
            self.assertTrue(all(n.split('.')[0] in ('__future__','math','dataclasses','typing','torch') for n in names),names)
        ast.parse((Path(pilot.__file__)).read_text())
    def test_summary(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);rows=[]
            for seed in (1,2,3):
                for mode,cad,scale in [('no_probe',0,1),('direct_fd',1,2)]:
                    for m in range(1,21):rows.append(dict(backend='cpu',seed=seed,length=256,mode=mode,cadence=cad,repeat=m,ms=m*scale,status='ok'))
            pilot.write_csv(out/'timings.csv',rows,list(rows[0]));pilot.summarize(out)
            with (out/'summary.csv').open() as f:res=list(csv.DictReader(f))
            r=next(x for x in res if x['mode']=='direct_fd');self.assertEqual(float(r['median_ms_mean']),21);self.assertEqual(float(r['p95_ms_mean']),38);self.assertEqual(float(r['added_pct_mean']),100);self.assertEqual(float(r['median_ms_sd']),0)
    def test_fixed_loop(self):
        class Core:
            def __init__(self):self.calls=0
            def residual_update(self,h,a):self.calls+=1;return h+a
            def __call__(self,h,a):return 2*h+a
        class Model:pass
        for mode,cad in (("no_probe",0),("direct_fd",1),("exact_jvp",2)):
            model=Model();model.core=Core()
            calls=[]
            def fakejvp(fn,h,g,**kw):calls.append((h,g,kw));return (0,0)
            def fakefd(fn,h,g,**kw):calls.append((h,g,kw));fn(h);return (0,0)
            state,outputs=pilot.fixed_loop(None,mode,cad,model,1,0,fakejvp,fakefd)
            self.assertEqual(state,63);n=sum(pilot.scheduled(t,cad) for t in range(6));self.assertEqual(len(outputs),n);self.assertEqual(len(calls),n);self.assertEqual(model.core.calls,6+(n if mode=="direct_fd" else 0));self.assertTrue(all(c[2]["per_token"] for c in calls))
    def test_p95(self):self.assertEqual(pilot.p95(list(range(1,21))),19)
if __name__=='__main__':unittest.main()
