#!/usr/bin/env python3
"""Independent stdlib check of the saved L256 pilot output, no model execution."""
import csv,json,math,statistics as S,collections as C,sys
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else 'mac-pilot')
def csvrows(name):
    with (p/name).open() as f:return list(csv.DictReader(f))
def near(a,b):return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)
env=json.loads((p/'environment.json').read_text());assert env['mode']=='PILOT' and env['fallback']=='0' and env['args']['seeds']==[1,2,3] and env['args']['lengths']==[256] and env['args']['warmup']==5 and env['args']['repeats']==20 and env['threads']==4
assert env['hardware']['machdep.cpu.brand_string']=='Apple M3 Pro' and int(env['hardware']['hw.memsize'])==36*1024**3
raw=json.loads((p/'raw.json').read_text());t=csvrows('timings.csv');e=csvrows('errors.csv');f=json.loads((p/'failures.json').read_text());i=json.loads((p/'integrity.json').read_text());assert len(t)==len(raw['timings'])==1080 and len(e)==len(raw['errors'])==24576 and raw['failures']==f==[] and raw['integrity']==i
assert all(all(str(rr[k])==v for k,v in r.items()) for r,rr in zip(t,raw['timings']));assert all(all(str(rr[k])==v for k,v in r.items()) for r,rr in zip(e,raw['errors']))
configs={('no_probe',0)}|{(m,c) for m in ('exact_jvp','direct_fd','residual_only','random_probe') for c in (1,2)}
a=C.defaultdict(list)
for r in t:
 b,s,l,m,c,rep=(r['backend'],int(r['seed']),int(r['length']),r['mode'],int(r['cadence']),int(r['repeat'])); assert l==256 and r['status']=='ok' and math.isfinite(float(r['ms'])) and float(r['ms'])>0
 n={0:0,1:5,2:3}[c];assert int(r['steps'])==int(r['base_core_passes'])==6 and int(r['probe_count'])==n and int(r['fd_extra_passes'])==(n if m=='direct_fd' else 0) and int(r['jvp_calls'])==(n if m=='exact_jvp' else 0)
 assert r['effective_core_passes']==('' if m=='exact_jvp' else str(6+n if m=='direct_fd' else 6));a[b,s,m,c].append((rep,float(r['ms'])))
assert set(a)=={(b,s,m,c) for b in ('cpu','mps') for s in (1,2,3) for m,c in configs};assert all(sorted(x[0] for x in vals)==list(range(20)) for vals in a.values())
seeds=csvrows('seed_summary.csv');assert len(seeds)==54
for r in seeds:
 b,s,m,c=r['backend'],int(r['seed']),r['mode'],int(r['cadence']);vals=sorted(v for _,v in a[b,s,m,c]);base=S.median(v for _,v in a[b,s,'no_probe',0]);med=S.median(vals)
 assert int(r['n'])==20 and near(r['median_ms'],med) and near(r['p95_ms'],vals[18]) and near(r['added_ms'],med-base) and near(r['added_pct'],(med/base-1)*100)
for r in csvrows('summary.csv'):
 sr=[x for x in seeds if all(x[k]==r[k] for k in ('backend','length','mode','cadence'))];assert len(sr)==3 and int(r['n_seeds'])==3
 for col in ('median_ms','p95_ms','added_ms','added_pct'):
  vals=[float(x[col]) for x in sr];assert near(r[col+'_mean'],S.mean(vals)) and near(r[col+'_sd'],S.stdev(vals))
assert len(csvrows('summary.csv'))==18
seen=set();ec=C.defaultdict(list)
for r in e:
 b,ref,s,l,c,step,tok=r['backend'],r['reference'],int(r['seed']),int(r['length']),int(r['cadence']),int(r['step']),int(r['token']); assert b in ('cpu','mps') and ref in ('native_exact','cpu_exact_shared_cpu_h_native_g') and s in (1,2,3) and l==256 and step in ({1,2,3,4,5} if c==1 else {1,3,5}) and 0<=tok<256
 k=(b,ref,s,l,c,step,tok);assert k not in seen;seen.add(k)
 vals=[float(r[x]) for x in ('kappa_fd','rho_fd','kappa_jvp','rho_jvp','kappa_abs_error','rho_abs_error')]; assert all(math.isfinite(v) for v in vals);assert near(abs(vals[0]-vals[2]),vals[4]) and near(abs(vals[1]-vals[3]),vals[5]);ec[b,ref,c].append(vals[4:])
for b in ('cpu','mps'):
 for ref in ('native_exact','cpu_exact_shared_cpu_h_native_g'):
  for c in (1,2):
   vals=ec[b,ref,c];assert len(vals)==3*(5 if c==1 else 3)*256;ks,rs=zip(*vals);print(b,ref,'cadence',c,'N',len(vals),'kappa median/max',S.median(ks),max(ks),'rho median/max',S.median(rs),max(rs))
ints=[x for x in i if 'final_state_max_delta' in x];assert len(ints)==54 and all(x['final_state_max_delta']==0 and x['probe_count']==x['expected'] for x in ints)
print('PASS: 1080 complete timing rows, 24576 finite and unique numerical rows, JSON/CSV exact, seed and aggregate recomputation exact, 54 state/probe checks, no failures.')
