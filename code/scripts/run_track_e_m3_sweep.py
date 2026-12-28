#!/usr/bin/env python3
"""JGAR Track E counterbalanced fixed-depth sweep. No training/downloads, only frozen synthetic weights."""
import argparse,csv,random,resource,re,datetime,hashlib,importlib.util,json,math,os,platform,statistics,subprocess,sys,time,traceback,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PIN='ed691c22405c2299083191464e899392d1131b6b'
BLOBS={'lm.py':'4a93a1001b0579a3c1a06e0ae59e9739488bbaa9','model.py':'00eec23d51d72de6aa678451540f7040450515bc','probes.py':'be673e281da4853fa834600101dc6073c742902e'}
CONFIGS=[('no_probe',0)]+[(m,c) for m in ('exact_jvp','direct_fd','residual_only','random_probe') for c in (1,2)]
STEPS=6; ETA=5e-4

def scheduled(t,c): return c>0 and t<STEPS-1 and t%c==0

def p95(xs): return sorted(xs)[math.ceil(.95*len(xs))-1]

def verify_sources():
    out={}
    for file,expected in BLOBS.items():
        p=ROOT/'jgar'/file; data=p.read_bytes(); actual=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if actual!=expected:raise RuntimeError(f'Pinned source mismatch {file}: {actual}')
        out[file]={'git_blob_sha1':actual,'sha256':hashlib.sha256(data).hexdigest()}
    return out

def load_vendor():
    # Intentionally skip upstream package __init__ and unrelated maze/tasks.
    pkg=types.ModuleType('_tracke_jgar'); pkg.__path__=[str(ROOT/'jgar')];sys.modules[pkg.__name__]=pkg
    from _tracke_jgar.lm import JGARLMConfig,JGARLanguageModel
    from _tracke_jgar.probes import residual_jacobian_jvp,residual_jacobian_direct_fd
    return JGARLMConfig,JGARLanguageModel,residual_jacobian_jvp,residual_jacobian_direct_fd

def config_order(seed,length,dev,phase,round_index):
    # Every consecutive full block of 9 rounds uses a random cyclic Latin square.
    # Across 20 rounds, each configuration appears twice in every position,
    # with two additional distinct positions. Warmups use a separate stream.
    block,shift=divmod(round_index,len(CONFIGS))
    rng=random.Random(f'track-e-v1:{seed}:{length}:{dev}:{phase}:{block}')
    base=list(CONFIGS);rng.shuffle(base)
    return base[shift:]+base[:shift]

def resource_snapshot(torch,dev,seed,length,phase,round_index):
    # Only aggregate resource metrics; no host/process names, IDs or paths.
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),backend=dev,seed=seed,length=length,phase=phase,round=round_index,loadavg=list(os.getloadavg()),logical_cores=os.cpu_count(),rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024))
    if platform.system()=='Darwin':
        p=subprocess.run(['/usr/bin/memory_pressure','-Q'],capture_output=True,text=True,check=False,timeout=10)
        match=re.search(r'System-wide memory free percentage: (\d+)%',p.stdout)
        result['memory_free_pct']=int(match.group(1)) if match else None
    if dev=='mps':
        result['mps_current_allocated_bytes']=torch.mps.current_allocated_memory()
        result['mps_driver_allocated_bytes']=torch.mps.driver_allocated_memory()
    return result

def guard_snapshot(snap,previous):
    if snap.get('memory_free_pct') is None and platform.system()=='Darwin':return 'memory pressure unavailable'
    if snap.get('memory_free_pct',100)<15:return 'system-wide memory free below 15%'
    if snap['rss_peak_bytes']>8*1024**3:return 'process peak RSS above 8 GiB'
    if snap.get('mps_driver_allocated_bytes',0)>12*1024**3:return 'MPS driver allocation above 12 GiB'
    if previous and snap['loadavg'][0]>snap['logical_cores'] and previous['loadavg'][0]>previous['logical_cores']:return 'two consecutive snapshots above logical-core count'
    return None

def write_csv(p,rows,fields):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def diagnostic(torch,mode,model,anchor,h,g,jvp,fd):
    if mode=='exact_jvp':return jvp(lambda s:model.core(s,anchor),h,g,per_token=True)
    if mode=='direct_fd':return fd(lambda s:model.core.residual_update(s,anchor),h,g,step_size=ETA,per_token=True)
    if mode=='residual_only':return (g.norm(dim=-1)/(h.norm(dim=-1)+1e-6),)
    if mode=='random_probe':
        shape=h.shape[:2]; kw={'device':h.device,'dtype':h.dtype}
        return (torch.exp(torch.randn(shape,**kw)*.25),torch.randn(shape,**kw)*.25,torch.exp(torch.randn(shape,**kw)*.25))
    raise ValueError(mode)

def fixed_loop(torch,mode,cadence,model,anchor,h0,jvp,fd):
    h=h0;out=[]
    for t in range(STEPS):
        g=model.core.residual_update(h,anchor)
        if scheduled(t,cadence):out.append((t,diagnostic(torch,mode,model,anchor,h,g,jvp,fd)))
        h=h+g
    return h,out

def summarize(out):
    with (out/'timings.csv').open() as f:raw=list(csv.DictReader(f))
    buckets={}
    for r in raw:
        if r['status']=='ok':buckets.setdefault((r['backend'],r['seed'],r['length'],r['mode'],r['cadence']),[]).append(float(r['ms']))
    summaries=[]
    for (backend,seed,length,mode,cadence),vals in sorted(buckets.items()):
        base=buckets.get((backend,seed,length,'no_probe','0'))
        med=statistics.median(vals); baseline=statistics.median(base) if base else None
        summaries.append(dict(backend=backend,seed=seed,length=length,mode=mode,cadence=cadence,n=len(vals),median_ms=med,p95_ms=p95(vals),added_ms=med-baseline if baseline else '',added_pct=(med/baseline-1)*100 if baseline else ''))
    write_csv(out/'seed_summary.csv',summaries,['backend','seed','length','mode','cadence','n','median_ms','p95_ms','added_ms','added_pct'])
    aggregate=[]
    for key in sorted({(r['backend'],r['length'],r['mode'],r['cadence']) for r in summaries}):
        subset=[r for r in summaries if (r['backend'],r['length'],r['mode'],r['cadence'])==key]
        r=dict(zip(('backend','length','mode','cadence'),key));r['n_seeds']=len(subset)
        for col in ('median_ms','p95_ms','added_ms','added_pct'):
            vals=[float(x[col]) for x in subset if x[col]!=''];r[col+'_mean']=statistics.mean(vals) if vals else '';r[col+'_sd']=statistics.stdev(vals) if len(vals)>1 else ''
        aggregate.append(r)
    cols=['backend','length','mode','cadence','n_seeds']+[c+'_'+s for c in ('median_ms','p95_ms','added_ms','added_pct') for s in ('mean','sd')]
    write_csv(out/'summary.csv',aggregate,cols)
    if (out/'errors.csv').exists():
        with (out/'errors.csv').open() as f:errs=list(csv.DictReader(f))
        by={}
        for e in errs:by.setdefault((e['backend'],e['reference'],e['seed'],e['length'],e['cadence']),[]).append(e)
        es=[]
        for k,rows in sorted(by.items()):
            r=dict(zip(('backend','reference','seed','length','cadence'),k));r['n_tokens']=len(rows)
            for name in ('kappa_abs_error','rho_abs_error'):
                v=[float(x[name]) for x in rows];r[name+'_median']=statistics.median(v);r[name+'_max']=max(v)
            es.append(r)
        write_csv(out/'error_summary.csv',es,['backend','reference','seed','length','cadence','n_tokens','kappa_abs_error_median','kappa_abs_error_max','rho_abs_error_median','rho_abs_error_max'])

def hardware():
    if platform.system()=="Darwin":
        result={}
        for name in ("hw.model","hw.memsize","machdep.cpu.brand_string","hw.ncpu"):
            p=subprocess.run(["/usr/sbin/sysctl","-n",name],capture_output=True,text=True,check=False)
            result[name]=p.stdout.strip() if p.returncode==0 else None
        return result
    return {"machine":platform.machine(),"processor":platform.processor(),"logical_cpu_count":os.cpu_count()}

def run(args):
    source_hashes=verify_sources();fallback=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')
    if fallback not in ('0','1'):raise ValueError('PYTORCH_ENABLE_MPS_FALLBACK must be 0/1')
    if importlib.util.find_spec('torch') is None:raise RuntimeError('PyTorch missing; no benchmark run. Install a reviewed pinned wheel on target only.')
    import torch
    if args.expected_torch and torch.__version__!=args.expected_torch:raise RuntimeError(f"expected torch {args.expected_torch}, found {torch.__version__}")
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    cfgcls,modcls,jvp,fd=load_vendor()
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    mode_label='SMOKE_NOT_SWEEP' if args.smoke else 'COUNTERBALANCED_SWEEP'
    env=dict(commit=PIN,source_hashes=source_hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),mode=mode_label,python=sys.version,torch=torch.__version__,platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),hardware=hardware(),macos=platform.mac_ver(),threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),mps_built=torch.backends.mps.is_built(),mps_available=torch.backends.mps.is_available(),fallback=fallback,backend_flags={k:v for k,v in os.environ.items() if k.startswith(('PYTORCH_','OMP_','MKL_','VECLIB_'))},args=vars(args),steps=STEPS,fd_step=ETA,weight_policy='random frozen Track A architecture; no checkpoint; confirmed 2026-12-28 UTC',order_policy='randomized cyclic balanced blocks of nine, per backend/seed/length/phase')
    (out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    timings=[];errors=[];failures=[];integrity=[];orders=[];resources=[]
    aborted=False
    def check_resource(dev,seed,length,phase,round_index):
        snap=resource_snapshot(torch,dev,seed,length,phase,round_index);reason=guard_snapshot(snap,resources[-1] if resources else None);resources.append(snap)
        if reason:raise RuntimeError('Resource guard: '+reason)
    def sync(dev):
        if dev=='mps':torch.mps.synchronize()
    def tfields(dev,seed,length,mode,cad,rep):
        n=sum(scheduled(t,cad) for t in range(STEPS));return dict(backend=('mps_fallback_enabled' if dev=='mps' and fallback=='1' else dev),seed=seed,length=length,mode=mode,cadence=cad,repeat=rep,steps=STEPS,probe_count=n,base_core_passes=STEPS,fd_extra_passes=n if mode=='direct_fd' else 0,jvp_calls=n if mode=='exact_jvp' else 0,effective_core_passes=STEPS+n if mode=='direct_fd' else ('' if mode=='exact_jvp' else STEPS))
    def fail(dev,seed,length,mode,cad,stage,exc):failures.append(dict(backend=dev,seed=seed,length=length,mode=mode,cadence=cad,stage=stage,error=repr(exc),traceback=traceback.format_exc()))
    with torch.no_grad():
        for seed in args.seeds:
            if aborted:break
            torch.manual_seed(seed)
            cfg=cfgcls(vocab_size=256,d_model=32 if args.smoke else 256,n_heads=4 if args.smoke else 8,d_ff=64 if args.smoke else 1024,max_seq_len=1024,n_prelude_layers=0,n_recurrent_layers=1,max_steps=6,mode='fixed',dropout=0.)
            cpu=modcls(cfg).eval().requires_grad_(False);tokens=torch.randint(0,256,(1,1024),generator=torch.Generator().manual_seed(seed+10000))
            import copy
            for length in args.lengths:
                if aborted:break
                anchor=cpu.prelude_norm(cpu.token_emb(tokens[:,:length])+cpu.pos_emb(torch.arange(length).unsqueeze(0)))
                canonical=[]; hc=anchor.clone()
                for t in range(STEPS):
                    gc=cpu.core.residual_update(hc,anchor)
                    canonical.append((hc.clone(),gc.clone()));hc=hc+gc
                for dev in args.backends:
                    if aborted:break
                    if dev=='mps' and not torch.backends.mps.is_available():fail(dev,seed,length,'all',0,'setup',RuntimeError('MPS unavailable'));continue
                    try:model=copy.deepcopy(cpu).to(dev).eval().requires_grad_(False); a=anchor.to(dev);h0=a.clone();sync(dev);check_resource(dev,seed,length,'setup',-1)
                    except Exception as e:
                        fail(dev,seed,length,'all',0,'setup',e)
                        if str(e).startswith('Resource guard:'):aborted=True
                        continue
                    # Untimed numeric reference on each backend's own state schedule; CPU replay of
                    # exact on identical native state/anchor/direction if forward AD unavailable.
                    h=h0; points=[]
                    try:
                        for t in range(STEPS):
                            g=model.core.residual_update(h,a)
                            if t<STEPS-1:
                                f=diagnostic(torch,'direct_fd',model,a,h,g,jvp,fd)
                                try:e=diagnostic(torch,'exact_jvp',model,a,h,g,jvp,fd);ref='native_exact'
                                except Exception as exc:
                                    fail(dev,seed,length,'exact_jvp',0,'numeric_reference',exc)
                                    if dev!='mps':raise
                                    e=jvp(lambda s:cpu.core(s,anchor),h.cpu(),g.cpu(),per_token=True);ref='cpu_exact_replay_native_h_g';
                                points.append((t,ref,[x.detach().cpu().flatten().tolist() for x in f],[x.detach().cpu().flatten().tolist() for x in e]))
                            h=h+g
                        for cad in (1,2):
                            for t,ref,f,e in points:
                                if scheduled(t,cad):
                                    for pos,(fk,fr,ek,er) in enumerate(zip(*f,*e)):
                                        if not all(math.isfinite(z) for z in (fk,fr,ek,er)):raise ValueError('nonfinite diagnostic')
                                        errors.append(dict(backend=('mps_fallback_enabled' if dev=='mps' and fallback=='1' else dev),reference=ref,seed=seed,length=length,cadence=cad,step=t+1,token=pos,kappa_fd=fk,rho_fd=fr,kappa_jvp=ek,rho_jvp=er,kappa_abs_error=abs(fk-ek),rho_abs_error=abs(fr-er)))
                    except Exception as exc:fail(dev,seed,length,'direct_fd/exact_jvp',0,'numerical',exc)
                    # Supplement: identical CPU-generated states and anchor for backend comparison.
                    # FD baseline and perturbation remain native; compare against CPU exact using
                    # the native G direction, and record baseline drift instead of amplifying it.
                    try:
                        for t,(hc,gc) in enumerate(canonical[:-1]):
                            hh=hc.to(dev);gg=model.core.residual_update(hh,a)
                            ff=diagnostic(torch,'direct_fd',model,a,hh,gg,jvp,fd)
                            ee=jvp(lambda s:cpu.core(s,anchor),hc,gg.cpu(),per_token=True)
                            drift=float((gg.cpu()-gc).abs().max());integrity.append(dict(backend=('mps_fallback_enabled' if dev=='mps' and fallback=='1' else dev),seed=seed,length=length,step=t+1,comparison='shared_cpu_schedule',native_G_vs_cpu_G_max_abs=drift))
                            ff=[x.cpu().flatten().tolist() for x in ff];ee=[x.cpu().flatten().tolist() for x in ee]
                            for cad in (1,2):
                                if scheduled(t,cad):
                                    for pos,(fk,fr,ek,er) in enumerate(zip(*ff,*ee)):
                                        if not all(math.isfinite(z) for z in (fk,fr,ek,er)):raise ValueError('nonfinite shared-state diagnostic')
                                        errors.append(dict(backend=('mps_fallback_enabled' if dev=='mps' and fallback=='1' else dev),reference='cpu_exact_shared_cpu_h_native_g',seed=seed,length=length,cadence=cad,step=t+1,token=pos,kappa_fd=fk,rho_fd=fr,kappa_jvp=ek,rho_jvp=er,kappa_abs_error=abs(fk-ek),rho_abs_error=abs(fr-er)))
                    except Exception as exc:fail(dev,seed,length,'direct_fd/exact_jvp',0,'shared_cpu_schedule',exc)
                    # One trial/config/round; outside-timer resource snapshots and RNG reset.
                    # Baseline may appear anywhere: compare all first-round states after its run.
                    first_states={}
                    failed_configs=set()
                    for phase,n_rounds in (('warmup',args.warmup),('timed',args.repeats)):
                        if aborted:break
                        for rep in range(n_rounds):
                            try:check_resource(dev,seed,length,phase,rep)
                            except Exception as e:
                                fail(dev,seed,length,'all',0,'resource_guard',e);aborted=True;break
                            order=config_order(seed,length,dev,phase,rep)
                            orders.append(dict(backend=dev,seed=seed,length=length,phase=phase,round=rep,configs=[list(x) for x in order]))
                            for index,(mode,cad) in enumerate(order):
                                if (mode,cad) in failed_configs:continue
                                # Identical seeds across backends/lengths for random controls.
                                torch.manual_seed(seed+20000+1000*cad+rep+(0 if phase=='warmup' else 100))
                                try:
                                    sync(dev)
                                    if phase=='timed':start=time.perf_counter_ns()
                                    result,diagnostics=fixed_loop(torch,mode,cad,model,a,h0,jvp,fd);sync(dev)
                                    if phase=='timed':
                                        end=time.perf_counter_ns();r=tfields(dev,seed,length,mode,cad,rep);r.update(ms=(end-start)/1e6,status='ok');timings.append(r)
                                        if rep==0:first_states[(mode,cad)]=(result.detach().clone(),len(diagnostics),r)
                                except Exception as exc:
                                    fail(dev,seed,length,mode,cad,phase,exc);failed_configs.add((mode,cad))
                            if phase=='timed' and rep==0 and ('no_probe',0) in first_states:
                                base=first_states['no_probe',0][0]
                                for (mode,cad),(result,n,r) in first_states.items():
                                    integrity.append(dict(backend=r['backend'],seed=seed,length=length,mode=mode,cadence=cad,final_state_max_delta=float((result-base).abs().max().cpu()),probe_count=n,expected=r['probe_count']))
                                first_states.clear()
                    if not aborted:
                        try:check_resource(dev,seed,length,'finished',-1)
                        except Exception as exc:fail(dev,seed,length,'all',0,'resource_guard',exc);aborted=True
    write_csv(out/'timings.csv',timings,['backend','seed','length','mode','cadence','repeat','steps','probe_count','base_core_passes','fd_extra_passes','jvp_calls','effective_core_passes','ms','status'])
    write_csv(out/'errors.csv',errors,['backend','reference','seed','length','cadence','step','token','kappa_fd','rho_fd','kappa_jvp','rho_jvp','kappa_abs_error','rho_abs_error'])
    (out/'failures.json').write_text(json.dumps(failures,indent=2)+'\n');(out/'integrity.json').write_text(json.dumps(integrity,indent=2)+'\n')
    (out/'raw.json').write_text(json.dumps({'timings':timings,'errors':errors,'failures':failures,'integrity':integrity},indent=2)+'\n');summarize(out)
    (out/'order.json').write_text(json.dumps(orders,indent=2)+'\n');(out/'resources.json').write_text(json.dumps(resources,indent=2)+'\n');(out/'completion.json').write_text(json.dumps({'aborted':aborted,'complete':not aborted and not failures},indent=2)+'\n')
    print('finished',out,'timings',len(timings),'errors',len(errors),'failures',len(failures))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='pilot-results');p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3]);p.add_argument('--lengths',type=int,nargs='+',default=[256]);p.add_argument('--backends',nargs='+',choices=['cpu','mps'],default=['cpu','mps']);p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeats',type=int,default=20);p.add_argument('--threads',type=int,default=4);p.add_argument('--smoke',action='store_true');p.add_argument('--rebuild',type=Path);p.add_argument('--verify-only',action='store_true');p.add_argument('--expected-torch');args=p.parse_args()
    if args.verify_only:print(json.dumps(verify_sources(),indent=2));return
    if args.rebuild:summarize(args.rebuild);return
    if any(x<1 or x>1024 for x in args.lengths) or args.warmup<0 or args.repeats<1 or args.threads<1:raise ValueError('invalid range')
    if not args.smoke and (args.seeds!=[1,2,3] or len(args.lengths)!=1 or args.lengths[0] not in (256,512,1024) or args.warmup!=5 or args.repeats!=20 or args.threads!=4 or args.backends!=['cpu','mps']):raise ValueError('approved sweep: one of L256/512/1024, seeds 1 2 3, CPU/MPS, 5 warmups, 20 repeats, 4 threads')
    if not args.smoke and not args.expected_torch:raise ValueError('pin the installed exact torch version with --expected-torch')
    if not args.smoke and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')!='0':raise ValueError('main sweep requires fallback disabled')
    run(args)
if __name__=='__main__':main()
