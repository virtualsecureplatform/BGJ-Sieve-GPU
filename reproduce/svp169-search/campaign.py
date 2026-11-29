#!/usr/bin/env python3
"""Run paired pilots inside one allocation with a hard cumulative wall budget."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase_pair_budget(observed_seconds):
    """Equal trial caps and enough room to finish both sides of a pair."""
    if not observed_seconds:
        return 7200
    return min(7200,max(3600,int(max(observed_seconds)*1.25)+60))


def native_preflight_valid(text):
    counts=re.findall(r'\[GPU-BWC\] buckets direct (\d+), host fallback (\d+), exact entries (\d+), overflow (\d+)',text)
    return bool(counts) and '[GPU-BWC] enabled:' in text and '(verified)' in text and any(
        int(direct)>0 and int(entries)>0 for direct,_,entries,_ in counts) and all(
        int(fallback)==0 and int(overflow)==0 for _,fallback,_,overflow in counts)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot','run','container','base'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--started',type=float,required=True)
    ap.add_argument('--budget-seconds',type=int,default=43200)
    a=ap.parse_args()
    if not 600 <= a.budget_seconds <= 43200: ap.error('Invalid cumulative budget')
    end=a.started+a.budget_seconds-100
    if not os.environ.get('SLURM_JOB_ID'):
        ap.error('GPU pilots require a Slurm allocation')
    manifest=json.loads((a.snapshot/'manifest.json').read_text())
    for name,expected in manifest['files'].items():
        if sha(a.snapshot/name)!=expected:
            raise ValueError('Snapshot content changed: '+name)
    seed=a.base/'runs/svp167-search/potlll-simulation-8744618/seed-38'
    root=seed/'scheduled-bkz/bkz-checkpoints'
    def checkpoint(stage):
        paths=list(root.glob('*/stage-%03d-*.basis'%stage))
        if len(paths)!=1: raise ValueError('Ambiguous/missing checkpoint %d'%stage)
        return paths[0]
    basis=checkpoint(52)
    pump_basis=checkpoint(40)
    binaries={str(p.relative_to(a.snapshot)):sha(p) for p in
              (a.snapshot/'app/hd_sieve',a.snapshot/'app/hd_phase_bench',a.snapshot/'app/test_hbm_writeback')}
    (a.snapshot/'binaries.json').write_text(json.dumps(binaries,indent=2)+'\n')
    report=dict(coverage_plan='native-bucket-preflight-complete-pumps-first',budget_seconds=a.budget_seconds,started=a.started,job_id=os.environ['SLURM_JOB_ID'],snapshot=str(a.snapshot),binaries=binaries,
                sources={str(p):sha(p) for p in (basis,pump_basis,seed/'input.raw')},trials=[])
    def save():
        report['elapsed_seconds']=time.time()-a.started
        tmp=a.run/'campaign.json.tmp'
        tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(a.run/'campaign.json')
    def run_trial(label,args,env,deadline,timeout,cwd=None):
        remaining=min(deadline-time.time(),end-time.time())
        if remaining<60:
            return None
        cap=max(1,min(timeout,remaining-30))
        start=time.time()
        child_env=dict(os.environ,**{'APPTAINERENV_'+k:str(v) for k,v in env.items()})
        effective={k[len('APPTAINERENV_'):]:v for k,v in child_env.items() if k.startswith('APPTAINERENV_HD_')}
        entry=dict(label=label,args=list(map(str,args)),timeout_seconds=cap,
                   environment=effective,started=start,status='running')
        report['trials'].append(entry);save()
        with (a.run/(label+'.log')).open('w') as log:
            process=subprocess.Popen(['apptainer','exec','--cleanenv','--nv','--bind',str(a.base),str(a.container)]+list(map(str,args)),
                                     cwd=cwd,env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                rc=process.wait(timeout=cap)
                entry['status']='completed' if rc==0 else 'failed'
                entry['returncode']=rc
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
                entry['status']='timeout'
        entry['elapsed_seconds']=time.time()-start;save()
        print(label,entry['status'],round(entry['elapsed_seconds'],2),flush=True)
        return entry
    phase=a.snapshot/'app/hd_phase_bench'
    solver=a.snapshot/'app/hd_sieve'
    smoke=run_trial('smoke-phase60',[phase,basis,60,a.run/'smoke-phase60'],
                    dict(HD_BGJ2_REDUCER_THREADS=32,HD_SIEVE_SEED=1234),a.started+7200,600)
    if not smoke or smoke['status']!='completed':
        raise RuntimeError('Small real-pool validation failed; inspect smoke log')
    # Exercise the HBM ownership guard and existing durable serializer on GPU.
    regression=a.snapshot/'app/test_hbm_writeback'
    for mode,gb in [('generous','0.25'),('spill','0.01')]:
        work=a.run/('hbm-'+mode);work.mkdir()
        for kind in ('.pool','.bucket','.sol','.uid'):
            for d in (0,1): (work/kind/str(d)).mkdir(parents=True)
        test_basis=a.base/'runs/svp169-search/potlll-simulation-20261105-184254/seed-52/potlll.basis'
        entry=run_trial('hbm-'+mode,[regression,test_basis,mode],
            dict(HD_HBM_PWC_WRITEBACK=1,HD_HBM_PWC_GB=gb,HD_HBM_PWC_MIN_CSD=40),
            a.started+7200,600,cwd=work)
        if not entry or entry['status']!='completed':
            raise RuntimeError('HBM ownership/durability regression failed')
    # Verify actual pinned capacity at the dimensions that failed or were
    # never reached. This is allocation validation, not a sieve timing trial.
    for csd in (133,138):
        label='reserve%d'%csd
        entry=run_trial(label,[phase,basis,csd,a.run/label],
            dict(HD_PHASE_BENCH_RESERVE_ONLY=1,HD_FAIL_ON_SPILL=1),end,600)
        if not entry or entry['status']!='completed':
            raise RuntimeError('Pre-sampling arena validation failed: '+label)
    # Exercise both one- and two-level GPU bucket paths before paying the
    # ~23-minute CSD128 sampling cost. Keep the no-spill guard enabled and
    # sample exact GPU materialization against the host implementation.
    for csd in (100,112):
        label='native-preflight%d'%csd
        entry=run_trial(label,[phase,basis,csd,a.run/label],
            dict(HD_BGJ2_REDUCER_THREADS=32,HD_SIEVE_SEED=1234,
                 HD_FAIL_ON_SPILL=1,HD_GPU_NATIVE_BWC_VERIFY=64),end,900)
        text=(a.run/(label+'.log')).read_text(errors='replace') if entry else ''
        if not entry or entry['status']!='completed' or not native_preflight_valid(text):
            raise RuntimeError('GPU-native bucket preflight did not pass: '+label)
        entry['native_bucket_validated']=True;save()
    # Prioritize complete paired pumps over another series of cold-phase
    # timeouts. Their durable bases and GSO profiles are the launch gate.
    pump_timeout=False
    for bsd in (120,):
        for pair in range(2):
            for reducers in ((32,16) if pair==0 else (16,32)):
                if pump_timeout: break
                label='pump%d-pair%d-skip%d'%(bsd,pair,int(reducers==16))
                work=a.run/label
                work.mkdir()
                for kind in ('.pool','.bucket','.sol','.uid'):
                    for d in (0,1): (work/kind/str(d)).mkdir(parents=True)
                (work/'input.basis').write_bytes(pump_basis.read_bytes())
                entry=run_trial(label,[solver,'--input','input.basis','--task','bkz','--BSD',bsd,
                    '--D4F',26,'--JUMP',9,'--BDH',0,'--STI',0,'--STOP_INDEX',9,'--output','output.basis'],
                    dict(HD_BGJ2_REDUCER_THREADS=32,HD_SIEVE_SEED=1234+pair,
                         HD_HBM_PWC_WRITEBACK=1,HD_SKIP_EMPTY_HBM_FLUSH=int(reducers==16),HD_PUMP_VALIDATE_POOL=1),end,3600,cwd=work)
                if entry and entry['status']=='completed':
                    verify=subprocess.run(['python3',str(a.snapshot/'tools/check_basis_det_mod.py'),str(seed/'input.raw'),str(work/'output.basis')],
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,timeout=60)
                    (a.run/(label+'.det-check.txt')).write_text(verify.stdout)
                    entry['determinant_valid']=verify.returncode==0
                    dumper=a.base/'runs/svp169-search/potlll-simulation-20261105-184254/dump_gso'
                    gso=subprocess.run(['apptainer','exec','--bind',str(a.base),str(a.container),str(dumper),str(work/'output.basis')],
                        check=True,stdout=subprocess.PIPE,universal_newlines=True,timeout=60)
                    (work/'output.gso').write_text(gso.stdout)
                    save()
                    if verify.returncode: raise RuntimeError('Pilot determinant verification failed')
                elif entry and entry['status']=='failed':
                    raise RuntimeError('Complete pump failed: '+label)
                elif entry and entry['status']=='timeout':
                    pump_timeout=True
                    report['pump_stop_reason']='First full-pump timeout; do not repeat the same bound'
                    save()
    # Allow up to two hours per cold CSD128 trial, including its measured
    # ~23-minute sampling cost. Start only pairs for which both cases fit.
    # A timeout ends this group instead of consuming the budget on repeats.
    phase_durations=[]
    for pair in range(2):
        available=end-time.time()
        estimate=min(phase_pair_budget(phase_durations),int((available-120)//2))
        minimum=5400 if not phase_durations else phase_pair_budget(phase_durations)
        if estimate<minimum:
            report['phase_stop_reason']='Insufficient time for a complete matched pair'
            save();break
        stop=False
        for reducers in ((32,16) if pair==0 else (16,32)):
            label='phase128-pair%d-r%d'%(pair,reducers)
            entry=run_trial(label,[phase,basis,128,a.run/label],
                dict(HD_BGJ2_REDUCER_THREADS=reducers,HD_SIEVE_SEED=1234+pair,HD_FAIL_ON_SPILL=1),end,estimate)
            if not entry or entry['status']=='timeout':
                report['phase_stop_reason']='Cold-phase timeout; no repeated timeout trials'
                save();stop=True;break
            if entry['status']=='failed':
                raise RuntimeError('Pilot failed; preserve scratch and investigate '+label)
            phase_durations.append(entry['elapsed_seconds'])
        if stop:break
    report['status']='finished';save()

if __name__=='__main__': main()
