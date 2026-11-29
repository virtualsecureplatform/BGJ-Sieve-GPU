#!/usr/bin/env python3
"""Snapshot the working sources and submit exactly one 12-hour calibration job."""
import argparse
import datetime
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess


def validate_local_includes(snapshot):
    """Fail before submission if any quoted C/CUDA include is absent."""
    missing=[]
    pattern=re.compile(r'^\s*#\s*include\s*"([^"\n]+)"',re.M)
    for folder in ('include','src','app','dep/phmap','dep/g6k'):
        for source in (snapshot/folder).rglob('*'):
            if not source.is_file() or source.suffix not in ('.h','.hpp','.cpp','.cu','.inc'):
                continue
            for include in pattern.findall(source.read_text(errors='replace')):
                if not (source.parent/include).is_file():
                    missing.append('%s -> %s'%(source.relative_to(snapshot),include))
    if missing:
        raise ValueError('Missing snapshot includes: '+'; '.join(missing))


def remaining_budget(previous_jobs):
    used=0
    for job in dict.fromkeys(previous_jobs):
        result=subprocess.check_output(['sacct','-j',str(job),'-X','-n','-P',
            '--format=State,ElapsedRaw'],universal_newlines=True).strip().splitlines()
        if len(result)!=1:
            raise ValueError('Cannot establish accounting for prior job '+str(job))
        state,seconds=result[0].split('|')[:2]
        if not state.startswith(('FAILED','COMPLETED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED')):
            raise ValueError('Prior job is not terminal: '+state)
        used+=int(seconds)
    # Slurm wall limits use minute resolution. Round down, never replenish
    # time consumed by earlier builds or failed trials.
    remaining=((43200-used)//60)*60
    if remaining<600:
        raise ValueError('Less than ten minutes remain in the pilot budget')
    return used,remaining


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=Path('/LARGE0/gr20116')/os.environ['USER']/'BGJ-Sieve-GPU')
    ap.add_argument('--previous-job',type=int,action='append',default=[])
    ap.add_argument('--diagnostic',action='store_true',help='Run one instrumented BKZ-120 pump')
    ap.add_argument('--screen',action='store_true',help='Fresh 65-minute allocation for two short diagnostic trials')
    ap.add_argument('--gpu-path-test',action='store_true',help='Validate exact GPU bucket writes and compare UID cache settings')
    a=ap.parse_args()
    if a.gpu_path_test and (a.screen or a.diagnostic or a.previous_job):
        ap.error('--gpu-path-test is a separate allocation')
    if a.screen and (a.diagnostic or a.previous_job):
        ap.error('--screen is a separate allocation')
    used,budget=(0,3900) if a.screen else ((0,2100) if a.gpu_path_test else remaining_budget(a.previous_job))
    repo=Path(__file__).resolve().parents[2]
    stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    snapshot=a.base/'builds'/('svp169-tuning-'+stamp)
    snapshot.mkdir()
    files=[]
    for folder in ('include','src','app','tools','tests','reproduce/svp169-search','reproduce/svp167-search','dep/phmap','dep/g6k'):
        for source in (repo/folder).rglob('*'):
            if not source.is_file() or '__pycache__' in source.parts: continue
            if source.name in ('Makefile','LICENSE') or source.suffix in ('.h','.hpp','.cpp','.cu','.inc','.py','.sbatch','.sh'):
                rel=source.relative_to(repo)
                target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,target);files.append(rel)
    validate_local_includes(snapshot)
    manifest=dict(created=stamp,source_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],universal_newlines=True).strip(),
        files={str(p):hashlib.sha256((snapshot/p).read_bytes()).hexdigest() for p in sorted(files)})
    (snapshot/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    env=dict(os.environ,TUNING_SNAPSHOT=str(snapshot),TUNING_BUDGET_SECONDS=str(budget))
    if a.screen:
        env['TUNING_PUMP_SCREEN']='1'
    launcher='diagnose_pump.sbatch' if a.diagnostic or a.screen else 'calibrate.sbatch'
    if a.gpu_path_test:
        launcher='gpu_path_test.sbatch'
    job=subprocess.check_output(['sbatch','--parsable','--time=%d'%(budget//60),'--output='+str(a.base/'logs/mpi/svp169-calibration-%j.out'),
        str(snapshot/'reproduce/svp169-search'/launcher)],env=env,universal_newlines=True).strip().split(';')[0]
    record=dict(job_id=job,snapshot=str(snapshot),allocation_seconds_limit=budget,previous_jobs=a.previous_job,previous_elapsed_seconds=used)
    (snapshot/'submission.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__': main()
