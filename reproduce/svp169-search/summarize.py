#!/usr/bin/env python3
"""Gate matched pilot results; timeouts never count as fast completed trials."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

PHASE=re.compile(r'\[PHASE-BENCH\] ranks=1 csd=(\d+) sampling_seconds=([\d.]+) sieve_seconds=([\d.]+) vectors=(\d+) sieve_rc=(-?\d+)')
RESERVE=re.compile(r'\[PHASE-RESERVE\] csd=(\d+) target_vectors=(\d+) required=(\d+) capacity=(\d+)')
QUALITY=re.compile(r'\[PHASE-QUALITY\] check_rc=(-?\d+) sampled_vectors=(\d+) mean_norm=([\d.]+) min_norm=(\d+)')


def first_norm2(path):
    text=path.read_text()
    match=re.search(r'\[\s*\[([^\]]+)\]',text)
    if not match: raise ValueError('Invalid basis first row')
    values=list(map(int,match[1].split()))
    if len(values)!=167: raise ValueError('Wrong pilot basis dimension')
    return sum(x*x for x in values)


def summarize(root):
    campaign=json.loads((root/'campaign.json').read_text())
    trials=[]
    for trial in campaign['trials']:
        row=dict(trial)
        text=(root/(trial['label']+'.log')).read_text(errors='replace')
        row['operations']=[json.loads(line.split(' ',1)[1]) for line in text.splitlines() if line.startswith('[BKZ-TIMING] ')]
        reservation=RESERVE.search(text)
        if reservation:
            row['reservation']=dict(csd=int(reservation[1]),target_vectors=int(reservation[2]),
                                    required=int(reservation[3]),capacity=int(reservation[4]))
            row['allocation_valid']=trial['status']=='completed' and int(reservation[4])>=int(reservation[3])
        m=PHASE.search(text);q=QUALITY.search(text)
        if m and q and trial['status']=='completed':
            row.update(csd=int(m[1]),sampling_seconds=float(m[2]),sieve_seconds=float(m[3]),vectors=int(m[4]),
                       valid=int(m[5])>=-1 and int(q[1])==0 and int(q[2])>0,
                       mean_norm=float(q[3]),min_norm=int(q[4]))
        if trial['label'].startswith('pump') and trial['status']=='completed':
            row['norm2']=first_norm2(root/trial['label']/'output.basis')
            gso_path=root/trial['label']/'output.gso'
            row['gso']=list(map(float,gso_path.read_text().split())) if gso_path.exists() else []
            row['valid']=trial.get('determinant_valid',False) and len(row['gso'])==167 and all(math.isfinite(x) for x in row['gso'])
        trials.append(row)
    indexed={t['label']:t for t in trials}
    gates={}
    for csd in (128,133,138):
        ratios=[];qualities=[]
        for pair in range(2):
            baseline=indexed.get('phase%d-pair%d-r32'%(csd,pair),{})
            candidate=indexed.get('phase%d-pair%d-r16'%(csd,pair),{})
            if not baseline.get('valid') or not candidate.get('valid'): continue
            ratios.append(candidate['sieve_seconds']/baseline['sieve_seconds'])
            qualities.append(candidate['vectors']>=.99*baseline['vectors'] and
                             candidate['mean_norm']<=1.05*baseline['mean_norm'] and candidate['min_norm']<=1.05*baseline['min_norm'])
        gates[str(csd)]=dict(pairs=len(ratios),ratios=ratios,
            passed=len(ratios)==2 and all(qualities) and statistics.median(ratios)<=.9)
    pump_gates={}
    for bsd in (120,128):
        ratios=[];qualities=[]
        for pair in range(2):
            baseline=indexed.get('pump%d-pair%d-skip0'%(bsd,pair),{})
            candidate=indexed.get('pump%d-pair%d-skip1'%(bsd,pair),{})
            if not baseline.get('valid') or not candidate.get('valid'):continue
            ratios.append(candidate['elapsed_seconds']/baseline['elapsed_seconds'])
            # Exact first vector norm cannot establish full profile equivalence;
            # the launch package also retains both bases for GSO comparisons.
            rmse=math.sqrt(statistics.mean((x-y)**2 for x,y in zip(candidate['gso'],baseline['gso'])))
            qualities.append(candidate['norm2']<=1.01*baseline['norm2'] and rmse<=.02 and
                             abs(sum(candidate['gso'])-sum(baseline['gso']))<1e-7)
        pump_gates[str(bsd)]=dict(pairs=len(ratios),ratios=ratios,
            passed=len(ratios)==2 and all(qualities) and statistics.median(ratios)<=.9)
    hbm_valid=all(indexed.get('hbm-'+mode,{}).get('status')=='completed' for mode in ('generous','spill'))
    reducer_pass=all(g['passed'] for g in gates.values())
    code_pass=hbm_valid and all(g['passed'] for g in pump_gates.values())
    full_pump_valid=any(all(indexed.get('pump%d-pair%d-skip%d'%(b,p,c),{}).get('valid')
                            for p in range(2) for c in (0,1)) for b in (120,128))
    native_valid=all(indexed.get('native-preflight%d'%d,{}).get('native_bucket_validated',False) for d in (100,112))
    launch_ready=native_valid and campaign.get('status')=='finished' and hbm_valid and full_pump_valid and indexed.get('smoke-phase60',{}).get('valid',False)
    return dict(job_id=campaign['job_id'],snapshot=campaign.get('snapshot'),binaries=campaign.get('binaries',{}),
        serial_launch_ready=launch_ready,native_bucket_preflight_passed=native_valid,reserve_checks={t['label']:t['reservation'] for t in trials if t.get('allocation_valid')},phase_gates=gates,pump_gates=pump_gates,hbm_regressions_passed=hbm_valid,
        reducer_candidate_passed=reducer_pass,code_candidate_passed=code_pass,
        production_settings=dict(HD_GPU_NATIVE_BWC=1,HD_GPU_NATIVE_BWC_P2P=1,HD_HBM_BWC_MIN_CSD=100,
                                 HD_REQUIRE_GPU_NATIVE_BWC=1,HD_BGJ2_REDUCER_THREADS=16 if reducer_pass else 32,
                                 HD_SKIP_EMPTY_HBM_FLUSH=0),
        production_runtime_multiplier=1.,schedule_quality_validated=False,
        code_promotion_requires='Matched full-GSO comparison and high-dimension validation; keep experimental switch off until covered.',
        unmeasured_dimensions=[d for d in (128,133,138,143,144,145,146,147) if not gates.get(str(d),{}).get('pairs')],trials=trials)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    report=summarize(a.run)
    with a.output.open('x') as out:json.dump(report,out,indent=2);out.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='trials'},indent=2))

if __name__=='__main__': main()
