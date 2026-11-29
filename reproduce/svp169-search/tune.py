#!/usr/bin/env python3
"""Calibrate saved GSO transitions and compare bounded progressive BKZ schedules.

This command performs no reduction and submits no jobs. Runtime uncertainty and
unmeasured MPI continuation are explicit; absent completed pilots the executable
selection remains the original control schedule.
"""
import argparse
import ast
import contextlib
import copy
import hashlib
import functools
import io
import json
import math
from pathlib import Path
import statistics

RECORD_NORM2 = 11659244
TARGET_NORM2 = RECORD_NORM2 - 1
PREFIX = [(b, 9) for b in (60, 80, 100, 112, 120, 128)]
CONTROL = PREFIX + [(138, 9), (143, 9)]
DIMENSIONS = (132, 134, 136, 138, 140, 142, 143)
JUMPS = (9, 6, 3, 1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_simulator(path):
    node = next(x for x in ast.parse(path.read_text()).body
                if isinstance(x, ast.FunctionDef) and x.name == 'pnjBKZ_simulator')
    ns = dict(copy=copy, math=math, log=math.log, sqrt=math.sqrt, lgamma=math.lgamma, pi=math.pi)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
    return ns['pnjBKZ_simulator']


def validate_profile(profile, dimension=None, logdet=None):
    if len(profile) < 46 or (dimension is not None and len(profile) != dimension):
        raise ValueError('Wrong GSO profile dimension')
    if not all(math.isfinite(v) for v in profile):
        raise ValueError('Non-finite log GSO length')
    if logdet is not None and abs(sum(profile)-logdet) > 1e-7:
        raise ValueError('Simulator determinant drift')


def slope(profile):
    centre = (len(profile)-1)/2
    return sum((i-centre)*v for i,v in enumerate(profile))/sum((i-centre)**2 for i in range(len(profile)))


def effective_beta(profile, bsd, offset=0):
    bonus = max(0, int(math.log(math.sqrt(4/3))/max(-slope(profile)/2, 1e-9)))
    # beta=n degenerates in the reference tail model. Never exceed n-1.
    return min(len(profile)-1, max(46, bsd+bonus+offset))


def advance(profile, bsd, jump, simulator, offset=0):
    return list(_advance_cached(tuple(profile),bsd,jump,simulator,offset))


@functools.lru_cache(maxsize=16384)
def _advance_cached(profile, bsd, jump, simulator, offset):
    validate_profile(profile)
    if not 40 <= bsd < len(profile) or jump < 1:
        raise ValueError('Invalid BSD/jump')
    beta = effective_beta(profile, bsd, offset)
    with contextlib.redirect_stdout(io.StringIO()):
        result = simulator(profile, beta, 1, len(profile), jump)
    validate_profile(result, len(profile), sum(profile))
    return tuple(result)


def profile_error(predicted, actual):
    return dict(log_gso_rmse=math.sqrt(statistics.mean((p-a)**2 for p,a in zip(predicted,actual))),
                first_norm_relative_error=math.expm1(predicted[0]-actual[0]))


def calibrate(evidence, simulator):
    transitions = evidence['transitions']
    train = [t for t in transitions if t['bsd'] in (120,128,138)]
    holdout = [t for t in transitions if t['bsd']==143]
    if len(train)!=3 or len(holdout)!=1:
        raise ValueError('Require training tours 120/128/138 and held-out tour 143')
    fits=[]
    for offset in range(-3,4):
        errors=[profile_error(advance(t['before'],t['bsd'],t['jump'],simulator,offset),t['after']) for t in train]
        fits.append(dict(offset=offset,training_rmse=statistics.mean(e['log_gso_rmse'] for e in errors)))
    fit=min(fits,key=lambda x:(x['training_rmse'],abs(x['offset']),x['offset']))
    t=holdout[0]
    held={str(o):profile_error(advance(t['before'],t['bsd'],t['jump'],simulator,o),t['after'])
          for o in {0,fit['offset']}}
    accepted=held[str(fit['offset'])]['log_gso_rmse'] <= held['0']['log_gso_rmse']
    chosen=fit['offset'] if accepted else 0
    residuals=[]
    for t in transitions:
        p=advance(t['before'],t['bsd'],t['jump'],simulator,chosen)
        residuals.append(dict(bsd=t['bsd'],**profile_error(p,t['after'])))
    return dict(offset=chosen,training_fits=fits,training_best=fit,holdout=held,
                fitted_mapping_accepted=accepted,residuals=residuals,
                sensitivity_offsets=sorted({max(-3,chosen-1),chosen,min(3,chosen+1)}))


def pump_starts(n, bsd, jump):
    if not 40 <= bsd < n or jump<1:
        raise ValueError('Invalid pump dimensions')
    # The C++ loop executes the first index satisfying index+BSD+2 >= n.
    return list(range(0, jump*max(0,math.ceil((n-bsd-2)/jump))+1,jump))


def schedule(actions, dimension=169, name='svp169-seed52-progressive'):
    stages=[]
    for b,j in actions:
        starts=pump_starts(dimension,b,j)
        for k,start in enumerate(starts):
            stage=dict(sieve_dimension=b,d4f=min(26,dimension-b),jump=j,start_index=start)
            if k+1<len(starts): stage['stop_index']=starts[k+1]
            stages.append(stage)
    return dict(name=name,target_norm2=TARGET_NORM2,defaults=dict(tours=1,dual_hash_ratio=0),stages=stages)


def log_interpolate(points, x):
    ordered=sorted(points)
    if len(ordered)<2 or any(points[k]<=0 for k in ordered):
        raise ValueError('Need two positive runtime anchors')
    lo,hi=ordered[:2] if x<=ordered[0] else ordered[-2:]
    for a,b in zip(ordered,ordered[1:]):
        if a<=x<=b:
            lo,hi=a,b;break
    return math.exp(math.log(points[lo])+(x-lo)/(hi-lo)*math.log(points[hi]/points[lo]))


class RuntimeModel:
    def __init__(self,evidence,pilots=None):
        self.evidence=evidence
        self.per_pump={t['bsd']:t['seconds']/t['pumps'] for t in evidence['tours']}
        self.phases={}
        for direction in ('up','down'):
            groups={}
            for p in evidence['phases']:
                if p['direction']==direction and p['seconds']>0:
                    groups.setdefault(p['csd'],[]).append(p['seconds'])
            self.phases[direction]={k:statistics.median(v) for k,v in groups.items()}
        overhead={}
        for number,pump in enumerate(evidence['pumps']):
            if 'seconds' not in pump: continue
            active=sum(p['seconds'] for p in evidence['phases'] if p['pump']==number)
            overhead.setdefault(pump['bsd'],[]).append(max(.001,pump['seconds']-active))
        self.overhead={b:statistics.median(v) for b,v in overhead.items()}
        self.pilots=pilots or {}
        self.multiplier=self.pilots.get('production_runtime_multiplier',1.)

    @functools.lru_cache(maxsize=256)
    def tour(self,bsd,jump,mpi=False):
        # Tail pumps often truncate their maximum CSD; preserve their actual
        # contexts rather than scaling tour time simply by 9/jump.
        sizes=[min(bsd,169-i-1) for i in pump_starts(169,bsd,jump)]
        seconds=0.
        for size in sizes:
            active=0.
            for direction,dimensions in (
                    ('up',range(min(100,size),size+1)),
                    ('down',range(60,size))):
                active+=sum(log_interpolate(self.phases[direction],d) for d in dimensions)
            seconds+=active+log_interpolate(self.overhead,max(60,size))
        seconds*=self.multiplier
        if mpi:
            # No multi-node performance claim: this is a scenario interval
            # around single-node work extrapolation, never labelled measured.
            return [seconds*.5,seconds*2.]
        return [seconds*.7,seconds*1.4]


def simulate_actions(initial,actions,simulator,offset):
    p=list(initial)
    for b,j in actions:
        p=advance(p,b,j,simulator,offset)
    return p


def evaluate(initial,actions,simulator,offsets,runtime):
    serial=[0.,0.]
    for b,j in actions:
        bounds=runtime.tour(b,j)
        serial=[x+y for x,y in zip(serial,bounds)]
    scenarios=[]
    terminal_profiles=[]
    for offset in offsets:
        p=simulate_actions(initial,actions,simulator,offset)
        terminal_profiles.append(p)
        continuation=[]
        mpi=[0.,0.]
        for b in range(144,148):
            beta=effective_beta(p,b,offset)
            p=advance(p,b,9,simulator,offset)
            bounds=runtime.tour(b,9,mpi=True)
            mpi=[x+y for x,y in zip(mpi,bounds)]
            norm=math.exp(p[0])
            continuation.append(dict(bsd=b,effective_beta=beta,predicted_norm=norm))
            if 2*p[0]<math.log(RECORD_NORM2): break
        success=2*p[0]<math.log(RECORD_NORM2)
        scenarios.append(dict(offset=offset,predicted_crossing=success,continuation=continuation,
                              mpi_seconds_range=mpi,total_seconds_range=[x+y for x,y in zip(serial,mpi)]))
    return dict(actions=actions,preprocessing_seconds_range=serial,scenarios=scenarios,
                predicted_bsd143_norms=[math.exp(p[0]) for p in terminal_profiles],
                robust_crossing=all(s['predicted_crossing'] for s in scenarios),
                pessimistic_seconds=max(s['total_seconds_range'][1] for s in scenarios))


def search(initial,simulator,calibration,runtime,beam_width=32):
    offset=calibration['offset']
    prefix=simulate_actions(initial,PREFIX,simulator,offset)
    candidates={tuple(CONTROL)}
    beam=[([],prefix,0.)]
    for depth in range(8):
        expanded=[]
        for actions,p,h in beam:
            for b in DIMENSIONS:
                if actions and (b<actions[-1][0] or sum(x[0]==b for x in actions)>=2): continue
                for j in JUMPS:
                    q=advance(p,b,j,simulator,offset)
                    aa=actions+[(b,j)]
                    hh=h+sum(runtime.tour(b,j))/2
                    if b==143:
                        candidates.add(tuple(PREFIX+aa))
                        if sum(x[0]==143 for x in aa)<2 and depth<7:
                            # Explicitly retain a second terminal tour candidate.
                            for jj in JUMPS: candidates.add(tuple(PREFIX+aa+[(143,jj)]))
                    else:
                        expanded.append((aa,q,hh))
        # Beam pruning uses cost and leading-profile quality; final ranking
        # always evaluates the full continuation and uncertainty scenarios.
        beam=sorted(expanded,key=lambda x:x[2]+3600000*max(0,math.exp(x[1][0])/3500-1))[:beam_width]
    reports=[evaluate(initial,list(actions),simulator,calibration['sensitivity_offsets'],runtime)
             for actions in sorted(candidates)]
    reports.sort(key=lambda r:(not r['robust_crossing'],r['pessimistic_seconds'],r['actions']))
    baseline=next(r for r in reports if r['actions']==CONTROL)
    best=reports[0]
    # A predicted win is not empirical evidence of a schedule improvement.
    # Explicit pilot schedule-quality coverage is required to change control.
    robust_advantage=best['robust_crossing'] and all(
        b['total_seconds_range'][1] < c['total_seconds_range'][0]
        for b,c in zip(best['scenarios'],baseline['scenarios']))
    validated=runtime.pilots.get('schedule_quality_validated',False)
    selected=best if robust_advantage and validated else baseline
    return reports,baseline,best,selected,robust_advantage


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_root',type=Path)
    ap.add_argument('--evidence',required=True,type=Path)
    ap.add_argument('--pilots',type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--beam',type=int,default=32)
    a=ap.parse_args()
    if a.beam<1: ap.error('beam must be positive')
    profile_path=a.run_root/'seed-52/potlll.gso'
    initial=list(map(float,profile_path.read_text().split()))
    validate_profile(initial,169)
    simulator_path=a.run_root/'reference-simulator.py'
    sim=load_simulator(simulator_path)
    evidence=json.loads(a.evidence.read_text())
    pilots=json.loads(a.pilots.read_text()) if a.pilots else {}
    calibration=calibrate(evidence,sim)
    runtime=RuntimeModel(evidence,pilots)
    reports,baseline,best,selected,advantage=search(initial,sim,calibration,runtime,a.beam)
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='control retained' if selected is baseline else 'validated candidate selected',
                dimension=169,seed=52,target_norm2=TARGET_NORM2,
                inputs={str(p):digest(p) for p in ([profile_path,simulator_path,a.evidence]+([a.pilots] if a.pilots else []))},
                calibration=calibration,baseline=baseline,best_predicted=best,selected=selected,
                robust_advantage=advantage,pilots=pilots,candidates=reports[:50],
                runtime_model=dict(historical_per_pump_seconds=runtime.per_pump,
                    historical_phase_seconds_by_csd=runtime.phases,
                    historical_overhead_seconds=runtime.overhead,
                    unmeasured_dimensions=[144,145,146,147],
                    caveat='Sensitivity bounds, not statistical confidence intervals. MPI is unmeasured work extrapolation. Profile-dependent runtime remains unvalidated.'),
                selection_reason='Require non-overlapping cost ranges and matched schedule-quality validation; otherwise retain original control.')
    (a.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,actions in [('selected',selected['actions']),('candidate',best['actions']),('baseline',CONTROL)]:
        (a.output/(name+'.schedule.json')).write_text(json.dumps(schedule(actions,name='svp169-seed52-'+name),indent=2)+'\n')
    continuation=schedule([(b,9) for b in range(144,148)],name='svp169-seed52-mpi-continuation')
    (a.output/'mpi.schedule.json').write_text(json.dumps(continuation,indent=2)+'\n')
    lines=["SVP-169 seed-52 progressive BKZ tuning", "", "Selection: "+report['status'],
           "Strict squared-norm target: %d"%TARGET_NORM2,
           "Selected actions: "+str(selected['actions']),
           "Best predicted actions: "+str(best['actions']),
           "Calibrated effective-beta offset: %d"%calibration['offset'],
           "", "Held-out BSD-143 errors:",json.dumps(calibration['holdout'],indent=2),
           "", "Historical measured pump hours (SVP-167):"]
    lines += ["BSD %d: %.3f hours"%(t['bsd'],t['seconds']/3600) for t in evidence['tours']]
    for label,item in [('Control',baseline),('Best prediction',best)]:
        lines += ["",label+" preprocessing sensitivity hours: "+str([round(x/3600,2) for x in item['preprocessing_seconds_range']])]
        for scenario in item['scenarios']:
            lines += ["offset %d: modeled total hours %s; predicted crossing %s"%(
                scenario['offset'],[round(x/3600,2) for x in scenario['total_seconds_range']],scenario['predicted_crossing'])]
    lines += ["", "MPI BSD 144-147 costs are extrapolated, not measured.",
              "Bounds are sensitivity scenarios, not statistical confidence intervals.",
              "No predicted profile certifies a challenge vector.",
              "Serial launch ready: "+str(pilots.get('serial_launch_ready',False)),
              "Experimental empty-HBM-flush switch remains off in production."]
    (a.output/'comparison.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(a.output),status=report['status'],calibration_offset=calibration['offset'],
                         selected_actions=selected['actions'],best_predicted_actions=best['actions']),indent=2))

if __name__=='__main__': main()
