#!/usr/bin/env python3
"""Extract measured pump costs and exact GSO transitions from a prior run."""
import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_log(text):
    pumps=[]
    current=None
    for line in text.splitlines():
        if line.startswith('running:') and '--BSD ' in line:
            if current is not None:
                pumps.append(current)
            current=dict(bsd=int(re.search(r'--BSD (\d+)',line)[1]),
                         start=int(re.search(r'--STI (\d+)',line)[1]),events=[],operations=[])
        if current is None:
            continue
        if line.startswith('pump time ='):
            current['seconds']=float(re.search(r'pump time = ([\d.]+)',line)[1])
        if line.startswith('checkpoint first-vector norm2:'):
            current['norm2']=int(line.split(':')[1].split()[0])
        if line.startswith('[rss]'):
            m=re.search(r'epoch_ms=(\d+) phase=(\S+) csd=(-?\d+)',line)
            if m:
                current['events'].append(dict(ms=int(m[1]),phase=m[2],csd=int(m[3])))
        if line.startswith('[BKZ-TIMING] '):
            current['operations'].append(json.loads(line.split(' ',1)[1]))
    if current is not None:
        pumps.append(current)
    phases=[]
    for number,pump in enumerate(pumps):
        events=pump.pop('events')
        maximum=max((x['csd'] for x in events),default=-1)
        descending=False
        for before,after in zip(events,events[1:]):
            if after['csd']<before['csd'] and before['csd']==maximum:
                descending=True
            if before['phase']=='reducer_buffers_ready' and after['phase']=='sieve_workers_done' and before['csd']==after['csd']:
                phases.append(dict(pump=number,bsd=pump['bsd'],start=pump['start'],csd=before['csd'],
                                   direction='down' if descending else 'up',seconds=(after['ms']-before['ms'])/1000))
    return pumps,phases


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log',required=True,type=Path)
    ap.add_argument('--seed-root',required=True,type=Path)
    ap.add_argument('--dump-gso',required=True,type=Path)
    ap.add_argument('--container',required=True,type=Path)
    ap.add_argument('--bind',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    pumps,phases=parse_log(args.log.read_text())
    checkpoints=list((args.seed_root/'scheduled-bkz/bkz-checkpoints').glob('*/stage-*.basis'))
    by_stage={int(re.search(r'stage-(\d+)',p.name)[1]):p for p in checkpoints}
    n=167
    initial=list(map(float,(args.seed_root/'potlll.gso').read_text().split()))
    transitions=[]
    previous=initial
    for i,pump in enumerate(pumps):
        if 'seconds' not in pump or 'norm2' not in pump:
            continue
        if i+1<len(pumps) and pumps[i+1]['bsd']==pump['bsd']:
            continue
        checkpoint=by_stage[i+1]
        result=subprocess.run(['apptainer','exec','--bind',str(args.bind),str(args.container),
                               str(args.dump_gso),str(checkpoint)],check=True,stdout=subprocess.PIPE,universal_newlines=True)
        profile=list(map(float,result.stdout.split()))
        if len(profile)!=n or not all(math.isfinite(x) for x in profile) or abs(sum(profile)-sum(initial))>1e-7:
            raise ValueError('Invalid exact checkpoint GSO: '+str(checkpoint))
        if abs(math.exp(2*profile[0])/pump['norm2']-1)>1e-7:
            raise ValueError('Checkpoint/log first-vector mismatch')
        transitions.append(dict(bsd=pump['bsd'],jump=9,before=previous,after=profile,
                                checkpoint=str(checkpoint),sha256=digest(checkpoint)))
        previous=profile
    tours=[]
    for transition in transitions:
        b=transition['bsd']
        matched=[p for p in pumps if p['bsd']==b and 'seconds' in p]
        tours.append(dict(bsd=b,seconds=sum(p['seconds'] for p in matched),pumps=len(matched),norm2=matched[-1]['norm2']))
    report=dict(dimension=n,log=str(args.log),log_sha256=digest(args.log),pumps=pumps,phases=phases,
                tours=tours,transitions=transitions,caveat='Historical pump clocks exclude outer process startup. RSS event intervals are host wall times, not exclusive kernel timers.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as out:
        json.dump(report,out,indent=2);out.write('\n')
    print(json.dumps(dict(output=str(args.output),tours=tours),indent=2))

if __name__=='__main__': main()
