#!/usr/bin/env python3
"""Wait for a screen using at most one Slurm query every 15 minutes."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('job')
parser.add_argument('result_dir', type=Path)
args = parser.parse_args()
while True:
    state = subprocess.run(['sacct', '-X', '-n', '-P', '-j', args.job,
                            '--format=State'], stdout=subprocess.PIPE,
                           universal_newlines=True)
    value = state.stdout.strip().split('|')[0]
    if state.returncode == 0 and value.startswith(
            ('COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'NODE_FAIL',
             'OUT_OF_MEMORY', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE')):
        break
    time.sleep(900)

cases = {}
for workers in (32, 48):
    path = args.result_dir / ('r%d' % workers)
    log = path / 'pump.log'
    content = log.read_text(errors='replace') if log.exists() else ''
    samples = [int(x) for x in re.findall(
        r'^\[sieve-progress\] csd=118 direction=down .* saturation_deficit=(\d+)$',
        content, re.M)]
    rc = path / 'pump.exit-code'
    cases[str(workers)] = dict(
        exit_code=int(rc.read_text()) if rc.exists() else None,
        samples_15s=samples,
        first_five_minutes_deficit_drop=samples[0]-samples[20] if len(samples)>20 else None)
args.result_dir.mkdir(parents=True, exist_ok=True)
report = dict(job=args.job, state=value, target='descending CSD 118', trials=cases)
output = args.result_dir / 'screen-report.json'
temp = output.with_suffix('.tmp')
temp.write_text(json.dumps(report, indent=2)+'\n')
temp.replace(output)
