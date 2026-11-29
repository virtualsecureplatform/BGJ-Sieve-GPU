#!/usr/bin/env python3
"""Poll Slurm every 15 minutes and summarize the completed pump pair."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

job, directory = sys.argv[1:]
root = Path(directory)
terminal = ('COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'NODE_FAIL',
            'OUT_OF_MEMORY', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE')
while True:
    result = subprocess.run(['sacct', '-X', '-n', '-P', '-j', job, '--format=State'],
                            stdout=subprocess.PIPE, universal_newlines=True)
    state = result.stdout.strip().split('|')[0]
    if result.returncode == 0 and state.startswith(terminal):
        break
    time.sleep(900)

trials = {}
profiles = {}
for workers in (32, 48):
    path = root / ('r%d' % workers)
    row = {}
    for name in ('wall-seconds', 'exit-code'):
        file = path / ('pump.' + name)
        row[name] = int(file.read_text()) if file.exists() else None
    if row['exit-code'] == 0 and (path / 'output.gso').exists():
        profile = list(map(float, (path / 'output.gso').read_text().split()))
        first = re.search(r'\[\s*\[([^\]]+)\]', (path / 'output.basis').read_text())
        if len(profile) == 167 and all(map(math.isfinite, profile)) and first:
            profiles[workers] = profile
            row['first_norm2'] = sum(int(x)**2 for x in first[1].split())
    trials[workers] = row

report = dict(job=job, state=state, trials=trials)
if len(profiles) == 2 and state == 'COMPLETED':
    report['speedup_32_over_48'] = trials[32]['wall-seconds'] / trials[48]['wall-seconds']
    report['log_gso_rmse'] = math.sqrt(sum(
        (a-b)**2 for a,b in zip(profiles[32], profiles[48])) / 167)
root.mkdir(parents=True, exist_ok=True)
temp = root / 'full-pair-report.tmp'
temp.write_text(json.dumps(report, indent=2) + '\n')
temp.replace(root / 'full-pair-report.json')
print(json.dumps(report, indent=2))
