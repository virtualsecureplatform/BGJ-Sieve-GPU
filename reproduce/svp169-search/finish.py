#!/usr/bin/env python3
"""Assemble reports and launch scripts after a calibration campaign ends."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign',type=Path,required=True)
    ap.add_argument('--run-root',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--beam',type=int,default=32)
    a=ap.parse_args()
    campaign=json.loads((a.campaign/'campaign.json').read_text())
    if campaign.get('status')!='finished':
        ap.error('Campaign has not finished; preserve its active job and inspect logs')
    root=Path(__file__).resolve().parent
    pilots=a.output.with_name(a.output.name+'.pilots.json')
    subprocess.run([sys.executable,str(root/'summarize.py'),str(a.campaign),'--output',str(pilots)],check=True)
    subprocess.run([sys.executable,str(root/'tune.py'),str(a.run_root),'--evidence',str(a.evidence),
                    '--pilots',str(pilots),'--output',str(a.output),'--beam',str(a.beam)],check=True)
    for name in ('single_node.sbatch','mpi_continuation.sbatch'):
        shutil.copy2(root/name,a.output/name)
    subprocess.run([sys.executable,str(root/'verify_package.py'),str(a.output),campaign['snapshot'],'--backend','serial'],check=True)
    print('Verified launch package: '+str(a.output))
    print('No production or MPI jobs submitted.')

if __name__=='__main__': main()
