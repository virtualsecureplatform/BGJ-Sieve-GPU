#!/usr/bin/env python3
"""Validate package provenance and calibration gates before an explicit launch."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(package,snapshot,backend,release=None,binary=None):
    report=json.loads((package/'comparison.json').read_text())
    if report.get('target_norm2')!=11659243:
        raise ValueError('Strict record threshold missing')
    for name,expected in report['inputs'].items():
        if sha(Path(name))!=expected: raise ValueError('Input changed: '+name)
    pilots=report.get('pilots',{})
    if not pilots.get('serial_launch_ready'):
        raise ValueError('Complete pump, pool and HBM calibration gates have not passed')
    if Path(pilots['snapshot']).resolve()!=snapshot.resolve():
        raise ValueError('Calibration build differs from launch build')
    manifest=json.loads((snapshot/'manifest.json').read_text())
    for name,expected in manifest['files'].items():
        if sha(snapshot/name)!=expected: raise ValueError('Source changed: '+name)
    for name,expected in pilots['binaries'].items():
        if sha(snapshot/name)!=expected: raise ValueError('Binary changed: '+name)
    filename='selected.schedule.json' if backend=='serial' else 'mpi.schedule.json'
    plan=json.loads((package/filename).read_text())
    if plan.get('target_norm2')!=11659243 or plan.get('defaults',{}).get('dual_hash_ratio')!=0:
        raise ValueError('Invalid record target or BDH policy')
    expected=report['selected']['actions'] if backend=='serial' else [[b,9] for b in range(144,148)]
    # Compare full generated plan: changed pump coverage cannot silently pass.
    import importlib.util
    spec=importlib.util.spec_from_file_location('svp169_tune',Path(__file__).with_name('tune.py'))
    tune=importlib.util.module_from_spec(spec);spec.loader.exec_module(tune)
    canonical=tune.schedule(expected,name=plan['name'])
    if canonical!=plan: raise ValueError('Schedule differs from evaluated actions')
    if backend=='mpi':
        if release is None or binary is None:raise ValueError('MPI needs a separate validated binary and release report')
        r=json.loads(release.read_text())
        if r.get('passed') is not True or r.get('max_sieving_dimension',0)<147 or r.get('binary_sha256')!=sha(binary):
            raise ValueError('MPI release must bind this binary and validate capacity through BSD 147')
        if r.get('async_profile')!='baseline' or r.get('checkpoint_writer')!='legacy':
            raise ValueError('MPI settings differ from this continuation launcher')
    return dict(backend=backend,status='verified',job_id=pilots['job_id'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('package',type=Path);ap.add_argument('snapshot',type=Path)
    ap.add_argument('--backend',choices=('serial','mpi'),required=True)
    ap.add_argument('--mpi-release',type=Path);ap.add_argument('--mpi-binary',type=Path)
    a=ap.parse_args()
    print(json.dumps(verify(a.package,a.snapshot,a.backend,a.mpi_release,a.mpi_binary)))

if __name__=='__main__': main()
