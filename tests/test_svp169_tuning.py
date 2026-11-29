import importlib.util
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'reproduce/svp169-search'/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
T=load('tune')
E=load('evidence')
S=load('summarize')
SUBMIT=load('submit_calibration')
CAMPAIGN=load('campaign')

class TuningTests(unittest.TestCase):
    def test_pump_boundaries_match_cpp_loop(self):
        for n in (167,169):
            for b in (60,120,128,138,143,147):
                for j in (1,3,6,9):
                    actual=[]
                    for index in range(0,n,j):
                        actual.append(index)
                        if index+b+2>=n:break
                    self.assertEqual(T.pump_starts(n,b,j),actual)

    def test_strict_target_and_full_width_d4f(self):
        plan=T.schedule([(143,9)])
        self.assertEqual(plan['target_norm2'],11659243)
        self.assertEqual([s['start_index'] for s in plan['stages']],[0,9,18,27])
        self.assertTrue(all(s['d4f']==26 for s in plan['stages']))
        self.assertNotIn('stop_index',plan['stages'][-1])

    def test_finite_profile_and_determinant_drift(self):
        for p in ([0.]*168+[math.nan],[0.]*168+[math.inf]):
            with self.assertRaises(ValueError):T.validate_profile(p,169)
        with self.assertRaises(ValueError):
            T.advance([0.]*169,143,9,lambda p,*args:[x+.1 for x in p])
        self.assertEqual(T.effective_beta([0.]*169,143),168)

    def test_training_requires_holdout(self):
        with self.assertRaises(ValueError):T.calibrate({'transitions':[]},None)

    def test_historical_parser_handles_up_and_down(self):
        lines=['running: solver --BSD 138 --STI 0']
        for ms,phase,csd in [(0,'reducer_buffers_ready',137),(1000,'sieve_workers_done',137),
                             (1100,'reducer_buffers_ready',138),(3100,'sieve_workers_done',138),
                             (3200,'reducer_buffers_ready',137),(4700,'sieve_workers_done',137)]:
            lines.append('[rss] epoch_ms=%d phase=%s csd=%d'%(ms,phase,csd))
        lines+=['pump time = 5.00s, dPot = 1','checkpoint first-vector norm2: 100 (target 99)']
        pumps,phases=E.parse_log('\n'.join(lines))
        self.assertEqual(pumps[0]['norm2'],100)
        self.assertEqual([p['direction'] for p in phases],['up','up','down'])
        self.assertEqual([p['seconds'] for p in phases],[1,2,1.5])

    def test_timeout_is_never_promoted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            trials=[]
            for r in (16,32):
                label='phase128-pair0-r%d'%r
                trials.append(dict(label=label,status='timeout',elapsed_seconds=1))
                (root/(label+'.log')).write_text('[PHASE-BENCH] ranks=1 csd=128 sampling_seconds=1 sieve_seconds=1 vectors=10 sieve_rc=0\n[PHASE-QUALITY] check_rc=0 sampled_vectors=10 mean_norm=1 min_norm=1\n')
            (root/'campaign.json').write_text(json.dumps(dict(job_id='test',trials=trials)))
            report=S.summarize(root)
            self.assertFalse(report['reducer_candidate_passed'])
            self.assertFalse(report['code_candidate_passed'])
            self.assertEqual(report['production_settings']['HD_SKIP_EMPTY_HBM_FLUSH'],0)

    def test_snapshot_preflight_detects_missing_transitive_header(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'include').mkdir()
            (root/'dep/phmap').mkdir(parents=True)
            (root/'include/test.h').write_text('#include "../dep/phmap/phmap.h"\n')
            (root/'dep/phmap/phmap.h').write_text('#include "phmap_base.h"\n')
            with self.assertRaisesRegex(ValueError,'phmap_base.h'):
                SUBMIT.validate_local_includes(root)
            (root/'dep/phmap/phmap_base.h').write_text('// complete dependency\n')
            SUBMIT.validate_local_includes(root)

    def test_retry_budget_subtracts_failed_job_and_rounds_down(self):
        from unittest import mock
        with mock.patch.object(SUBMIT.subprocess,'check_output',return_value='FAILED|15|\n'):
            self.assertEqual(SUBMIT.remaining_budget([311700,311700]),(15,43140))

    def test_retry_rejects_live_previous_job(self):
        from unittest import mock
        with mock.patch.object(SUBMIT.subprocess,'check_output',return_value='RUNNING|15|\n'):
            with self.assertRaisesRegex(ValueError,'not terminal'):
                SUBMIT.remaining_budget([311700])

    def test_sampling_arena_regression(self):
        with tempfile.TemporaryDirectory() as d:
            binary=Path(d)/'sampling-arena'
            subprocess.run(['g++','-std=c++11','-O2',str(ROOT/'tests/test_sampling_arena.cpp'),'-o',str(binary)],check=True)
            subprocess.run([str(binary)],check=True,stdout=subprocess.PIPE)

    def test_retry_budget_includes_all_used_allocation_time(self):
        from unittest import mock
        with mock.patch.object(SUBMIT.subprocess,'check_output',side_effect=['FAILED|15|\n','FAILED|15791|\n']):
            self.assertEqual(SUBMIT.remaining_budget([311700,312377]),(15806,27360))

    def test_cold_phase_pair_timeouts_cover_sampling_and_remain_bounded(self):
        self.assertEqual(CAMPAIGN.phase_pair_budget([]),7200)
        self.assertEqual(CAMPAIGN.phase_pair_budget([1800,1700]),3600)
        self.assertEqual(CAMPAIGN.phase_pair_budget([5400,5200]),6810)
        self.assertEqual(CAMPAIGN.phase_pair_budget([9000]),7200)

    def test_reservation_only_is_not_a_performance_measurement(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'campaign.json').write_text(json.dumps(dict(job_id='test',trials=[dict(label='reserve133',status='completed') ])))
            (root/'reserve133.log').write_text('[PHASE-RESERVE] csd=133 target_vectors=650992461 required=92955 capacity=92955\n')
            report=S.summarize(root)
            self.assertIn('reserve133',report['reserve_checks'])
            self.assertEqual(report['phase_gates']['133']['pairs'],0)
            self.assertIn(133,report['unmeasured_dimensions'])
            self.assertFalse(report['reducer_candidate_passed'])

    def test_serial_runtime_restores_native_buckets_at_pump_start(self):
        runtime=ROOT/'reproduce/svp169-search/serial_runtime.sh'
        script='source "$1"; printf "%s %s %s %s %s" "$APPTAINERENV_HD_GPU_NATIVE_BWC" "$APPTAINERENV_HD_GPU_NATIVE_BWC_P2P" "$APPTAINERENV_HD_HBM_BWC_MIN_CSD" "$APPTAINERENV_HD_HBM_BWC_GB" "$APPTAINERENV_HD_REQUIRE_GPU_NATIVE_BWC"'
        values=subprocess.check_output(['bash','-c',script,'bash',str(runtime)]).decode()
        self.assertEqual(values,'1 1 100 12 1')

    def test_native_preflight_requires_verified_work_without_fallback(self):
        text='[GPU-BWC] enabled: exact GPU materialization\n[GPU-BWC] materialized 1 GiB (verified)\n[GPU-BWC] buckets direct 12, host fallback 0, exact entries 100, overflow 0\n'
        self.assertTrue(CAMPAIGN.native_preflight_valid(text))
        self.assertFalse(CAMPAIGN.native_preflight_valid(text.replace('host fallback 0','host fallback 1')))
        self.assertFalse(CAMPAIGN.native_preflight_valid(text.replace('overflow 0','overflow 1')))
        self.assertFalse(CAMPAIGN.native_preflight_valid(text.replace('(verified)','')))
        self.assertFalse(CAMPAIGN.native_preflight_valid('[PHASE-RESERVE] capacity=100000\n'))

    def test_retry_budget_counts_third_failed_job(self):
        from unittest import mock
        with mock.patch.object(SUBMIT.subprocess,'check_output',side_effect=['FAILED|15|\n','FAILED|15791|\n','FAILED|4881|\n']):
            self.assertEqual(SUBMIT.remaining_budget([311700,312377,313730]),(20687,22500))

    def test_operation_timer_emits_opt_in_json(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'timer.cpp';binary=root/'timer'
            source.write_text('#include "operation_timing.h"\nint main(){return hd_timed("unit",128,0,154,"up",[]{return 0;});}\n')
            subprocess.run(['g++','-std=c++11','-I'+str(ROOT/'include'),str(source),'-o',str(binary)],check=True)
            import os
            self.assertEqual(subprocess.check_output([str(binary)],env=dict(os.environ,HD_OPERATION_TIMING='0')),b'')
            text=subprocess.check_output([str(binary)],env=dict(os.environ,HD_OPERATION_TIMING='1')).decode()
            event=json.loads(text.split(' ',1)[1]);self.assertEqual(event['operation'],'unit');self.assertGreaterEqual(event['seconds'],0)

if __name__=='__main__':unittest.main()
