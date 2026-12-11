from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class MemorySafetyGuards(unittest.TestCase):
    def test_inactive_center_warps_do_not_load(self):
        source = (ROOT/'src/kernel_buc.cu').read_text()
        loader = source.split('void _center_load(')[1].split('void _buffer_init(')[0]
        self.assertIn('if (active)',loader)
        self.assertTrue('wmma::fill_fragment' in loader or 'center_frag[b][l] = {}' in loader)
    def test_no_unsafe_clock_write_branches(self):
        for name in ('kernel_buc.cu','kernel_red.cu','kernel_mred.cu'):
            source = (ROOT/'src'/name).read_text()
            self.assertNotIn('RECORD_CLK',source)
            self.assertNotIn('end_clk',source)
    def test_queue_completion_is_synchronized(self):
        source = (ROOT/'src/bgj_hd_device.cu').read_text().split('int Reducer_t::_ld_lbuc(')[1]
        self.assertIn('tasks.pop(task)',source)
        self.assertIn('tasks.close()',source)
        self.assertIn('num_chunks > published_chunks',source)
        self.assertNotIn('num_task_vol',source)
    def test_import_does_not_weaken_resume(self):
        source = (ROOT/'app/mpi_bkz_driver.inc').read_text()
        normal = source.split('int mpi_bkz_run(')[1]
        self.assertIn('saved.identity == s.identity',normal)
        self.assertIn('unreviewed checkpoint source revision',source)
        self.assertIn('source checkpoint is in use',source)
    def test_dual_hash_safety_guards(self):
        dhr = (ROOT/'src/kernel_dhr.cu').read_text()
        self.assertIn('if (tid < 8) sbuc_num[tid] = 0;\n    __syncthreads();', dhr)
        self.assertIn('if (b_size <= 0) return;', dhr)
        self.assertIn('if (pos < 0 || pos >= out_max_size) return;', dhr)
        v2h = (ROOT/'src/kernel_v2h.cu').read_text()
        self.assertIn('if (wid >= 4) return;', v2h)
        pop = (ROOT/'src/kernel_pop.cu').read_text()
        self.assertIn('if (tid < ESD8) min_norm[tid] = min_norm_glob[tid];', pop)
        self.assertIn('int has_one = force_one ? 0 : 1;', pop)

if __name__ == '__main__': unittest.main()
