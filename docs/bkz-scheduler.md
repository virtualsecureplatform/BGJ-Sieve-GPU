# Progressive BKZ scheduler

`tools/bkz_scheduler.py` runs a checkpointed sequence of BGJ-backed pnj-BKZ
tours. It is an orchestration tool: invoke it only in a Slurm GPU allocation,
not on a login node. Each stage calls the existing `hd_sieve --task bkz` path.

The scheduler uses paper-style block size `beta`. BGJ's command line instead
splits this into `BSD` (the maximum sieve dimension) and `D4F`, so
`beta = BSD + D4F`. If `d4f` is omitted, the default from Algorithm 9 of Wang,
Wang, and Wang (ASIA CCS 2023) is used. Explicit `sieve_dimension` may be used
instead of `block_size`.

Inspect a schedule safely on a login node:

```bash
python3 tools/bkz_scheduler.py \
  --input /path/to/basis \
  --schedule example/bkz-schedule.json \
  --work-dir /path/to/job-work \
  --dry-run
```

Run the same command without `--dry-run` inside a GPU job. The work directory
must contain the hardware-specific `.pool`, `.bucket`, `.sol`, and `.uid`
directories required by `hd_sieve`. Completed tours are retained under
`WORK_DIR/bkz-checkpoints`; rerunning the command resumes at the first missing
checkpoint. Use `--output /path/to/reduced.basis` to copy out the final basis.
Existing output files are never overwritten.

[`example/bkz-scheduler.sbatch`](../example/bkz-scheduler.sbatch) is a generic
Slurm wrapper. For example, after adapting its `#SBATCH` resource lines:

```bash
BGJ_INPUT=/path/to/input.basis \
BGJ_OUTPUT=/path/to/reduced.basis \
sbatch example/bkz-scheduler.sbatch
```

The block-size schedules from Table 3 of the paper are built in for dimensions
130, 140, 150, and 154:

```bash
python3 tools/bkz_scheduler.py \
  --input /path/to/svp-150.basis \
  --paper-preset 150 \
  --binary /path/to/hd_sieve \
  --work-dir "$SLURM_TMPDIR/bgj-bkz" \
  --output /path/to/svp-150.progressive.basis
```

The preset is preprocessing only. Select the final pump/sieve dimension from
the available GPU memory and then run `hd_sieve --task sieve` on the reduced
basis. A custom JSON plan can run this step directly by adding, for example,
`"final_sieve": {"target_sieving_dimension": 120,
"min_lifting_dimension": 120}`. Do not assume that a paper schedule transfers unchanged to another BGJ
implementation or hardware profile; compare GSO slope and peak memory at each
checkpoint first.

Schedule fields are:

- `block_size` or `sieve_dimension` (exactly one is required per stage)
- `d4f`, `jump`, `tours`, `start_index`, and `dual_hash_ratio`
- top-level `defaults`, overridden by a stage
- optional top-level `final_sieve`, with `target_sieving_dimension`,
  `current_sieving_dimension`, and/or `min_lifting_dimension`

The scheduler deliberately provides no automatic cleanup. This preserves both
BGJ crash-recovery data and the user's checkpoints after preemption. A run
identity derived from the input contents and normalized schedule prevents a
changed input or plan from being mistaken for a resumable run.

## SVP-169 seed-52 tuning

`reproduce/svp169-search` contains a bounded calibration and schedule-search
workflow. It starts from the saved PotLLL basis, retains the BSD
60/80/100/112/120/128 prefix, and searches higher stages through BSD 143.
Configured sieve dimensions, D4F, and the simulator's effective beta are
reported separately. The inclusive integer stop threshold is 11659243,
strictly below the existing vector's squared norm 11659244.

1. Run `evidence.py --help` to extract the previous SVP-167 pump timings and
   exact checkpoint GSO transitions. Training uses transitions at BSD
   120/128/138; BSD 143 is held out. All input files are hashed.
2. Run `submit_calibration.py` once. It snapshots the working sources and
   submits one four-GPU, 12-hour allocation. Build time and failed trials
   count toward that limit. The job does not submit production work.
3. Inspect `diagnostics/svp169-calibration-JOBID/campaign.json` and individual
   logs. Completed phase trials include a real pool check and sampled norm
   statistics. Matched complete pumps retain output bases, determinant
   checks, and full GSO profiles. Timeouts are incomplete observations.
4. After the campaign finishes, run `finish.py --help` to assemble a fresh
   output directory containing comparison JSON/text, selected/control/candidate
   schedules, an MPI continuation schedule, and two launch scripts.

The launch verifier checks calibration gates, source/binary hashes, schedule
coverage, and the strict target. Rerunning a finished analysis uses a new output
directory. Production is a separate, explicit `sbatch` operation, using
`PACKAGE_ROOT` and the recorded `TUNING_SNAPSHOT`; `BKZ_WORK_DIR` may be set to
resume the same scheduler checkpoints.

The current runtime model separates measured sieve intervals from residual
pump overhead and models the actual truncated tail pumps. Serial bounds and
MPI factors are sensitivity scenarios, not confidence intervals. BSD
144--147 MPI time remains extrapolated. A different schedule is selected only
with robust modeled advantage and matched schedule-quality evidence;
otherwise the original control remains selected.

`HD_OPERATION_TIMING=1` enables host-wall operation records prefixed with
`[BKZ-TIMING]`. Context flush records nest inside insertion/extension records;
do not add nested timings to their parent durations. Process I/O block counts
can include asynchronous worker I/O and are not CUDA kernel timings.

`HD_SKIP_EMPTY_HBM_FLUSH=1` is an experimental context-transition optimization.
It skips an otherwise unconditional flush only when HBM owns no dirty data.
Dirty-HBM drains, checkpoint persistence, and destructor flushing are retained.
The production default is off. Paired trials isolate this option from reducer
thread changes; phase-only improvements are never reported as pump speedups.

The MPI launcher is a future continuation recipe, not evidence that BSD 147
has been validated. It requires a separate passed release report binding the
MPI executable SHA-256, `max_sieving_dimension >= 147`, baseline async profile,
and legacy checkpoint writer. Existing BSD-144-only builds do not satisfy this
requirement. No two-node work is part of the calibration allocation.

Calibration retry after job 312377: the sampler now reserves the staged arena
before creating worker tasks; the solution manager also reserves its actual
shared-arena demand before starting workers. The retry checks pinned capacity
at CSD 133/138 without sampling or sieving (`HD_PHASE_BENCH_RESERVE_ONLY=1`).
These checks are allocation evidence only and never enter performance gates.
Complete paired BKZ-120 pumps run before cold CSD-128 comparisons. A cold
trial may use up to two hours including sampling; a timeout stops that group
rather than repeating the same time limit. A second pair starts only when both
cases fit the remaining budget. Use all prior allocation IDs with repeated
`submit_calibration.py --previous-job JOBID` arguments so failed-job time is
subtracted from the original 12-hour budget.

Calibration retry after job 313730: serial launchers now source
`serial_runtime.sh` to restore GPU-native buckets, peer transfers, and the
CSD-100 HBM bucket threshold from the earlier working workflow. The omitted
settings had routed buckets through a 4-GiB host cache. Timed insertion was
also preceded by repeated durable context flushes; the existing experimental
empty-HBM-flush option remains a paired candidate, not a production default.

Before full pumps or CSD-128 trials, preflights at CSD 100/112 must complete
with sampled exact GPU materialization verification and zero bucket fallbacks
or overflows. The no-spill guard remains active. `HD_REQUIRE_GPU_NATIVE_BWC=1`
rejects an unavailable GPU-native path at or above the configured threshold;
it does not apply to MPI. Spill failures now identify pool/bucket/solution
cache type and directory. Campaign records retain the effective HD runtime
settings, including inherited launcher settings, for each trial.
