# SVP-177 seed 0 run artifacts (2x A100-PCIE-40GB / 1 TiB RAM)

This directory archives the official TU Darmstadt SVP Challenge instance for
**dimension 177, seed 0** (`GH = 3352.894743`, 1770-bit determinant) solved
end-to-end on a **single 2× NVIDIA A100-PCIE-40GB + 1 TiB RAM server** with
**zero runtime disk spill** through **CSD 146** (`4.224B` vectors) and
dual-hash lifting (`dh_final`, `ESD 31`).

The best recovered lattice vector (`known-vector.txt` / `artifacts/solution-3517.txt`)
has exact squared norm **12,369,195** (Euclidean norm **3516.986636**, rounded
**3517**, **1.048940 GH**), beating the `1.05 GH` SVP Challenge threshold
(`12,394,198`, `3520.539480`) by **25,003** squared-norm units and claiming the
previously open dimension 177 Hall of Fame entry.

## Hardware & Environment

- **GPUs:** 2× NVIDIA A100-PCIE-40GB (`39.52 GiB` HBM2e each, `sm_80`, 108 SMs, PCIe Gen3 x16)
- **CPUs:** 2× Intel Xeon Silver 4216 (32 cores / 64 threads, AVX-512BW)
- **Host RAM:** 1 TiB (`1,006 GiB` usable; NUMA-interleaved raw pinned host caches, zero compression, zero runtime disk spill)
- **Local NVMe scratch:** 4× 1 TB WD_BLACK SN8100 in Linux `mdadm` RAID-0 + stripe-aligned XFS (`/mnt/nvme_raid0`, `su=256k,sw=4,reflink=1`, `~10.6 GB/s` sustained writes)
- **Build:** `tools/build_a100x2.sh` (`HD_A100X2_1TB_CACHE_PROFILE=1`, `HD_GPU_NUM=2`, `POOL_HOST_VEC_MAX_DIM=147`, `HD_A100X2_PWC_GB=740`, `ENABLE_PROFILING=1`, `HD_FILTER_TASK_VECS=524288`, `-gencode arch=compute_80,code=sm_80`)

## Preprocessing & Simulator-Guided BKZ Schedule

A calibrated pnj-BKZ simulator (`pro-pnj-bkz/PnJBKZ_Simulator`, Strategy-5
effective `beta = BSD + floor(log(sqrt(4/3)) / (-slope / 2))`, calibrated on
SVP-175 transitions to RMSE `0.041–0.060`) selected a sparse 4-stage `JUMP=9`
progressive GPU BKZ schedule (`BSD 100 → 116 → 126 → 132`, `--BDH 0`).

For CPU preprocessing comparison on `input.raw`, we benchmarked both LLL and
PotLLL (all verified with 4-prime determinant checks):
- `LLL`: `38.1 s` (`‖b_0‖ = 36,143.1`, slope `-0.043673`)
- `PotLLL (heuristic, MPFR 256-bit)`: `12m 58s` (`‖b_0‖ = 13,739.0`, slope `-0.031539`)
- `LLL + pruned BKZ-60 (8 loops)`: `5m 36s` (`‖b_0‖ = 7,988.6`, slope `-0.023724`)
- `PotLLL + pruned BKZ-60 (8 loops)`: `18m 05s` (`‖b_0‖ = 7,682.3`, slope `-0.023589`, used as Phase 1 input)

## Stage-by-Stage Runtime Summary

| Stage | Command / Config | Source Commit | Wall Time | Pure Sieve Time | Output / Best Norm |
| --- | --- | --- | ---: | ---: | --- |
| PotLLL | `fplll 5.5.0 -a potlll -m heuristic -f mpfr -p 256` | `fplll 5.5.0` | `778.02 s` (`12m 58s`) | — | `potlll.basis` (`13739.00`, `4.098 GH`) |
| Pruned BKZ-60 | `fplll 5.5.0 -a bkz -b 60 -s default.json -bkzmaxloops 8` | `fplll 5.5.0` | `307.26 s` (`5m 07s`) | — | `potlll_bkz60.basis` (`7682.30`, `2.291 GH`) |
| 1-tour GPU BKZ-124 | `hd_sieve --task bkz --BSD 100 --D4F 24 --JUMP 9 --BDH 0` | `9a4a26d` | `2415.00 s` (`40m 15s`) | — | `bkz124.basis` (`5707.04`, `1.702 GH`) |
| 1-tour GPU BKZ-142 | `hd_sieve --task bkz --BSD 116 --D4F 26 --JUMP 9 --BDH 0` | `9a4a26d` | `5672.00 s` (`1h 34m 32s`) | — | `bkz142.basis` (`4564.92`, `1.362 GH`) |
| 1-tour GPU BKZ-152 | `hd_sieve --task bkz --BSD 126 --D4F 26 --JUMP 9 --BDH 0` | `9a4a26d` | `18762.00 s` (`5h 12m 42s`) | — | `bkz152.basis` (`4296.76`, `1.282 GH`) |
| 1-tour GPU BKZ-158 | `hd_sieve --task bkz --BSD 132 --D4F 26 --JUMP 9 --BDH 0` | `9a4a26d` | `53509.00 s` (`14h 51m 49s`) | — | `bkz158.basis` (`b_0=3969.94`, `b_2=3966.87`, `1.183 GH`, `tailGH(147)=0.7229 GH`) |
| GPU Sieve CSD 60 → 145 | `hd_sieve --task sieve --TSD 145 --MLD 120` (raw `592/240 GiB`, `batch0=128`, zero spill) | `9a4a26d` | `65454.00 s` (`18h 10m 54s`) | `62631.57 s` (`17h 23m 52s`) | `3.658B` vecs, `solution-3613.txt` (`3612.82`, `1.0775 GH`) |
| GPU Sieve CSD 145 → 146 | `hd_sieve --task sieve --CSD 145 --TSD 146 --MLD 120` (`pwc=640G`, `arena=678G`, `bwc=160G`, `batch0=64`, zero spill) | `f318623` | `25760.00 s` (`7h 09m 20s`) | `24564.61 s` (`6h 49m 25s`) | `4.224B` vecs (`100.09%` sat, `927.2 GiB` HWM RSS), `solution-3603.txt` (`3603.24`, `1.0747 GH`) |
| Dual-Hash CSD 146 (`ESD 31`) | `hd_sieve --task dh --POS 0` (`HD_DH_MAXTIME=5400`, `arena=745G`, `bwc=96G`, 13 batches) | `f318623` | `6653.00 s` (`1h 50m 53s`) | — | **`3516.99`** (`1.04894 GH`, `9787.3T` pairs, `138.1B` lifts; hit **`1h 29m 31s`** into search) |
| **Total Active Runtime** | **End-to-end single-machine (PotLLL → BKZ-158 → CSD 60..146 → DH146)** | `9a4a26d`..`f318623` | **`179310.28 s` (`49h 48m 30s`)** | **`87196.18 s` (`24h 13m 16s`)** | **`3516.986636` (`norm2 = 12,369,195`; `49h 40m 12s` to hit)** |

## GPU Power Consumption (10-Second `nvidia-smi` Sampling)

| Stage | Samples | GPU 0 Peak / Avg | GPU 1 Peak / Avg | Combined 2-GPU Peak / Avg |
| --- | ---: | ---: | ---: | ---: |
| GPU BKZ-124 | 242 | `121.6 W` / `65.7 W` | `124.9 W` / `72.2 W` | `242.1 W` / `137.8 W` |
| GPU BKZ-142 | 565 | `283.3 W` / `108.1 W` | `280.1 W` / `115.4 W` | `547.1 W` / `224.0 W` |
| GPU BKZ-152 | 1,872 | `322.9 W` / `166.1 W` | `320.5 W` / `169.7 W` | `608.4 W` / `336.1 W` |
| GPU BKZ-158 | 5,347 | `381.9 W` / `186.3 W` | `374.8 W` / `187.4 W` | `720.4 W` / `373.9 W` |
| GPU Sieve CSD 60 → 145 | 6,535 | `405.8 W` / `185.3 W` | `377.3 W` / `188.8 W` | `734.4 W` / `374.3 W` |
| GPU Sieve CSD 145 → 146 | 2,569 | `359.8 W` / `154.1 W` | `390.9 W` / `157.2 W` | `653.7 W` / `311.6 W` |
| Dual-Hash CSD 146 (`ESD 31`) | 658 | `284.2 W` / `196.4 W` | `286.5 W` / `198.9 W` | `551.4 W` / `397.3 W` |
| **Overall (all GPU stages)** | **17,788** | **`405.8 W` / `175.6 W`** | **`390.9 W` / `178.4 W`** | **`734.4 W` / `354.0 W`** |

## Key Fixes & Engineering Notes

- Commit `9a4a26d`: Fixed `buc_iterator_t::pop()` double-pop self-deadlock under `HD_BUC_DOUBLE_BUFFER=1` (triggered on small BGJ1 pools during BKZ) and added numeric wave-cap support to `HD_FULL_WAVE_BATCH0` (`64` for CSD 146).
- Commit `f318623`: Raised `HD_A100X2_PWC_GB` to `740` and `POOL_HOST_VEC_MAX_DIM` to `147`, enabling 100.0% RAM-resident zero-spill sieving at CSD 146 (`515,571` chunks = `635.3 GiB` PWC, `927.2 GiB` HWM RSS / `1,006 GiB`, `pwc = 1.000`, `O = 0.00`).
- All-row basis scanning after `bkz158` confirmed the shortest basis row was at index `2` (`b_2 = 3966.87` vs. `b_0 = 3969.94`).

## Verification & Archived Logs

- `known-vector.txt`: winning primitive lattice vector (`norm2 = 12,369,195`, `norm = 3516.986636`, `1.048940 GH`).
- `submission-note.txt`: TU Darmstadt SVP Challenge Hall of Fame submission note.
- `artifacts/basis-norms.tsv`: exact `row0` and `min_row` norms and GH ratios across all 9 archived bases and 3 milestone solutions.
- `artifacts/determinant-checks.txt`: 4-prime modular determinant equivalence checks for all 8 reduced bases and exact HNF lattice membership (`mod p == 0`, `gcd = 1`) for all 3 solutions against `artifacts/input.raw`.
- `artifacts/runtime-summary.tsv`: stage-by-stage and per-CSD (`60..146`) sieve timings.
- `artifacts/gpu-power-summary.tsv`: 10-second `nvidia-smi` GPU power summary across all 7 GPU stages.
- `logs/`: complete raw run logs, `gpu.csv` / `memory.csv` telemetry, launch scripts (`run_phase1_bkz.sh`, `run_phase2_sieve.sh`), and `bkz_schedule_svp177.json`.
- Verify integrity from `artifacts/` and `logs/` with:
  ```bash
  sha256sum -c SHA256SUMS
  ```
