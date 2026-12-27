# SVP-179 seed 0 run artifacts (2x A100-PCIE-40GB / 1 TiB RAM)

This directory archives the official TU Darmstadt SVP Challenge instance for
**dimension 179, seed 0** (`GH = 3366.303294`, 1790-bit determinant) solved
end-to-end on a **single 2× NVIDIA A100-PCIE-40GB + 1 TiB RAM + 4× 1 TB NVMe
RAID-0 server** through **CSD 151** (`8.670B` vectors) and tuned dual-hash
lifting (`dh_final`, `ESD 28`, `HD_DH_TH=194`).

The winning primitive lattice vector (`known-vector.txt` / `artifacts/solution-3475.txt`)
has exact squared norm **12,073,594** (Euclidean norm **3474.707757**, rounded
**3475**, **1.032203 GH**), beating the dimension 179 Hall of Fame record
(`3480`, `1.03534 GH`, seed 18) by **5.29** Euclidean norm units (`33,326`
squared-norm units below the strict `< 3479.5` cutoff `12,106,920`).

## Hardware & Environment

- **GPUs:** 2× NVIDIA A100-PCIE-40GB (`39.52 GiB` HBM2e each, `sm_80`, 108 SMs, PCIe Gen3 x16)
- **CPUs:** 2× Intel Xeon Silver 4216 (32 cores / 64 threads, AVX-512BW)
- **Host RAM:** 1 TiB (`1,006.5 GiB` usable; 2 MiB THP NUMA-interleaved pinned host caches + 6-byte `CompactUset`)
- **Local NVMe scratch:** 4× 1 TB WD_BLACK SN8100 in Linux `mdadm` RAID-0 + stripe-aligned XFS (`/mnt/nvme_raid0`, `su=256k,sw=4,reflink=1`)
- **Build:** `tools/build_a100x2.sh` (`HD_A100X2_1TB_CACHE_PROFILE=1`, `HD_GPU_NUM=2`, `ENABLE_PROFILING=1`, `HD_FILTER_TASK_VECS=524288`, `-gencode arch=compute_80,code=sm_80`)

## Stage-by-Stage Runtime Summary

| Stage | Command / Config | Wall Time | Output / Best `[pos 0]` Norm |
| --- | --- | ---: | --- |
| CPU LLL + BKZ-60 | `fplll` LLL + pruned BKZ-60 | `~5m` | `lll_bkz60.basis` (`8130.82`, `2.415 GH`) |
| 1-tour GPU BKZ-124 | `hd_sieve --task bkz --BSD 100 --D4F 24 --JUMP 9 --BDH 0` | `2,420 s` (`0h 40m 20s`) | `bkz124.basis` (`6111.56`, `1.816 GH`) |
| 1-tour GPU BKZ-144 | `hd_sieve --task bkz --BSD 118 --D4F 26 --JUMP 9 --BDH 0` | `7,036 s` (`1h 57m 16s`) | `bkz144.basis` (`b_0=4828.22`, `b_5=4644.99`, `1.380 GH`) |
| 1-tour GPU BKZ-154 | `hd_sieve --task bkz --BSD 128 --D4F 26 --JUMP 9 --BDH 0` | `28,568 s` (`7h 56m 08s`) | `bkz154.basis` (`b_0=4319.66`, `b_1=4139.70`, `1.230 GH`) |
| 1-tour GPU BKZ-160 | `hd_sieve --task bkz --BSD 132 --D4F 28 --JUMP 12 --BDH 0` | `49,998 s` (`13h 53m 18s`) | `bkz160.basis` (`4010.71`, `1.191 GH`) |
| GPU Sieve CSD 60 → 145 | `BGJ1/BGJ2` (`MLD 120`, zero spill, `arena=580G`, `bwc=240G`) | `66,914 s` (`18h 35m 14s`) | `3730.28` (`1.1081 GH`) |
| GPU Sieve CSD 145 → 146 | `BGJ3` (`rep=4`, zero pool spill) | `14,846 s` (`4h 07m 26s`) | `3730.28` (`1.1081 GH`) |
| GPU Sieve CSD 146 → 147 | `BGJ3` (`rep=4`, zero pool spill) | `19,724 s` (`5h 28m 44s`) | `3661.36` (`1.0877 GH`) |
| GPU Sieve CSD 147 → 148 | `BGJ3` (`t=4, b1=128, tpb=2, gpu_uid=1`) | `34,330 s` (`9h 32m 10s`) | `3661.36` (`1.0877 GH`) |
| GPU Sieve CSD 148 → 149 | `BGJ3` (`t=4, b1=128, tpb=2, rep=10`, flat `O_DIRECT` spill, `359.8 TOPS`) | `47,530 s` (`13h 12m 10s`) | `6.50B` vecs, `3611.61` (`1.0729 GH`) |
| GPU Sieve CSD 149 → 150 | `BGJ3` (`t=4, b1=128, tpb=2, rep=12, z1_every=3`, `BWC=188G` zero-spill, `372.4 TOPS`) | `66,281 s` (`18h 24m 41s`) | `7.51B` vecs, `3611.61` (`1.0729 GH`) |
| GPU Sieve CSD 150 → 151 | `BGJ3` (`t=4, b1=128, tpb=2, rep=10, bt=24`, lock-free BWC scatter, `z1_every=3`, `351.0 TOPS`) | `76,946 s` (`21h 22m 26s`) | `8.67B` vecs, `solution-3490.txt` (`3489.82`, `1.0367 GH` single-vector lift) |
| Tuned Dual-Hash CSD 151 (`ESD 28`) | `hd_sieve --task dh --POS 0` (`HD_DH_TH=194`, `dhr_t=8`, `108/216`-SM blocks, fixed `v_dual`, high-prio `dhb`, lock-free scatter, `2,413.6 Gpairs/s`) | `13,608 s` (`3h 46m 48s`) | **`solution-3475.txt`** (**`3474.71`**, **`1.032203 GH`**, `32,471.4T` pairs; hit **`27m 20s`** from launch / **`10m 27s`** into `dhr`) |
| *Intermediate DH Gates (146–150)* | *`dh146` (`1h12m`, `3563.29`), `dh147` (`2h21m`, `3605.64`), `dh148` (`3h17m`, `3559.24`), `dh149` (`4h08m`, `3587.37`), `dh150` (`5h03m`, `3531.00`)* | *`57,650 s` (`16h 00m 50s`)* | *`solution-3531.txt` (`3531.00`, `1.048924 GH`)* |
| **Critical Path Total** | **BKZ-124..160 + Sieve CSD 60..151 + Tuned DH151** | **`428,201 s` (`118h 56m 41s`)** | **`3474.707757` (`115h 37m 13s` to hit)** |
| **Total Active GPU Runtime** | **All 17 GPU stages incl. intermediate DH146–DH150 gates** | **`485,851 s` (`134h 57m 31s`)** | **`norm2 = 12,073,594` (`1.032203 GH`)** |

## GPU Power Consumption (10-Second `nvidia-smi` Sampling)

| Stage | Samples | GPU 0 Peak / Avg | GPU 1 Peak / Avg | Combined 2-GPU Peak / Avg |
| --- | ---: | ---: | ---: | ---: |
| GPU BKZ-124..160 (4 stages) | 8,795 | `371.6 W` / `160.1 W` | `363.2 W` / `164.0 W` | `665.8 W` / `324.2 W` |
| GPU Sieve CSD 60 → 145 | 6,684 | `416.9 W` / `186.3 W` | `396.4 W` / `188.0 W` | `678.5 W` / `374.5 W` |
| GPU Sieve CSD 146 → 151 (6 stages) | 25,931 | `366.8 W` / `188.5 W` | `371.7 W` / `191.2 W` | `669.4 W` / `379.9 W` |
| Dual-Hash Gates DH146–DH150 (5 stages) | 5,737 | `289.3 W` / `214.6 W` | `287.7 W` / `216.1 W` | `549.2 W` / `431.4 W` |
| Tuned Dual-Hash DH151 (`ESD 28`) | 1,357 | `287.9 W` / `234.8 W` | `285.3 W` / `235.8 W` | `548.7 W` / `471.5 W` |
| **Overall (all 17 GPU stages)** | **48,504** | **`416.9 W` / `186.9 W`** | **`396.4 W` / `189.5 W`** | **`678.5 W` / `376.7 W`** |

*(Full per-stage breakdown is in `artifacts/gpu-power-summary.tsv`.)*

## Key Engineering Improvements Developed During This Run (`perf/a100-2gpu-1TB`)

- **Memory & NVMe Spill (`c498680`..`947fa21`)**: 2 MiB THP host arenas, 6-byte `CompactUset`, Bresenham interleaved two-zone pinned PWC (`HD_PWC_PIN_PREFIX=1`, `HD_PWC_INTERLEAVE_TARGET`), flat `O_DIRECT` PWC & ephemeral BWC spill (`HD_PWC_SPILL_FLAT=1`, `HD_BWC_SPILL_FLAT=1`), proactive BWC writeback watermark + MRF `pop_bucket`, upstream spurious-dirty chunk bugfixes, and `HD_ZONE1_INSERT_EVERY=3` (eliminating SN8100 TLC GC saturation and dropping `md0` latency `56×`).
- **Lock-Free BWC Scatter & Stream Priority (`ceddcbf`, `9987192`)**: Replaced per-vector mutex copies with atomic `reserve_write_slice()` / `finish_write_slice()` across 24 bucketer threads, added `HD_BUC_MAX_SIZE_SCALE=0.92` to fit `t=4, b1=128, tpb=2` inside 40 GB HBM at CSD 151, and enabled high-priority CUDA streams (`HD_BUC_HIGH_PRIORITY=1`) for `buc` and `dhb`.
- **Dual-Hash Optimization (`66b7d05`)**: Fixed the upstream `v_dual_sampling()` bug (`new_norm` ignored / `sum_norm` never updated; `cond` improved `34.81 → 28.71` in 8,000 iters), added `ESD` zero-padding skip + exact warp early-exit in `dh_buc_kernel` (0 register spills), aligned `dhb`/`v2h`/`dhr`/`mlf` to A100's 108 SMs (`108`/`216` blocks) with `8` `dhr` threads (`6.98 GiB` vs `25.68 GiB` HBM), lock-free AVX2 `dhb` scatter, and `HD_DH_TH=194` — lifting DH throughput from `1,864 Gpairs/s` (`DH150`) to **`2,413.6 Gpairs/s`** (`DH151`, `+29.5%` overall / `3,100 Gpairs/s` during `dhr`-only drain) and cutting CPU usage in half (`50.9 → 23.5` cores).

## Verification & Archived Logs

- `known-vector.txt`: winning primitive lattice vector (`norm2 = 12,073,594`, `norm = 3474.707757`, `1.032203 GH`).
- `submission-note.txt`: TU Darmstadt SVP Challenge Hall of Fame submission note.
- `artifacts/basis-norms.tsv`: exact `row0` and `min_row` norms and GH ratios across all 7 archived bases and 3 milestone solutions (`3531`, `3490`, `3475`).
- `artifacts/determinant-checks.txt`: 4-prime modular determinant equivalence checks for all 6 reduced bases and exact HNF lattice membership (`mod p == 0`, `gcd = 1`) for all 3 solutions against `artifacts/input.raw`.
- `artifacts/gpu-power-summary.tsv`: 10-second `nvidia-smi` GPU power summary across all 17 GPU stages.
- `logs/`: complete raw run logs, `gpu.csv` / `memory.csv` telemetry, launch scripts, and `bkz_schedule_svp179.json`.
- Verify integrity from `artifacts/` and `logs/` with:
  ```bash
  sha256sum -c SHA256SUMS
  ```
