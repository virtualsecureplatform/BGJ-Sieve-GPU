# SVP-175 seed 0 run artifacts (2x H200 NVL + 2x A100-PCIE-40GB / 1 TiB RAM)

This directory archives the official TU Darmstadt SVP Challenge instance for
**dimension 175, seed 0** (`GH = 3336.7870`, 1750-bit determinant) from the raw
HNF challenge basis through progressive GPU BKZ-156 and CSD 60 → 142 on 2× H200
NVL, followed by zero-spill raw-RAM GPU sieving through **CSD 143 → 144 → 145**
(`3.658B` vectors) and dual-hash lifting (`dh_final`, `ESD 30`) on 2× NVIDIA
A100-PCIE-40GB + 1 TiB host RAM + 4× NVMe RAID-0.

The best recovered lattice vector (`known-vector.txt` / `artifacts/solution-3503.txt`)
has exact squared norm **12,269,995** (Euclidean norm **3502.855264**, rounded
**3503**, **1.049769 GH**), beating the `1.05 GH` SVP Challenge threshold
(`12,275,397`, `3503.626264`) by **5,402** squared-norm units.

## Hardware & Environment

### Phase 1 — Preprocessing & CSD 60 → 142 (2× H200 NVL)
- **GPUs:** 2× NVIDIA H200 NVL (141 GB HBM3e each, `sm_90`, 600 W TDP/GPU, NV18 P2P NVLink)
- **CPUs:** 2× AMD EPYC 9355 (64 cores total), **251 GiB** host RAM
- **Build:** `tools/build_h200x2.sh` (`HD_H200X2_256G_CACHE_PROFILE=1`, `sm_90`)

### Phase 2 — Continuation CSD 142 → 145 & Final Dual-Hash (2× A100-40GB + 1 TiB RAM)
- **GPUs:** 2× NVIDIA A100-PCIE-40GB (39.52 GiB HBM2e each, `sm_80`, 108 SMs, PCIe Gen3 x16)
- **CPUs:** 2× Intel Xeon Silver 4216 (32 cores / 64 threads, AVX-512BW)
- **Host RAM:** 1 TiB (`1,006 GiB` usable; NUMA-interleaved raw pinned host caches, zero compression, zero sieve spill)
- **Local NVMe scratch:** 4× 1 TB WD_BLACK SN8100 in Linux `mdadm` RAID-0 + stripe-aligned XFS (`/mnt/nvme_raid0`, `su=256k,sw=4,reflink=1`, `~10.6 GB/s` sustained writes)
- **Build:** `tools/build_a100x2.sh` (`HD_A100X2_1TB_CACHE_PROFILE=1`, `HD_GPU_NUM=2`, `POOL_HOST_VEC_MAX_DIM=144` for CSD 143–144 / `145` for CSD 145, `ENABLE_PROFILING=1`, `HD_FILTER_TASK_VECS=524288`, `-gencode arch=compute_80,code=sm_80`)

## Stage-by-Stage Runtime Summary

| Stage | Host | Command / Config | Source Commit | Wall Time | Pure Sieve Time | Output / Best Norm |
| --- | --- | --- | --- | ---: | ---: | --- |
| LLL | H200 | `fplll 5.5.0 -a lll` | `fplll 5.5.0` | `18.19 s` | — | `lll.basis` (`50550.21`, `15.149 GH`) |
| Pruned BKZ-60 | H200 | `fplll 5.5.0 -a bkz -b 60 -bkzmaxloops 8` | `fplll 5.5.0` | `156.06 s` (`2m 36s`) | — | `bkz60.basis` (`7377.92`, `2.211 GH`) |
| 1-tour GPU BKZ-124 | H200 | `hd_sieve --task bkz --BSD 100 --D4F 24 --JUMP 6 --BDH 0` | `3a09579` | `1489.72 s` (`24m 50s`) | — | `bkz124.basis` (`5616.43`, `1.683 GH`) |
| 1-tour GPU BKZ-134 | H200 | `hd_sieve --task bkz --BSD 108 --D4F 26 --JUMP 6 --BDH 0` | `3a09579` | `2000.57 s` (`33m 21s`) | — | `bkz134.basis` (`5616.43`, `1.683 GH`) |
| 1-tour GPU BKZ-142 | H200 | `hd_sieve --task bkz --BSD 116 --D4F 26 --JUMP 7 --BDH 0` | `3a09579` | `3258.61 s` (`54m 19s`) | — | `bkz142.basis` (`4437.17`, `1.330 GH`) |
| 1-tour GPU BKZ-148 | H200 | `hd_sieve --task bkz --BSD 122 --D4F 26 --JUMP 8 --BDH 0` | `3a09579` | `5441.28 s` (`1h 30m 41s`) | — | `bkz148.basis` (`4276.94`, `1.282 GH`) |
| 1-tour GPU BKZ-152 | H200 | `hd_sieve --task bkz --BSD 126 --D4F 26 --JUMP 8 --BDH 0` | `3a09579` | `9270.65 s` (`2h 34m 31s`) | — | `bkz152.basis` (`4043.24`, `1.212 GH`) |
| Round 1 Sieve CSD 60 → 141 + DH | H200 | `bkz152.basis`, zero-spill CSD 60..141 + 6h DH | `3a09579` | `51911.61 s` (`14h 25m 12s`) | — | `solution-3638.txt` → `solution-3522.txt` (`1.0556 GH`, inserted into `bkz152_ins3522.basis`) |
| 1-tour GPU BKZ-156 | H200 | `hd_sieve --task bkz --BSD 130 --D4F 26 --JUMP 8 --BDH 0` on `bkz152_ins3522.basis` | `3a09579` | `18816.43 s` (`5h 13m 36s`) | — | `bkz156.basis` (`3522.25`, `1.0556 GH`) |
| Round 2 Sieve CSD 60 → 141 + DH | H200 | `bkz156.basis`, zero-spill CSD 60..141 + 6h DH | `3a09579` | `52023.11 s` (`14h 27m 03s`) | `28923.88 s` | `solution-3551.txt` (`1.0641 GH`) |
| Run 5 Sieve CSD 141 → 142 | H200 | `hd_sieve --task sieve --CSD 141 --TSD 142 --MLD 120` (zero pool spill: `137 GiB` host + `2×107.5 GiB` HBM3e PWC) | `run5` | `22601.00 s` (`6h 16m 41s`) | `22072.68 s` (`6h 07m 53s`) | `2.376B` vecs (`290,009` chunks, `11,024` buc), `3550.55` |
| Run 5 Dual-Hash CSD 142 (`ESD 33`) | H200 | `hd_sieve --task dh --POS 0` (`120+` batches, `>6869.3T` pairs, stopped SIGTERM) | `run5` | `23857.00 s` (`6h 37m 37s`) | — | `solution-3507.txt` (`3506.58`, `1.0509 GH`, hit at `4h 11m 41s` into DH) |
| GPU Sieve CSD 142 → 143 | A100 | `hd_sieve --task sieve --CSD 142 --TSD 143 --MLD 120` (raw `455/224/48 GiB`, zero spill) | `878d48d` | `13349.00 s` (`3h 42m 29s`) | `12671.84 s` (`3h 31m 12s`) | `2.743B` vecs (`14,208` buc, `100.14%` sat) |
| GPU Sieve CSD 143 → 144 | A100 | `hd_sieve --task sieve --CSD 143 --TSD 144 --MLD 120` (raw `520/280/48 GiB`, `batch0=128`, double-buf, 10 red, `kb=104`, `hbm0`, zero spill) | `92d3966` | `12495.00 s` (`3h 28m 15s`) | `11569.39 s` (`3h 12m 49s`) | `3.168B` vecs (`13,824` buc, `100.11%` sat) |
| Dual-Hash CSD 144 (`ESD 31`) | A100 | `hd_sieve --task dh --POS 0` (`HD_DH_MAXTIME=1500`, 3 batches) | `92d3966` | `2175.00 s` (`36m 15s`) | — | `pos0 = 3609.06` (`1.082 GH`), `pos1 = 3469.70` (`1.050 GH`, `2508.0T` pairs) |
| GPU Sieve CSD 144 → 145 | A100 | `hd_sieve --task sieve --CSD 144 --TSD 145 --MLD 120` (`POOL_HOST_VEC_MAX_DIM=145`, raw `550/240/36 GiB`, `batch0=128`, zero spill) | `4477a38` | `15030.00 s` (`4h 10m 30s`) | `14049.07 s` (`3h 54m 09s`) | `3.658B` vecs (`14,336` buc, `100.15%` sat) |
| Dual-Hash CSD 145 (`ESD 30`) | A100 | `hd_sieve --task dh --POS 0` (`HD_DH_MAXTIME=2700`, 6 batches) | `4477a38` | `3352.00 s` (`55m 52s`) | — | **`3502.86`** (`1.0498 GH`, `4645.6T` pairs; hit **`12m 33s`** into DH) |
| **Total A100 Continuation** | **A100** | **CSD 143 → 145 + DH144 + DH145 (from CSD 142 checkpoint)** | `878d48d`..`4477a38` | **`46401.00 s` (`12h 53m 21s`)** | **`38290.31 s` (`10h 38m 10s`)** | **`3502.855264` (`norm2 = 12,269,995`)** |
| **Combined Direct Lineage** | **H200 + A100** | **LLL → BKZ-156 → CSD 60 → 145 + DH145 (excl. intermediate DH141/142/144)** | `3a09579`..`4477a38` | **`189368.11 s` (`52h 36m 08s`)** | **`89286.87 s` (`24h 48m 07s`)** | **`3502.855264` (`52h 02m 51s` to hit)** |

## GPU Power Consumption (`nvidia-smi` Sampling)

| Stage | Hardware | Interval | Samples | GPU 0 Peak / Avg | GPU 1 Peak / Avg | Combined 2-GPU Peak / Avg | Max Temp | Max SM Clock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Round 2 Sieve CSD 60 → 141 | 2× H200 NVL | 2 s | 14,709 | `485.6 W` / `226.6 W` | `485.6 W` / `225.6 W` | `968.7 W` / `452.2 W` | `65.2 °C` | `1785 MHz` |
| Round 2 Dual-Hash CSD 141 | 2× H200 NVL | 2 s | 10,662 | `198.0 W` / `181.3 W` | `198.0 W` / `181.1 W` | `394.7 W` / `362.5 W` | `48.6 °C` | `1785 MHz` |
| Run 5 Sieve CSD 141 → 142 | 2× H200 NVL | 10 s | 2,258 | `487.5 W` / `167.0 W` | `487.3 W` / `166.3 W` | `954.8 W` / `333.3 W` | — | — |
| Run 5 Dual-Hash CSD 142 | 2× H200 NVL | 10 s | 2,384 | `194.2 W` / `180.8 W` | `204.0 W` / `180.6 W` | `387.0 W` / `361.5 W` | — | — |
| GPU Sieve CSD 142 → 143 | 2× A100-40GB | 10 s | 1,334 | `369.3 W` / `152.1 W` | `369.4 W` / `161.9 W` | `612.7 W` / `314.0 W` | — | — |
| GPU Sieve CSD 143 → 144 | 2× A100-40GB | 10 s | 1,247 | `416.2 W` / `172.8 W` | `367.2 W` / `176.4 W` | `679.7 W` / `349.2 W` | — | — |
| GPU Sieve CSD 144 → 145 | 2× A100-40GB | 10 s | 1,499 | `367.8 W` / `178.8 W` | `367.1 W` / `182.7 W` | `622.4 W` / `361.6 W` | — | — |
| Dual-Hash CSD 145 (`ESD 30`) | 2× A100-40GB | 10 s | 333 | `270.4 W` / `187.1 W` | `269.3 W` / `186.7 W` | `523.6 W` / `373.8 W` | — | — |
| **A100 Continuation Overall** | **2× A100-40GB** | **10 s** | **4,413** | **`416.2 W` / `169.7 W`** | **`369.4 W` / `175.0 W`** | **`679.7 W` / `344.6 W`** | — | — |

## Key A100-40GB + 1 TiB RAM Configuration (CSD 144–145)

Commits `92d3966` and `4477a38` enabled raw, uncompressed, zero-spill BGJ2 sieving
through CSD 145 (`3.658B` vectors, `543.3 GiB` pool + `240 GiB` host BWC, peak
RSS `915.3 GiB` / `1,006 GiB`, peak HBM `27.38 / 39.52 GiB` per A100):

- Full-wave `batch0=128` scheduling (`HD_FULL_WAVE_BATCH0=1`) + 2-slot
  double-buffered bucketer (`HD_BUC_DOUBLE_BUFFER=1`) + single-pass AVX-512BW
  `l0_sign_copy_epi8` + O(1) full-chunk lookup → **`3.68×` faster bucketing**
  (`28.7 s` vs `105.5 s` per 128-bucket wave at CSD 143, sustaining `14.04 GB/s`
  = 93% of PCIe Gen3 x16 aggregate peak).
- Batched async H2D/D2D in reducer `_ld_sbuc` / `_ld_hbm_sbuc`, `buc_traits_t::kernelBlocks=104`
  (divisible by `blockTypes=8`), and `HD_HBM_BWC_GB=0` with `10` BGJ2 reducer
  threads (`5/GPU`).

```bash
export HD_RESUME_COMPLETED_CSD=144
export HD_BGJ3_MIN_CSD=146
export HD_SIEVE_SEED=0
export HD_HOST_ARENA_INITIAL_GB=586   # 550 GiB PWC + 36 GiB SWC (POOL_HOST_VEC_MAX_DIM=145)
export HD_BWC_CACHE_GB=240
export HD_BWC_SSD_GB=240
export HD_BWC_LAZY_SYNC=1
export HD_HBM_BWC_GB=0
export HD_GPU_NATIVE_BWC=0
export HD_BGJ2_REDUCER_THREADS=10
export HD_BUCKET_THREADS=12
export HD_FULL_WAVE_BATCH0=1
export HD_BUC_DOUBLE_BUFFER=1
export HD_BUC_KERNEL_BLOCKS=104
export HD_PROFILE_BUCKET_STATS=0
```

## Archived Run Logs

All raw run logs, telemetry (`gpu.csv`, `memory.csv`), and launch scripts from both the prior 2× H200 NVL backup and the 2× A100-40GB continuation are archived under `logs/`:

- `logs/h200/`: prior 2× H200 NVL logs copied from `svp175-seed0-backup` (`pipeline.log`, `pipeline_zs141.log`, `pipeline_autocont_stdout.log`, `pipeline_round2.log`, `run_60_141.log`, `run_dh_141.log`, `gpu_power_60_141.log`, `gpu_power_dh_141.log`, `run4_142_143/`, `run5_142/`, and the interrupted spilling `csd143-raw/` run logs).
- `logs/a100/`: complete 2× A100-40GB + 1 TiB RAM continuation logs, telemetry, and launch scripts (`csd143/`, `csd144/`, `csd144_dh/`, `csd145/`, `csd145_dh/`).
- Verify log integrity from `logs/` with:
  ```bash
  sha256sum -c SHA256SUMS
  ```

## Verification

- `artifacts/basis-norms.tsv`: exact squared norms, Euclidean norms, and GH ratios for all 10 archived bases and 5 solutions.
- `artifacts/determinant-checks.txt`: exact HNF lattice membership and 4-prime modular determinant equivalence checks against `artifacts/input.raw`.
- `artifacts/runtime-summary.tsv`: stage-by-stage and per-CSD (60..141, 143..145) sieve timings.
- `artifacts/gpu-power-summary.tsv`: `nvidia-smi` GPU power summary across H200 and A100 stages.
- Verify file integrity from `artifacts/` with:
  ```bash
  sha256sum -c SHA256SUMS
  ```
