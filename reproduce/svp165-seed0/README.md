# SVP-165 seed 0 run artifacts (2x H200 NVL)

This directory archives the official TU Darmstadt SVP Challenge instance for
**dimension 165, seed 0** (`GH = 3233.2763`, 1650-bit determinant) from the raw
HNF challenge basis through progressive GPU BKZ, zero-pool-spill GPU sieving to
CSD 140 (`1.782B` vectors), and dual-hash lifting (`dh_final`) on the CSD 140 pool.

The best recovered lattice vector (`known-vector.txt` / `artifacts/solution-3349.txt`)
has exact squared norm **11,213,598** (Euclidean norm **3348.671080**, rounded
**3349**, **1.035690 GH**), beating the prior Hall of Fame record of **3370**
(`1.04214 GH`, seed 0) by **21** norm units.

## Hardware & Environment

- **GPUs:** 2x NVIDIA H200 NVL (141 GB HBM3e each, `sm_90`, 600 W TDP/GPU, NV18 P2P NVLink)
- **CPUs:** 2x AMD EPYC 9355 (64 cores total)
- **Host RAM:** 251 GiB
- **Local NVMe scratch:** Micron 7450 PRO 1.92 TB (`/home/local/kmatsuoka`)
- **Build:** `tools/build_h200x2.sh` (`HD_H200X2_256G_CACHE_PROFILE=1`, `HD_GPU_NUM=2`, `ENABLE_PROFILING=1`, `HD_FILTER_TASK_VECS=524288`, `-gencode arch=compute_90,code=sm_90`)

## Stage-by-Stage Runtime Summary

| Stage | Command / Config | Source Commit | Wall Time | Pure Sieve Time | Output / Best Norm |
| --- | --- | --- | ---: | ---: | --- |
| LLL | `fplll 5.5.0 -a lll` | `fplll 5.5.0` | `15.85 s` | — | `lll.basis` (`33250.07`, `10.284 GH`) |
| Pruned BKZ-60 | `fplll 5.5.0 -a bkz -b 60 -s default.json -bkzmaxloops 8` | `fplll 5.5.0` | `135.15 s` (`2m 15s`) | — | `bkz60.basis` (`6609.08`, `2.044 GH`) |
| 1-tour GPU BKZ-124 | `hd_sieve --task bkz --BSD 100 --D4F 24 --JUMP 6 --BDH 0` | `6dfda1e` | `1289.17 s` (`21m 29s`) | — | `bkz124.basis` (`4792.52`, `1.482 GH`) |
| 1-tour GPU BKZ-134 | `hd_sieve --task bkz --BSD 108 --D4F 26 --JUMP 6 --BDH 0` (resumed `--STI 24`) | `6dfda1e` | `1797.45 s` (`29m 57s`) | — | `bkz134.basis` (`4418.37`, `1.367 GH`) |
| 1-tour GPU BKZ-142 | `hd_sieve --task bkz --BSD 116 --D4F 26 --JUMP 7 --BDH 0` | `6dfda1e` | `2638.10 s` (`43m 58s`) | — | `bkz142.basis` (`4077.20`, `1.261 GH`) |
| GPU Sieve CSD 60 → 138 | `hd_sieve --task sieve --TSD 138 --MLD 120` | `6dfda1e` | `9341.79 s` (`2h 35m 42s`) | `8550.92 s` | `3420.84` (`1.0580 GH`, `1.336B` vecs) |
| GPU Sieve CSD 138 → 139 (resume) | `hd_sieve --task sieve --CSD 138 --TSD 139 --MLD 120` | `77edb99` | `4869.80 s` (`1h 21m 10s`) | `4559.56 s` | `3420.84` (`1.0580 GH`, `1.543B` vecs) |
| GPU Sieve CSD 139 → 140 (resume) | `hd_sieve --task sieve --CSD 139 --TSD 140 --MLD 120` | `77edb99` | `6579.46 s` (`1h 49m 39s`) | `6220.87 s` | `3420.84` (`1.0580 GH`, `1.782B` vecs) |
| Dual-Hash Pass 1 (CSD 140) | `hd_sieve --task dh --POS 0` (`HD_DH_MAXTIME=1800`, 7 batches) | `77edb99` | `2048.69 s` (`34m 09s`) | — | `3377.47` (`1.0446 GH`, `816.5T` pairs) |
| Dual-Hash Pass 2 (CSD 140) | `hd_sieve --task dh --POS 0` (`HD_DH_MAXTIME=10800`, 42 batches) | `77edb99` | `11103.39 s` (`3h 05m 03s`) | — | **`3348.67`** (`1.0357 GH`, `4899.3T` pairs) |
| **Total Active Runtime** | **End-to-end (LLL through DH Pass 2)** | — | **`39818.85 s` (`11h 03m 39s`)** | **`19331.34 s` (`5h 22m 11s`)** | **`3348.671080` (`norm2 = 11,213,598`)** |

Time to Hall-of-Fame-beating vector (`3348.67`, found `1h 47m 40s` into Dual-Hash Pass 2): **`9h 46m 30s`** (`35,190.40 s`) active wall time.

## GPU Power Consumption (2-Second `nvidia-smi` Sampling)

| Stage | 2-s Samples | GPU 0 Peak / Avg | GPU 1 Peak / Avg | Combined 2-GPU Peak / Avg | Max Temp | Max SM Clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU BKZ-124 | 623 | `208.1 W` / `126.1 W` | `209.3 W` / `126.3 W` | `416.6 W` / `252.5 W` | `44.9 °C` | `1785 MHz` |
| GPU BKZ-134 (part 1 + resume) | 923 | `305.1 W` / `136.2 W` | `309.6 W` / `136.3 W` | `614.7 W` / `272.4 W` | `48.3 °C` | `1785 MHz` |
| GPU BKZ-142 | 1,284 | `353.0 W` / `186.3 W` | `354.6 W` / `185.9 W` | `707.2 W` / `372.1 W` | `59.2 °C` | `1785 MHz` |
| GPU Sieve CSD 60 → 138 | 4,544 | `487.0 W` / `284.8 W` | `485.3 W` / `284.4 W` | **`969.0 W`** / `569.2 W` | **`65.2 °C`** | `1785 MHz` |
| GPU Sieve CSD 138 → 139 | 2,371 | `483.0 W` / `220.0 W` | `484.2 W` / `217.9 W` | `963.3 W` / `437.8 W` | `61.4 °C` | `1785 MHz` |
| GPU Sieve CSD 139 → 140 | 3,200 | **`489.5 W`** / `212.9 W` | **`485.7 W`** / `212.7 W` | `961.7 W` / `425.7 W` | `61.6 °C` | `1785 MHz` |
| Dual-Hash Pass 1 (`CSD 140`) | 998 | `230.5 W` / `182.0 W` | `230.7 W` / `182.3 W` | `461.2 W` / `364.2 W` | `49.6 °C` | `1785 MHz` |
| Dual-Hash Pass 2 (`CSD 140`) | 5,451 | `241.5 W` / `191.4 W` | `241.3 W` / `191.7 W` | `482.8 W` / `383.1 W` | `51.7 °C` | `1785 MHz` |
| **Overall (All GPU Stages)** | **19,394** | **`489.5 W` / `214.9 W`** | **`485.7 W` / `214.5 W`** | **`969.0 W` / `429.4 W`** | **`65.2 °C`** | **`1785 MHz`** |

## Memory & HBM3e Pool Cache Configuration

With commits `525a82d` and `77edb99` preserving `HD_PWC_CACHE_GB=132` across
recovery and between-sieve transitions, the entire `1.782B`-vector CSD 140 pool
(`217,507` chunks, `263.0 GiB`) remained 100% in host RAM (`109,157` chunks =
`132.0 GiB`) plus HBM3e write-back PWC (`108,350 / 125,696` chunks = `131.02 / 152 GiB`,
`0` overflows, zero pool disk spill) with peak host RSS `216.9 / 251 GiB` (`27.3 GiB`
free at sieve end):

```bash
export HD_SIEVE_SEED=0
export HD_PWC_CACHE_GB=132
export HD_HOST_ARENA_INITIAL_GB=148
export HD_SWC_GROW_GB=0
export HD_HBM_PWC_MIN_CSD=133
export HD_HBM_PWC_GB=76        # 70 during dual-hash passes
export HD_HBM_PWC_RESERVE_GB=24
export HD_HBM_PWC_WRITEBACK=1
export HD_PROFILE_BUCKET_STATS=0
export HD_CUDA_BLOCKING_SYNC=0
export HD_REQUIRE_GPU_NATIVE_BWC=1
```

## Verification

- `artifacts/basis-norms.tsv`: exact squared norms, Euclidean norms, and GH ratios for all archived bases and solutions.
- `artifacts/determinant-checks.txt`: exact HNF lattice membership and 4-prime modular determinant equivalence checks against `artifacts/input.raw`.
- `artifacts/runtime-summary.tsv`: stage-by-stage and per-CSD sieve timings.
- `artifacts/gpu-power-summary.tsv`: 2-second `nvidia-smi` GPU power, temperature, and clock summary across all GPU stages.
- Verify file integrity from `artifacts/` with:
  ```bash
  sha256sum -c SHA256SUMS
  ```
