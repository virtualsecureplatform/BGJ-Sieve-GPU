# SVP-159 seed 0 run artifacts (2x H200 NVL)

This directory archives the official TU Darmstadt SVP Challenge instance for
**dimension 159, seed 0** (`GH = 3172.3502`, 1590-bit determinant) from the raw
HNF challenge basis through preprocessing and zero-spill GPU sieving to CSD 138.

The best recovered lattice vector (`known-vector.txt` / `artifacts/solution-3317.txt`)
has exact squared norm **11,001,895** (Euclidean norm **3316.910460**, rounded
**3317**, **1.045569 GH**), beating the prior Hall of Fame record of **3321**
(`1.04681 GH`, seed 0) by **4** norm units.

## Hardware & Environment

- **GPUs:** 2x NVIDIA H200 NVL (141 GB HBM3e each, `sm_90`, 600 W TDP/GPU, NV18 P2P NVLink)
- **CPUs:** 2x AMD EPYC 9355 (64 cores total)
- **Host RAM:** 251 GiB
- **Local NVMe scratch:** Micron 7450 PRO 1.92 TB (`/home/local/kmatsuoka`)
- **Build:** `tools/build_h200x2.sh` (`HD_H200X2_256G_CACHE_PROFILE=1`, `HD_GPU_NUM=2`, `ENABLE_PROFILING=1`, `HD_FILTER_TASK_VECS=524288`, `-gencode arch=compute_90,code=sm_90`)

## Stage-by-Stage Runtime Summary

| Stage | Command / Config | Source Commit | Wall Time | Pure Sieve Time | Output / Best Norm |
| --- | --- | --- | ---: | ---: | --- |
| LLL | `fplll 5.5.0 -a lll` | `fplll 5.5.0` | `12.41 s` | — | `lll.basis` (`24393.51`, `7.689 GH`) |
| Pruned BKZ-60 | `fplll 5.5.0 -a bkz -b 60 -s default.json -bkzmaxloops 8` | `fplll 5.5.0` | `128.36 s` (`2m 08s`) | — | `bkz60.basis` (`6334.12`, `1.997 GH`) |
| 1-tour GPU BKZ-124 | `hd_sieve --task bkz --BSD 100 --D4F 24 --JUMP 4 --BDH 0` | `5c461cd` | `1683.81 s` (`28m 04s`) | — | `bkz124.basis` (`4862.79`, `1.533 GH`) |
| GPU Sieve CSD 60 → 136 | `hd_sieve --task sieve --TSD 136 --MLD 120` | `5c461cd` | `5971.27 s` (`1h 39m 31s`) | `5367.80 s` | CSD 136: `3335.60` (`1.0515 GH`, `1.002B` vecs) |
| GPU Sieve CSD 136 → 138 (resume) | `hd_sieve --task sieve --CSD 136 --TSD 138 --MLD 120` | `5c461cd` | `4986.00 s` (`1h 23m 06s`) | `4643.83 s` | CSD 137: **`3316.91`** (`1.0456 GH`, `1.157B` vecs)<br>CSD 138: **`3316.91`** (`1.0456 GH`, `1.336B` vecs) |
| **Total Active Runtime** | **End-to-end (LLL through CSD 138)** | — | **`12781.85 s` (`3h 33m 02s`)** | **`10011.63 s` (`2h 46m 52s`)** | **`3316.910460` (`norm2 = 11,001,895`)** |

Time to Hall-of-Fame-beating vector (`3316.91` at CSD 137): **~2h 45m** active wall time (`~9,930 s`).

## GPU Power Consumption (2-Second `nvidia-smi` Sampling)

| Segment | 2-s Samples | GPU 0 Peak / Avg | GPU 1 Peak / Avg | Combined 2-GPU Peak / Avg | Max Temp | Max SM Clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU Sieve CSD 60 → 136 | 2,892 | `478.9 W` / `303.5 W` | `484.4 W` / `305.1 W` | `958.4 W` / `608.6 W` | `65.2 °C` | `1785 MHz` |
| GPU Sieve CSD 136 → 138 | 2,416 | `483.2 W` / `265.4 W` | `483.1 W` / `264.4 W` | `963.6 W` / `529.8 W` | `62.8 °C` | `1785 MHz` |
| **Overall Sieve (CSD 60 → 138)** | **5,308** | **`483.2 W` / `286.2 W`** | **`484.4 W` / `286.6 W`** | **`963.6 W` / `572.7 W`** | **`65.2 °C`** | **`1785 MHz`** |

## Zero-Spill Sieve Configuration

Both sieve segments (`60 → 136` and `136 → 138`) ran with **zero runtime disk spill**
(`.bucket = 0M`, `.sol = 0M`, `.uid = 0M`, `read_bytes = 0`; only end-of-CSD `.pool/`
checkpoints were persisted on NVMe). For CSD `136 → 138`, `HD_SWC_GROW_GB=0` kept the
host regular arena inside the `256 GiB` profile cap while `PWC-HBM` absorbed the
excess `13,808` pool chunks (`16.70 GiB` of `152 GiB` HBM3e PWC capacity) with `0` overflows:

```bash
export HD_SIEVE_SEED=0
export HD_PWC_CACHE_GB=120
export HD_HOST_ARENA_INITIAL_GB=148
export HD_SWC_GROW_GB=0
export HD_HBM_PWC_MIN_CSD=133
export HD_HBM_PWC_GB=76
export HD_HBM_PWC_RESERVE_GB=24
export HD_HBM_PWC_WRITEBACK=1
export HD_PROFILE_BUCKET_STATS=0
export HD_CUDA_BLOCKING_SYNC=0
export HD_REQUIRE_GPU_NATIVE_BWC=1
```

At CSD 138 (`1,336,357,958` vectors, `163,130` chunks, `149,322` host-resident +
`13,808` HBM-resident chunks), `GPU-BWC` materialized `9,168` buckets directly in
HBM/NVLink P2P (`3,255.9 GiB` local + `3,255.9 GiB` P2P, `0` host fallbacks,
`49.24B` exact entries, `0` overflows), with peak host RSS `233.9 GiB` and
`101.1 / 139.8 GiB` HBM used per GPU during sieving.

## Verification

- `artifacts/basis-norms.tsv`: exact squared norms, Euclidean norms, and GH ratios for all archived bases and solutions.
- `artifacts/determinant-checks.txt`: exact HNF lattice membership and 4-prime modular determinant equivalence checks against `artifacts/input.raw`.
- `artifacts/runtime-summary.tsv`: stage-by-stage and per-CSD sieve timings.
- `artifacts/gpu-power-summary.tsv`: 2-second `nvidia-smi` GPU power, temperature, and clock summary.
- Verify file integrity from `artifacts/` with:
  ```bash
  sha256sum -c SHA256SUMS
  ```
