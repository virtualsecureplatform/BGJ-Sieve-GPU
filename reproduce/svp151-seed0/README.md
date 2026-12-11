# SVP-151 seed 0 run artifacts (2x H200 NVL)

This directory archives the official TU Darmstadt SVP Challenge instance for
**dimension 151, seed 0** (`GH = 3096.4550`, 1510-bit determinant) from the raw
HNF challenge basis through preprocessing and zero-spill GPU sieving to CSD 137.

The best recovered lattice vector (`known-vector.txt` / `artifacts/solution-3128.txt`)
has exact squared norm **9,784,987** (Euclidean norm **3128.096386**, rounded
**3128**, **1.010219 GH**), beating the prior Hall of Fame record of **3163**
(`1.02267 GH`, seed 6611) by **35** norm units.

## Hardware & Environment

- **GPUs:** 2x NVIDIA H200 NVL (141 GB HBM3e each, `sm_90`, NV18 P2P NVLink)
- **CPUs:** 2x AMD EPYC 9355 (64 cores total)
- **Host RAM:** 251 GiB
- **Local NVMe scratch:** Micron 7450 PRO 1.92 TB (`/home/local/kmatsuoka`)
- **Build:** `tools/build_h200x2.sh` (`HD_H200X2_256G_CACHE_PROFILE=1`, `HD_GPU_NUM=2`, `ENABLE_PROFILING=1`, `HD_FILTER_TASK_VECS=524288`, `-gencode arch=compute_90,code=sm_90`)

## Stage-by-Stage Runtime Summary

| Stage | Command / Config | Source Commit | Wall Time | Pure Sieve Time | Output / Best Norm |
| --- | --- | --- | ---: | ---: | --- |
| LLL | `fplll 5.5.0 -a lll` | `fplll 5.5.0` | `12.60 s` | — | `lll.basis` (`23389.47`, `7.554 GH`) |
| Pruned BKZ-60 | `fplll 5.5.0 -a bkz -b 60 -s default.json -bkzmaxloops 8` | `fplll 5.5.0` | `116.55 s` | — | `bkz60.basis` (`5686.34`, `1.836 GH`) |
| 1-tour GPU BKZ-114 | `hd_sieve --task bkz --BSD 92 --D4F 22 --JUMP 2 --BDH 0` | `05e9bb9` | `1718.31 s` (`28m 38s`) | — | `bkz114.basis` (`4498.39`, `1.453 GH`) |
| GPU Sieve CSD 60 → 135 | `hd_sieve --task sieve --TSD 135 --MLD 120` | `3d3abf1` | `4849.59 s` (`1h 20m 50s`) | `4312.35 s` | `3167.62` (`1.0230 GH`, `868M` vecs) |
| GPU Sieve CSD 135 → 137 (resume) | `hd_sieve --task sieve --CSD 135 --TSD 137 --MLD 120` | `051d04d` | `3672.47 s` (`1h 01m 12s`) | `3374.40 s` | CSD 136: **`3137.02`** (`1.0131 GH`, `1.002B` vecs)<br>CSD 137: **`3128.10`** (`1.0102 GH`, `1.157B` vecs) |
| **Total Active Runtime** | **End-to-end (LLL through CSD 137)** | — | **`10369.52 s` (`2h 52m 50s`)** | **`7686.75 s` (`2h 08m 07s`)** | **`3128.096386` (`norm2 = 9,784,987`)** |

Time to first Hall-of-Fame-beating vector (`3137.02` at CSD 136): **~2h 18m** active wall time (`~8,260 s`).

## Zero-Spill Sieve Configuration

Both sieve segments (`60 → 135` and `135 → 137`) ran with **zero runtime disk spill**
(`.bucket = 0M`, `.sol = 0M`, `.uid = 0M`, `read_bytes = 0`; only end-of-CSD `.pool/`
checkpoints were persisted on NVMe):

```bash
export HD_SIEVE_SEED=0
export HD_PWC_CACHE_GB=120
export HD_SWC_GROW_GB=32
export HD_SWC_GROW_MIN_CSD=112
export HD_HBM_PWC_MIN_CSD=133
export HD_HBM_PWC_GB=76
export HD_HBM_PWC_RESERVE_GB=24
export HD_HBM_PWC_WRITEBACK=1
export HD_PROFILE_BUCKET_STATS=0
export HD_CUDA_BLOCKING_SYNC=0
export HD_REQUIRE_GPU_NATIVE_BWC=1
```

At CSD 137 (`1,157,319,940` vectors, `141,275` chunks, `170.8 GiB` resident pool),
`GPU-BWC` materialized `8,960` buckets directly in HBM/NVLink P2P (`2,835.7 GiB` local +
`2,835.7 GiB` P2P, `0` host fallbacks), with peak host RSS `227.1 GiB` and `77.1 / 139.8 GiB`
HBM used per GPU.

## Verification

- `artifacts/basis-norms.tsv`: exact squared norms, Euclidean norms, and GH ratios for all archived bases and solutions.
- `artifacts/determinant-checks.txt`: exact HNF lattice membership and 4-prime modular determinant equivalence checks against `artifacts/input.raw`.
- `artifacts/runtime-summary.tsv`: stage-by-stage and per-CSD sieve timings.
- Verify file integrity from `artifacts/` with:
  ```bash
  sha256sum -c SHA256SUMS
  ```
