#!/usr/bin/env bash
set -euo pipefail

REPO="/home/work-bleaker/kmatsuoka/sources/SVP-workspace/BGJ-Sieve-GPU"
W="/mnt/nvme_raid0/bgj-sieve-gpu/work/svp179_seed0"
SYSROOT_LIB="/home/local/kmatsuoka/bgj-sieve-gpu/sysroot/usr/lib/x86_64-linux-gnu"
PIPE_LOG="$W/phase1_pipeline.log"

log() {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$PIPE_LOG"
}

check_basis_full() {
    local stage="$1"
    local basis="$2"
    local gso_out="$3"
    python3 "$REPO/tools/check_basis_det_mod.py" "$W/L_179_0.raw" "$basis" >> "$PIPE_LOG" 2>&1
    LD_LIBRARY_PATH="$SYSROOT_LIB" "$W/dump_gso" "$basis" > "$gso_out"
    python3 - "$stage" "$basis" "$gso_out" "$W" <<'PY' | tee -a "$PIPE_LOG"
import math, sys
from pathlib import Path

stage, basis_path, gso_path, w_dir = sys.argv[1:5]
gh = 3366.303294
target_norm2 = 12408006  # strict < 3522.5 (beats HoF 3523)

rows = []
for line in Path(basis_path).read_text().splitlines():
    s = line.strip().strip('[]').strip()
    if s:
        vals = [int(x) for x in s.split()]
        if vals:
            rows.append(vals)
assert len(rows) == 179, f"Expected 179 rows, got {len(rows)}"

norms2 = [sum(x * x for x in r) for r in rows]
b0_n2 = norms2[0]
min_n2 = min(norms2)
min_idx = norms2.index(min_n2)

p = [float(x) for x in Path(gso_path).read_text().split()]
n = len(p); m = (n - 1) / 2.0
sl = sum((i - m) * x for i, x in enumerate(p)) / sum((i - m) ** 2 for i in range(n))
t146 = math.exp(sum(p[n-146:]) / 146 + math.lgamma(74) / 146 - 0.5 * math.log(math.pi))
t147 = math.exp(sum(p[n-147:]) / 147 + math.lgamma(74.5) / 147 - 0.5 * math.log(math.pi))
h32 = math.exp(sum(p[:32]) / 32)

print(
    f"  [{stage}] det=OK | ||b_0||={math.sqrt(b0_n2):.2f} ({math.sqrt(b0_n2)/gh:.4f} GH, n2={b0_n2}) "
    f"| min_row=b_{min_idx} ||b_{min_idx}||={math.sqrt(min_n2):.2f} ({math.sqrt(min_n2)/gh:.4f} GH, n2={min_n2})"
)
print(
    f"  [{stage}] slope={sl:.6f} | tailGH146={t146:.2f} ({t146/gh:.4f} GH) "
    f"| tailGH147={t147:.2f} ({t147/gh:.4f} GH) | head32={h32:.2f} ({h32/gh:.4f} GH)"
)
if min_idx != 0:
    print(f"  [{stage}] NOTE: shortest vector is at row {min_idx} (NOT row 0), shorter by {math.sqrt(b0_n2)-math.sqrt(min_n2):.2f}!")
if min_n2 <= target_norm2:
    vec = rows[min_idx]
    sol_path = Path(w_dir) / f"solution_svp179_seed0_{min_n2}.txt"
    sol_path.write_text("[" + " ".join(str(x) for x in vec) + "]\n")
    print(f"  [{stage}] *** TARGET BEATEN! Saved {sol_path} (norm={math.sqrt(min_n2):.6f}, {math.sqrt(min_n2)/gh:.6f} GH) ***")
PY
}

run_stage() {
    local stage="$1"
    local in_basis="$2"
    local out_basis="$3"
    local bsd="$4"
    local d4f="$5"
    local jump="$6"
    local arena_gb="$7"
    local bwc_gb="$8"
    local full_wave="${9:-1}"

    if [[ -s "$out_basis" ]]; then
        log "Skipping $stage (already exists: $out_basis)"
        return 0
    fi

    local rel_work="svp179_seed0/${stage}_work"
    local work="/mnt/nvme_raid0/bgj-sieve-gpu/work/${rel_work}"
    local log_dir="$W/logs/${stage}"
    rm -rf "$work"
    mkdir -p "$work" "$log_dir"
    cp "$in_basis" "$work/input.basis"

    log "START $stage: BSD=$bsd D4F=$d4f JUMP=$jump BDH=0 arena=${arena_gb}G bwc=${bwc_gb}G input=$(basename "$in_basis")"
    local t0
    t0=$(date +%s)

    nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used --format=csv -l 10 > "$log_dir/gpu.csv" 2>&1 &
    local gpu_pid=$!
    (
        echo "timestamp,mem_used_gib,mem_avail_gib"
        while true; do
            awk '/MemTotal:/{t=$2}/MemAvailable:/{a=$2} END{printf "%s,%.2f,%.2f\n", strftime("%Y-%m-%dT%H:%M:%SZ"), (t-a)/1048576, a/1048576}' /proc/meminfo
            sleep 10
        done
    ) > "$log_dir/memory.csv" &
    local mem_pid=$!

    local rc=0
    HD_HOST_ARENA_INITIAL_GB="$arena_gb" \
    HD_BWC_CACHE_GB="$bwc_gb" \
    HD_BWC_SSD_GB=256 \
    HD_HBM_BWC_GB=0 \
    HD_GPU_NATIVE_BWC=0 \
    HD_BGJ2_REDUCER_THREADS=10 \
    HD_BUCKET_THREADS=12 \
    HD_FULL_WAVE_BATCH0="$full_wave" \
    HD_BUC_DOUBLE_BUFFER=1 \
    HD_BUC_KERNEL_BLOCKS=104 \
    HD_PROFILE_BUCKET_STATS=0 \
    HD_SIEVE_SEED=0 \
    HD_BGJ3_MIN_CSD=150 \
    bash "$REPO/tools/run_a100x2.sh" \
        sieve "$rel_work" \
        --task bkz --input input.basis --output out.basis \
        --BSD "$bsd" --D4F "$d4f" --JUMP "$jump" --BDH 0 \
        > "$log_dir/${stage}.log" 2>&1 || rc=$?

    kill "$gpu_pid" "$mem_pid" 2>/dev/null || true
    wait "$gpu_pid" "$mem_pid" 2>/dev/null || true

    local t1 elapsed
    t1=$(date +%s)
    elapsed=$((t1 - t0))
    if (( rc != 0 )); then
        log "ERROR $stage failed with rc=$rc after ${elapsed}s (see $log_dir/${stage}.log)"
        exit "$rc"
    fi

    cp "$work/out.basis" "$out_basis"
    log "DONE $stage in ${elapsed}s ($(printf '%dh %02dm %02ds' $((elapsed/3600)) $(((elapsed%3600)/60)) $((elapsed%60))))"
    check_basis_full "$stage" "$out_basis" "${out_basis}.gso"

    rm -rf "$work"
}

log "=== SVP-179 seed 0 Phase 1 GPU BKZ (2x A100-40GB + 1TB RAM, JUMP=9) ==="
run_stage "bkz124" "$W/L_179_0.lll_bkz60"  "$W/L_179_0.bkz124.pre" 100 24 9  64  64 0
run_stage "bkz144" "$W/L_179_0.bkz124.pre" "$W/L_179_0.bkz144.pre" 118 26 9  64  64 1
run_stage "bkz154" "$W/L_179_0.bkz144.pre" "$W/L_179_0.bkz154.pre" 128 26 9 112  96 1
run_stage "bkz160" "$W/L_179_0.bkz154.pre" "$W/L_179_0.bkz160.pre" 132 28 12 160 128 1
log "=== Phase 1 GPU BKZ COMPLETE ==="
