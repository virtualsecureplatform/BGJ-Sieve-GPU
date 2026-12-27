#!/usr/bin/env bash
set -euo pipefail

REPO="/home/work-bleaker/kmatsuoka/sources/SVP-workspace/BGJ-Sieve-GPU"
W="/mnt/nvme_raid0/bgj-sieve-gpu/work/svp179_seed0"
BASIS="${BASIS:-$W/L_179_0.bkz160.pre}"
RAW="$W/L_179_0.raw"
PIPE_LOG="$W/phase2_pipeline.log"

log() {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$PIPE_LOG"
}

check_solution_in_log() {
    local stage="$1"
    local logfile="$2"
    python3 - "$stage" "$logfile" "$RAW" "$W" <<'PY' | tee -a "$PIPE_LOG"
import math, re, sys
from pathlib import Path

stage, logfile, raw_path, w_dir = sys.argv[1:5]
gh = 3366.303294
target_n2 = 12408006  # strict < 3522.5 (beats HoF 3523)

text = Path(logfile).read_text(errors="replace")
pat = re.compile(r"\[pos\s+0\][^\n]*?vec\s*=\s*\[\s*([-\d\s]+?)\s*\]")
best_n2 = None
best_vec = None
for m in pat.finditer(text):
    vec = [int(x) for x in m.group(1).split()]
    if len(vec) != 179:
        continue
    n2 = sum(x * x for x in vec)
    if n2 > 0 and (best_n2 is None or n2 < best_n2):
        best_n2 = n2
        best_vec = vec

if best_vec is None:
    print(f"  [{stage}] No [pos 0] vector logged.")
    sys.exit(1)

norm = math.sqrt(best_n2)
print(f"  [{stage}] Best [pos 0]: norm={norm:.6f} ({norm/gh:.6f} GH, norm2={best_n2}, margin={target_n2 - best_n2})")

if best_n2 <= target_n2:
    rows = []
    for line in Path(raw_path).read_text().splitlines():
        s = line.strip().strip("[]").strip()
        if s:
            vals = [int(x) for x in s.split()]
            if vals:
                rows.append(vals)
    p = rows[0][0]
    a = [rows[i][0] for i in range(1, 179)]
    lhs = (best_vec[0] - sum(best_vec[i] * a[i - 1] for i in range(1, 179))) % p
    g = 0
    for x in best_vec:
        g = math.gcd(g, abs(x))
    assert lhs == 0, f"HNF membership FAILED: mod p = {lhs}"
    vec_str = "[" + " ".join(str(x) for x in best_vec) + "]\n"
    sol_nvme = Path(w_dir) / f"solution_svp179_seed0_{best_n2}.txt"
    sol_nfs = Path("/home/work-bleaker/kmatsuoka/sources/SVP-workspace") / f"solution_svp179_seed0_{best_n2}.txt"
    sol_nvme.write_text(vec_str)
    sol_nfs.write_text(vec_str)
    print(f"  [{stage}] *** SOLVED SVP-179 SEED 0! Verified mod p == 0, gcd={g}, norm={norm:.6f} ({norm/gh:.6f} GH) ***")
    print(f"  [{stage}] Saved: {sol_nvme} and {sol_nfs}")
    sys.exit(0)

sys.exit(1)
PY
}

run_with_telemetry() {
    local stage="$1"
    local log_dir="$2"
    shift 2
    mkdir -p "$log_dir"
    local logfile="$log_dir/${stage}.log"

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
    "$@" > "$logfile" 2>&1 || rc=$?

    kill "$gpu_pid" "$mem_pid" 2>/dev/null || true
    wait "$gpu_pid" "$mem_pid" 2>/dev/null || true

    local t1 elapsed
    t1=$(date +%s)
    elapsed=$((t1 - t0))
    if (( rc != 0 )); then
        log "ERROR $stage exited rc=$rc after ${elapsed}s (see $logfile)"
        return "$rc"
    fi
    log "DONE $stage in ${elapsed}s ($(printf '%dh %02dm %02ds' $((elapsed/3600)) $(((elapsed%3600)/60)) $((elapsed%60))))"
    return 0
}

log "=== SVP-179 seed 0 Phase 2 Zero-Spill Sieve (BGJ2 <=145, tuned BGJ3 repeat=4 @ 146-147) ==="

# Step 2A: CSD 60 -> 145 (BGJ2 batch0=128, zero spill)
if [[ ! -f "$W/csd145.done" ]]; then
    rm -rf "$W/sieve_csd145"
    mkdir -p "$W/sieve_csd145"
    log "START csd60_145: --TSD 145 --MLD 120 (BGJ2, arena=580G, bwc=240G, batch0=128, zero spill)"
    run_with_telemetry "sieve145" "$W/logs/csd60_145" \
        env HD_PWC_CACHE_GB=560 \
            HD_HOST_ARENA_INITIAL_GB=580 \
            HD_BWC_CACHE_GB=240 \
            HD_BWC_SSD_GB=256 \
            HD_BWC_LAZY_SYNC=1 \
            HD_HBM_BWC_GB=0 \
            HD_GPU_NATIVE_BWC=0 \
            HD_BGJ2_REDUCER_THREADS=10 \
            HD_BUCKET_THREADS=12 \
            HD_FULL_WAVE_BATCH0=1 \
            HD_BUC_DOUBLE_BUFFER=1 \
            HD_BUC_KERNEL_BLOCKS=104 \
            HD_PROFILE_BUCKET_STATS=0 \
            HD_SIEVE_SEED=0 \
            HD_BGJ3_MIN_CSD=146 \
            bash "$REPO/tools/run_a100x2.sh" \
                sieve svp179_seed0/sieve_csd145 \
                --task sieve --input "$BASIS" --TSD 145 --MLD 120
    touch "$W/csd145.done"
    if check_solution_in_log "csd60_145" "$W/logs/csd60_145/sieve145.log"; then
        log "=== SOLVED AT CSD 145! Stopping early. ==="
        exit 0
    fi
fi

# Step 2B: CSD 145 -> 146 (tuned BGJ3 repeat=4, 2 threads/GPU, zero pool spill)
if [[ ! -f "$W/csd146.done" ]]; then
    log "Cloning CSD 145 checkpoint to sieve_csd146 via XFS reflink..."
    rm -rf "$W/sieve_csd146"
    cp -a --reflink=always "$W/sieve_csd145" "$W/sieve_csd146"
    rm -rf "$W/sieve_csd146/.bucket" "$W/sieve_csd146/.sol" "$W/sieve_csd146/.uid"
    mkdir -p "$W/sieve_csd146/.bucket"/{0,1} "$W/sieve_csd146/.sol"/{0,1} "$W/sieve_csd146/.uid"/{0,1}

    log "START csd146: --CSD 145 --TSD 146 --MLD 120 (BGJ3 repeat=4, 4 red, arena=660G, bwc=180G, zero pool spill)"
    run_with_telemetry "sieve146" "$W/logs/csd146" \
        env HD_RESUME_COMPLETED_CSD=145 \
            HD_PWC_CACHE_GB=640 \
            HD_HOST_ARENA_INITIAL_GB=660 \
            HD_BWC_CACHE_GB=180 \
            HD_BWC_SSD_GB=320 \
            HD_BWC_LAZY_SYNC=1 \
            HD_HBM_BWC_GB=0 \
            HD_GPU_NATIVE_BWC=0 \
            HD_BUCKET_THREADS=12 \
            HD_FULL_WAVE_BATCH0=1 \
            HD_BUC_DOUBLE_BUFFER=1 \
            HD_BUC_KERNEL_BLOCKS=104 \
            HD_PROFILE_BUCKET_STATS=0 \
            HD_SIEVE_SEED=0 \
            HD_BGJ3_MIN_CSD=146 \
            HD_USE_BGJ3L=0 \
            HD_RED_GRAM_SLIMIT_GB=35 \
            HD_BGJ3_REPEAT=4 \
            bash "$REPO/tools/run_a100x2.sh" \
                sieve svp179_seed0/sieve_csd146 \
                --task sieve --input "$BASIS" --CSD 145 --TSD 146 --MLD 120
    touch "$W/csd146.done"
    if check_solution_in_log "csd146" "$W/logs/csd146/sieve146.log"; then
        log "=== SOLVED AT CSD 146! Stopping early. ==="
        exit 0
    fi
fi

# Step 2C: Quick Dual-Hash Gate 1 at CSD 146 (ESD = 33, 60 min)
if [[ ! -f "$W/dh146.done" ]]; then
    log "Cloning CSD 146 checkpoint to sieve_csd146_dh via XFS reflink..."
    rm -rf "$W/sieve_csd146_dh"
    cp -a --reflink=always "$W/sieve_csd146" "$W/sieve_csd146_dh"
    rm -rf "$W/sieve_csd146_dh/.bucket" "$W/sieve_csd146_dh/.sol" "$W/sieve_csd146_dh/.uid"
    mkdir -p "$W/sieve_csd146_dh/.bucket"/{0,1} "$W/sieve_csd146_dh/.sol"/{0,1} "$W/sieve_csd146_dh/.uid"/{0,1}

    log "START dh146: --task dh --POS 0 (ESD=33, HD_DH_MAXTIME=3600, arena=745G, bwc=96G)"
    run_with_telemetry "dh146" "$W/logs/csd146_dh" \
        env HD_DH_MAXTIME=3600 \
            HD_PWC_CACHE_GB=640 \
            HD_HOST_ARENA_INITIAL_GB=745 \
            HD_BWC_CACHE_GB=96 \
            HD_BWC_SSD_GB=256 \
            HD_BWC_LAZY_SYNC=1 \
            HD_HBM_BWC_GB=0 \
            HD_GPU_NATIVE_BWC=0 \
            HD_BUCKET_THREADS=12 \
            HD_SIEVE_SEED=0 \
            bash "$REPO/tools/run_a100x2.sh" \
                sieve svp179_seed0/sieve_csd146_dh \
                --task dh --input "$BASIS" --POS 0
    touch "$W/dh146.done"
    rm -rf "$W/sieve_csd146_dh"
    if check_solution_in_log "dh146" "$W/logs/csd146_dh/dh146.log"; then
        log "=== SOLVED AT DH146! Stopping early. ==="
        exit 0
    fi
fi

# Step 2D: CSD 146 -> 147 (tuned BGJ3 repeat=4, 2 threads/GPU, zero pool spill)
if [[ ! -f "$W/csd147.done" ]]; then
    log "Cloning CSD 146 checkpoint to sieve_csd147 via XFS reflink..."
    rm -rf "$W/sieve_csd147"
    cp -a --reflink=always "$W/sieve_csd146" "$W/sieve_csd147"
    rm -rf "$W/sieve_csd147/.bucket" "$W/sieve_csd147/.sol" "$W/sieve_csd147/.uid"
    mkdir -p "$W/sieve_csd147/.bucket"/{0,1} "$W/sieve_csd147/.sol"/{0,1} "$W/sieve_csd147/.uid"/{0,1}

    log "START csd147: --CSD 146 --TSD 147 --MLD 120 (BGJ3 repeat=4, 4 red, arena=756G, bwc=100G, zero pool spill)"
    run_with_telemetry "sieve147" "$W/logs/csd147" \
        env HD_RESUME_COMPLETED_CSD=146 \
            HD_PWC_CACHE_GB=736 \
            HD_HOST_ARENA_INITIAL_GB=756 \
            HD_BWC_CACHE_GB=100 \
            HD_BWC_SSD_GB=320 \
            HD_BWC_LAZY_SYNC=1 \
            HD_HBM_BWC_GB=0 \
            HD_GPU_NATIVE_BWC=0 \
            HD_BUCKET_THREADS=12 \
            HD_FULL_WAVE_BATCH0=1 \
            HD_BUC_DOUBLE_BUFFER=1 \
            HD_BUC_KERNEL_BLOCKS=104 \
            HD_PROFILE_BUCKET_STATS=0 \
            HD_SIEVE_SEED=0 \
            HD_BGJ3_MIN_CSD=146 \
            HD_USE_BGJ3L=0 \
            HD_RED_GRAM_SLIMIT_GB=35 \
            HD_BGJ3_REPEAT=4 \
            bash "$REPO/tools/run_a100x2.sh" \
                sieve svp179_seed0/sieve_csd147 \
                --task sieve --input "$BASIS" --CSD 146 --TSD 147 --MLD 120
    touch "$W/csd147.done"
    if check_solution_in_log "csd147" "$W/logs/csd147/sieve147.log"; then
        log "=== SOLVED AT CSD 147! Stopping early. ==="
        exit 0
    fi
fi

# Step 2E: Dual-Hash Gate 2 at CSD 147 (ESD = 32, 120 min)
log "Cloning CSD 147 checkpoint to sieve_csd147_dh via XFS reflink..."
rm -rf "$W/sieve_csd147_dh"
cp -a --reflink=always "$W/sieve_csd147" "$W/sieve_csd147_dh"
rm -rf "$W/sieve_csd147_dh/.bucket" "$W/sieve_csd147_dh/.sol" "$W/sieve_csd147_dh/.uid"
mkdir -p "$W/sieve_csd147_dh/.bucket"/{0,1} "$W/sieve_csd147_dh/.sol"/{0,1} "$W/sieve_csd147_dh/.uid"/{0,1}

log "START dh147: --task dh --POS 0 (ESD=32, HD_DH_MAXTIME=7200, arena=804G, bwc=64G)"
run_with_telemetry "dh147" "$W/logs/csd147_dh" \
    env HD_DH_MAXTIME=7200 \
        HD_PWC_CACHE_GB=736 \
        HD_HOST_ARENA_INITIAL_GB=804 \
        HD_BWC_CACHE_GB=64 \
        HD_BWC_SSD_GB=256 \
        HD_BWC_LAZY_SYNC=1 \
        HD_HBM_BWC_GB=0 \
        HD_GPU_NATIVE_BWC=0 \
        HD_BUCKET_THREADS=12 \
        HD_SIEVE_SEED=0 \
        bash "$REPO/tools/run_a100x2.sh" \
            sieve svp179_seed0/sieve_csd147_dh \
            --task dh --input "$BASIS" --POS 0

check_solution_in_log "dh147" "$W/logs/csd147_dh/dh147.log" || true
log "=== Phase 2 COMPLETE ==="
