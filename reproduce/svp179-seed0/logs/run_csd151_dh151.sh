#!/usr/bin/env bash
set -euo pipefail

REPO="/home/work-bleaker/kmatsuoka/sources/SVP-workspace/BGJ-Sieve-GPU"
W="/mnt/nvme_raid0/bgj-sieve-gpu/work/svp179_seed0"
BASIS="$W/L_179_0.bkz160.pre"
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
target_n2 = 12106920  # strict < 3479.5 (beats HoF 3480, dim 179 seed 18)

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

BTHREADS="${CSD151_BTHREADS:-24}"
REPEAT="${CSD151_REPEAT:-10}"
ALPHA2="${CSD151_ALPHA2:-0.295}"

log "=== SVP-179 seed 0 Phase 2E: CSD 150 -> 151 (BGJ3 t=4 b1=128 tpb=2 rep=$REPEAT a2=$ALPHA2 bt=$BTHREADS lock-free BWC scatter, z1_every=3, BWC=200G zero-spill) + DH151 (ESD=28) ==="

if [[ ! -f "$W/csd151.done" ]]; then
    log "Cloning CSD 150 checkpoint to sieve_csd151 via XFS reflink..."
    rm -rf "$W/sieve_csd151"
    cp -a --reflink=always "$W/sieve_csd150" "$W/sieve_csd151"
    rm -rf "$W/sieve_csd151/.bucket" "$W/sieve_csd151/.sol" "$W/sieve_csd151/.uid"
    mkdir -p "$W/sieve_csd151/.bucket"/{0,1} "$W/sieve_csd151/.sol"/{0,1} "$W/sieve_csd151/.uid"/{0,1}

    log "START csd151: --CSD 150 --TSD 151 --MLD 120 (BGJ3 t=4 b1=128 tpb=2 rep=$REPEAT a2=$ALPHA2 bt=$BTHREADS batch0=16 z1_every=3 BWC=200G PWC=648G/arena=660G)"
    run_with_telemetry "sieve151" "$W/logs/csd151" \
        env HD_RESUME_COMPLETED_CSD=150 \
            HD_AUTO_REPORT_SEC=900 \
            HD_FAST_LOAD=1 \
            HD_SKIP_LOAD_CHECK=1 \
            HD_THP_ARENA=1 \
            HD_COMPACT_UID_TABLE=1 \
            HD_PWC_PFCH_AHEAD=256 \
            HD_PWC_IO_THREADS=24 \
            HD_PWC_MAX_SYNC=32 \
            HD_PWC_EAGER_ZONE1_SYNC=1 \
            HD_PWC_PIN_PREFIX=1 \
            HD_PWC_SPILL_FLAT=1 \
            HD_PWC_INTERLEAVE_TARGET=1059000 \
            HD_ZONE1_INSERT_EVERY=3 \
            HD_PWC_CACHE_GB=648 \
            HD_HOST_ARENA_INITIAL_GB=660 \
            HD_BWC_CACHE_GB=200 \
            HD_BWC_SSD_GB=400 \
            HD_BWC_MAX_READY=15 \
            HD_BWC_IO_THREADS=24 \
            HD_BWC_MAX_SYNC=32 \
            HD_BWC_SPILL_FLAT=1 \
            HD_BWC_LAZY_SYNC=1 \
            HD_HBM_BWC_GB=0 \
            HD_GPU_NATIVE_BWC=0 \
            HD_BUCKET_THREADS="$BTHREADS" \
            HD_FULL_WAVE_BATCH0=16 \
            HD_BUC_DOUBLE_BUFFER=1 \
            HD_BUC_KERNEL_BLOCKS=104 \
            HD_BUC_MAX_SIZE_SCALE=0.92 \
            HD_PROFILE_BUCKET_STATS=0 \
            HD_SIEVE_SEED=0 \
            HD_BGJ3_MIN_CSD=146 \
            HD_USE_BGJ3L=0 \
            HD_RED_GRAM_SLIMIT_GB=39 \
            HD_BGJ3_REDUCER_THREADS=4 \
            HD_BGJ3_BATCH1=128 \
            HD_BGJ3_TPB=2 \
            HD_BGJ3_REPEAT="$REPEAT" \
            HD_BGJ3_ALPHA2="$ALPHA2" \
            HD_BGJ3_GPU_UID_DEDUP=1 \
            bash "$REPO/tools/run_a100x2.sh" \
                sieve svp179_seed0/sieve_csd151 \
                --task sieve --input "$BASIS" --CSD 150 --TSD 151 --MLD 120
    touch "$W/csd151.done"
    if check_solution_in_log "csd151" "$W/logs/csd151/sieve151.log"; then
        log "=== SOLVED AT CSD 151! Stopping early. ==="
        exit 0
    fi
fi

# Dual-Hash Gate 6 at CSD 151 (ESD = 28, 360 min = 6h)
log "Cloning CSD 151 checkpoint to sieve_csd151_dh via XFS reflink..."
rm -rf "$W/sieve_csd151_dh"
cp -a --reflink=always "$W/sieve_csd151" "$W/sieve_csd151_dh"
rm -rf "$W/sieve_csd151_dh/.bucket" "$W/sieve_csd151_dh/.sol" "$W/sieve_csd151_dh/.uid"
mkdir -p "$W/sieve_csd151_dh/.bucket"/{0,1} "$W/sieve_csd151_dh/.sol"/{0,1} "$W/sieve_csd151_dh/.uid"/{0,1}

log "START dh151: --task dh --POS 0 (ESD=28, HD_DH_MAXTIME=21600, fast_load+skip_chk+THP+pin+interleave, PWC=776G, arena=788G, BWC=72G)"
run_with_telemetry "dh151" "$W/logs/csd151_dh" \
    env HD_DH_MAXTIME=21600 \
        HD_FAST_LOAD=1 \
        HD_SKIP_LOAD_CHECK=1 \
        HD_THP_ARENA=1 \
        HD_COMPACT_UID_TABLE=1 \
        HD_PWC_IO_THREADS=24 \
        HD_PWC_PIN_PREFIX=1 \
        HD_PWC_INTERLEAVE_TARGET=1059000 \
        HD_PWC_CACHE_GB=776 \
        HD_HOST_ARENA_INITIAL_GB=788 \
        HD_BWC_CACHE_GB=72 \
        HD_BWC_SSD_GB=256 \
        HD_BWC_LAZY_SYNC=1 \
        HD_HBM_BWC_GB=0 \
        HD_GPU_NATIVE_BWC=0 \
        HD_BUCKET_THREADS=12 \
        HD_SIEVE_SEED=0 \
        bash "$REPO/tools/run_a100x2.sh" \
            sieve svp179_seed0/sieve_csd151_dh \
            --task dh --input "$BASIS" --POS 0

check_solution_in_log "dh151" "$W/logs/csd151_dh/dh151.log" || true
log "=== Phase 2E (CSD 151 + DH151) COMPLETE ==="
