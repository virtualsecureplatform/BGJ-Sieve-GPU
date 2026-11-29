#!/bin/bash
# Sourced by diagnose_pump.sbatch in an isolated trial directory.
inputs=("${seed}"/scheduled-bkz/bkz-checkpoints/*/stage-040-*.basis)
[[ ${#inputs[@]} == 1 && -f "${inputs[0]}" ]]
cp "${inputs[0]}" input.basis
sha256sum input.basis "${TUNING_SNAPSHOT}/app/hd_sieve" > sha256.txt
for kind in pool bucket sol uid; do mkdir -p ".${kind}/0" ".${kind}/1"; done
remaining=$(( started + TUNING_BUDGET_SECONDS - $(date +%s) - 100 ))
if [[ -n "${TUNING_SCREEN_REDUCERS:-}" ]]; then
    export APPTAINERENV_HD_BGJ2_REDUCER_THREADS="${TUNING_SCREEN_REDUCERS}"
    (( remaining >= 1500 )) || exit 2
    remaining=1500
fi
if [[ -n "${TUNING_PAIR_REDUCERS:-}" ]]; then
    export APPTAINERENV_HD_BGJ2_REDUCER_THREADS="${TUNING_PAIR_REDUCERS}"
    (( remaining >= 43200 )) || exit 2
    remaining=43200
fi
(( remaining > 60 ))
trial_start=$(date +%s)
timeout --kill-after=20 "${remaining}" apptainer exec --cleanenv --nv --bind "${base}" "${sif}" \
    bash -c 'echo "$$" > solver.pid; exec "$@"' bash "${TUNING_SNAPSHOT}/app/hd_sieve" \
    --input input.basis --task bkz --BSD 120 --D4F 26 --JUMP 9 --BDH 0 --STI 0 --STOP_INDEX 9 \
    --output output.basis > pump.log 2>&1 &
trial=$!
(
    while kill -0 "${trial}" 2>/dev/null; do
        date -Is
        timeout 10 nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used \
          --format=csv,noheader,nounits || true
        if [[ -s solver.pid ]]; then
            read -r pid < solver.pid
            ps -p "${pid}" -o pid,time,rss,stat || true
            cat "/proc/${pid}/io" 2>/dev/null || true
        fi
        sleep 900
    done
) > utilization.log 2>&1 &
monitor=$!
trap 'kill "${monitor}" 2>/dev/null || true' EXIT
rc=0
wait "${trial}" || rc=$?
printf '%s\n' "$(( $(date +%s) - trial_start ))" > pump.wall-seconds
printf '%s\n' "${rc}" > pump.exit-code
if (( rc == 0 )); then
    python3 "${TUNING_SNAPSHOT}/tools/check_basis_det_mod.py" "${seed}/input.raw" output.basis > determinant.log
    if [[ -n "${TUNING_PAIR_REDUCERS:-}" ]]; then
        dump="${base}/runs/svp169-search/potlll-simulation-20261105-184254/dump_gso"
        apptainer exec --cleanenv --bind "${base}" "${sif}" "${dump}" output.basis > output.gso
    fi
fi
if [[ -n "${TUNING_SCREEN_REDUCERS:-}" ]] && (( rc == 124 )); then
    exit 0
fi
exit "${rc}"
