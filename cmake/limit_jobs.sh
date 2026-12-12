#!/usr/bin/env bash
# Serializes heavy compiler/shader invocations into N flock slots even under unbounded `make -j`.
lock_dir="$1"
max_jobs="$2"
shift 2

if [[ -z "$max_jobs" || "$max_jobs" -le 0 ]] || ! command -v flock >/dev/null 2>&1; then
    exec "$@"
fi

mkdir -p "$lock_dir"
slot=$(( $$ % max_jobs ))
acquired=0
attempt=0
while [[ "$acquired" -eq 0 ]]; do
    for ((i = 0; i < max_jobs; ++i)); do
        cur=$(( (slot + i) % max_jobs ))
        exec 9>"$lock_dir/slot_${cur}.lock"
        if flock -n 9; then
            acquired=1
            break
        fi
        exec 9>&-
    done
    if [[ "$acquired" -eq 0 ]]; then
        wait_slot=$(( (slot + attempt) % max_jobs ))
        attempt=$(( attempt + 1 ))
        exec 9>"$lock_dir/slot_${wait_slot}.lock"
        if flock -w 1 9; then
            acquired=1
        else
            exec 9>&-
        fi
    fi
done

"$@"
rc=$?
exec 9>&-
exit "$rc"
