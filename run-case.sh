#!/usr/bin/env bash
set -euo pipefail

case_name=${1:?usage: run-case.sh 4k|16k|64k|128k|1m}
case "$case_name" in
    4k)   args=(4096 0 2048 192 123892) ;;
    16k)  args=(16384 0 1024 85 123785) ;;
    64k)  args=(65536 90 1024 16 122916); prefix=58880 ;;
    128k) args=(131072 90 1024 8 122908); prefix=117888 ;;
    1m)   args=(1000000 99 1024 1 141001); prefix=990080 ;;
    *) exit 2 ;;
esac
env_opts=()
if [[ "$case_name" == 1m ]]; then
    docker exec -w /tmp/pd1228 pd1228-aisbench python3 warm.py "$prefix" 1
    env_opts=(-e PREFIX_LEN_OVERRIDE=990080 -e PREFILL_RANK=0)
elif [[ -n "${prefix:-}" ]]; then
    docker exec -w /tmp/pd1228 pd1228-aisbench python3 warm.py "$prefix"
fi
docker exec "${env_opts[@]}" pd1228-aisbench bash /tmp/pd1228/bench.sh "${args[@]}"
