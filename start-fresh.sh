#!/usr/bin/env bash
set -euo pipefail

role=${1:?usage: start-fresh.sh prefill|decode|aisbench [standard|million]}
profile=${2:-standard}
bundle=$(cd "$(dirname "$0")" && pwd)
weights=/home/weight
registry=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang
server_image="$registry@sha256:7e941d7cc78ed412cc893c2bdf946cccf4fbd46e0cb37658cb95d705cb776355"
bench_image="$registry@sha256:006f70c2a09c66b03ef68120efb7b7ee4ec2ddb3ca35e83e19e0fc560fe78589"

if [[ "$role" == aisbench ]]; then
    benchmark_source=${AISBENCH_SOURCE:-/home/y30082119/benchmark}
    test "$(git -C "$benchmark_source" rev-parse HEAD)" = 272dfb716de341ddaef8991cfbb6c1c882b8ff29
    dataset=/home/w00937173/run_file/ShareGPT_V3_unfiltered_cleaned_split.json
    docker run -d --name pd1228-aisbench --net host \
        -v "$bundle:/tmp/pd1228" -w /tmp/pd1228 \
        -v "$weights:$weights:ro" -v "$dataset:$dataset:ro" \
        -v "$benchmark_source:/opt/aisbench-source:ro" "$bench_image" sleep infinity
    docker exec pd1228-aisbench bash -c '
        cp -a /opt/aisbench-source /tmp/aisbench-source
        python3 -m pip install /tmp/aisbench-source
        python3 corpus.py
        ais_bench --help >/dev/null'
    exit
fi

case "$role:$profile" in
    prefill:standard) launch=launch-prefill.sh ;;
    decode:standard) launch=launch-decode.sh ;;
    prefill:million) launch=launch-million-prefill-dp8.sh ;;
    decode:million) launch=launch-million.sh ;;
    *) echo 'usage: start-fresh.sh prefill|decode|aisbench [standard|million]' >&2; exit 2 ;;
esac
name="pd1228-$role"
docker run -d --name "$name" --net host --shm-size 256g \
    --device=/dev/davinci{0..7} --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/sbin:/usr/local/sbin:ro \
    -v "$weights:$weights:ro" -v "$bundle:/work" -w /work \
    "$server_image" sleep infinity
docker exec -d "$name" bash -c 'bash "$1" >"$2" 2>&1' bash "$launch" "fresh-$role-$profile.log"
if [[ "$role" == decode ]]; then
    router=router.py
    if [[ "$profile" == million ]]; then router=router-million.py; fi
    docker exec -d "$name" bash -c 'python3 "$1" >fresh-router.log 2>&1' bash "$router"
fi
