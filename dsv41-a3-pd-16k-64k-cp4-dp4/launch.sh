#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
role=$1
case "$role" in
    prefill|decode|router) ;;
    *) echo "Usage: bash launch.sh {prefill|decode|router} [--dry-run]" >&2; exit 2 ;;
esac
if (( $# > 2 )) || [[ -n "${2:-}" && "$2" != --dry-run ]]; then
    echo "Usage: bash launch.sh {prefill|decode|router} [--dry-run]" >&2
    exit 2
fi
source "${PD_CONFIG:-$root/pd.env}"
: "${PREFILL_IP:?set PREFILL_IP in pd.env}" "${DECODE_IP:?set DECODE_IP in pd.env}"
prefill_port=${PREFILL_PORT:-25126}
decode_port=${DECODE_PORT:-25127}
bootstrap_port=${BOOTSTRAP_PORT:-28126}
router_port=${ROUTER_PORT:-26626}
served_model=dsv41-a3-int8-indexer

if [[ "$role" == router ]]; then
    export NO_PROXY="127.0.0.1,localhost,$PREFILL_IP,$DECODE_IP${NO_PROXY:+,$NO_PROXY}"
    export no_proxy="$NO_PROXY"
    command=("${ROUTER_BIN:-sgl-router}" --model-id "$served_model" --no-tokenizer
        --worker-urls "http://$PREFILL_IP:$prefill_port" "http://$DECODE_IP:$decode_port"
        --host 127.0.0.1 --port "$router_port" --dp-aware
        --dp-rank-policy round_robin --decode-dp-rank-policy round_robin)
else
    source "$root/worker-env.sh"
    eplb_steps=1024
    if [[ "$role" == prefill ]]; then
        export DEEPEP_HCCL_BUFFSIZE=1152
        role_args=(--host "$PREFILL_IP" --port "$prefill_port"
            --disaggregation-bootstrap-port "$bootstrap_port" --deepep-mode normal
            --attn-dp-size 4 --enable-prefill-cp --attn-cp-size 4 --cp-strategy interleave
            --chunked-prefill-size 12288 --max-prefill-tokens 3072 --disable-cuda-graph)
    else
        export DEEPEP_HCCL_BUFFSIZE=384
        eplb_steps=4096
        role_args=(--host "$DECODE_IP" --port "$decode_port" --deepep-mode low_latency
            --attn-dp-size 16 --cuda-graph-bs-decode 1 2 4)
    fi
    command=("${SERVER_PYTHON:-python}" -m sglang.launch_server
        --json-model-override-args '{"quantization_config": null}' --model-path "$MODEL_PATH"
        --served-model-name "$served_model" --language-model-only --trust-remote-code
        --device npu --attention-backend dsv4 --quantization modelslim --dtype bfloat16
        --kv-cache-dtype bfloat16 --tp-size 16 --ep-size 16
        --page-size 128 --context-length 147456 --max-total-tokens 163840
        --mem-fraction-static 0.87 --max-running-requests 64 --enable-dp-lm-head
        --moe-a2a-backend deepep --enable-eplb --ep-num-redundant-experts 16
        --eplb-algorithm deepseek --eplb-rebalance-num-iterations "$eplb_steps"
        --eplb-rebalance-layers-per-chunk 1
        --speculative-algorithm DSPARK --speculative-draft-model-path "$MODEL_PATH"
        --speculative-draft-model-quantization unquant --speculative-draft-attention-backend dsv4
        --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5
        --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake
        --disable-overlap-schedule --enable-cache-report --skip-server-warmup
        --random-seed 12345 --watchdog-timeout 900 "${role_args[@]}")
fi
printf '$'
printf ' %q' "${command[@]}"
printf '\n'
if [[ "${2:-}" == --dry-run ]]; then
    exit 0
fi
exec "${command[@]}"
