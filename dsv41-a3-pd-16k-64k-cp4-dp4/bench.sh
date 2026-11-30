#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
source "${PD_CONFIG:-$root/pd.env}"
: "${PREFILL_IP:?set PREFILL_IP in pd.env}" "${DECODE_IP:?set DECODE_IP in pd.env}"
: "${MODEL_PATH:?set MODEL_PATH in pd.env}"
export NO_PROXY="127.0.0.1,localhost,$PREFILL_IP,$DECODE_IP${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec "${AIS_PYTHON:-python}" "$root/bench_pd.py" \
    --model-path "$MODEL_PATH" --ais-bench-bin "${AIS_BENCH_BIN:-ais_bench}" \
    --prefill-url "http://$PREFILL_IP:${PREFILL_PORT:-25126}" \
    --decode-url "http://$DECODE_IP:${DECODE_PORT:-25127}" \
    --port "${ROUTER_PORT:-26626}" "$@"
