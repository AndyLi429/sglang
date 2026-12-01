#!/usr/bin/env bash
: "${PREFILL_IP:?Set PREFILL_IP}"
: "${DECODE_IP:?Set DECODE_IP}"
set -- prefill cold-eplb-fused-slo
set -eo pipefail
role=${1:?prefill or decode}
limit=${2:?standard, latency, or million}
source /tmp/dsv41-a3-moe-runtime-20261119/env.sh
model=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8
fusion=/tmp/dsv41-a3-throughput-next-20261124
premix=/tmp/dsv41-a3-mhc-premix-151
gmm=/tmp/dsv41-issue26-pd/fusion
coeff=/tmp/dsv41-a3-mhc-coeff-20261120/round1/coeff-only-a3
coeff_opp=$coeff/opp/vendors/sgl_mhc_coeff_transformer
test -d "$gmm/gmm_opp/op_api"
export PYTHONPATH="$gmm/runtime/python:$gmm/kernel_site:$fusion:$premix:$coeff:$PYTHONPATH"
export ASCEND_CUSTOM_OPP_PATH="$coeff_opp:$ASCEND_CUSTOM_OPP_PATH:$gmm/gmm_opp"
export LD_LIBRARY_PATH="$coeff_opp/op_api/lib:$LD_LIBRARY_PATH"
export SGLANG_NPU_MHC_COEFF_BUILD_DIR="$coeff/torch-extensions/sglang_mhc_coeff_a3"
export SGLANG_A3_MHC_PREMIX_MODE=premix
export SGLANG_NPU_DSV41_A3_ENGRAM_E8M0_LUT=1 SGLANG_NPU_DSV41_A3_MHC_POST=1
export SGLANG_NPU_DSV41_A3_MHC_COEFF=1
export SGLANG_NPU_DSV41_A3_SWIGLU_QUANT=1 SGLANG_SIMULATE_ACC_LEN=-1
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_RAGGED_VERIFY_MODE=static
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true MC_USE_TENT=1
export SGLANG_NPU_DSV41_A3_DISPATCH_FFN_W4A8=0
if [[ "$role" == decode && "$limit" == *-fused-slo ]]; then
    dispatch_opp=/tmp/dsv41-a3-dispatch-ffn-20261119/opp/vendors/custom_transformer
    test -d "$dispatch_opp"
    export ASCEND_CUSTOM_OPP_PATH="$dispatch_opp:$ASCEND_CUSTOM_OPP_PATH"
    export SGLANG_NPU_DSV41_A3_DISPATCH_FFN_W4A8=1
fi
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=180 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=180
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_OP_EXPANSION_MODE=HOST
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=256
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

prefill_tokens=3072
decode_graph=(1 2 4 8)
if [[ "$limit" == million || "$limit" == million-slo || "$limit" == million-fused-slo || "$limit" == million-dp2-fused-slo ]]; then
    export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=900 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=900
    dp=4
    if [[ "$limit" == million-dp2-fused-slo ]]; then
        dp=2
    fi
    context=1048576
    kv=1100000
    cap=16
    memory=0.95
    prefill_tokens=4096
    decode_graph=(1 2 4)
    namespace=(--swa-full-tokens-ratio 0.015)
elif [[ "$limit" == peak128 ]]; then
    dp=8
    context=147456
    kv=163840
    cap=128
    memory=0.87
    decode_graph=(1 2 4 8 12 14 16)
    namespace=()
elif [[ "$limit" == peak ]]; then
    dp=8
    context=147456
    kv=163840
    cap=96
    memory=0.87
    decode_graph=(1 2 4 8 10 12)
    namespace=()
elif [[ "$limit" == latency || "$limit" == shortgamma ]]; then
    dp=4
    context=147456
    kv=163840
    cap=24
    memory=0.87
    prefill_tokens=4096
    decode_graph=(1 2 3 4)
    namespace=()
else
    dp=8
    context=147456
    kv=163840
    cap=64
    memory=0.87
    namespace=()
fi

if [[ "$role" == prefill ]]; then
    export DEEPEP_HCCL_BUFFSIZE=1152
    endpoint=(--host "${PREFILL_IP}" --port 25126 --disaggregation-bootstrap-port 28126)
    mode=(--deepep-mode normal --chunked-prefill-size "$((dp * prefill_tokens))" --max-prefill-tokens "$prefill_tokens" --disable-cuda-graph)
else
    export DEEPEP_HCCL_BUFFSIZE=384
    endpoint=(--host "${DECODE_IP}" --port 25127)
    mode=(--deepep-mode low_latency --cuda-graph-bs-decode "${decode_graph[@]}")
    if [[ "$limit" == million || "$limit" == million-slo || "$limit" == million-fused-slo || "$limit" == million-dp2-fused-slo ]]; then
        mode+=(--disaggregation-decode-enable-radix-cache)
    fi
fi

draft_tokens=5
draft_block=4
if [[ "$limit" == shortgamma ]]; then
    draft_tokens=3
    draft_block=2
elif [[ "$limit" == cold-slo || "$limit" == million-slo || "$limit" == *-fused-slo ]]; then
    draft_tokens=6
    draft_block=5
fi

eplb_steps=1024
if [[ "$role" == decode && "$limit" == cold-eplb-fused-slo ]]; then
    eplb_steps=4096
fi

exec python -m sglang.launch_server \
    --json-model-override-args '{"quantization_config": null}' --model-path "$model" \
    --served-model-name dsv41-a3-int8-indexer --language-model-only --trust-remote-code \
    --device npu --attention-backend dsv4 --quantization modelslim --dtype bfloat16 \
    --kv-cache-dtype bfloat16 --tp-size 16 --ep-size 16 --attn-dp-size "$dp" \
    --page-size 128 --context-length "$context" --max-total-tokens "$kv" \
    --mem-fraction-static "$memory" --max-running-requests "$cap" --enable-dp-lm-head \
    --moe-a2a-backend deepep --enable-eplb --ep-num-redundant-experts 16 \
    --eplb-algorithm deepseek --eplb-rebalance-num-iterations "$eplb_steps" --eplb-rebalance-layers-per-chunk 1 \
    --speculative-algorithm DSPARK --speculative-draft-model-path "$model" \
    --speculative-draft-model-quantization unquant --speculative-draft-attention-backend dsv4 \
    --speculative-num-draft-tokens "$draft_tokens" --speculative-dspark-block-size "$draft_block" \
    --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake \
    --disable-overlap-schedule --enable-cache-report --skip-server-warmup \
    --random-seed 12345 --watchdog-timeout 900 "${endpoint[@]}" "${mode[@]}" "${namespace[@]}"
