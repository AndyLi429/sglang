# Sourced by launch.sh for the prefill/decode roles.
need_dir() {
    if [[ -z "$2" || ! -d "$2" ]]; then
        printf 'Set %s to an existing directory (got %q)\n' "$1" "$2" >&2
        return 2
    fi
}

need_dir MODEL_PATH "${MODEL_PATH:-}"
need_dir GMM_ROOT "${GMM_ROOT:-}"
need_dir GMM_RUNTIME "$GMM_ROOT/runtime/python"
need_dir GMM_KERNEL_SITE "$GMM_ROOT/kernel_site"
need_dir GMM_OPP "$GMM_ROOT/gmm_opp/op_api"
need_dir FUSION_ROOT "${FUSION_ROOT:-}"
need_dir MHC_PREMIX_ROOT "${MHC_PREMIX_ROOT:-}"
need_dir MHC_COEFF_ROOT "${MHC_COEFF_ROOT:-}"
coeff_opp=$MHC_COEFF_ROOT/opp/vendors/sgl_mhc_coeff_transformer
need_dir MHC_COEFF_OPP "$coeff_opp/op_api/lib"

if [[ -n "${RUNTIME_ENV:-}" ]]; then
    source "$RUNTIME_ENV"
else
    source "${CANN_ENV:-/usr/local/Ascend/cann-9.2.0/set_env.sh}"
    source "${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}" --cxx_abi=1
fi

if [[ -n "${BASE_SGLANG_PYTHON:-}" ]]; then
    need_dir BASE_SGLANG_PYTHON "$BASE_SGLANG_PYTHON/sglang"
    export PYTHONPATH="$BASE_SGLANG_PYTHON${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -n "${BASE_CUSTOM_OPP:-}" ]]; then
    need_dir BASE_CUSTOM_OPP "$BASE_CUSTOM_OPP"
    export ASCEND_CUSTOM_OPP_PATH="$BASE_CUSTOM_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi
if [[ -n "${BASE_KERNEL_SITE:-}" ]]; then
    need_dir BASE_KERNEL_SITE "$BASE_KERNEL_SITE/sgl_kernel_npu"
    export PYTHONPATH="$BASE_KERNEL_SITE${PYTHONPATH:+:$PYTHONPATH}"
    vendors=$BASE_KERNEL_SITE/sgl_kernel_npu/_cann/vendors
    for name in vendor_sgl_ops_transformer_dsv4_transformer vendor_sgl_ops_transformer_experimental_transformer \
                vendor_sgl_ops_transformer_transformer sgl_kernel_npu; do
        if [[ -d "$vendors/$name" ]]; then
            export ASCEND_CUSTOM_OPP_PATH="$vendors/$name${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        fi
    done
fi
export PYTHONPATH="$GMM_ROOT/runtime/python:$GMM_ROOT/kernel_site:$FUSION_ROOT:$MHC_PREMIX_ROOT:$MHC_COEFF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$coeff_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}:$GMM_ROOT/gmm_opp"
export LD_LIBRARY_PATH="$coeff_opp/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SGLANG_NPU_MHC_COEFF_BUILD_DIR="${MHC_COEFF_BUILD_DIR:-$MHC_COEFF_ROOT/torch-extensions/sglang_mhc_coeff_a3}"
need_dir MHC_COEFF_BUILD_DIR "$SGLANG_NPU_MHC_COEFF_BUILD_DIR"

export SGLANG_A3_MHC_PREMIX_MODE=premix
export SGLANG_NPU_DSV41_A3_MHC_SINKHORN=1 SGLANG_NPU_DSV41_A3_MHC_POST=1
export SGLANG_NPU_DSV41_A3_MHC_COEFF=1 SGLANG_NPU_DSV41_A3_ENGRAM_E8M0_LUT=1
export SGLANG_NPU_DSV41_A3_SWIGLU_QUANT=1 SGLANG_NPU_DSV41_A3_DISPATCH_FFN_W4A8=0
if [[ "$role" == decode ]]; then
    need_dir DISPATCH_OPP "${DISPATCH_OPP:-}"
    export ASCEND_CUSTOM_OPP_PATH="$DISPATCH_OPP:$ASCEND_CUSTOM_OPP_PATH"
    export SGLANG_NPU_DSV41_A3_DISPATCH_FFN_W4A8=1
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1 SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_SIMULATE_ACC_LEN=-1
export SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE=512 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true MC_USE_TENT=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=180 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=180
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 SGLANG_WAIT_PORT_TIMEOUT=120
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_OP_EXPANSION_MODE=HOST
export HCCL_BUFFSIZE=256 HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export TTFT_PROFILE_HOOKS=0 SGLANG_PROFILE_V2=0
