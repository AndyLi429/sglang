#!/usr/bin/env bash
export PYTHONPATH=/tmp/dsv41-issue26-aisbench-151:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe:/usr/local/Ascend/cann-9.2.0/python/site-packages:/usr/local/Ascend/cann-9.2.0/opp/built-in/op_impl/ai_core/tbe:
export AIS_SHAREGPT_FIXTURE=/tmp/dsv41-issue26-aisbench-151/fixtures/65536-59008-s12345
export AIS_SHAREGPT_SALT=64k-hot90-50-c72-s12345
export AIS_SHAREGPT_DP=8
export AIS_SHAREGPT_ROUTER_DP=0
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
exec /home/l00567497/dsv41-aisbench-151-20261127/venv/bin/ais_bench --config-dir /tmp/dsv41-issue26-aisbench-151/runs-1201-mixed-64-c72-refill24/hot64-refill24-padding-151/64k-hot90-50-c72-s12345 --models sharegpt_completion --datasets sharegpt_exact --mode perf --summarizer stable_stage --num-warmups 0 --work-dir /tmp/dsv41-issue26-aisbench-151/runs-1201-mixed-64-c72-refill24/hot64-refill24-padding-151/64k-hot90-50-c72-s12345/outputs --debug
