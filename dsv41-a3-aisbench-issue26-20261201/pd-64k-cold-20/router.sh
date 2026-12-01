#!/usr/bin/env bash
: "${PREFILL_IP:?Set PREFILL_IP}"
: "${DECODE_IP:?Set DECODE_IP}"
exec sgl-router --model-id dsv41-a3-int8-indexer --no-tokenizer --worker-urls http://"${PREFILL_IP}":25126 http://"${DECODE_IP}":25127 --host 127.0.0.1 --port 26626 --dp-aware --dp-rank-policy round_robin --decode-dp-rank-policy round_robin
