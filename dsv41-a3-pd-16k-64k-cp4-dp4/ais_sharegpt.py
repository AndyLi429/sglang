"""Replace AISBench index rows with the archived ShareGPT token IDs."""

import os
from functools import cache

import numpy as np
from ais_bench.benchmark.models.api_models.vllm_custom_api import VLLMCustomAPI
from ais_bench.benchmark.registry import MODELS


@cache
def load_prompts(folder):
    return np.load(os.path.join(folder, "suffix.npy"), mmap_mode="r", allow_pickle=False)


@MODELS.register_module()
class ShareGPTStream(VLLMCustomAPI):
    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        body = await super().get_request_body(input_data, max_out_len, output, **kwargs)
        prompts = load_prompts(os.environ["AIS_SHAREGPT_FIXTURE"])
        body["prompt"] = prompts[int(input_data)].tolist()
        body["cache_salt"] = os.environ["AIS_SHAREGPT_SALT"]
        return body

    async def parse_stream_response(self, api_response, output):
        spec = (api_response.get("sglext") or {}).get("spec_tokens_details")
        if spec:
            output.extra_perf_data["sglang_spec"] = spec
        if usage := api_response.get("usage"):
            details = usage.get("prompt_tokens_details") or {}
            output.extra_perf_data["sglang_cached_tokens"] = details.get("cached_tokens")
        await super().parse_stream_response(api_response, output)
        output.extra_perf_data["nonempty_output"] = bool(output.content and output.content.strip())
