from mmengine.config import read_base

with read_base():
    from ais_bench.benchmark.configs.datasets.synthetic.synthetic_gen_string import synthetic_datasets
    from ais_bench.benchmark.configs.models.vllm_api.vllm_api_general_stream import models
    from ais_bench.benchmark.configs.summarizers.perf.stable_stage import summarizer

from token_workload import ExactTokensAPI

concurrency = int(__import__("os").environ["CONCURRENCY"])
request_count = int(__import__("os").environ["REQUEST_COUNT"])
output_len = int(__import__("os").environ["OUTPUT_LEN"])
datasets = synthetic_datasets
datasets[0]["config"] = {
    "Type": "string",
    "RequestCount": request_count,
    "StringConfig": {
        "Input": {"Method": "uniform", "Params": {"MinValue": 1, "MaxValue": 1}},
        "Output": {
            "Method": "uniform",
            "Params": {
                "MinValue": output_len,
                "MaxValue": output_len,
            },
        },
    },
}
models[0].update(
    type=ExactTokensAPI,
    abbr="sglang-dsv41",
    path=__import__("os").getenv("MODEL_PATH", "/home/weight/DeepSeek-V4.1-Flash-1017"),
    model="dsv41",
    host_ip=__import__("os").getenv("BENCH_HOST", "127.0.0.1"),
    host_port=int(__import__("os").getenv("PORT", "39089")),
    max_out_len=output_len,
    batch_size=concurrency,
    request_rate=0,
    retry=1,
    generation_kwargs={"temperature": 0, "ignore_eos": True},
)


