"""Drive AISBench stable_stage with token-exact ShareGPT requests."""

import argparse
import json
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import requests
from ais_bench.benchmark.models.api_models.vllm_custom_api import VLLMCustomAPI
from ais_bench.benchmark.registry import MODELS


AIS_HOME = Path(os.environ.get("AIS_BENCH_HOME", "/home/l00567497/dsv41-aisbench-151-20261127"))


@cache
def load_fixture(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    prefix = np.load(folder / "prefix.npy").tolist()
    suffixes = np.load(folder / "suffix.npy", mmap_mode="r")
    if (len(prefix) != manifest["prefix_len"]
            or suffixes.shape != (manifest["count"], manifest["input_len"] - len(prefix))):
        raise ValueError("ShareGPT fixture lengths differ from the benchmark workload")
    return prefix, suffixes


@MODELS.register_module()
class ShareGPTStream(VLLMCustomAPI):
    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        body = await super().get_request_body(input_data, max_out_len, output, **kwargs)
        prefix, suffix = load_fixture(Path(os.environ["AIS_SHAREGPT_FIXTURE"]))
        index = int(input_data)
        body["prompt"] = prefix + suffix[index].tolist()
        if os.environ.get("AIS_SHAREGPT_ROUTER_DP") != "1":
            body["routed_dp_rank"] = index % int(os.environ["AIS_SHAREGPT_DP"])
        body["cache_salt"] = os.environ["AIS_SHAREGPT_SALT"]
        return body

    async def parse_stream_response(self, api_response, output):
        spec = (api_response.get("sglext") or {}).get("spec_tokens_details")
        if spec:
            output.extra_perf_data["sglang_spec"] = spec
        usage = api_response.get("usage")
        if usage:
            details = usage.get("prompt_tokens_details") or {}
            output.extra_perf_data["sglang_cached_tokens"] = details.get("cached_tokens")
        await super().parse_stream_response(api_response, output)
        output.extra_perf_data["nonempty_output"] = bool(output.content and output.content.strip())


def make_config(point, model, port, concurrency, count, output_len):
    for name in ("models", "datasets", "data"):
        (point / name).mkdir()
    src = AIS_HOME / "benchmark/ais_bench/benchmark/configs/datasets/gsm8k/gsm8k_gen_0_shot_cot_str_perf.py"
    dataset = src.read_text().replace("'ais_bench/datasets/gsm8k'", repr(str(point / "data")))
    (point / "datasets/sharegpt_exact.py").write_text(dataset)
    (point / "data/train.jsonl").touch()
    with (point / "data/test.jsonl").open("w") as stream:
        for index in range(count):
            stream.write(json.dumps({"question": str(index), "answer": "#### 0"}) + "\n")
    (point / "models/sharegpt_completion.py").write_text(
        "from ais_sharegpt import ShareGPTStream\n"
        "models = [dict(type=ShareGPTStream, attr='service', abbr='dsv41-sharegpt', stream=True, "
        f"path={str(model)!r}, model='dsv41-a3-int8-indexer', host_ip='127.0.0.1', host_port={port}, "
        f"request_rate=0, retry=1, max_out_len={output_len}, batch_size={concurrency}, "
        "generation_kwargs=dict(temperature=0, ignore_eos=True, return_spec_tokens_details=True))]\n"
    )
    return [
        str(AIS_HOME / "venv/bin/ais_bench"), "--config-dir", str(point),
        "--models", "sharegpt_completion", "--datasets", "sharegpt_exact",
        "--mode", "perf", "--summarizer", "stable_stage", "--num-warmups", "0",
        "--work-dir", str(point / "outputs"), "--debug",
    ]


def run_case(point, model, port, fixture, dp, concurrency, dry_run=False, *,
             output_len=1024, count=None, controls=()):
    point = point.resolve()
    fixture = fixture.resolve()
    count = count if count is not None else 6 * concurrency
    point.mkdir(parents=True)
    prefix, suffix = load_fixture(fixture)
    if len(suffix) < count:
        raise ValueError(f"ShareGPT fixture has only {len(suffix)} of {count} requests")
    command = make_config(point, model, port, concurrency, count, output_len)
    router_dp = len(controls) > 1
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parent) + ":" + env.get("PYTHONPATH", ""),
        AIS_SHAREGPT_FIXTURE=str(fixture), AIS_SHAREGPT_SALT=point.name, AIS_SHAREGPT_DP=str(dp),
        AIS_SHAREGPT_ROUTER_DP="1" if router_dp else "0",
        NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
    )
    (point / "bench.sh").write_text(
        "#!/usr/bin/env bash\n" + "\n".join(
            f"export {name}={shlex.quote(env[name])}" for name in (
                "PYTHONPATH", "AIS_SHAREGPT_FIXTURE", "AIS_SHAREGPT_SALT", "AIS_SHAREGPT_DP",
                "AIS_SHAREGPT_ROUTER_DP",
                "NO_PROXY", "no_proxy", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TOKENIZERS_PARALLELISM",
            )
        ) + "\nexec " + shlex.join(command) + "\n"
    )
    if dry_run:
        subprocess.run([*command, "--dry-run"], env=env, check=True, timeout=120)
        return None

    base = f"http://127.0.0.1:{port}"
    controls = controls or (base,)
    for control in controls:
        flush = requests.post(f"{control}/flush_cache", params={"timeout": 30}, timeout=60)
        flush.raise_for_status()
    server = requests.get(f"{controls[-1]}/server_info", timeout=10)
    server.raise_for_status()
    server = server.json()
    if not server.get("enable_eplb") or server.get("speculative_algorithm") != "DSPARK":
        raise RuntimeError("Server must have both EPLB and DSpark enabled")

    def warm(rank):
        body = dict(input_ids=prefix + [prefix[0]], cache_salt=point.name,
                    sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True))
        if not router_dp:
            body["routed_dp_rank"] = rank
        response = requests.post(
            f"{base}/generate", timeout=900, json=body,
        )
        response.raise_for_status()
        meta = response.json().get("meta_info") or {}
        if meta.get("prompt_tokens") != len(prefix) + 1 or meta.get("completion_tokens") != 1:
            raise RuntimeError(f"Prefix warmup returned unexpected token counts on DP rank {rank}")
        print(f"Warmed ShareGPT prefix on Attention DP rank {rank}", flush=True)

    if prefix:
        with ThreadPoolExecutor(max_workers=dp) as pool:
            list(pool.map(warm, range(dp)))
    with (point / "bench.log").open("wb") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=2400)
    with (point / "summary.log").open("wb") as stream:
        subprocess.run([str(AIS_HOME / "venv/bin/python"), str(AIS_HOME / "summarize_case.py"), str(point)],
                       stdout=stream, stderr=subprocess.STDOUT, timeout=60, check=True)
    stable = json.loads((point / "steady.json").read_text())
    details = Path(stable["native_report_dir"]) / "gsm8k_details.jsonl"
    with details.open() as stream:
        samples = [json.loads(line) for line in stream]
    valid = len(samples) == count and all(
        row["success"] and row["input_tokens"] == len(prefix) + suffix.shape[1]
        and row["output_tokens"] == output_len
        and row["extra_perf_data"].get("nonempty_output") for row in samples
    )
    stable.update(valid=valid, count=count, fixture=str(fixture), eplb_enabled=True, dspark_enabled=True)
    (point / "steady.json").write_text(json.dumps(stable, indent=2) + "\n")
    return stable


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--concurrency", type=int, default=56)
    parser.add_argument("--port", type=int, default=25013)
    parser.add_argument("--dp", type=int, default=8)
    parser.add_argument("--output-len", type=int, default=1024)
    parser.add_argument("--count", type=int)
    parser.add_argument("--control", action="append", default=[])
    args = parser.parse_args()
    run_case(args.point, args.model, args.port, args.fixture, args.dp, args.concurrency, args.dry_run,
             output_len=args.output_len, count=args.count, controls=args.control)
