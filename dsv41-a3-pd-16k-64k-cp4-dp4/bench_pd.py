"""Run the Issue #26 cold-cache 1P1D cases with Prefill CP4 and DP4."""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

import numpy as np
import requests

from summarize_case import summarize


ROOT = Path(__file__).resolve().parent
MODEL_ID = "dsv41-a3-int8-indexer"
OUTPUT_TOKENS = 1024
CASES = (
    ("16k", 16384, 24),
    ("64k", 65536, 12),
    ("16k", 16384, 32),
    ("64k", 65536, 16),
    ("16k", 16384, 4),
    ("64k", 65536, 1),
)
SUMMARY_FIELDS = (
    "scenario", "concurrency", "seed", "submitted_rows", "steady_requests",
    "output_toks_per_s", "ttft_mean_ms", "tpot_mean_ms", "e2e_mean_ms",
    "ttft_p99_ms", "tpot_p99_ms", "cache_hit_rate", "spec_accept_rate",
    "spec_accepted_drafts", "spec_proposed_drafts", "valid", "eligible", "error",
)
DATASET_PATH_MARKER = "__PD_CASE_DATA_PATH__"


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_point(point, args, input_len, concurrency, count):
    fixture = ROOT / "fixtures" / f"{input_len}-0-s{args.seed}"
    manifest = json.loads((fixture / "manifest.json").read_text(encoding="utf-8"))
    shape = np.load(fixture / "suffix.npy", mmap_mode="r", allow_pickle=False).shape
    if manifest["seed"] != args.seed or manifest["input_len"] != input_len or manifest["prefix_len"] != 0:
        raise ValueError(f"ShareGPT fixture does not match the selected seed or cold-cache input length: {fixture}")
    if shape != (manifest["count"], input_len) or manifest["count"] < count:
        raise ValueError(f"ShareGPT fixture has shape {shape}, need at least {count} rows of {input_len} tokens")

    for name in ("models", "datasets", "data"):
        (point / name).mkdir()
    dataset = (ROOT / "dataset_config.py.in").read_text(encoding="utf-8")
    (point / "datasets/sharegpt_exact.py").write_text(
        dataset.replace(DATASET_PATH_MARKER, repr(str(point / "data"))),
        encoding="utf-8",
    )
    (point / "data/train.jsonl").touch()
    with (point / "data/test.jsonl").open("w", encoding="utf-8") as out:
        for index in range(count):
            out.write(json.dumps({"question": str(index), "answer": "#### 0"}) + "\n")

    (point / "models/sharegpt_completion.py").write_text(
        "from ais_sharegpt import ShareGPTStream\n"
        "models = [dict(type=ShareGPTStream, attr='service', abbr='dsv41-sharegpt', stream=True, "
        f"path={str(args.model_path.resolve())!r}, model={MODEL_ID!r}, host_ip='127.0.0.1', "
        f"host_port={args.port}, request_rate=0, retry=1, max_out_len={OUTPUT_TOKENS}, "
        f"batch_size={concurrency}, generation_kwargs=dict(temperature=0, ignore_eos=True, "
        "return_spec_tokens_details=True))]\n",
        encoding="utf-8",
    )

    command = [
        args.ais_bench_bin, "--config-dir", str(point), "--models", "sharegpt_completion",
        "--datasets", "sharegpt_exact", "--mode", "perf", "--summarizer", "stable_stage",
        "--num-warmups", "0", "--work-dir", str(point / "outputs"), "--debug",
    ]
    overrides = {
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
        "AIS_SHAREGPT_FIXTURE": str(fixture),
        "AIS_SHAREGPT_SALT": f"{point.parent.name}-{point.name}",
        "NO_PROXY": os.environ.get("NO_PROXY", "127.0.0.1,localhost"),
        "no_proxy": os.environ.get("no_proxy", "127.0.0.1,localhost"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    exports = "".join(f"export {key}={shlex.quote(value)}\n" for key, value in overrides.items())
    (point / "bench.sh").write_text(
        "#!/usr/bin/env bash\n" + exports + "exec " + shlex.join(command) + "\n",
        encoding="utf-8", newline="\n",
    )
    return command, {**os.environ, **overrides}


def wait_workers(args, session):
    endpoints = {
        "prefill": args.prefill_url,
        "decode": args.decode_url,
        "router": f"http://127.0.0.1:{args.port}",
    }
    deadline = time.monotonic() + args.ready_timeout
    while True:
        infos = {}
        pending = []
        for role, endpoint in endpoints.items():
            try:
                path = "/readyz" if role == "router" else "/server_info"
                response = session.get(f"{endpoint}{path}", timeout=5)
                response.raise_for_status()
                if role != "router":
                    infos[role] = response.json()
            except (requests.RequestException, ValueError):
                pending.append(role)
        if not pending:
            prefill = infos["prefill"]
            expected_prefill = {
                "disaggregation_mode": "prefill",
                "disaggregation_transfer_backend": "mooncake",
                "attn_dp_size": 4,
                "attn_cp_size": 4,
                "enable_prefill_cp": True,
                "cp_strategy": "interleave",
            }
            if any(prefill.get(key) != value for key, value in expected_prefill.items()):
                actual = {key: prefill.get(key) for key in expected_prefill}
                raise RuntimeError(f"Expected Mooncake Prefill CP4/DP4 with interleave; got {actual}")
            decode = infos["decode"]
            expected_decode = {
                "disaggregation_mode": "decode",
                "disaggregation_transfer_backend": "mooncake",
                "attn_dp_size": 16,
                "attn_cp_size": 1,
            }
            if any(decode.get(key) != value for key, value in expected_decode.items()):
                actual = {key: decode.get(key) for key in expected_decode}
                raise RuntimeError(f"Expected Mooncake Decode CP1/DP16; got {actual}")
            if decode.get("speculative_algorithm") != "DSPARK" or not decode.get("enable_eplb"):
                raise RuntimeError("Decode server must have EPLB and DSPARK enabled")
            return infos
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Readiness timeout for {', '.join(pending)}")
        time.sleep(5)


def measure(point, args, session, case, input_len, concurrency):
    count = max(12, 3 * concurrency)
    row = {
        "scenario": f"pd-{case}-cold-20", "concurrency": concurrency, "seed": args.seed,
        "valid": False, "eligible": False,
    }
    point.mkdir()
    try:
        command, env = prepare_point(point, args, input_len, concurrency, count)
        if args.dry_run:
            print(f"Prepared {point.name}: {count} requests, input={input_len}, output={OUTPUT_TOKENS}")
            return None
        for worker in (args.prefill_url, args.decode_url):
            response = session.post(f"{worker}/flush_cache", params={"timeout": 30}, timeout=60)
            response.raise_for_status()
            if not response.text.lstrip().startswith("Cache flushed"):
                raise RuntimeError(f"Cache flush was not confirmed by {worker}: {response.text[:160]}")
        with (point / "bench.log").open("wb") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=2400, check=True)
        stable = summarize(point)
        native_dir = Path(stable["native_report_dir"])
        details = native_dir / "gsm8k_details.jsonl"
        with details.open(encoding="utf-8") as source:
            samples = [json.loads(line) for line in source]
        valid = len(samples) == count and all(
            sample["success"] and sample["input_tokens"] == input_len
            and sample["output_tokens"] == OUTPUT_TOKENS
            and sample["extra_perf_data"].get("nonempty_output")
            for sample in samples
        )
        acceptance = stable["spec_accept_rate"]
        cache = stable["cache_hit_rate"]
        eligible = (valid and stable["ttft_mean_ms"] < 30000 and stable["tpot_mean_ms"] < 20
                    and acceptance is not None and 0 <= acceptance <= 0.9
                    and cache is not None and 0 <= cache <= 0.0001)
        row.update(stable, valid=valid, eligible=eligible)
        write_json(point / "steady.json", stable)
    except (OSError, ValueError, KeyError, StopIteration, AssertionError, RuntimeError,
            requests.RequestException, subprocess.SubprocessError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    write_json(point / "summary.json", row)
    if (point / "bench.log").is_file():
        try:
            from snapshot import render
            render(point / "bench.log")
        except (ImportError, OSError, ValueError) as error:
            print(f"PNG could not be generated for {point.name}: {error}")
    shown = {field: row[field] for field in SUMMARY_FIELDS if field in row}
    print(json.dumps(shown, ensure_ascii=False))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--ais-bench-bin", default="ais_bench")
    parser.add_argument("--prefill-url", required=True)
    parser.add_argument("--decode-url", required=True)
    parser.add_argument("--port", type=int, default=26626)
    parser.add_argument("--only", choices=("16k", "64k"))
    parser.add_argument("--concurrency", type=int, choices=range(1, 33), metavar="1..32")
    parser.add_argument("--seed", choices=(12345, 12346), type=int, default=12345)
    parser.add_argument("--out-dir", type=Path, help="New directory for this run")
    parser.add_argument("--ready-timeout", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true", help="Generate configs and commands without sending requests")
    args = parser.parse_args()
    if args.concurrency is not None and args.only is None:
        parser.error("--concurrency requires --only")
    if not args.dry_run and not args.model_path.is_dir():
        parser.error("--model-path must point to the local model/tokenizer directory")
    cases = [case for case in CASES if args.only is None or case[0] == args.only]
    if args.concurrency is not None:
        cases = [(args.only, cases[0][1], args.concurrency)]

    if args.out_dir:
        output = args.out_dir.resolve()
        output.mkdir(parents=True)
    else:
        parent = ROOT / "runs"
        parent.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="pd-", dir=parent))
    print(f"Output: {output}")
    rows = []
    with requests.Session() as session:
        session.trust_env = False
        for case, input_len, concurrency in cases:
            if not args.dry_run:
                infos = wait_workers(args, session)
                if not rows:
                    write_json(output / "server-info.json", infos)
            point = output / f"pd-{case}-cold-20-c{concurrency}-s{args.seed}"
            print(f"Begin {point.name}")
            row = measure(point, args, session, case, input_len, concurrency)
            if row is not None:
                rows.append(row)
                with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
    if args.dry_run:
        return int(bool(rows))
    return 0 if rows and all(row["valid"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
