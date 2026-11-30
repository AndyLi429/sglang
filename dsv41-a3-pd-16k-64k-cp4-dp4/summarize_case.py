import csv
import io
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np


def summarize(run):
    reports = sorted(run.glob("outputs/*/performances/*/gsm8k.json"))
    stable = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in reports]
    path, native = next((p, data) for p, data in reversed(stable) if "stable" in data["Total Requests"])
    selected = path.parent

    raw = []
    with (selected / "gsm8k_details.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            raw.append({key: row.get(key) for key in (
                "id", "data_id", "success", "input_tokens", "output_tokens",
                "extra_perf_data", "time_points", "db_name", "error_info",
            )})
    invalid = [row for row in raw if not row["success"]]
    successes = [row for row in raw if row["success"]]
    for db_name in {row["db_name"] for row in successes}:
        with sqlite3.connect(selected / "db_data" / db_name) as conn:
            for row in successes:
                if row["db_name"] != db_name:
                    continue
                ref = row["time_points"]["__db_ref__"]
                (blob,) = conn.execute("SELECT arr_blob FROM numpy_store WHERE id = ?", (ref,)).fetchone()
                points = np.load(io.BytesIO(blob), allow_pickle=False)
                row["start"], row["first"], row["end"] = map(float, (points[0], points[1], points[-1]))

    concurrency = int(native["Max Concurrency"]["stable"])
    events = [(row["start"], 1) for row in successes] + [(row["end"], -1) for row in successes]
    active = 0
    full_starts = 0
    start = end = None
    for timestamp, change in sorted(events, key=lambda event: event[0]):
        active += change
        if active != concurrency:
            continue
        if change == 1:
            full_starts += 1
            if full_starts == 2:
                start = timestamp
        end = timestamp
    assert start is not None and end > start
    samples = [row for row in successes if start <= row["start"] <= end]
    assert len(samples) == native["Success Requests"]["stable"]

    with (selected / "gsm8k.csv").open(encoding="utf-8-sig", newline="") as source:
        stats = {row["Performance Parameters"]: row for row in csv.DictReader(source)}
    acceptance = [row["extra_perf_data"].get("sglang_spec") for row in samples]
    draft_correct = sum(item["spec_num_correct_drafts"] for item in acceptance if item)
    draft_proposed = sum(item["spec_num_proposed_drafts"] for item in acceptance if item)
    cached = [row["extra_perf_data"].get("sglang_cached_tokens") for row in samples]
    prompts = [row["input_tokens"] for row in samples]
    outputs = [row["output_tokens"] for row in samples]
    duration = end - start
    verified = sum(item["spec_verify_ct"] for item in acceptance if item)
    return {
        "native_report_dir": str(selected),
        "concurrency": concurrency,
        "submitted_rows": len(raw),
        "failed": len(invalid),
        "failure_examples": [{"id": row["id"], "error": row["error_info"]} for row in invalid[:5]],
        "steady_requests": len(samples),
        "steady_seconds": duration,
        "ttft_mean_ms": float(stats["TTFT"]["Average"].split()[0]),
        "tpot_mean_ms": float(stats["TPOT"]["Average"].split()[0]),
        "e2e_mean_ms": float(stats["E2EL"]["Average"].split()[0]),
        "ttft_p99_ms": float(stats["TTFT"]["P99"].split()[0]),
        "tpot_p99_ms": float(stats["TPOT"]["P99"].split()[0]),
        "e2e_max_ms": float(stats["E2EL"]["Max"].split()[0]),
        "output_toks_per_s": float(native["Output Token Throughput"]["stable"].split()[0]),
        "cache_hit_rate": (sum(cached) / sum(prompts)) if all(x is not None for x in cached) else None,
        "spec_accept_rate": draft_correct / draft_proposed if draft_proposed and all(acceptance) else None,
        "spec_accepted_drafts": draft_correct,
        "spec_proposed_drafts": draft_proposed,
        "spec_verify_calls": verified,
        "prompt_tokens": {"min": min(prompts), "mean": sum(prompts) / len(prompts), "max": max(prompts)},
        "output_tokens": {"min": min(outputs), "mean": sum(outputs) / len(outputs), "max": max(outputs)},
    }


if __name__ == "__main__":
    case = Path(sys.argv[1])
    results = summarize(case)
    (case / "steady.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: results[key] for key in (
        "concurrency", "steady_requests", "failed", "ttft_mean_ms", "tpot_mean_ms",
        "e2e_mean_ms", "output_toks_per_s", "cache_hit_rate", "spec_accept_rate",
    )}))
