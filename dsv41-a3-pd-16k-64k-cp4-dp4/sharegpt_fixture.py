"""Build token-exact prompts from the archived ShareGPT corpus."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


INPUT_LEN = 131072
PREFIX_LEN = 118016
REFERENCE_MIN_TOKENS = 768
SOURCE_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--count", type=int, default=384)
    parser.add_argument("--input-len", type=int, default=INPUT_LEN)
    parser.add_argument("--prefix-len", type=int, default=PREFIX_LEN)
    args = parser.parse_args()
    if not 0 <= args.prefix_len < args.input_len or args.prefix_len % 128:
        parser.error("prefix length must be page-aligned and shorter than the input")

    with args.corpus.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("ShareGPT corpus differs from the archived source")
        source.seek(0)
        rows = json.load(source)
    randomizer = random.Random(args.seed)
    randomizer.shuffle(rows)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    start = encode("<\uff5cbegin\u2581of\u2581sentence\uff5c><\uff5cUser\uff5c>")
    end = encode("<\uff5cAssistant\uff5c><think>")
    if start != [0, 128803] or len(end) != 2 or end[0] != 128804:
        raise ValueError("Unexpected DeepSeek V4.1 control tokens")

    questions = {}
    for row in rows[: len(rows) // 2]:
        turns = row.get("conversations") or []
        if len(turns) >= 2 and turns[0].get("from") == "human" and turns[1].get("from") == "gpt":
            question = turns[0]["value"].strip()
            answer = turns[1]["value"]
            if (question and len(question) <= 8000 and len(answer) >= REFERENCE_MIN_TOKENS
                    and len(encode(answer)) >= REFERENCE_MIN_TOKENS):
                questions.setdefault(question, row["id"])
        if len(questions) == args.count:
            break
    if len(questions) != args.count:
        raise ValueError("Insufficient distinct ShareGPT questions")

    context = []
    context_target = max(420_000, args.input_len + 300_000)
    for row in rows[len(rows) // 2 :]:
        turns = (row.get("conversations") or [])[:6]
        if not turns:
            continue
        excerpt = "\n\n".join(f"{turn['from']}: {turn['value'][:12000]}" for turn in turns)
        context.extend(encode(f"\n\nTranscript excerpt\n{excerpt}"))
        if len(context) >= context_target:
            break
    if len(context) < context_target:
        raise ValueError("Insufficient ShareGPT context text")

    heading = encode("Read the conversation excerpts below as background. Then answer the final user request.\n\n")
    shared_context_len = args.prefix_len - len(start) - len(heading) if args.prefix_len else 0
    common = start + heading + context[:shared_context_len] if args.prefix_len else []
    prefix = np.asarray(common, dtype=np.int32)
    suffix = np.empty((args.count, args.input_len - args.prefix_len), dtype=np.int32)
    context_offsets = randomizer.sample(range(shared_context_len, len(context) - suffix.shape[1]), args.count)
    opening = [] if args.prefix_len else start + heading
    for index, ((question, _), offset) in enumerate(zip(questions.items(), context_offsets, strict=True)):
        tail = encode("\n\nFinal user request\n" + question) + end
        body_len = suffix.shape[1] - len(opening) - len(tail)
        if body_len <= 0:
            raise ValueError(f"Question {index} exceeds the available request suffix")
        suffix[index] = opening + context[offset : offset + body_len] + tail
    if len({row[:128].tobytes() for row in suffix}) != args.count:
        raise ValueError("Two measured prompts share a cache page beyond the target prefix")

    args.destination.mkdir(parents=True)
    np.save(args.destination / "prefix.npy", prefix)
    np.save(args.destination / "suffix.npy", suffix)
    manifest = dict(
        source_sha256=SOURCE_SHA256, seed=args.seed, count=args.count, input_len=args.input_len,
        prefix_len=args.prefix_len, reference_min_output_tokens=REFERENCE_MIN_TOKENS,
        sourced_question_ids=list(questions.values()),
        prefix_sha256=hashlib.sha256(prefix.tobytes()).hexdigest(),
        suffix_sha256=hashlib.sha256(suffix.tobytes()).hexdigest(),
    )
    (args.destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {args.count} ShareGPT prompts: {args.input_len} tokens each, {args.prefix_len} shared.")


if __name__ == "__main__":
    main()
