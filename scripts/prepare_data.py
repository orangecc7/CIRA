"""Write a deterministic annotation subset and selection manifest, without images."""

import argparse
import hashlib
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    if args.output.suffix != ".jsonl":
        parser.error("output must end in .jsonl")
    raw = args.input.read_bytes()
    if args.input.suffix == ".jsonl":
        records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    else:
        value = json.loads(raw)
        records = value["data"] if isinstance(value, dict) else value
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        parser.error("expected a record list or JSON with a data array")
    if not 1 <= args.num_samples <= len(records):
        parser.error("num-samples must be positive and no larger than the input")
    indices = list(range(len(records)))
    if not args.first:
        random.Random(args.seed).shuffle(indices)
    indices = indices[: args.num_samples]
    manifest = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest.exists():
        parser.error("output or manifest already exists; choose new paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selection = {
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "mode": "first" if args.first else "shuffle",
        "seed": args.seed,
        "source_indices": indices,
        "question_ids": [records[i].get("question_id") for i in indices],
    }
    with args.output.open("x", encoding="utf-8") as handle:
        for i in indices:
            handle.write(json.dumps(records[i], ensure_ascii=False) + "\n")
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {len(indices)} records: {args.output}; manifest: {manifest}")


if __name__ == "__main__":
    main()
