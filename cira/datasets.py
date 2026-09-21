"""POPE, TextVQA and MME records with benchmark-specific answer matching."""

import importlib.util
import json
from pathlib import Path
import re
import string

TEXTVQA_INSTRUCTION = "Answer the question using a single word or a short phrase."
_ANSWER_PROCESSOR = None
LLAVA_ROOT = Path(__file__).resolve().parents[1] / "external" / "LLaVA"


def normalize_yes_no(answer):
    text = str(answer).lower().translate(str.maketrans("", "", string.punctuation))
    match = re.search(r"\b(yes|no)\b", text)
    return match.group(1) if match else (text.split()[0] if text.split() else "")


def ensure_yes_no_prompt(question):
    return (
        question
        if "yes or no" in question.lower()
        else question.rstrip() + " Please answer yes or no."
    )


def ensure_textvqa_prompt(question):
    return (
        question
        if "single word or a short phrase" in question.lower()
        else question.rstrip() + " " + TEXTVQA_INSTRUCTION
    )


def _answer_processor():
    global _ANSWER_PROCESSOR
    if _ANSWER_PROCESSOR is None:
        path = LLAVA_ROOT / "llava" / "eval" / "m4c_evaluator.py"
        spec = importlib.util.spec_from_file_location("cira_m4c", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ANSWER_PROCESSOR = module.EvalAIAnswerProcessor()
    return _ANSWER_PROCESSOR


def textvqa_correct(prediction, answers):
    processor = _answer_processor()
    return processor(prediction) in {processor(answer) for answer in answers}


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def resolve_image(root, candidates):
    root = Path(root)
    for relative in candidates:
        path = root / relative
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f"image not found under {root}: {candidates[0]}")


def find_pope_image_path(root, image_name):
    return resolve_image(
        root,
        [
            image_name,
            f"sample_pope/{image_name}",
            f"val2014/{image_name}",
            f"images/{image_name}",
        ],
    )


def find_mme_image_path(root, image_name):
    return resolve_image(root, [image_name, f"sample_mme/{image_name}", f"images/{image_name}"])


def find_textvqa_image_path(root, image_id):
    stem = Path(str(image_id)).stem
    candidates = [f"sample_textvqa/{stem}.{ext}" for ext in ("jpg", "png", "jpeg")]
    candidates += [
        f"{folder}/{stem}.jpg"
        for folder in (
            "train_val_images/train_images",
            "train_val_images/val_images",
            "train_images",
            "val_images",
        )
    ]
    candidates += [
        str(Path(folder) / f"{stem}.{ext}")
        for folder in ("", "images")
        for ext in ("jpg", "png", "jpeg")
    ]
    return resolve_image(root, candidates)


def load_textvqa_records(path):
    with open(path, "r") as f:
        if str(path).endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)["data"]


def load_samples(args):
    if args.dataset == "pope":
        records = load_jsonl(args.question_file)[: args.num_samples]
        samples = []
        for item in records:
            image_name = item["image"]
            label = normalize_yes_no(item["label"])
            samples.append(
                {
                    "id": item.get("question_id"),
                    "image_key": image_name,
                    "image_path": find_pope_image_path(args.data_root, image_name),
                    "question": ensure_yes_no_prompt(item["text"]),
                    "label": label,
                    "answers": [label],
                    "category": item.get("category", "pope"),
                }
            )
        return samples

    if args.dataset == "mme":
        records = load_jsonl(args.question_file)[: args.num_samples]
        samples = []
        for item in records:
            image_name = item["image"]
            answers = item.get("answers", [])
            label = answers[0] if answers else item.get("answer", "")
            label = normalize_yes_no(label)
            samples.append(
                {
                    "id": item.get("question_id"),
                    "image_key": image_name,
                    "image_path": find_mme_image_path(args.data_root, image_name),
                    "question": item["question"],
                    "label": label,
                    "answers": [label],
                    "category": item.get("category", "unknown"),
                }
            )
        return samples

    if args.dataset == "textvqa":
        records = load_textvqa_records(args.question_file)[: args.num_samples]
        samples = []
        for item in records:
            image_id = item["image_id"]
            samples.append(
                {
                    "id": item["question_id"],
                    "image_key": str(image_id),
                    "image_path": find_textvqa_image_path(args.data_root, image_id),
                    "question": ensure_textvqa_prompt(item["question"]),
                    "label": None,
                    "answers": item["answers"],
                    "category": "textvqa",
                }
            )
        return samples

    raise ValueError(f"unsupported dataset: {args.dataset}")


def prepare_samples(args):
    """Return the selected records in annotation order."""
    samples = load_samples(args)
    if not samples:
        raise ValueError("annotation file contains no selected records")
    for i, sample in enumerate(samples):
        if not isinstance(sample["question"], str) or not sample["question"].strip():
            raise ValueError(f"record {i}: missing question")
        if not isinstance(sample["answers"], list) or not sample["answers"]:
            raise ValueError(f"record {i}: answers must be a nonempty list")
        if args.dataset != "textvqa" and sample["label"] not in ("yes", "no"):
            raise ValueError(f"record {i}: answer must be yes or no")
        if any(not isinstance(a, str) or not a.strip() for a in sample["answers"]):
            raise ValueError(f"record {i}: answers must be nonempty strings")
        sample["sample_index"] = i
    return samples
