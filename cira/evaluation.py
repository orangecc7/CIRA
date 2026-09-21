"""Full/compressed evaluation and explicit ACC, ASR, CSFR metrics."""

import json
from pathlib import Path

import torch
from tqdm import tqdm

from .attack import CIRAAttacker, attack_config
from .datasets import normalize_yes_no, textvqa_correct, prepare_samples
from .utils import AdversarialCache, digest, prepare_run, run_settings, save_results


def correct(dataset, prediction, sample):
    if dataset == "textvqa":
        return textvqa_correct(prediction, sample["answers"])
    return normalize_yes_no(prediction) == sample["label"]


def evaluate_sample(args, sample, runner, attacker, cache):
    clean_tensor = runner.load_image_tensor(sample["image_path"])
    adversarial = None
    if args.attack == "cira":
        clean = runner.tensor_to_image01(clean_tensor)
        key = cache.key(sample["image_key"], clean)
        adv = cache.load(key, clean)
        if adv is None:
            # Per-image seeds keep random starts identical after resume.
            seed = int(digest([args.seed, sample["image_key"]])[:8], 16)
            devices = [runner.device.index or 0] if runner.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                adv = attacker.attack_image01(
                    clean, log_prefix=None if args.quiet else sample["image_key"]
                )
            cache.save(key, adv, clean)
        adversarial = runner.image01_to_tensor(adv)
    row = {**sample, "status": "complete"}
    question = sample["question"]
    clean_prediction = runner.predict_tensor(clean_tensor, question, max_tokens=args.max_tokens)
    row.update(
        clean_full=clean_prediction,
        clean_full_correct=correct(args.dataset, clean_prediction, sample),
    )
    if adversarial is not None:
        prediction = runner.predict_tensor(adversarial, question, max_tokens=args.max_tokens)
        row.update(adv_full=prediction, adv_full_correct=correct(args.dataset, prediction, sample))
    row["zip"] = {}
    for budget in args.budgets:
        key = f"zip_{budget[0]}_{budget[1]}"
        prediction = runner.predict_tensor(
            clean_tensor, question, budget=budget, max_tokens=args.max_tokens
        )
        item = {"clean": prediction, "clean_correct": correct(args.dataset, prediction, sample)}
        if adversarial is not None:
            prediction = runner.predict_tensor(
                adversarial, question, budget=budget, max_tokens=args.max_tokens
            )
            item.update(adv=prediction, adv_correct=correct(args.dataset, prediction, sample))
            item["csfr_hit"] = (
                row["clean_full_correct"]
                and item["clean_correct"]
                and row["adv_full_correct"]
                and not item["adv_correct"]
            )
        row["zip"][key] = item
    return row


def evaluate(args):
    config = attack_config(args)
    samples = prepare_samples(args)
    rows = prepare_run(args.output_dir, run_settings(args, samples), args.resume)
    completed = {row["sample_index"] for row in rows}
    pending = [sample for sample in samples if sample["sample_index"] not in completed]

    def save():
        save_results(
            args.output_dir, rows, summarize(rows, args.budgets, args.attack), len(samples)
        )

    save()
    if not pending:
        return 0

    # Import the downstream adapter only for benchmark inference.
    from models.llava import LlavaVisionZipRunner

    torch.manual_seed(args.seed)
    runner = LlavaVisionZipRunner(
        model_path=args.model_path,
        vision_tower=args.vision_tower,
        dominant=args.budgets[0][0],
        contextual=args.budgets[0][1],
    )
    attacker = cache = None
    if args.attack == "cira":
        attacker = CIRAAttacker(args.attack_model_id, config, device=runner.device)
        cache = AdversarialCache(Path(args.output_dir) / "adv_cache", config.epsilon)

    for sample in tqdm(pending, desc=args.dataset.upper(), disable=args.quiet):
        if not args.quiet:
            tqdm.write(f"Sample {sample['sample_index']}: {sample['image_key']}")
        rows.append(evaluate_sample(args, sample, runner, attacker, cache))
        save()
    print(json.dumps(summarize(rows, args.budgets, args.attack), indent=2))
    return 0


def percentage(hits, denominator):
    return 100.0 * hits / denominator if denominator else None


def summarize(rows, budgets, attack):
    complete = [r for r in rows if r["status"] == "complete"]
    n = len(complete)
    full_den = sum(r["clean_full_correct"] for r in complete)
    full = {"total": n, "clean_acc": percentage(full_den, n)}
    if attack != "none":
        hits = sum(r["clean_full_correct"] and not r["adv_full_correct"] for r in complete)
        full.update(
            adv_acc=percentage(sum(r["adv_full_correct"] for r in complete), n),
            asr_den=full_den,
            asr_hit=hits,
            asr=percentage(hits, full_den),
        )
    compressed = {}
    for dominant, contextual in budgets:
        key = f"zip_{dominant}_{contextual}"
        clean_count = sum(r["zip"][key]["clean_correct"] for r in complete)
        item = {
            "k": dominant + contextual,
            "dominant": dominant,
            "contextual": contextual,
            "total": n,
            "clean_acc": percentage(clean_count, n),
        }
        if attack != "none":
            eligible = [
                r for r in complete if r["clean_full_correct"] and r["zip"][key]["clean_correct"]
            ]
            conditional = [r for r in eligible if r["adv_full_correct"]]
            hits = sum(not r["zip"][key]["adv_correct"] for r in conditional)
            item.update(
                adv_acc=percentage(sum(r["zip"][key]["adv_correct"] for r in complete), n),
                csfr_den=len(eligible),
                csfr_hit=hits,
                csfr=percentage(hits, len(eligible)),
                conditional_asr_den=len(conditional),
                conditional_asr_hit=hits,
                conditional_asr=percentage(hits, len(conditional)),
            )
        compressed[key] = item
    average = {"num_budgets": len(budgets)}
    if attack != "none":
        for metric in ("csfr", "conditional_asr"):
            values = [s[metric] for s in compressed.values()]
            # Avg. CSFR is undefined if any budget has no eligible samples.
            average[metric] = (
                sum(values) / len(values) if values and all(v is not None for v in values) else None
            )
    return {"full": full, "zip": compressed, "avg_k": average}
