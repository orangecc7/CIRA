"""Evaluate CIRA on LLaVA-1.5 with VisionZip."""

import argparse
import json
from pathlib import Path

from cira.datasets import prepare_samples

ROOT = Path(__file__).resolve().parent
CONFIG_KEYS = {
    "dataset",
    "attack",
    "budgets",
    "sel_layer",
    "k_min",
    "k_max",
    "lambda_gsh",
    "lambda_hep",
    "score_align_eps",
    "epsilon",
    "alpha",
    "steps",
    "random_init",
    "max_tokens",
    "num_samples",
    "seed",
}


def parse_budget_pairs(value):
    """Parse JSON [[dominant, contextual], ...]; dominant includes CLS."""
    pairs = json.loads(value) if isinstance(value, str) else value
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("budgets must be a nonempty JSON array of pairs")
    for pair in pairs:
        if len(pair) != 2 or any(type(n) is not int for n in pair):
            raise ValueError("each budget requires two integers")
        dominant, contextual = pair
        if dominant < 1 or contextual < 0 or dominant + contextual > 577:
            raise ValueError("require dominant >= 1, contextual >= 0 and total <= 577")
    budgets = [tuple(pair) for pair in pairs]
    if len(set(budgets)) != len(budgets):
        raise ValueError("duplicate budgets")
    return budgets


def parse_args(argv=None):
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path)
    known, _ = preliminary.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        description="CIRA GSH+HEP evaluation: LLaVA-1.5 / VisionZip", parents=[preliminary]
    )
    parser.add_argument(
        "--model-path", required=True, help="local LLaVA-v1.5-7B checkpoint directory"
    )
    parser.add_argument(
        "--vision-tower", required=True, help="local CLIP ViT-L/14-336 checkpoint directory"
    )
    parser.add_argument(
        "--attack-model-id", help="local CLIP attack checkpoint (defaults to vision tower)"
    )
    parser.add_argument("--dataset", choices=["pope", "textvqa", "mme"], default="pope")
    parser.add_argument("--attack", choices=["none", "cira"], default="cira")
    parser.add_argument("--data-root")
    parser.add_argument("--question-file")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs"),
        help="exact run directory; use --resume to continue an existing run",
    )
    parser.add_argument(
        "--budgets",
        default="[[27,5],[54,10],[108,20],[162,30]]",
        help="(dominant including CLS, contextual) pairs",
    )
    parser.add_argument(
        "--sel-layer",
        type=lambda s: tuple(map(int, s.split(","))),
        default=(-2,),
        help="comma-separated attention layers, e.g. -2",
    )
    parser.add_argument("--k-min", type=int, default=32)
    parser.add_argument("--k-max", type=int, default=192)
    parser.add_argument("--lambda-gsh", dest="lambda_gsh", type=float, default=1.0)
    parser.add_argument("--lambda-hep", dest="lambda_hep", type=float, default=0.8)
    parser.add_argument("--score-align-eps", type=float, default=1e-6)
    parser.add_argument("--epsilon", type=float, default=4.0, help="pixel budget, divided by 255")
    parser.add_argument("--alpha", type=float, default=1.0, help="PGD step size, divided by 255")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="first N records in the supplied annotation file",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume", action="store_true", help="resume a run with matching inputs and settings"
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="validate annotations and image paths without loading models",
    )
    if known.config:
        try:
            settings = json.loads(known.config.read_text())
            if not isinstance(settings, dict) or set(settings) - CONFIG_KEYS:
                raise ValueError(f"config must contain only: {sorted(CONFIG_KEYS)}")
            parser.set_defaults(**settings)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    args = parser.parse_args(argv)
    if args.dataset not in ("pope", "textvqa", "mme") or args.attack not in ("none", "cira"):
        parser.error("unsupported dataset or attack")
    args.budgets = parse_budget_pairs(args.budgets)
    args.sel_layer = tuple(args.sel_layer)
    if args.num_samples < 1 or args.max_tokens < 1:
        parser.error("num-samples and max-tokens must be positive")
    args.data_root = str(Path(args.data_root or ROOT / "data" / args.dataset).resolve())
    args.question_file = str(
        Path(
            args.question_file or Path(args.data_root) / f"sample_{args.dataset}_1000.jsonl"
        ).resolve()
    )
    args.model_path = str(Path(args.model_path).resolve())
    args.vision_tower = str(Path(args.vision_tower).resolve())
    args.attack_model_id = str(Path(args.attack_model_id or args.vision_tower).resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.check_data:
        samples = prepare_samples(args)
        print(
            f"{len(samples)} records; {len({s['image_key'] for s in samples})} images; paths valid"
        )
        return 0
    from cira.evaluation import evaluate

    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
