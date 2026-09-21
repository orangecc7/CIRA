"""Generate a CIRA perturbation for one image using only a CLIP vision encoder."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor

from cira import CIRAAttacker, CIRAConfig
from cira.encoder import denormalize_image


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--vision-tower", required=True, help="local CLIP ViT-L/14-336 checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/single_image"))
    parser.add_argument("--epsilon", type=float, default=4, help="pixel budget divided by 255")
    parser.add_argument("--alpha", type=float, default=1, help="step size divided by 255")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lambda-hep", type=float, default=0.8)
    parser.add_argument("--k-min", type=int, default=32)
    parser.add_argument("--k-max", type=int, default=192)
    parser.add_argument("--sel-layer", type=lambda s: tuple(map(int, s.split(","))), default=(-2,))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="cuda or cpu; defaults to an available device")
    return parser.parse_args(argv)


def save_outputs(folder, clean, adv, config, image_path, vision_tower):
    """Preserve exact float tensors alongside quantized PNG previews."""
    clean, adv = clean.detach().float().cpu(), adv.detach().float().cpu()
    delta = adv - clean
    torch.save({"clean": clean, "adversarial": adv, "delta": delta}, folder / "tensors.pt")
    previews = {"clean": clean, "adversarial": adv, "perturbation_x32": delta.abs() * 32}
    for name, pixels in previews.items():
        array = pixels[0].clamp(0, 1).permute(1, 2, 0).mul(255).round().numpy().astype(np.uint8)
        Image.fromarray(array).save(folder / f"{name}.png")
    report = {
        "input": str(image_path.resolve()),
        "vision_tower": str(Path(vision_tower).resolve()),
        "config": asdict(config),
        "linf": delta.abs().max().item(),
        "preprocessing": "CLIP image processor defaults; PNGs are quantized previews",
    }
    (folder / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def main(argv=None):
    args = parse_args(argv)
    config = CIRAConfig(
        epsilon=args.epsilon / 255,
        alpha=args.alpha / 255,
        steps=args.steps,
        lambda_hep=args.lambda_hep,
        k_min=args.k_min,
        k_max=args.k_max,
        attn_score_layers=args.sel_layer,
    )
    if args.output_dir.exists():
        raise FileExistsError(f"choose a new output directory: {args.output_dir}")

    torch.manual_seed(args.seed)
    processor = CLIPImageProcessor.from_pretrained(args.vision_tower, local_files_only=True)
    with Image.open(args.image) as image:
        normalized = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
    clean = denormalize_image(normalized.float(), processor)
    attacker = CIRAAttacker(args.vision_tower, config, device=args.device)
    adv = attacker.attack_image01(clean, log_prefix=args.image.stem)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save_outputs(args.output_dir, clean, adv, config, args.image, args.vision_tower)
    print(f"Saved float tensors and image previews to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
