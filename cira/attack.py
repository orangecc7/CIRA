"""CIRA configuration and projected sign-gradient ascent."""

from dataclasses import dataclass
import math

import torch
from transformers import CLIPModel

from .encoder import get_clip_feats_scores, project_linf_image
from .objectives import cira_loss


@dataclass(frozen=True)
class CIRAConfig:
    epsilon: float = 4 / 255
    alpha: float = 1 / 255
    steps: int = 100
    k_min: int = 32
    k_max: int = 192
    lambda_gsh: float = 1.0
    lambda_hep: float = 0.8
    score_align_eps: float = 1e-6
    attn_score_layers: tuple[int, ...] = (-2,)
    random_init: bool = False

    def __post_init__(self):
        if not (0 <= self.epsilon <= 1 and 0 < self.alpha <= 1):
            raise ValueError("epsilon must be in [0,1] and alpha in (0,1]")
        if self.steps < 1 or not 1 <= self.k_min <= self.k_max:
            raise ValueError("require steps >= 1 and 1 <= k_min <= k_max")
        weights = (self.lambda_gsh, self.lambda_hep)
        if not all(math.isfinite(w) and w >= 0 for w in weights) or sum(weights) == 0:
            raise ValueError("loss weights must be finite, nonnegative and not both zero")
        if not math.isfinite(self.score_align_eps) or self.score_align_eps <= 0:
            raise ValueError("score_align_eps must be positive and finite")


def attack_config(args):
    return CIRAConfig(
        epsilon=args.epsilon / 255,
        alpha=args.alpha / 255,
        steps=args.steps,
        k_min=args.k_min,
        k_max=args.k_max,
        lambda_gsh=args.lambda_gsh,
        lambda_hep=args.lambda_hep,
        score_align_eps=args.score_align_eps,
        attn_score_layers=tuple(args.sel_layer),
        random_init=args.random_init,
    )


class CIRAAttacker:
    def __init__(self, model_id=None, config=None, device=None, *, encoder=None):
        self.config = config or CIRAConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if encoder is None:
            encoder = CLIPModel.from_pretrained(model_id, attn_implementation="eager")
        self.model = encoder.to(self.device).eval().requires_grad_(False)

    def attack_image01(self, image: torch.Tensor, log_prefix=None) -> torch.Tensor:
        """Return adversarial BCHW pixels in [0,1], within epsilon of image."""
        cfg = self.config
        image = image.detach().to(self.device, dtype=torch.float32)
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[0] < 1:
            raise ValueError("expected a nonempty BCHW RGB image tensor")
        if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("input pixels must be finite and in [0,1]")
        with torch.no_grad():
            clean_features, clean_scores = get_clip_feats_scores(
                self.model, image, cfg.attn_score_layers
            )
        if cfg.k_max > clean_scores.shape[-1]:
            raise ValueError("k_max exceeds the encoder patch-token count")
        delta = torch.zeros_like(image)
        if cfg.random_init:
            delta.uniform_(-cfg.epsilon, cfg.epsilon)
            delta = project_linf_image(image, image + delta, cfg.epsilon) - image
        for step in range(cfg.steps):
            delta = delta.detach().requires_grad_(True)
            adv = project_linf_image(image, image + delta, cfg.epsilon)
            features, scores = get_clip_feats_scores(self.model, adv, cfg.attn_score_layers)
            loss, info = cira_loss(
                clean_features,
                features,
                clean_scores,
                scores,
                k_min=cfg.k_min,
                k_max=cfg.k_max,
                lambda_gsh=cfg.lambda_gsh,
                lambda_hep=cfg.lambda_hep,
                eps=cfg.score_align_eps,
            )
            gradient = torch.autograd.grad(loss, delta)[0]
            if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                raise FloatingPointError(f"non-finite attack loss/gradient at step {step}")
            with torch.no_grad():
                delta = (
                    project_linf_image(
                        image, image + delta + cfg.alpha * gradient.sign(), cfg.epsilon
                    )
                    - image
                )
            if log_prefix and (step % max(1, cfg.steps // 5) == 0 or step == cfg.steps - 1):
                print(
                    f"[{log_prefix}] step {step:03d} loss={loss.item():.4f} "
                    f"GSH={info['gsh'].mean().item():.4f} HEP={info['hep'].mean().item():.4f}"
                )
        return project_linf_image(image, image + delta, cfg.epsilon).detach()
