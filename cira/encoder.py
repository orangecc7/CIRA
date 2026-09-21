"""CLIP preprocessing, attention scores, and final output representations."""

import torch

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _image_stats(processor, reference):
    mean = torch.tensor(processor.image_mean, device=reference.device, dtype=reference.dtype).view(
        1, 3, 1, 1
    )
    std = torch.tensor(processor.image_std, device=reference.device, dtype=reference.dtype).view(
        1, 3, 1, 1
    )
    return mean, std


def normalize_image(image, processor):
    mean, std = _image_stats(processor, image)
    return (image - mean) / std


def denormalize_image(image, processor):
    mean, std = _image_stats(processor, image)
    return (image * std + mean).clamp(0.0, 1.0)


def clip_normalize(image):
    mean = torch.tensor(CLIP_MEAN, device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
    return (image - mean) / std


def project_linf_image(clean, candidate, epsilon):
    delta = (candidate - clean).clamp(-float(epsilon), float(epsilon))
    return (clean + delta).clamp(0.0, 1.0)


def cls_patch_attention_score(attentions, layers=(-2,)):
    if not attentions:
        raise ValueError("encoder did not return attention; use eager attention")
    values = []
    for layer in layers:
        index = layer if layer >= 0 else len(attentions) + layer
        if not 0 <= index < len(attentions):
            raise ValueError(f"attention layer {layer} is out of range")
        values.append(attentions[index][:, :, 0, 1:].sum(1).float())
    return torch.stack(values).mean(0)


def get_clip_feats_scores(model, image, attn_score_layers=(-2,)):
    """Return patch features [B,N,D] and CLS-attention scores [B,N]; exclude CLS."""
    output = model.vision_model(
        clip_normalize(image.float()),
        output_attentions=True,
        output_hidden_states=False,
    )
    features = output.last_hidden_state
    norm = getattr(model.vision_model, "post_layernorm", None)
    if norm is not None:
        features = norm(features)
    return features[:, 1:].float(), cls_patch_attention_score(output.attentions, attn_score_layers)
