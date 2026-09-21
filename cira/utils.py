"""Run settings, atomic result files, and per-image adversarial caches."""

import hashlib
import json
from pathlib import Path

import torch
import transformers


def digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def file_digest(path):
    with open(path, "rb") as handle:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def checkpoint_info(folder):
    """Record local config contents and weight size/mtime, without reading weights."""
    folder = Path(folder)
    files = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if path.suffix in (".json", ".txt", ".model"):
            files[path.name] = file_digest(path)
        elif path.suffix in (".bin", ".safetensors"):
            files[path.name] = file_stamp(path)
    return {"path": str(folder.resolve()), "files": files}


def run_settings(args, samples):
    ignored = {"config", "output_dir", "resume", "quiet", "check_data"}
    settings = {k: v for k, v in vars(args).items() if k not in ignored}
    return {
        "format_version": 2,
        "settings": json.loads(json.dumps(settings)),
        "annotations": file_digest(args.question_file),
        "images": {
            path: file_stamp(Path(path)) for path in sorted({s["image_path"] for s in samples})
        },
        "models": {
            name: checkpoint_info(getattr(args, name))
            for name in ("model_path", "vision_tower", "attack_model_id")
        },
        "environment": {"torch": str(torch.__version__), "transformers": transformers.__version__},
    }


def atomic_json(path, value):
    """Replace a JSON file after writing it completely; one writer per run."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare_run(output_dir, settings, resume=False):
    """Load completed records, or create a new run without overwriting files."""
    folder = Path(output_dir)
    if resume:
        previous = json.loads((folder / "config.json").read_text())
        if previous != settings:
            raise ValueError("run settings or inputs changed; choose a new output directory")
        result_path = folder / "results.json"
        return json.loads(result_path.read_text())["results"] if result_path.exists() else []
    folder.mkdir(parents=True, exist_ok=False)
    atomic_json(folder / "config.json", settings)
    return []


def save_results(output_dir, rows, metrics, requested):
    report = {
        "status": "complete" if len(rows) == requested else "incomplete",
        "requested": requested,
        "completed": len(rows),
        "metrics": metrics,
        "results": rows,
    }
    atomic_json(Path(output_dir) / "results.json", report)


class AdversarialCache:
    """Pixel tensors scoped to a run; cache keys include the preprocessed image."""

    def __init__(self, path, epsilon):
        self.path = Path(path)
        self.path.mkdir(exist_ok=True)
        self.epsilon = epsilon

    def key(self, image_key, clean):
        tensor = clean.detach().float().cpu().contiguous()
        h = hashlib.sha256(str(image_key).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.numpy().tobytes())
        return h.hexdigest()

    def load(self, key, clean):
        path = self.path / f"{key}.pt"
        if not path.exists():
            return None
        value = torch.load(path, map_location="cpu", weights_only=True)
        self.validate(value, clean.cpu())
        return value.to(clean.device)

    def validate(self, value, clean):
        if not isinstance(value, torch.Tensor) or value.shape != clean.shape:
            raise ValueError("invalid adversarial cache shape/type")
        if (
            not torch.isfinite(value).all()
            or value.min() < 0
            or value.max() > 1
            or (value - clean).abs().max() > self.epsilon + 1e-6
        ):
            raise ValueError("adversarial cache violates the pixel/perturbation bounds")

    def save(self, key, value, clean):
        value = value.detach().float().cpu()
        self.validate(value, clean.cpu())
        temporary = self.path / f"{key}.tmp"
        torch.save(value, temporary)
        temporary.replace(self.path / f"{key}.pt")
