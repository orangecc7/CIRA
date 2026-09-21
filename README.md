# Still There, No Longer Seen: Exposing Compression-Induced Risk in Large Vision-Language Models

PyTorch implementation of **CIRA**, an image-space attack for studying
compression-specific failures in large vision-language models.

CIRA uses only white-box access to the vision encoder. Global Selection
Hijacking (GSH) changes token priorities, while Hidden-Evidence Preservation
(HEP) limits representation drift of displaced evidence.

![Overview from the accompanying manuscript](assets/overview.png)

Evaluation uses **LLaVA-v1.5-7B + VisionZip** on **POPE, TextVQA and MME**.

## Installation

Use Python 3.10 and a CUDA GPU for LLaVA evaluation.

```bash
conda create -n cira python=3.10 -y
conda activate cira
python -m pip install -r requirements.txt
```

Requirements pin PyTorch 2.1.2 and Transformers 4.37.2. Supply local checkpoints
for `clip-vit-large-patch14-336` and, for evaluation, a merged
`llava-v1.5-7b`. Include their tokenizer, processor and configuration files.

## Quick Start

Generate a perturbation for one image; no language model or questions are needed:

```bash
python attack.py \
  --image /path/to/image.jpg \
  --vision-tower /path/to/clip-vit-large-patch14-336 \
  --output-dir outputs/example
```

Outputs include clean/adversarial PNGs, an amplified perturbation preview,
exact float tensors (`tensors.pt`) and settings (`result.json`).
PNG previews are quantized; use the tensors for exact perturbation checks.
The demo uses CLIP's default image preprocessing. Benchmark evaluation instead
uses LLaVA's preprocessing, so use the evaluation entry point for reproduction.

The attack is also available as a Python API:

```python
from cira import CIRAAttacker, CIRAConfig

attacker = CIRAAttacker("/path/to/clip-vit-large-patch14-336",
                       CIRAConfig(steps=100))
adversarial = attacker.attack_image01(images)  # BCHW, RGB pixels in [0, 1]
```

Defaults: 100 PGD steps, epsilon 4/255, step size 1/255, HEP weight 0.8,
penultimate-layer attention and integer proxy budgets [32,192].
CLI `--epsilon` / `--alpha` use 0–255 units; the Python API uses 0–1 units.
For a quick execution check, pass `--steps 2`; use 100 steps for evaluation.

## Evaluation

### Prepare data

Provide benchmark images and annotations locally. The following synthetic
JSONL records illustrate the required fields:

```json
{"image": "example.jpg", "text": "Is there a chair?", "label": "yes"}
{"image_id": "example", "question_id": 1, "question": "What number?", "answers": ["5"]}
{"image": "example.jpg", "question": "Is there a dog? Please answer yes or no.", "answers": ["no"]}
```

The lines correspond to POPE, TextVQA and MME respectively; use separate files.
TextVQA also accepts JSON with a `data` array. Images can be placed under the
dataset root or `images/`; existing `sample_pope/`, `sample_textvqa/`,
`sample_mme/` and standard COCO/TextVQA image subdirectories are supported.
Native MME per-image annotations must first be exported to this JSONL schema.

The evaluator takes the first 1,000 records in file order. Use the paper subset
for matched reproduction. To prepare a new subset with a saved index/hash
manifest, see `scripts/prepare_data.py --help`. The attack seed controls
perturbation initialization independently of subset selection.

### Run

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/llava_visionzip.json --dataset pope \
  --model-path /path/to/llava-v1.5-7b \
  --vision-tower /path/to/clip-vit-large-patch14-336 \
  --data-root /path/to/data/pope \
  --question-file /path/to/data/pope/questions.jsonl \
  --output-dir outputs/pope
```

Change `--dataset` and data paths for TextVQA/MME. Useful options:

- `--check-data`: validate annotations and image paths without loading weights.
- `--attack none`: clean evaluation.
- `--num-samples 1 --steps 2`: short execution check.
- `--resume`: resume a matching run, skipping fully saved records.

Custom budgets use JSON, for example `--budgets '[[108,20],[54,10]]'`.
The Python config expects attention layers as an integer tuple, such as `(-2,)`.

One perturbation per image is cached and reused across questions and all
budgets. VisionZip pairs (27,5), (54,10), (108,20), (162,30) give nominal
K=32,64,128,192; dominant counts include CLS, with contextual tokens merged
from remaining patches. Run the inference adapter serially.

### Results

Results go directly into `--output-dir`: `config.json` records the settings
and input metadata; `results.json` contains metrics and all completed raw
predictions; `adv_cache/` stores image perturbations. Each completed sample
is saved with an atomic JSON replacement. New runs require a new directory;
`--resume` checks settings and inputs before reusing saved results.

Use one process per output directory. Resume checks annotation/config hashes,
image and weight size/mtime, and PyTorch/Transformers versions. Cache keys also
include the preprocessed image pixels. Keep inputs unchanged when resuming,
and start a new directory after changing the method, preprocessing or inference
implementation.

Full ASR conditions on clean full-token correctness. CSFR counts adversarial
full-correct/compressed-incorrect outcomes among samples clean-correct under
both paths. Avg. CSFR averages budgets equally. Additional `conditional_asr`
further conditions on adversarial full-token correctness and is not CSFR.
ACC covers all completed records; rates are percentages and empty denominators
are `null`. POPE/MME use yes/no matching; TextVQA uses normalized binary
reference matching, not official consensus scoring.

If execution stops, completed records remain available for `--resume`.
`results.json` reports completion status alongside metrics.

## Code Guide

- `cira/attack.py`: attack configuration and PGD.
- `cira/objectives.py`: GSH, HEP and hidden-evidence weights.
- `cira/encoder.py`: CLIP preprocessing, representations and attention.
- `cira/datasets.py`, `cira/evaluation.py`: datasets, evaluation and metrics.
- `models/llava.py`: LLaVA/VisionZip inference adapter.
- `cira/utils.py`: caching, run settings and result storage.

## Acknowledgements and License

We build on [LLaVA](https://github.com/haotian-liu/LLaVA) and
[VisionZip](https://github.com/JIA-Lab-research/VisionZip).
Their retained source and licenses are under `external/`; see [NOTICE.md](NOTICE.md).
Model weights and datasets retain their own terms.

CIRA-specific code is licensed under the [Apache License 2.0](LICENSE).
