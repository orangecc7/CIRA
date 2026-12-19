<h1 align="center">Still There, No Longer Seen: Exposing Compression-Induced Risk in Large Vision-Language Models</h1>

<p align="center">
  <strong>Qiankun Li</strong><sup>1,*</sup> &nbsp; <strong>Yuechen Zhang</strong><sup>2,*</sup> &nbsp; Bowen&nbsp;Chen<sup>2</sup> &nbsp; Shilinlu&nbsp;Yan<sup>2</sup><br>
  Zhenhong&nbsp;Zhou<sup>1</sup> &nbsp; Kun&nbsp;Wang<sup>1,†</sup> &nbsp; Li&nbsp;Sun<sup>2,†</sup>
</p>

<p align="center">
  <sup>1</sup>Nanyang Technological University &nbsp; <sup>2</sup>Beijing University of Posts and Telecommunications<br>
  <sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors
</p>

<p align="center">
  <img alt="Accepted at ICLR 2027" src="https://img.shields.io/badge/ICLR_2027-Accepted-13795b">
  <a href="https://arxiv.org/abs/2609.35002"><img alt="arXiv 2609.35002" src="https://img.shields.io/badge/arXiv-2609.35002-b31b1b"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache_2.0-3268ad"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2609.35002">Paper</a> ·
  <a href="https://orangecc7.github.io/CIRA/">Project page</a> ·
  <a href="#results">Results</a> ·
  <a href="#case-study">Case study</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

**“Is there a pillow in the image?”** In the example below, LLaVA answers **yes** with all visual tokens. On the same perturbed image, it answers **no** after PruMerge compresses the input to 64 visual tokens.

**CIRA** (Compression-Induced Risk Attack) tests when visual token compression turns a correct answer into a wrong one. It uses white-box access to the vision encoder and a range of possible token budgets. It needs no questions, labels, language model, deployed compressor, or exact budget.

[![CIRA overview. In the pillow example, compression drops tokens that carry evidence for the correct answer.](assets/overview.png)](assets/overview.png)

CIRA optimizes two objectives on the same image. **Global Selection Hijacking (GSH)** pushes high-priority patches down the ranking. **Hidden-Evidence Preservation (HEP)** keeps their features close to the originals so the model can still use them when it sees all tokens.

<p align="center">
  <a href="docs/figures/priority-reallocation.png"><img width="55%" src="docs/figures/priority-reallocation.png" alt="Across all three benchmarks, the highest-ranked tokens lose priority and the lowest-ranked tokens gain it."></a>
  <a href="docs/figures/selection-representation-decoupling.png"><img width="42%" src="docs/figures/selection-representation-decoupling.png" alt="The top 10% of tokens lose 53.0% in normalized rank while their features drift by 12.4%."></a>
</p>

**What changes after CIRA?** The left plot groups tokens by their original priority. At K = 128, the highest-ranked tokens fall and the lowest-ranked tokens rise across all three benchmarks. The right plot shows that the tokens with the largest drops in rank also have the smallest changes in their features.

## Results

On LLaVA-v1.5-7B, CIRA reached a **20.35% mean compression-specific failure rate (CSFR)** across three benchmarks, four compressors and four token budgets. The **full-token attack success rate (Full ASR) was 6.92%** across the three benchmarks.

- **CSFR** starts with questions answered correctly both with and without compression on the clean image. It measures how often the perturbed image still yields a correct full-token answer but an incorrect compressed answer.
- **Full ASR** starts with questions answered correctly with all tokens on the clean image. It measures how often the perturbed image causes a wrong answer with all tokens.

The table shows the [paper](https://arxiv.org/pdf/2609.35002) results for **VisionZip**. Each *K* column reports CSFR with *K* visual tokens. Avg. CSFR weights all four budgets equally.

| Benchmark | K = 32 | K = 64 | K = 128 | K = 192 | Avg. CSFR | Full ASR |
|:----------|-------:|-------:|--------:|--------:|----------:|---------:|
| POPE      | 26.96% | 22.47% | 14.05%  | 7.61%   | **17.77%** | 4.96% |
| TextVQA   | 31.70% | 27.41% | 18.21%  | 11.35%  | **22.17%** | 10.61% |
| MME       | 22.17% | 19.07% | 10.26%  | 7.40%   | **14.73%** | 5.18% |

This release includes the PyTorch implementation of CIRA and an evaluator for **LLaVA-v1.5-7B + VisionZip**. The paper also reports results for VisPruner, PruMerge and FastV.

## Case study

**“Is there a pizza in the image?”** With all visual tokens, LLaVA answers **yes**. With FastV, the answer stays **yes** at 192 and 128 tokens, then flips to **no** at 64 and 32. VisionZip answers **no** at all four budgets on the same perturbed image.

[![POPE case study with input images, model answers, token priorities and displaced patches at four token budgets.](docs/figures/llava-pope-case.png)](docs/figures/llava-pope-case.png)

Red squares mark patches that ranked in the top *K* on the clean image and fell outside the top *K* after the attack. The table reports each compressor's actual answers.

## Quick start

### Install

```bash
git clone https://github.com/orangecc7/CIRA.git
cd CIRA
conda create -n cira python=3.10 -y
conda activate cira
python -m pip install -r requirements.txt
```

The [requirements](requirements.txt) pin PyTorch 2.1.2 and Transformers 4.37.2. Download the checkpoints you need, including their configuration, processor and tokenizer files.

| Task | Local checkpoints | Device |
|:-----|:------------------|:-------|
| Single image | [CLIP ViT-L/14@336px](https://huggingface.co/openai/clip-vit-large-patch14-336) | CPU or CUDA |
| Benchmark evaluation | CLIP and the merged [LLaVA-v1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b) | CUDA |

### Try one image

Replace the paths below with your local files and choose a new output directory. For a quick check, add `--steps 2`. The default is 100 steps.

```bash
python attack.py \
  --image /path/to/image.jpg \
  --vision-tower /path/to/clip-vit-large-patch14-336 \
  --sel-layer=-1,-3,-5 \
  --output-dir outputs/example
```

Open `clean.png`, `adversarial.png` and `perturbation_x32.png` to inspect the result. The PNGs are quantized. Use `tensors.pt` for exact pixel differences and `result.json` for the settings and measured perturbation norm.

**Attention layers.** The examples use the paper's three layers (`-1,-3,-5`) to score patches. Both entry points and the [default config](configs/llava_visionzip.json) use only the penultimate layer (`-2`) if you omit the override.

<details>
<summary>Python API and optimization settings</summary>

```python
from cira import CIRAAttacker, CIRAConfig

config = CIRAConfig(steps=100, attn_score_layers=(-1, -3, -5))
attacker = CIRAAttacker("/path/to/clip-vit-large-patch14-336", config)

# images is a batch of RGB tensors shaped [B, 3, 336, 336] with values in [0, 1].
adversarial = attacker.attack_image01(images)
```

CIRA starts from the clean image and runs 100 projected gradient steps. The default L∞ bound is 4/255, the step size is 1/255, and the HEP weight is 0.8. The candidate budgets include every integer from 32 to 192.

The CLI takes `--epsilon 4 --alpha 1` in pixel units. The Python API takes `epsilon=4/255, alpha=1/255` in normalized units.

</details>

## Evaluation

[Single-image generation](attack.py) uses CLIP's default preprocessing. Use [evaluate.py](evaluate.py) for benchmarks so that the attack and inference share LLaVA's image preprocessing. The evaluator reuses each image's perturbation across questions and token budgets.

### Prepare data

Provide local images and a separate annotation file per benchmark. Place images under the dataset root or its `images/` directory. The [dataset loader](cira/datasets.py) also recognizes `sample_pope/`, `sample_textvqa/`, `sample_mme/` and standard COCO and TextVQA image directories.

<details>
<summary>Example annotation records for POPE, TextVQA and MME</summary>

**POPE** · JSONL

```json
{"image": "example.jpg", "text": "Is there a chair?", "label": "yes"}
```

**TextVQA** · JSONL or a JSON object with a `data` array

```json
{"image_id": "example", "question_id": 1, "question": "What number?", "answers": ["5"]}
```

**MME** · Convert the native per-image annotations to JSONL first.

```json
{"image": "example.jpg", "question": "Is there a dog? Please answer yes or no.", "answers": ["no"]}
```

</details>

The paper uses fixed, randomly sampled subsets of 1,000 image–question pairs per benchmark. The evaluator reads the first 1,000 records in file order. Matching the reported results requires the same subsets. To create a new subset with an index and hash manifest, run `python scripts/prepare_data.py --help`. The evaluation seed controls random attack initialization separately.

### Run on POPE

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/llava_visionzip.json \
  --dataset pope \
  --model-path /path/to/llava-v1.5-7b \
  --vision-tower /path/to/clip-vit-large-patch14-336 \
  --sel-layer=-1,-3,-5 \
  --data-root /path/to/data/pope \
  --question-file /path/to/data/pope/questions.jsonl \
  --output-dir outputs/pope
```

For TextVQA or MME, change `--dataset` to `textvqa` or `mme` and update the data, annotation and output paths.

| Option | Purpose |
|:-------|:--------|
| `--check-data` | Validate records and image paths without loading model weights. |
| `--num-samples 1 --steps 2` | Check the full evaluation pipeline on one record. |
| `--attack none` | Evaluate clean images only. |
| `--budgets '[[108,20],[54,10]]'` | Evaluate only K = 128 and K = 64. |
| `--resume` | Continue a matching run and skip completed records. |

VisionZip uses (dominant, contextual) pairs of (27, 5), (54, 10), (108, 20) and (162, 30) for K = 32, 64, 128 and 192. The dominant count includes CLS. VisionZip merges remaining patches into contextual tokens.

### Read the outputs

Each run writes `config.json` (settings and input metadata), `results.json` (status, metrics and predictions) and, for CIRA, `adv_cache/` (cached perturbations) under `--output-dir`.

<details>
<summary>Metric fields and scoring rules</summary>

Under `metrics` in `results.json`, read `full.asr` for Full ASR, `zip.zip_27_5.csfr` for CSFR at K = 32, and `avg_k.csfr` for the mean across budgets. The separate `conditional_asr` field further restricts the CSFR denominator to examples that remain correct with all tokens after the attack.

Accuracy covers all completed records. Rates are percentages and undefined rates are `null`. POPE and MME use per-question yes/no matching. TextVQA counts a match to any normalized reference answer, which differs from the official consensus score.

</details>

<details>
<summary>Resume an interrupted run</summary>

Run the inference adapter serially and use one process per output directory. Each completed record triggers an atomic update to `results.json`. To continue, repeat the original command with `--resume`.

Keep the inputs unchanged. Resume checks include annotation and configuration hashes, image and weight file sizes and modification times, and PyTorch and Transformers versions. Cache keys include preprocessed pixels. Choose a fresh output directory when changing the method, preprocessing or inference code.

</details>

## Code guide

| File | Role |
|:-----|:-----|
| [cira/attack.py](cira/attack.py) | Attack configuration and projected gradient updates |
| [cira/objectives.py](cira/objectives.py) | GSH, HEP and displacement weights |
| [cira/encoder.py](cira/encoder.py) | CLIP features, preprocessing and attention scores |
| [cira/datasets.py](cira/datasets.py) and [cira/evaluation.py](cira/evaluation.py) | Data loading, predictions and metrics |
| [models/llava.py](models/llava.py) | LLaVA inference with and without VisionZip |
| [cira/utils.py](cira/utils.py) | Caching, run metadata and result storage |

## Citation

If you use CIRA in your research, please cite our [paper](https://arxiv.org/abs/2609.35002).

```bibtex
@article{li2026still,
  title={Still There, No Longer Seen: Exposing Compression-Induced Risk in Large Vision-Language Models},
  author={Li, Qiankun and Zhang, Yuechen and Chen, Bowen and Yan, Shilinlu and Zhou, Zhenhong and Wang, Kun and Sun, Li},
  journal={arXiv preprint arXiv:2609.35002},
  year={2026}
}
```

## Acknowledgements and license

We thank the [LLaVA](https://github.com/haotian-liu/LLaVA) and [VisionZip](https://github.com/JIA-Lab-research/VisionZip) teams for releasing their code. The bundled sources retain their respective [LLaVA](external/LLaVA/LICENSE) and [VisionZip](external/VisionZip/LICENSE) licenses.

CIRA code is released under the [Apache License 2.0](LICENSE). Model weights and datasets retain their own terms.
