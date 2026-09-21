"""Serial LLaVA-1.5 inference with optional VisionZip compression."""

# ruff: noqa: E402 -- vendored imports require the external paths below.
from contextlib import contextmanager
from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import AutoConfig, LlamaConfig
from transformers.models.clip.modeling_clip import CLIPAttention, CLIPEncoderLayer

from cira.encoder import denormalize_image, normalize_image

EXTERNAL_ROOT = Path(__file__).resolve().parents[1] / "external"
sys.path[:0] = [str(EXTERNAL_ROOT / "LLaVA"), str(EXTERNAL_ROOT)]

from llava.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.model.llava_arch import LlavaMetaForCausalLM
from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
from llava.utils import disable_torch_init
from VisionZip.visionzip import visionzip
from VisionZip.visionzip.clip_encoder import CLIPVisionTower_VisionZip
from VisionZip.visionzip.llava_arch import (
    encode_images_visionzip,
    encode_images_visionzip_multi,
    prepare_inputs_labels_for_multimodal_visionzip,
    restore_image_features_sorted,
)
from VisionZip.visionzip.utils import CLIPAttention_forward, CLIP_EncoderLayer_forward

_ORIG_CLIP_LAYER = CLIPEncoderLayer.forward
_ORIG_CLIP_ATTN = CLIPAttention.forward
_ORIG_CLIP_TOWER = CLIPVisionTower.forward
_ORIG_PREPARE = LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal


def patch_llama_config(config):
    defaults = LlamaConfig().to_dict()
    for key, value in defaults.items():
        if not hasattr(config, key):
            setattr(config, key, value)
    return config


class LlavaVisionZipRunner:
    def __init__(
        self,
        model_path,
        vision_tower=None,
        dominant=27,
        contextual=5,
        device=None,
    ):
        config = AutoConfig.from_pretrained(model_path)
        if config.model_type != "llava":
            raise ValueError("This adapter supports LLaVA-1.5 (model_type=llava) only")
        config = patch_llama_config(config)
        if vision_tower:
            config.mm_vision_tower = vision_tower
        # The builder selects the architecture from model_name, not config.model_type.
        resets = (torch.nn.Linear.reset_parameters, torch.nn.LayerNorm.reset_parameters)
        try:
            disable_torch_init()
            self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
                model_path=model_path,
                model_base=None,
                model_name="llava-v1.5-7b",
                config=config,
                device=str(device or "cuda:0"),
            )
        finally:
            torch.nn.Linear.reset_parameters, torch.nn.LayerNorm.reset_parameters = resets
        self.device = self.model.device if device is None else torch.device(device)
        self.model.eval()
        self.current_budget = (int(dominant), int(contextual))
        self.visionzip_initialized = False
        self.base_conv = conv_templates["llava_v1"].copy()

    def use_llava(self):
        CLIPEncoderLayer.forward = _ORIG_CLIP_LAYER
        CLIPAttention.forward = _ORIG_CLIP_ATTN
        CLIPVisionTower.forward = _ORIG_CLIP_TOWER
        LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal = _ORIG_PREPARE

    def use_visionzip(self):
        if not self.visionzip_initialized:
            self.model = visionzip(
                self.model,
                dominant=self.current_budget[0],
                contextual=self.current_budget[1],
            )
            self.visionzip_initialized = True
            return
        CLIPEncoderLayer.forward = CLIP_EncoderLayer_forward
        CLIPAttention.forward = CLIPAttention_forward
        CLIPVisionTower.forward = CLIPVisionTower_VisionZip.forward
        LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal = (
            prepare_inputs_labels_for_multimodal_visionzip
        )
        LlavaMetaForCausalLM.restore_image_features_sorted = restore_image_features_sorted
        LlavaMetaForCausalLM.encode_images_visionzip_multi = encode_images_visionzip_multi
        LlavaMetaForCausalLM.encode_images_visionzip = encode_images_visionzip

    def set_visionzip_budget(self, dominant, contextual):
        self.use_visionzip()
        tower = self.model.model.vision_tower.vision_tower
        tower._info["dominant"] = int(dominant) - 1
        tower._info["contextual"] = int(contextual)
        self.current_budget = (int(dominant), int(contextual))

    def build_prompt(self, question):
        conversation = self.base_conv.copy()
        if getattr(self.model.config, "mm_use_im_start_end", False):
            prompt = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        else:
            prompt = DEFAULT_IMAGE_TOKEN
        conversation.append_message(conversation.roles[0], prompt + "\n" + question)
        conversation.append_message(conversation.roles[1], None)
        return conversation.get_prompt()

    def load_image_tensor(self, path):
        image = Image.open(path).convert("RGB")
        tensor = process_images([image], self.image_processor, self.model.config)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return tensor.to(device=self.device, dtype=torch.float16)

    def tensor_to_image01(self, tensor):
        return denormalize_image(tensor.float(), self.image_processor)

    def image01_to_tensor(self, image):
        return normalize_image(image.float(), self.image_processor).to(
            device=self.device, dtype=torch.float16
        )

    @contextmanager
    def inference_mode(self, budget):
        # VisionZip patches shared CLIP methods; restore them before the next attack.
        try:
            if budget is None:
                self.use_llava()
            else:
                self.set_visionzip_budget(*budget)
            yield
        finally:
            self.use_llava()

    def predict_tensor(self, image, question, budget=None, max_tokens=64):
        with self.inference_mode(budget):
            input_ids = (
                tokenizer_image_token(
                    self.build_prompt(question),
                    self.tokenizer,
                    IMAGE_TOKEN_INDEX,
                    return_tensors="pt",
                )
                .unsqueeze(0)
                .to(self.device)
            )
            with torch.inference_mode():
                output = self.model.generate(
                    input_ids,
                    images=image.to(device=self.device, dtype=torch.float16),
                    do_sample=False,
                    max_new_tokens=max_tokens,
                    use_cache=True,
                )
            return self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
