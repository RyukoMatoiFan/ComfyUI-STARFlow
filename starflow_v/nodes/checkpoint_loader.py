import os

import torch
import folder_paths

from ..config import STARFlowVConfig
from ..comfy_integration.loader import load_starflow_v_checkpoint
from ..comfy_integration.model_wrapper import STARFlowVModelWrapper

STARFLOW_V_FOLDER = "starflow_v"
if STARFLOW_V_FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path(
        STARFLOW_V_FOLDER, os.path.join(folder_paths.models_dir, "starflow_v"))

_DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _list_checkpoints():
    exts = (".pth", ".pt", ".safetensors", ".index.json")
    try:
        files = folder_paths.get_filename_list(STARFLOW_V_FOLDER)
    except Exception:
        files = []
    files = [f for f in files if f.lower().endswith(exts)]
    return files or ["<no checkpoints found in models/starflow_v>"]


class STARFlowVCheckpointLoader:
    CATEGORY = "STARFlow-V"
    RETURN_TYPES = ("STARFLOW_V_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint_name": (_list_checkpoints(),),
                "dtype": (list(_DTYPE_MAP.keys()), {"default": "bf16"}),
            },
            "optional": {"low_vram": ("BOOLEAN", {"default": False})},
        }

    def load(self, checkpoint_name, dtype, low_vram=False):
        checkpoint_path = folder_paths.get_full_path(STARFLOW_V_FOLDER, checkpoint_name)
        if checkpoint_path is None:
            checkpoint_path = checkpoint_name  # allow absolute / directory paths
        cfg = STARFlowVConfig()
        transformer = load_starflow_v_checkpoint(checkpoint_path, cfg=cfg, dtype=_DTYPE_MAP[dtype])
        wrapper = STARFlowVModelWrapper(transformer, cfg, low_vram=low_vram)
        return (wrapper,)
