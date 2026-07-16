import os

import torch
import folder_paths

from ..text.encoder import STARFlowVTextEncoder

_DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _text_encoder_search_dirs():
    dirs = []
    try:
        for base in folder_paths.get_folder_paths("text_encoders"):
            dirs.append(base)
    except Exception:
        pass
    return dirs


def _list_text_encoder_dirs():
    names = []
    for base in _text_encoder_search_dirs():
        if not os.path.isdir(base):
            continue
        for entry in sorted(os.listdir(base)):
            full = os.path.join(base, entry)
            if os.path.isdir(full) and os.path.exists(os.path.join(full, "config.json")):
                names.append(entry)
    return names or ["<no local FLAN-T5-XL directory found in models/text_encoders>"]


def _resolve_text_encoder_dir(name: str) -> str:
    for base in _text_encoder_search_dirs():
        candidate = os.path.join(base, name)
        if os.path.isdir(candidate):
            return candidate
    return name  # allow an absolute path typed directly


class STARFlowVTextEncoderLoader:
    CATEGORY = "STARFlow-V"
    RETURN_TYPES = ("STARFLOW_V_TEXT_ENCODER",)
    RETURN_NAMES = ("text_encoder",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_encoder_dir": (_list_text_encoder_dirs(),),
                "dtype": (list(_DTYPE_MAP.keys()), {"default": "bf16"}),
            },
        }

    def load(self, text_encoder_dir, dtype):
        resolved = _resolve_text_encoder_dir(text_encoder_dir)
        encoder = STARFlowVTextEncoder(resolved, dtype=_DTYPE_MAP[dtype])
        return (encoder,)
