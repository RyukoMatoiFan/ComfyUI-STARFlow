"""
Thin wrapper pairing a STARFlow-V transformer with a comfy ModelPatcher so
it participates in ComfyUI's VRAM management (offload to CPU / reload to
GPU on demand) instead of being fully resident on GPU at import/load time.
"""
from typing import Optional

import torch

from .runtime import load_transformer


class STARFlowVModelWrapper:
    def __init__(self, model: torch.nn.Module, cfg, load_device: Optional[torch.device] = None,
                 offload_device: Optional[torch.device] = None, low_vram: bool = False):
        import comfy.model_management as mm
        from comfy.model_patcher import ModelPatcher

        self.cfg = cfg
        self.low_vram = low_vram
        load_device = load_device or mm.get_torch_device()
        offload_device = offload_device or mm.unet_offload_device()
        if not hasattr(model, "device"):
            model.device = offload_device
        size = mm.module_size(model)
        self.patcher = ModelPatcher(model, load_device=load_device, offload_device=offload_device, size=size)

    def load(self, memory_required: int = 0) -> torch.nn.Module:
        return load_transformer(self.patcher, self.low_vram, memory_required)

    @property
    def device(self) -> torch.device:
        return self.patcher.load_device

    @property
    def model(self) -> torch.nn.Module:
        return self.patcher.model
