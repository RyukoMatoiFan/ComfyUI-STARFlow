"""ComfyUI residency and progress helpers shared by image and video nodes."""
from contextlib import contextmanager
from math import ceil

import torch


def text_patcher(model: torch.nn.Module):
    import comfy.model_management as mm

    try:
        from comfy.model_patcher import ModelPatcher
    except ImportError:
        return None
    # ModelPatcher writes .device, which is read-only on Hugging Face models.
    container = torch.nn.ModuleList([model])
    return ModelPatcher(container, load_device=mm.text_encoder_device(),
                        offload_device=mm.text_encoder_offload_device())


@contextmanager
def loaded_encoder(model: torch.nn.Module, patcher, device: torch.device):
    import comfy.model_management as mm

    try:
        if patcher is None:
            model.to(device)
        else:
            mm.load_models_gpu([patcher])
        yield
    finally:
        if patcher is not None and hasattr(patcher, "detach"):
            patcher.detach()
        else:
            model.to(mm.text_encoder_offload_device())


def load_transformer(patcher, low_vram: bool, memory_required: int = 0) -> torch.nn.Module:
    import comfy.model_management as mm

    model = patcher.model
    if low_vram:
        model.offload_device = patcher.offload_device
        if patcher.load_device != patcher.offload_device:
            modules = list(model.blocks)
            if hasattr(model, "learnable_self_denoiser"):
                modules.append(model.learnable_self_denoiser)
            largest = max(map(mm.module_size, modules))
            mm.free_memory(memory_required + largest, patcher.load_device)
    else:
        mm.load_models_gpu([patcher], memory_required=memory_required)
    return model


def sampling_steps(model, noise: torch.Tensor, caches, jacobi: bool, block_size: int,
                   max_iter: int, context_length: int) -> int:
    """Count ancestral tokens or the maximum iterations across Jacobi chunks."""
    frame = noise.size(-1) * noise.size(-2) // model.patch_size ** 2
    frames = noise.size(1) if noise.ndim == 5 else 1
    total = 0
    for i, block in enumerate(reversed(model.blocks)):
        if not hasattr(block, "attn_blocks"):
            continue
        local = i > 0 and model.shallow_block_local
        end = frame if local else frames * frame
        prefix = caches[i].prefix_cache if caches and not local else None
        start = prefix.size(1) if prefix is not None else 0
        if not jacobi:
            total += max(0, end - start - int(not block.use_sos))
            continue
        window = (block.local_attn_window or frames) * frame
        target = min(end, window)
        while start < end:
            # The first frame and the first chunk after it use smaller chunks.
            if start <= frame:
                count = min((frame - start) // block_size + 1, ceil((target - start) / block_size))
                total += count * max_iter
                start = min(target, start + count * block_size)
            total += ceil((target - start) / (4 * block_size)) * max_iter
            start = target
            if target < end:
                stride = window - context_length * frame
                if stride <= 0:
                    raise ValueError("context_length must be smaller than local_attn_window")
                target = min(end, target + stride)
    return max(1, total)


class SamplingProgress:
    def __init__(self, total: int):
        from comfy.utils import ProgressBar

        self.remaining = total
        self.bar = ProgressBar(total)

    def __call__(self) -> None:
        import comfy.model_management as mm

        mm.throw_exception_if_processing_interrupted()
        if self.remaining:
            self.bar.update(1)
            self.remaining -= 1

    def finish(self) -> None:
        if self.remaining:
            self.bar.update(self.remaining)
            self.remaining = 0
