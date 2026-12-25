"""Offline ComfyUI interfaces for exercising the real transformer on CPU."""
import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
torch.set_num_threads(1)
sys.modules["diffusers"] = None


def module(name, **attrs):
    mod = ModuleType(name)
    vars(mod).update(attrs)
    sys.modules[name] = mod
    if "." in name:
        parent, key = name.rsplit(".", 1)
        setattr(sys.modules[parent], key, mod)
    return mod


class ModelPatcher:
    def __init__(self, model, load_device, offload_device, size=0):
        self.model = model
        self.model.device = offload_device
        self.load_device = load_device
        self.offload_device = offload_device
        self.detached = False

    def detach(self):
        self.model.to(self.offload_device)
        self.model.device = self.offload_device
        self.detached = True


class ProgressBar:
    instances = []

    def __init__(self, total):
        self.total = total
        self.current = 0
        self.calls = 0
        self.instances.append(self)

    def update(self, n):
        self.calls += 1
        self.current += n
        assert self.current <= self.total


class InterruptProcessingException(Exception):
    pass


def load_models(patchers, memory_required=0, **kwargs):
    mm.loads.append((patchers, memory_required))
    for patcher in patchers:
        patcher.model.to(patcher.load_device)
        patcher.model.device = patcher.load_device


module("folder_paths", models_dir="models", folder_names_and_paths={},
       add_model_folder_path=lambda *args: None, get_filename_list=lambda key: [],
       get_folder_paths=lambda key: [], get_full_path=lambda key, name: None)
module("comfy")
mm = module("comfy.model_management", loads=[], load_models_gpu=load_models,
            module_size=lambda m: sum(p.numel() * p.element_size() for p in m.parameters()),
            text_encoder_dtype=lambda device: torch.float32,
            get_torch_device=lambda: CPU, intermediate_device=lambda: CPU,
            unet_offload_device=lambda: CPU, text_encoder_device=lambda: CPU,
            text_encoder_offload_device=lambda: CPU, soft_empty_cache=lambda: None,
            cuda_device_context=lambda device: nullcontext(),
            throw_exception_if_processing_interrupted=lambda: None,
            InterruptProcessingException=InterruptProcessingException)
module("comfy.model_patcher", ModelPatcher=ModelPatcher)
module("comfy.utils", ProgressBar=ProgressBar)
module("comfy.latent_formats", Wan22=lambda: SimpleNamespace(
    process_in=lambda x: (x - 1) / 2, process_out=lambda x: x * 2 + 1))
module("comfy_api")
module("comfy_api.latest", Types=SimpleNamespace(VideoComponents=SimpleNamespace),
       InputImpl=SimpleNamespace(VideoFromComponents=lambda c: SimpleNamespace(components=c)))

spec = importlib.util.spec_from_file_location("starflow", ROOT / "__init__.py")
package = importlib.util.module_from_spec(spec)
sys.modules["starflow"] = package
spec.loader.exec_module(package)
# Pytest collects a hyphenated repository root as the top-level __init__ module.
if not ROOT.name.isidentifier():
    sys.modules["__init__"] = package


@pytest.fixture(autouse=True)
def reset_runtime():
    mm.loads.clear()
    ProgressBar.instances.clear()
    torch.manual_seed(42)


@pytest.fixture
def tiny():
    def build(flow, video=False, dtype=torch.float32):
        model = flow.Model(
            in_channels=48 if video else 4, img_size=2, patch_size=1, channels=32,
            num_blocks=2, layers_per_block=[1, 1], head_dim=32, rope=True, sos=True,
            txt_size=2, txt_dim=8, cond_top_only=True, use_softplus=True,
            seq_order="L2R", temporal_causal=2 if video else 0,
            shallow_block_local=video, local_attn_window=21 if video else None,
            learnable_self_denoiser=video, conditional_denoiser=video,
            use_final_norm=True,
        ).to(dtype).eval().requires_grad_(False)
        for block in model.blocks:
            torch.nn.init.normal_(block.proj_out.weight, std=0.01)
        return model
    return build


@pytest.fixture
def track_moves(monkeypatch):
    moves = []

    def track(model):
        blocks = list(model.blocks)
        if hasattr(model, "learnable_self_denoiser"):
            blocks.append(model.learnable_self_denoiser)
        for i, block in enumerate(blocks):
            def move(device, index=i, original=block.to):
                moves.append((index, device))
                return original(device)
            monkeypatch.setattr(block, "to", move)
        return moves
    return track


@pytest.fixture
def cancel(monkeypatch):
    def interrupt():
        if ProgressBar.instances and ProgressBar.instances[-1].current == 1:
            raise InterruptProcessingException
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", interrupt)
