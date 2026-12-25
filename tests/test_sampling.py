from types import SimpleNamespace

import pytest
import torch
import comfy.model_management as mm
from comfy.utils import ProgressBar

from starflow import nodes
from starflow.ml_starflow import transformer_flow as image_flow
from starflow.starflow_v.model import transformer_flow as video_flow
from starflow.starflow_v.config import STARFlowVConfig
from starflow.starflow_v.comfy_integration.model_wrapper import STARFlowVModelWrapper
from starflow.starflow_v.nodes.sampler import STARFlowVSampler


def image_sample(model, batch_size=1, seed=2**50 + 7, low_vram=True, **kwargs):
    from comfy.model_patcher import ModelPatcher

    patcher = ModelPatcher(model, mm.get_torch_device(), mm.unet_offload_device())
    info = dict(model=model, config=SimpleNamespace(img_size=16), low_vram=low_vram, patcher=patcher)
    conditioning = dict(embeddings=torch.randn(2, 2, 8), metadata={"aspect_ratio": "1:1"})
    vae = SimpleNamespace(encode=lambda x: torch.zeros(len(x), 4, 2, 2))
    with torch.inference_mode():
        return nodes.STARFlowSampler().sample(
            info, conditioning, vae, seed, 2.5, batch_size=batch_size, **kwargs)[0]["samples"]


@pytest.mark.parametrize("batch,seed,jacobi", [(1, 2**64 - 1, False), (2, 2**50 + 7, True)])
def test_image(tiny, track_moves, batch, seed, jacobi):
    model = tiny(image_flow, dtype=torch.bfloat16)
    moves = track_moves(model)
    result = image_sample(model, batch, seed, jacobi=jacobi, jacobi_max_iter=1)
    assert result.shape == (batch, 4, 2, 2)
    assert result.isfinite().all() and result.device == mm.intermediate_device()
    assert not model.training
    assert [i for i, _ in moves] == [1, 1, 0, 0] + [0, 0, 1, 1] * batch
    bar, = ProgressBar.instances
    assert bar.calls == bar.current == bar.total == (2 if jacobi else 8)


def test_sequence_and_context(tiny, track_moves):
    model = tiny(image_flow)
    moves = track_moves(model)
    samples = image_sample(model, return_sequence=True, input_image=torch.zeros(1, 16, 16, 3))
    assert samples.shape == (3, 4, 2, 2)
    assert [i for i, _ in moves] == [0, 0, 1, 1, 1, 1, 0, 0]


def test_image_cancel(tiny, track_moves, cancel):
    model = tiny(image_flow)
    moves = track_moves(model)
    with pytest.raises(mm.InterruptProcessingException):
        image_sample(model)
    assert moves == [(1, torch.device("cpu"))] * 2


def test_denoising_chunks():
    sizes = []

    class Denoiser:
        learnable_self_denoiser = True

        def __call__(self, x, y, denoiser):
            assert denoiser and len(y) == len(x)
            sizes.append(len(x))
            return torch.ones_like(x)

    x = torch.ones(3, 4, 2, 2)
    kwargs = {"aspect_ratio": "1:1"}
    for db, sigma, sequence in [(2, 0.3, False), (0, 0.3, False), (2, 0, False),
                                (2, -1, False), (2, 0.3, True)]:
        args = SimpleNamespace(denoising_batch_size=db, return_sequence=sequence, finetuned_vae="")
        out = nodes._process_denoising(x, x, args, Denoiser(), None, None, kwargs, sigma)
        torch.testing.assert_close(out, x * (0.7 if db and sigma > 0 and not sequence else 1))
    assert sizes == [2, 1]
    assert nodes._apply_denoising(None, x, None, None, None, args, kwargs, 0) is x
    assert kwargs == {"aspect_ratio": "1:1"}


def test_denoise_exception():
    class Broken(torch.nn.Module):
        def forward(self, x, y):
            assert self.training and x.requires_grad
            raise RuntimeError("interrupted")

    model = Broken().eval()
    with pytest.raises(RuntimeError, match="interrupted"):
        nodes._self_denoise(model, torch.ones(1), None)
    assert not model.training


def video_sample(model, **kwargs):
    options = dict(width=32, height=32, num_frames=5, batch_size=1, seed=17, cfg=2.5,
                   sampling_mode="jacobi", jacobi_block_size=2, jacobi_max_iter=1,
                   jacobi_th=0.001, attn_temp=1, context_length=16, apply_learnable_denoiser=True)
    options.update(kwargs)
    conditioning = dict(cond=torch.randn(1, 2, 8), uncond=torch.zeros(1, 2, 8), meta={"fps": 24})
    return STARFlowVSampler().sample(model, conditioning, **options)[0]


@pytest.mark.parametrize("options,message", [
    (dict(num_frames=4), "4n"),
    (dict(num_frames=85, context_length=21), "context_length"),
    (dict(num_frames=85, sampling_mode="ancestral"), "jacobi"),
    (dict(attn_temp=0), "attn_temp"),
    (dict(attn_temp=-1), "attn_temp"),
    (dict(first_frame_latent={"samples": torch.ones(2, 48, 1, 2, 2)}), "batch_size"),
])
def test_video_validation(options, message):
    with pytest.raises(ValueError, match=message):
        video_sample(SimpleNamespace(cfg=STARFlowVConfig()), **options)


@pytest.mark.parametrize("mode,images", [("jacobi", 0), ("ancestral", 0), ("jacobi", 1), ("ancestral", 2)])
def test_video(tiny, track_moves, mode, images):
    model = tiny(video_flow, video=True)
    moves = track_moves(model)
    wrapper = STARFlowVModelWrapper(model, STARFlowVConfig(), low_vram=True)
    first = {"samples": torch.randn(images, 48, 1, 2, 2)} if images else None
    result = video_sample(wrapper, sampling_mode=mode, batch_size=2, first_frame_latent=first)
    assert result["samples"].shape == (2, 48, 2, 2, 2)
    assert result["samples"].isfinite().all()
    assert result["samples"].device == mm.intermediate_device()
    assert result["starflow_v_fps"] == 24
    assert [i for i, _ in moves] == ([0, 0, 1, 1] if images else []) + [1, 1, 0, 0, 2, 2]
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert not mm.loads
    bar, = ProgressBar.instances
    expected = (4 if images else 6) if mode == "jacobi" else (8 if images else 12)
    assert bar.calls == bar.current == bar.total == expected


def test_video_windows(tiny):
    model = tiny(video_flow, video=True, dtype=torch.bfloat16)
    wrapper = STARFlowVModelWrapper(model, STARFlowVConfig())
    result = video_sample(wrapper, width=16, height=16, num_frames=85, jacobi_block_size=1)
    assert result["samples"].shape == (1, 48, 22, 1, 1)
    assert mm.loads[0][1] > 0
    bar, = ProgressBar.instances
    assert bar.calls == bar.current == bar.total == 9


@pytest.mark.parametrize("mode", ["jacobi", "ancestral"])
def test_video_cancel(tiny, track_moves, mode, cancel):
    model = tiny(video_flow, video=True)
    moves = track_moves(model)
    wrapper = STARFlowVModelWrapper(model, STARFlowVConfig(), low_vram=True)
    with pytest.raises(mm.InterruptProcessingException):
        video_sample(wrapper, sampling_mode=mode)
    assert moves == [(1, torch.device("cpu"))] * 2


@pytest.mark.parametrize("video", [False, True])
def test_offload_equivalence(tiny, video):
    flow = video_flow if video else image_flow
    normal = tiny(flow, video=video)
    streamed = tiny(flow, video=video)
    streamed.load_state_dict(normal.state_dict(), strict=True)

    def sample(model, low_vram):
        torch.manual_seed(55)
        if video:
            wrapper = STARFlowVModelWrapper(model, STARFlowVConfig(), low_vram=low_vram)
            first = {"samples": torch.randn(1, 48, 1, 2, 2)}
            return video_sample(wrapper, first_frame_latent=first, jacobi_max_iter=3)["samples"]
        return image_sample(model, low_vram=low_vram, jacobi=True, jacobi_max_iter=3)

    expected = sample(normal, False)
    actual = sample(streamed, True)
    torch.testing.assert_close(actual, expected)
    assert len(mm.loads) == 1
    assert all(bar.current == bar.total for bar in ProgressBar.instances)
