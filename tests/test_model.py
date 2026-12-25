import pytest
import torch

from starflow.ml_starflow import transformer_flow as image
from starflow.starflow_v.model import transformer_flow as video
from starflow.starflow_v.model.pe import VisionRotaryEmbeddingFast
from starflow.starflow_v.config import frames_valid, latent_temporal_length, spatial_latent_size


def test_geometry():
    for frames in (1, 5, 81, 85):
        assert frames_valid(frames)
        assert latent_temporal_length(frames) == (frames - 1) // 4 + 1
    for frames in (-3, 0, 2, 80):
        assert not frames_valid(frames)
        with pytest.raises(ValueError):
            latent_temporal_length(frames)
    assert spatial_latent_size(848) == 53
    for size in (-16, 0, 17):
        with pytest.raises(ValueError):
            spatial_latent_size(size)


@pytest.mark.parametrize("flow", [image, video])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_kv_cache(flow, dtype, tiny, monkeypatch):
    block = tiny(flow, dtype=dtype).blocks[-1]
    cache = flow.KVCache()
    device = torch.device("cpu")
    zeros = torch.zeros
    calls = []

    def allocate(*args, **kwargs):
        calls.append(kwargs)
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", allocate)
    x = torch.empty(1, 2, 2, 4)
    block.initialize_kv_cache(cache, x, torch.empty(6, 32))
    assert calls == [{"device": device, "dtype": dtype}]
    storage, = cache.kv_caches
    assert storage.dtype == dtype and storage.device == device
    block.initialize_kv_cache(cache, x, torch.empty(6, 32))
    assert cache.kv_caches[0] is storage
    block.initialize_kv_cache(cache, x, torch.empty(9, 32))
    assert cache.size[2] == cache.kv_caches[0].size(3) == 9
    with pytest.raises(ValueError, match="attn_temp"):
        flow.Attention.apply_attention(None, None, None, None, temp=0)


def test_window_guard(tiny):
    model = tiny(video, video=True)
    with pytest.raises(ValueError, match="context_length"):
        model(torch.randn(1, 22, 48, 1, 1), torch.randn(1, 2, 8),
              reverse=True, jacobi=True, context_length=21)


def test_rope_state_dict(tiny):
    rope = VisionRotaryEmbeddingFast(16, no_buffer=True, is_1d=True)
    assert rope([[1.0]]).shape == (1, 32)
    assert not rope.state_dict()
    model = tiny(video, video=True)
    state = model.state_dict()
    assert {key for key in state if "rope" in key} == {"feat_rope.freqs_cos", "feat_rope.freqs_sin"}
    tiny(video, video=True).load_state_dict(state, strict=True)


def test_strict_checkpoint_round_trip(tiny, tmp_path):
    from safetensors.torch import save_file
    from starflow.starflow_v.comfy_integration.loader import load_state_dict_into_model

    source = tiny(video, video=True)
    path = tmp_path / "model.safetensors"
    # The two legacy RoPE buffers share storage.
    save_file({k: v.clone() for k, v in source.state_dict().items()}, str(path))
    loaded = load_state_dict_into_model(tiny(video, video=True), str(path), dtype=torch.float32)
    tiny(video, video=True).load_state_dict(loaded.state_dict(), strict=True)
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, source.state_dict()[name])
