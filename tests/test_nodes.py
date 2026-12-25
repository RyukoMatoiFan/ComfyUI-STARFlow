import sys
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
import folder_paths
import comfy.model_management as mm
from safetensors.torch import save_file

from starflow import nodes
from starflow.starflow_v.nodes import image_encode, checkpoint_loader
from starflow.starflow_v.nodes.decode import STARFlowVDecode, STARFlowVDecodeVideo
from starflow.starflow_v.nodes.text_encode import STARFlowVTextEncode
from starflow.starflow_v.text.encoder import STARFlowVTextEncoder
from starflow.starflow_v.vae.bridge import comfy_latent_to_starflow, starflow_to_comfy_latent


@pytest.mark.parametrize("batch", [1, 3, 5])
def test_first_frames(batch, monkeypatch):
    device = torch.device("cpu")
    patcher = SimpleNamespace(model=torch.nn.Identity(), load_device=device)
    vae = SimpleNamespace(
        throw_exception_if_invalid=lambda: None, vae_encode_crop_pixels=lambda x: x,
        latent_dim=3, not_video=False, memory_used_encode=lambda shape, dtype: 32,
        vae_dtype=torch.float32, patcher=patcher, disable_offload=False, device=device,
        first_stage_model=None, process_input=lambda x: x, output_device=device,
        vae_output_dtype=lambda: torch.float32,
    )

    def encode(model, pixels):
        assert pixels.shape == (1, 3, 1, 32, 48)
        return pixels[:, :1, :, ::16, ::16].expand(-1, 48, -1, -1, -1)

    monkeypatch.setattr(image_encode, "_wan22_posterior_sample", encode)
    image = torch.arange(batch).float()[:, None, None, None].expand(-1, 32, 48, 3)
    result, = image_encode.STARFlowVImageEncode().encode(vae, image, 48, 32, 22)
    assert result["samples"].shape == (batch, 48, 1, 2, 3)
    torch.testing.assert_close(result["samples"][:, 0, 0, 0, 0], torch.arange(batch).float())


@pytest.mark.parametrize("fps,meta,latent,expected", [
    (0, {}, {}, 16), (0, {}, {"starflow_v_fps": 25}, 25),
    (0, {"fps": 30}, {"starflow_v_fps": 25}, 30), (60, {"fps": 30}, {}, 60),
])
def test_decode(fps, meta, latent, expected):
    samples = dict(samples=torch.randn(1, 48, 2, 2, 2), **latent)
    vae = SimpleNamespace(decode=lambda x: x[:, :3].movedim(1, -1))
    images, = STARFlowVDecode().decode(vae, samples)
    video, = STARFlowVDecodeVideo().decode(samples, vae, fps, {"meta": meta})
    assert STARFlowVDecode.RETURN_TYPES == ("IMAGE",)
    assert STARFlowVDecodeVideo.RETURN_TYPES == ("VIDEO",)
    assert images.shape == (2, 2, 2, 3)
    torch.testing.assert_close(images, video.components.images)
    assert video.components.audio is None
    assert video.components.frame_rate == Fraction(expected)


def test_decode_scale_and_missing_api(monkeypatch):
    samples = {"samples": torch.full((1, 48, 2, 1, 1), 3.0)}
    vae = SimpleNamespace(decode=lambda x: x[:, :3].movedim(1, -1))
    video, = STARFlowVDecodeVideo().decode(samples, vae, vae_temporal_scale=1.2)
    assert video.components.images[:, 0, 0, 0].tolist() == [3, 2]
    monkeypatch.setitem(sys.modules, "comfy_api.latest", None)
    with pytest.raises(RuntimeError, match="comfy_api.latest"):
        STARFlowVDecodeVideo().decode(samples, vae)


def test_checkpoint_extensions(monkeypatch):
    expected = ["a.pth", "b.pt", "c.SAFETENSORS", "d.index.json"]
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda key: expected + ["config.json", "e.bin"])
    assert checkpoint_loader._list_checkpoints() == expected


def test_checkpoint_loading(tmp_path):
    path = tmp_path / "weights.SAFETENSORS"
    save_file({"x": torch.ones(1)}, str(path))
    assert nodes._load_state_dict(path)["x"].item() == 1
    path = tmp_path / "weights.pt"
    torch.save({"x": torch.ones(1)}, path)
    assert nodes._load_state_dict(path)["x"].item() == 1
    torch.save(SimpleNamespace(), path)
    with pytest.raises(ValueError, match="tensor-only"):
        nodes._load_state_dict(path)


@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_image_loader(monkeypatch, dtype):
    weights = torch.nn.Linear(2, 2)
    monkeypatch.setattr(nodes, "_resolve_checkpoint_path", lambda name: name)
    monkeypatch.setattr(nodes, "_load_state_dict", lambda path: weights.state_dict())
    monkeypatch.setattr(nodes, "setup_transformer", lambda *args, **kwargs: torch.nn.Linear(2, 2))
    info, = nodes.STARFlowCheckpointLoader().load_checkpoint(
        "file", nodes.get_config_names()[0], dtype=dtype, low_vram=True)
    assert info["patcher"].model is info["model"] and info["low_vram"]
    assert info["model"].weight.dtype == nodes._DTYPES[dtype]
    assert info["model"].weight.device.type == "cpu" and not mm.loads
    assert torch.equal(info["model"].weight, weights.weight.to(nodes._DTYPES[dtype]))


class FakeT5(torch.nn.Module):
    fail = False

    @property
    def device(self):
        return torch.device("cpu")

    def forward(self, input_ids, attention_mask):
        if self.fail:
            raise RuntimeError("encode failed")
        return SimpleNamespace(last_hidden_state=input_ids[..., None].float())


def test_local_t5(tmp_path, monkeypatch):
    directory = tmp_path / "flan-t5-xl"
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(folder_paths, "get_folder_paths", lambda key: [str(tmp_path)])

    def tokenize(texts, **kwargs):
        return dict(input_ids=torch.tensor([[1, 2], [3, 4]]), attention_mask=torch.tensor([[1, 0], [1, 1]]))

    def local(value):
        def load(path, **kwargs):
            assert path == str(directory) and kwargs["local_files_only"]
            return value
        return SimpleNamespace(from_pretrained=load)

    model = FakeT5()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        T5Config=local(SimpleNamespace(d_model=2048)), AutoTokenizer=local(tokenize),
        T5EncoderModel=local(model)))
    node = nodes.STARFlowT5TextEncode()
    monkeypatch.setattr(node, "_t5_cache", {})
    assert directory.name in node.INPUT_TYPES()["required"]["t5_model"][0]
    cond, = node.encode_text(directory.name, "cat", "1:1")
    assert cond["embeddings"].squeeze(-1).tolist() == [[1, 0], [3, 4]]
    assert mm.loads[-1][0][0].detached
    encoder = STARFlowVTextEncoder(str(directory))
    video, = STARFlowVTextEncode().encode(encoder, "cat", 16, 0.5, "1:1")
    torch.testing.assert_close(torch.cat([video["cond"], video["uncond"]]), cond["embeddings"])
    assert encoder.patcher.detached
    encoder.patcher.detached = False
    model.fail = True
    with pytest.raises(RuntimeError, match="encode failed"):
        encoder.encode(["cat"], 2, torch.device("cpu"))
    assert encoder.patcher.detached
    monkeypatch.setitem(sys.modules, "comfy.model_patcher", None)
    fallback = STARFlowVTextEncoder(str(directory))
    assert fallback.patcher is None
    model.fail = False
    assert fallback.encode(["cat", ""], 2, torch.device("cpu")).shape == (2, 2, 1)


def test_bridge():
    raw = torch.randn(2, 48, 3, 2, 2)
    torch.testing.assert_close(starflow_to_comfy_latent(comfy_latent_to_starflow(raw)), raw)
    for shape in [(2, 48, 2, 2), (1, 4, 1, 2, 2), (1, 48, 0, 1, 1), (1, 48, 1, 0, 1)]:
        with pytest.raises(ValueError):
            comfy_latent_to_starflow(torch.empty(shape))
