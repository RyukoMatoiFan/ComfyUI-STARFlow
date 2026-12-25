import json
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import starflow

ROOT = Path(__file__).resolve().parents[1]
WIDGETS = {
    "STARFlowCheckpointLoader": "checkpoint_name config_name vae_downscale text_dim",
    "STARFlowT5TextEncode": "t5_model aspect_ratio max_length noise_std cond_noise_level",
    "STARFlowSampler": ("seed cfg jacobi jacobi_th jacobi_block_size jacobi_max_iter attn_temp guide_top "
                        "annealed_guidance return_sequence denoising_batch_size disable_learnable_denoiser "
                        "target_noise_std context_length"),
    "STARFlowVAEDecode": "vae_scaling",
    "STARFlowVCheckpointLoader": "checkpoint_name dtype",
    "STARFlowVTextEncoderLoader": "text_encoder_dir dtype",
    "STARFlowVTextEncode": "prompt fps noise_std aspect_ratio",
    "STARFlowVImageEncode": "width height seed",
    "STARFlowVSampler": ("width height num_frames batch_size seed cfg sampling_mode jacobi_block_size "
                         "jacobi_max_iter jacobi_th attn_temp context_length apply_learnable_denoiser"),
    "STARFlowVDecode": "",
}
NEW_OPTIONS = {
    "STARFlowCheckpointLoader": ["dtype", "low_vram"],
    "STARFlowVCheckpointLoader": ["low_vram"],
    "STARFlowSampler": ["batch_size"],
}


def test_package():
    assert sys.modules["diffusers"] is None
    expected = set(WIDGETS) | {"STARFlowVDecodeVideo"}
    assert set(starflow.NODE_CLASS_MAPPINGS) == set(starflow.NODE_DISPLAY_NAME_MAPPINGS) == expected
    assert starflow.NODE_DISPLAY_NAME_MAPPINGS["STARFlowVDecodeVideo"] == "STARFlow-V Decode (Video)"


def test_requirements():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    names = {Requirement(line).name.lower() for line in lines if line.strip() and not line.startswith("#")}
    assert names == {"transformers", "sentencepiece"}


@pytest.mark.parametrize("filename", ["starflow_basic_t2i.json", "starflow_v_i2v.json", "starflow_v_t2v.json"])
def test_workflow(filename):
    data = json.loads((ROOT / "workflows" / filename).read_text(encoding="utf-8"))
    seen = set()
    for node in data["nodes"]:
        name = node["type"]
        if not name.startswith("STARFlow"):
            continue
        seen.add(name)
        cls = starflow.NODE_CLASS_MAPPINGS[name]
        assert node["outputs"][0]["type"] == cls.RETURN_TYPES[0]
        schema = cls.INPUT_TYPES()
        inputs = {**schema["required"], **schema.get("optional", {})}
        widgets = []
        sockets = []
        for key, spec in inputs.items():
            kind, *options = spec
            if (isinstance(kind, list) or kind in ("INT", "FLOAT", "BOOLEAN", "STRING")) and not (
                    options and options[0].get("forceInput")):
                widgets.append(key)
            else:
                sockets.append((key, kind))
        actual = [(s["name"], s["type"]) for s in node["inputs"]]
        assert sockets[:len(actual)] == actual
        assert all(key in schema["optional"] for key, _ in sockets[len(actual):])
        additions = NEW_OPTIONS.get(name, [])
        assert widgets == WIDGETS[name].split() + additions
        assert all(key in schema["optional"] for key in additions)
        values = list(node["widgets_values"])
        for key in WIDGETS[name].split():
            value = values.pop(0)
            kind, *options = inputs[key]
            if isinstance(kind, list):
                assert isinstance(value, str)
                if key not in {"checkpoint_name", "t5_model", "text_encoder_dir"}:
                    assert value in kind
            else:
                assert type(value) in {"BOOLEAN": (bool,), "INT": (int,), "FLOAT": (float, int),
                                        "STRING": (str,)}[kind]
                if kind in ("INT", "FLOAT"):
                    assert options[0]["min"] <= value <= options[0]["max"]
            if key == "seed":
                assert values.pop(0) in {"fixed", "randomize", "increment", "decrement"}
            if key == "target_noise_std":
                assert value == -1.0
        assert not values
    assert ("STARFlowSampler" if "t2i" in filename else "STARFlowVSampler") in seen
