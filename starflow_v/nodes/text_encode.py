import torch

from ..config import STARFlowVConfig

ASPECT_RATIOS = ["1:1", "2:3", "3:2", "16:9", "9:16", "4:5", "5:4", "21:9", "9:21"]


class STARFlowVTextEncode:
    """
    Encodes a prompt with FLAN-T5-XL using STARFlow-V's exact prompt
    wrapper (fps -> noise-level -> aspect-ratio, in that order), and also
    encodes the empty-string unconditional caption through the *same*
    wrapper (with the same fps/noise_std/aspect_ratio metadata), matching
    upstream sample.py's `y += [""] * len(y)` performed before encode_text.
    """
    CATEGORY = "STARFlow-V"
    RETURN_TYPES = ("STARFLOW_V_CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        cfg = STARFlowVConfig()
        return {
            "required": {
                "text_encoder": ("STARFLOW_V_TEXT_ENCODER",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "fps": ("INT", {"default": cfg.vid_fps, "min": 1, "max": 60}),
                "noise_std": ("FLOAT", {"default": cfg.noise_std, "min": 0.0, "max": 2.0, "step": 0.01}),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1"}),
            },
        }

    def encode(self, text_encoder, prompt, fps, noise_std, aspect_ratio):
        import comfy.model_management as mm

        device = mm.text_encoder_device()
        offload_device = mm.text_encoder_offload_device()

        cfg = STARFlowVConfig()
        common_kwargs = dict(aspect_ratio=aspect_ratio, fps=fps, noise_std=noise_std)

        text_encoder.to(device)
        y_cond = text_encoder.encode([prompt], cfg.txt_size, device, **common_kwargs).cpu()
        y_uncond = text_encoder.encode([""], cfg.txt_size, device, **common_kwargs).cpu()
        text_encoder.to(offload_device)

        conditioning = {
            "cond": y_cond,
            "uncond": y_uncond,
            "meta": {
                "prompt": prompt,
                "fps": fps,
                "noise_std": noise_std,
                "aspect_ratio": aspect_ratio,
            },
        }
        return (conditioning,)
