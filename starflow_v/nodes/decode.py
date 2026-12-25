from fractions import Fraction


class STARFlowVDecode:
    """
    Thin convenience wrapper around a standard core VAE's decode(), provided
    only so a STARFlow-V workflow can be expressed with suite-native node
    names. Byte-for-byte equivalent to feeding STARFlowVSampler's LATENT
    output directly into the core VAEDecode node with a normally-loaded
    Wan2.2-TI2V VAE -- both consume the same raw (un-bridged) standard
    LATENT layout and apply the same batch-reshape as comfy's own
    nodes.py::VAEDecode.
    """
    CATEGORY = "STARFlow-V"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "latent": ("LATENT",),
            },
        }

    def decode(self, vae, latent):
        samples = latent["samples"]
        if samples.is_nested:
            samples = samples.unbind()[0]
        images = vae.decode(samples)
        if len(images.shape) == 5:  # combine batches, matches core VAEDecode
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


class STARFlowVDecodeVideo:
    CATEGORY = "STARFlow-V"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"samples": ("LATENT",), "vae": ("VAE",)},
            "optional": {
                "fps": ("INT", {"default": 0, "min": 0, "max": 120}),
                "conditioning": ("STARFLOW_V_CONDITIONING",),
                "vae_temporal_scale": ("FLOAT", {"default": 0.6, "min": 0.01}),
            },
        }

    def decode(self, samples, vae, fps=0, conditioning=None, vae_temporal_scale=0.6):
        try:
            from comfy_api.latest import InputImpl, Types
        except ImportError as exc:
            raise RuntimeError("STARFlowVDecodeVideo requires ComfyUI with comfy_api.latest VIDEO support") from exc

        meta = (conditioning or {}).get("meta", {})
        resolved_fps = fps or meta.get("fps") or samples.get("starflow_v_fps", 16)
        # Sampler output is already unscaled. Only adjust a non-default scale.
        if vae_temporal_scale != 0.6:
            from ..config import STARFlowVConfig
            from ..vae.bridge import comfy_latent_to_starflow, starflow_to_comfy_latent

            if vae_temporal_scale <= 0:
                raise ValueError("vae_temporal_scale must be positive")
            latent = comfy_latent_to_starflow(samples["samples"])
            cfg = STARFlowVConfig(vae_temporal_scale=vae_temporal_scale)
            samples = {"samples": starflow_to_comfy_latent(latent, cfg)}
        images, = STARFlowVDecode().decode(vae, samples)
        components = Types.VideoComponents(images=images, audio=None, frame_rate=Fraction(resolved_fps))
        return (InputImpl.VideoFromComponents(components),)
