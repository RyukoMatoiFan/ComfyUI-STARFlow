import torch

from ..comfy_integration.runtime import SamplingProgress, sampling_steps
from ..config import latent_temporal_length, spatial_latent_size
from ..vae.bridge import comfy_latent_to_starflow, starflow_to_comfy_latent
from ..model.denoise import apply_learnable_denoiser as _apply_learnable_denoiser_fn


class STARFlowVSampler:
    """
    Runs STARFlow-V's block-wise reverse (autoregressive-flow inversion)
    sampling: deep (fully causal, text-conditioned) blocks first, then
    shallow (temporally-local) blocks, exactly matching upstream
    Model.reverse -> reverse_deep -> reverse_shallow. Supports both the
    default block-wise Jacobi iteration decoder and the (slower) strictly
    sequential ancestral decoder as a fallback/debugging mode.

    Output is a *raw*, un-normalized standard ComfyUI video LATENT
    (B, C, T, H, W) -- i.e. it is bridged back out of STARFlow-V's internal
    normalized + temporally-scaled latent space -- so it can be fed
    directly into the standard core VAEDecode node (or this suite's
    STARFlowVDecode, which is a thin equivalent) using a normally-loaded
    Wan2.2-TI2V VAE.
    """
    CATEGORY = "STARFlow-V"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "sample"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("STARFLOW_V_MODEL",),
                "conditioning": ("STARFLOW_V_CONDITIONING",),
                "width": ("INT", {"default": 848, "min": 16, "max": 2048, "step": 16}),
                "height": ("INT", {"default": 480, "min": 16, "max": 2048, "step": 16}),
                "num_frames": ("INT", {"default": 81, "min": 1, "max": 401, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "cfg": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 20.0, "step": 0.05}),
                "sampling_mode": (["jacobi", "ancestral"], {"default": "jacobi"}),
                "jacobi_block_size": ("INT", {"default": 32, "min": 1, "max": 4096}),
                "jacobi_max_iter": ("INT", {"default": 32, "min": 1, "max": 256}),
                "jacobi_th": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 1.0, "step": 0.0001}),
                "attn_temp": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 4.0, "step": 0.01}),
                "context_length": ("INT", {"default": 16, "min": 1, "max": 256}),
                "apply_learnable_denoiser": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "first_frame_latent": ("LATENT",),
            },
        }

    def sample(self, model, conditioning, width, height, num_frames, batch_size, seed, cfg,
               sampling_mode, jacobi_block_size, jacobi_max_iter, jacobi_th, attn_temp,
               context_length, apply_learnable_denoiser, first_frame_latent=None):
        import comfy.model_management as mm

        scfg = model.cfg

        lt = latent_temporal_length(num_frames, scfg.vae_temporal_downsample_factor)
        lh = spatial_latent_size(height, scfg.vae_downsample_factor)
        lw = spatial_latent_size(width, scfg.vae_downsample_factor)

        if attn_temp <= 0:
            raise ValueError("attn_temp must be positive")
        window = scfg.local_attn_window
        if window and lt > window:
            if sampling_mode == "ancestral":
                limit = (window - 1) * scfg.vae_temporal_downsample_factor + 1
                raise ValueError(f"Use jacobi mode or at most {limit} frames for ancestral sampling")
            if context_length >= window:
                raise ValueError(f"context_length must be smaller than local_attn_window ({window})")
        if first_frame_latent is not None:
            if cfg <= 0:
                raise ValueError("first-frame image conditioning (I2V) requires cfg > 0")
            raw = first_frame_latent["samples"]
            if raw.dim() != 5 or raw.size(2) != 1:
                raise ValueError(
                    f"first_frame_latent must be a single-frame (B,C,1,H,W) latent, got shape {tuple(raw.shape)}")
            count = raw.size(0)
            if count not in (1, batch_size):
                raise ValueError(f"first_frame_latent batch {count} must be 1 or match batch_size {batch_size}")

        # The deep cache reserves the full window, including both CFG branches.
        tokens = (window or lt) * lh * lw // scfg.patch_size ** 2 + scfg.txt_size
        width_bytes = scfg.top_block_channels * next(model.model.parameters()).element_size()
        branches = batch_size * (2 if cfg > 0 else 1)
        cache_bytes = 2 * scfg.layers_per_block[-1] * tokens * width_bytes * branches
        activation_bytes = 8 * max(tokens, lt * lh * lw) * width_bytes * branches
        transformer = model.load(memory_required=cache_bytes + activation_bytes)
        device = model.device
        param_dtype = next(transformer.parameters()).dtype

        y_cond = conditioning["cond"].to(device=device, dtype=param_dtype)
        y_uncond = conditioning["uncond"].to(device=device, dtype=param_dtype)
        if batch_size > 1:
            y_cond = y_cond.repeat(batch_size, 1, 1)
            y_uncond = y_uncond.repeat(batch_size, 1, 1)

        use_cfg = cfg > 0
        y = torch.cat([y_cond, y_uncond], dim=0) if use_cfg else y_cond

        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(batch_size, lt, scfg.channel_size, lh, lw, generator=generator)
        noise = noise.to(device=device, dtype=param_dtype)

        kv_caches = None
        if first_frame_latent is not None:
            raw = raw.to(device=device, dtype=torch.float32)
            if raw.shape[-2:] != (lh, lw):
                # The source image may be encoded at its native resolution
                # while a different output size is requested.  STARFlow builds
                # its I2V KV cache from this tensor, so a latent larger than the
                # requested canvas inflates the cache; match the requested
                # canvas with a centered aspect crop followed by bicubic latent
                # resampling.
                import torch.nn.functional as F

                src_h, src_w = raw.shape[-2:]
                target_aspect = lw / lh
                src_aspect = src_w / src_h
                if src_aspect > target_aspect:
                    crop_w = max(1, round(src_h * target_aspect))
                    left = (src_w - crop_w) // 2
                    raw = raw[..., :, left:left + crop_w]
                elif src_aspect < target_aspect:
                    crop_h = max(1, round(src_w / target_aspect))
                    top = (src_h - crop_h) // 2
                    raw = raw[..., top:top + crop_h, :]
                raw_2d = raw.permute(0, 2, 1, 3, 4).flatten(0, 1)
                raw_2d = F.interpolate(raw_2d, size=(lh, lw), mode="bicubic", align_corners=False)
                raw = raw_2d.unsqueeze(1).permute(0, 2, 1, 3, 4).contiguous()
                print("[STARFlow-V] Warning: resized an encoded I2V latent; use STARFlow-V Image Encode for best quality.")
            bridged = comfy_latent_to_starflow(raw, scfg)  # (B,C,1,H,W), still float32
            noise_std = conditioning["meta"].get("noise_std", scfg.noise_std)
            frame_noise = torch.randn(bridged.shape, generator=generator).to(device)
            bridged = bridged + noise_std * frame_noise
            img_ctx = bridged.permute(0, 2, 1, 3, 4).contiguous()  # (B,1,C,H,W)
            if img_ctx.size(0) == 1 and batch_size > 1:
                img_ctx = img_ctx.expand(batch_size, -1, -1, -1, -1)
            img_ctx = img_ctx.to(dtype=param_dtype)
            mm.throw_exception_if_processing_interrupted()
            with torch.no_grad():
                kv_caches = transformer(img_ctx, y, context=True)

        progress = SamplingProgress(sampling_steps(
            transformer, noise, kv_caches, sampling_mode == "jacobi",
            jacobi_block_size, jacobi_max_iter, context_length))
        sampling_kwargs = dict(
            step_callback=progress,
            guidance=cfg,
            verbose=False,
            return_sequence=False,
            jacobi=(sampling_mode == "jacobi"),
            context_length=context_length,
        )
        if sampling_mode == "jacobi":
            sampling_kwargs.update(jacobi_th=jacobi_th, jacobi_block_size=jacobi_block_size,
                                    jacobi_max_iter=jacobi_max_iter)
        else:
            sampling_kwargs.update(attn_temp=attn_temp, annealed_guidance=False)

        try:
            mm.throw_exception_if_processing_interrupted()
            with torch.no_grad():
                samples = transformer(noise, y, reverse=True, kv_caches=kv_caches, **sampling_kwargs)
        finally:
            # Context KV caches are very large at 480p.  Release partially
            # constructed caches as well when sampling is interrupted or fails,
            # so the next queue attempt starts with the memory freed.
            if kv_caches is not None:
                for cache in kv_caches:
                    cache.delete()
            del kv_caches
            mm.soft_empty_cache()

        if apply_learnable_denoiser and hasattr(transformer, "learnable_self_denoiser"):
            with torch.no_grad():
                samples = _apply_learnable_denoiser_fn(transformer, samples, y_cond)

        samples = samples.permute(0, 2, 1, 3, 4).contiguous().to(torch.float32)  # (B,T,C,H,W) -> (B,C,T,H,W)
        raw_latent = starflow_to_comfy_latent(samples, scfg)
        progress.finish()
        fps = conditioning.get("meta", {}).get("fps", scfg.vid_fps)
        return ({"samples": raw_latent.to(mm.intermediate_device()), "starflow_v_fps": int(fps)},)
