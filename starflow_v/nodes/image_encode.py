import torch
import torch.nn.functional as F


def _resize_and_center_crop(images, width, height):
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"expected RGB IMAGE (B,H,W,C), got {tuple(images.shape)}")
    images = images[..., :3].movedim(-1, 1)
    src_h, src_w = images.shape[-2:]
    scale = max(height / src_h, width / src_w)
    resized_h = max(height, round(src_h * scale))
    resized_w = max(width, round(src_w * scale))
    images = F.interpolate(images, size=(resized_h, resized_w), mode="bilinear",
                           align_corners=False, antialias=True)
    top = (resized_h - height) // 2
    left = (resized_w - width) // 2
    return images[..., top:top + height, left:left + width].movedim(1, -1).contiguous()


def _wan22_posterior_sample(model, pixels):
    from comfy.ldm.wan.vae2_2 import count_conv3d, patchify
    if not hasattr(model, "encoder") or not hasattr(model, "conv1"):
        raise TypeError("STARFlow-V Image Encode requires the Wan2.2-TI2V VAE")
    conv_idx = [0]
    feat_map = [None] * count_conv3d(model.encoder)
    pixels = patchify(pixels, patch_size=2)
    encoded = None
    for index in range(1 + (pixels.shape[2] - 1) // 4):
        conv_idx[0] = 0
        chunk = pixels[:, :, :1] if index == 0 else pixels[:, :, 1 + 4 * (index - 1):1 + 4 * index]
        part = model.encoder(chunk, feat_cache=feat_map, feat_idx=conv_idx)
        encoded = part if encoded is None else torch.cat((encoded, part), dim=2)
    mu, log_var = model.conv1(encoded).chunk(2, dim=1)
    return mu + torch.exp(0.5 * log_var.clamp(-30.0, 20.0)) * torch.randn_like(mu)


class STARFlowVImageEncode:
    CATEGORY = "STARFlow-V"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("first_frame_latent",)
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "image": ("IMAGE",),
            "width": ("INT", {"default": 848, "min": 16, "max": 2048, "step": 16}),
            "height": ("INT", {"default": 480, "min": 16, "max": 2048, "step": 16}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }}

    def encode(self, vae, image, width, height, seed):
        import comfy.model_management as mm
        vae.throw_exception_if_invalid()
        pixels = _resize_and_center_crop(image, width, height)
        pixels = vae.vae_encode_crop_pixels(pixels).movedim(-1, 1)
        if vae.latent_dim != 3 or vae.not_video:
            raise TypeError("STARFlow-V Image Encode requires a video Wan2.2-TI2V VAE")
        pixels = pixels.unsqueeze(2)
        memory_used = vae.memory_used_encode(pixels[:1].shape, vae.vae_dtype)
        mm.load_models_gpu([vae.patcher], memory_required=memory_used,
                           force_full_load=vae.disable_offload)
        mm.throw_exception_if_processing_interrupted()
        devices = [vae.device] if vae.device.type == "cuda" else []
        with mm.cuda_device_context(vae.device), torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            latents = []
            with torch.no_grad():
                for frame in pixels.split(1):
                    mm.throw_exception_if_processing_interrupted()
                    frame = vae.process_input(frame).to(device=vae.device, dtype=vae.vae_dtype)
                    latent = _wan22_posterior_sample(vae.first_stage_model, frame)
                    latents.append(latent.to(device=vae.output_device, dtype=vae.vae_output_dtype()))
        return ({"samples": torch.cat(latents)},)
