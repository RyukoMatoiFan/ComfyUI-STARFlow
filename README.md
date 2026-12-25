# ComfyUI-STARFlow

ComfyUI nodes for Apple's STARFlow text-to-image model and STARFlow-V text/image-to-video model.

## Installation

Clone this repository into `ComfyUI/custom_nodes/ComfyUI-STARFlow`, install `requirements.txt` in ComfyUI's Python environment, and restart ComfyUI.

## STARFlow text-to-image

### Models

- Checkpoint: place `starflow_3B_t2i_256x256.safetensors` in `ComfyUI/models/starflow/`.
- Text encoder: place a complete FLAN-T5-XL directory in `ComfyUI/models/text_encoders/flan-t5-xl/` for offline use. A single encoder weights file (`.safetensors` or `.pt`) also works with the tokenizer and configuration from `google/flan-t5-xl`, downloaded on first use if absent from the Hugging Face cache.
- VAE: use `sd-vae-ft-ema.safetensors` with the core `VAELoader`. This model was trained with `stabilityai/sd-vae-ft-ema`.

### Nodes

- `STARFlowCheckpointLoader`
- `STARFlowT5TextEncode`
- `STARFlowSampler` generates 1–16 images per prompt. Set `denoising_batch_size` to zero to skip refinement. The default `target_noise_std` of -1 uses the conditioning noise level.
- `STARFlowVAEDecode`

Example: `workflows/starflow_basic_t2i.json`.

## STARFlow-V text-to-video and image-to-video

### Models

- Checkpoint: place `starflow-v_7B_t2v_caus_480p_v3.safetensors` in `ComfyUI/models/starflow_v/`.
- Text encoder: place a complete local `google/flan-t5-xl` directory in `ComfyUI/models/text_encoders/flan-t5-xl/`.
- VAE: use a Wan2.2 TI2V VAE with the core `VAELoader`.

The checkpoint loader accepts the shipped single safetensors file directly. Legacy `.pth` and sharded safetensors checkpoints remain supported. `scripts/convert_checkpoint.py` converts a tensor-only `.pth` checkpoint to verified safetensors shards.

### Nodes

- `STARFlowVCheckpointLoader`
- `STARFlowVTextEncoderLoader`
- `STARFlowVTextEncode`
- `STARFlowVImageEncode` crops and resizes each input image to the requested dimensions and encodes one first frame per image. Connect its output to `first_frame_latent` on the sampler. A single image can be shared across the batch. Otherwise, match `batch_size` to the image count.
- `STARFlowVSampler` outputs a raw Wan2.2 latent with FPS metadata. For more than 81 frames, use `jacobi` and set `context_length` below 21.
- `STARFlowVDecode` returns an `IMAGE` batch.
- `STARFlowVDecodeVideo` returns a native `VIDEO` for ComfyUI's Save Video node. It takes the sampler output and the same Wan2.2 VAE. At `fps=0`, it reads FPS from optional conditioning, then latent metadata, then defaults to 16. A positive FPS overrides both. Leave `vae_temporal_scale` at 0.6 for standard sampler output.

Examples:

- `workflows/starflow_v_t2v.json`
- `workflows/starflow_v_i2v.json`

The video examples use the released inference profile: 848x480 (the nearest 16-aligned 16:9 size), 81 frames at 16 FPS, CFG 3.5, Jacobi block size 32, threshold 0.001, and the learnable denoiser enabled. Width and height must be divisible by 16, and frame counts must follow `4n+1`.

## Precision and memory

Both checkpoint loaders default to `dtype=bf16`. Select `fp16` for hardware with limited BF16 support or `fp32` for full precision at higher memory cost. ComfyUI manages model residency. Enable `low_vram` to transfer one transformer block at a time, including the learned denoiser when present. This increases transfer time. The largest block, attention cache, and working tensors still need to fit on the compute device.

## Tests

In the ComfyUI Python environment, install `pytest>=7.0` and run `python -m pytest -q` from the repository root. The CPU tests use small randomly initialized models and mock ComfyUI interfaces. They require no checkpoint downloads or network access.

## Model repository

Converted checkpoints and checksums are published at https://huggingface.co/AkaneTendo25/starflow.

## License

See `LICENSE` and `ACKNOWLEDGMENTS`. The implementation is based on Apple's `ml-starflow` release.
