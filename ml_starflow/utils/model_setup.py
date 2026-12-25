#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
"""STARFlow transformer construction."""

import pathlib

import torch

from ..transformer_flow import Model, pre_model_configs


def setup_transformer(args, dist, **other_kwargs):
    """Setup transformer model with given arguments."""
    common_kwargs = dict(
        in_channels=args.channel_size,
        img_size=args.img_size,
        txt_size=args.txt_size,
        sos=args.sos,  # sos_token
        cond_top_only=args.cond_top_only,
        use_softplus=args.use_softplus,
        use_pretrained_lm=args.use_pretrained_lm,
        use_mm_attn=args.use_mm_attn,
        use_final_norm=args.use_final_norm,
        soft_clip=args.soft_clip,
        seq_order=args.seq_order,
        learnable_self_denoiser=args.learnable_self_denoiser,
        conditional_denoiser=args.conditional_denoiser,
        noise_embed_denoiser=args.noise_embed_denoiser,
        temporal_causal=args.temporal_causal,
        shallow_block_local=args.shallow_block_local,
        denoiser_window=args.denoiser_window,
        local_attn_window=args.local_attn_window,
        top_block_channels=getattr(args, 'top_block_channels', None),
    )
    common_kwargs.update(other_kwargs)

    if getattr(args, "model_type", None) is not None:
        model = pre_model_configs[args.model_type](**common_kwargs)
    else:
        # generic model initialization
        model = Model(
            patch_size=args.patch_size,
            channels=args.channels,
            num_blocks=args.blocks if len(args.layers_per_block) == 1 else len(args.layers_per_block),
            layers_per_block=args.layers_per_block,
            rope=args.rope,
            pt_seq_len=args.pt_seq_len,
            head_dim=args.head_dim,
            num_heads=args.num_heads,
            num_kv_heads=args.num_kv_heads,
            use_swiglu=args.use_swiglu,
            use_bias=args.use_bias,
            use_qk_norm=args.use_qk_norm,
            use_post_norm=args.use_post_norm,
            norm_type=args.norm_type,
            **common_kwargs)
    
    if args.use_pretrained_lm:  # Note: pretrained model download removed
        model_name = args.use_pretrained_lm
        assert model_name in ['gemma3_4b', 'gemma2_2b', 'gemma3_1b'], f'{model_name} not supported'

        # Note: Pretrained LM weights are no longer automatically downloaded
        # Users should provide their own pretrained weights if needed
        local_path = pathlib.Path(args.logdir) / model_name / 'gemma_meta_block.pth'
        if local_path.exists():
            model.blocks[-1].load_state_dict(torch.load(local_path, map_location="cpu", weights_only=True), strict=False)
            print(f'Load top block with pretrained LLM weights from {model_name}')
        else:
            print(f"Warning: Pretrained LM weights for {model_name} not found at {local_path}")
            print("Please provide pretrained weights manually or disable use_pretrained_lm")

    return model
