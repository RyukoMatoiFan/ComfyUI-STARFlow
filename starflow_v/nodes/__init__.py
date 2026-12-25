from .checkpoint_loader import STARFlowVCheckpointLoader
from .text_encoder_loader import STARFlowVTextEncoderLoader
from .text_encode import STARFlowVTextEncode
from .sampler import STARFlowVSampler
from .decode import STARFlowVDecode, STARFlowVDecodeVideo
from .image_encode import STARFlowVImageEncode

NODE_CLASS_MAPPINGS = {
    "STARFlowVCheckpointLoader": STARFlowVCheckpointLoader,
    "STARFlowVTextEncoderLoader": STARFlowVTextEncoderLoader,
    "STARFlowVTextEncode": STARFlowVTextEncode,
    "STARFlowVSampler": STARFlowVSampler,
    "STARFlowVDecode": STARFlowVDecode,
    "STARFlowVDecodeVideo": STARFlowVDecodeVideo,
    "STARFlowVImageEncode": STARFlowVImageEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "STARFlowVCheckpointLoader": "STARFlow-V Checkpoint Loader",
    "STARFlowVTextEncoderLoader": "STARFlow-V Text Encoder Loader (FLAN-T5-XL)",
    "STARFlowVTextEncode": "STARFlow-V Text Encode",
    "STARFlowVSampler": "STARFlow-V Sampler",
    "STARFlowVDecode": "STARFlow-V Decode",
    "STARFlowVDecodeVideo": "STARFlow-V Decode (Video)",
    "STARFlowVImageEncode": "STARFlow-V Image Encode (Official I2V)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
