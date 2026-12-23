"""FashionLens: detection-guided multi-object segmentation and overlays."""

from .models import ModelBundle, ensure_sam_checkpoint, load_models, resolve_device
from .pipeline import Detection, InferenceResult, InstanceMask, run_inference

__all__ = [
    "Detection",
    "InferenceResult",
    "InstanceMask",
    "ModelBundle",
    "ensure_sam_checkpoint",
    "load_models",
    "resolve_device",
    "run_inference",
]

__version__ = "2.0.0"
