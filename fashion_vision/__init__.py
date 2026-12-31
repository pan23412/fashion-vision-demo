"""FashionLens: detection-guided multi-object segmentation and overlays."""

from .models import ModelBundle, ensure_sam_checkpoint, load_models, resolve_device
from .pipeline import Detection, InferenceResult, InstanceMask, run_inference
from .clothing import (
    ClothingModelBundle,
    ClothingRegion,
    ClothingResult,
    CLOTHING_LABELS,
    DEFAULT_CLOTHING_CLASS_IDS,
    GARMENT_CLASS_IDS,
    load_clothing_model,
    run_clothing_inference,
)

__all__ = [
    "Detection",
    "InferenceResult",
    "InstanceMask",
    "ModelBundle",
    "ClothingModelBundle",
    "ClothingRegion",
    "ClothingResult",
    "CLOTHING_LABELS",
    "DEFAULT_CLOTHING_CLASS_IDS",
    "GARMENT_CLASS_IDS",
    "ensure_sam_checkpoint",
    "load_models",
    "load_clothing_model",
    "resolve_device",
    "run_inference",
    "run_clothing_inference",
]

__version__ = "3.0.0"
