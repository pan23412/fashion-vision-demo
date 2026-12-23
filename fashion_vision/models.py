"""Pretrained detection, semantic segmentation and SAM model loading."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, Sequence

import torch
from PIL import Image
from torch import nn
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)

SAM_MODEL_TYPE = "vit_b"
SAM_CHECKPOINT_NAME = "sam_vit_b_01ec64.pth"
SAM_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
)


@dataclass
class ModelBundle:
    detection: nn.Module
    segmentation: nn.Module
    detection_transform: Callable[[Image.Image], torch.Tensor]
    segmentation_transform: Callable[[Image.Image], torch.Tensor]
    detection_categories: Sequence[str]
    segmentation_categories: Sequence[str]
    device: torch.device
    sam: nn.Module | None = None

    @property
    def device_name(self) -> str:
        if self.device.type == "cuda":
            return f"CUDA · {torch.cuda.get_device_name(self.device)}"
        return "CPU"

    @property
    def multi_object_available(self) -> bool:
        return self.sam is not None


def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 环境未检测到可用 CUDA，请改用 auto 或 cpu。")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device 仅支持 auto、cpu 或 cuda。")
    return torch.device(requested)


def ensure_sam_checkpoint() -> Path:
    """Return the SAM ViT-B checkpoint, downloading it on first use."""
    custom_path = os.environ.get("FASHIONLENS_SAM_CHECKPOINT")
    checkpoint = (
        Path(custom_path).expanduser().resolve()
        if custom_path
        else Path(torch.hub.get_dir()) / "checkpoints" / SAM_CHECKPOINT_NAME
    )
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            SAM_CHECKPOINT_URL,
            str(checkpoint),
            progress=True,
        )
    return checkpoint


def load_models(device: str = "auto", enable_sam: bool = True) -> ModelBundle:
    """Load course models and optionally SAM for detection-guided object masks.

    Torchvision weights total about 320 MB. SAM ViT-B adds about 375 MB.
    """
    resolved_device = resolve_device(device)
    detection_weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    segmentation_weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1

    detection = fasterrcnn_resnet50_fpn(weights=detection_weights)
    segmentation = deeplabv3_resnet50(weights=segmentation_weights)
    detection.to(resolved_device).eval()
    segmentation.to(resolved_device).eval()

    sam = None
    if enable_sam:
        from segment_anything import sam_model_registry

        checkpoint = ensure_sam_checkpoint()
        sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=str(checkpoint))
        sam.to(resolved_device).eval()

    return ModelBundle(
        detection=detection,
        segmentation=segmentation,
        detection_transform=detection_weights.transforms(),
        segmentation_transform=segmentation_weights.transforms(),
        detection_categories=detection_weights.meta["categories"],
        segmentation_categories=segmentation_weights.meta["categories"],
        device=resolved_device,
        sam=sam,
    )
