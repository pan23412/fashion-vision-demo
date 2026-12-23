"""Detection-guided multi-object masks with a DeepLabV3 person baseline."""

from dataclasses import dataclass
from collections import deque
from time import perf_counter
from typing import Any

import numpy as np
import torch
from PIL import Image

from .labels import FASHION_LABELS, LABEL_ZH
from .models import ModelBundle
from .visualize import (
    colorize_instance_masks,
    colorize_person_mask,
    combine_instance_masks,
    draw_detections,
    mask_to_image,
    overlay_instance_masks,
    overlay_person_mask,
)


@dataclass
class Detection:
    label: str
    label_zh: str
    score: float
    box: tuple[float, float, float, float]
    instance_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "label": self.label,
            "label_zh": self.label_zh,
            "score": round(self.score, 4),
            "box": [round(value, 2) for value in self.box],
        }
        if self.instance_id is not None:
            data["instance_id"] = self.instance_id
        return data


@dataclass
class InstanceMask:
    """One SAM mask prompted by one Faster R-CNN detection box."""

    instance_id: int
    label: str
    label_zh: str
    detection_score: float
    box: tuple[float, float, float, float]
    mask_score: float
    mask: np.ndarray
    pixel_count: int

    def metadata(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "label": self.label,
            "label_zh": self.label_zh,
            "detection_score": round(self.detection_score, 4),
            "sam_predicted_iou": round(self.mask_score, 4),
            "box": [round(value, 2) for value in self.box],
            "mask_pixels": self.pixel_count,
            "mask_pixel_ratio": round(float(self.mask.mean()), 6),
            "mask_source": "SAM ViT-B · best of 3 box-prompted masks · enclosed-hole filling",
        }


@dataclass
class InferenceResult:
    original: Image.Image
    detection_image: Image.Image
    mask_image: Image.Image
    binary_mask_image: Image.Image
    overlay: Image.Image
    person_mask_image: Image.Image
    person_overlay: Image.Image
    raw_mask: np.ndarray
    raw_person_mask: np.ndarray
    detections: list[dict]
    instances: list[InstanceMask]
    person_ratio: float
    object_ratio: float
    segmentation_mode: str
    inference_seconds: float
    detection_seconds: float
    segmentation_seconds: float
    sam_seconds: float
    device: str
    score_threshold: float
    mask_threshold: float
    mask_opacity: float

    def metadata(self) -> dict[str, Any]:
        sam_used = self.segmentation_mode == "sam"
        return {
            "image": {"width": self.original.width, "height": self.original.height},
            "models": {
                "detection": "torchvision Faster R-CNN ResNet-50 FPN · COCO_V1",
                "semantic_baseline": "torchvision DeepLabV3 ResNet-50 · COCO_WITH_VOC_LABELS_V1",
                "instance_segmentation": (
                    "Meta Segment Anything Model (SAM) ViT-B · detection-box prompts"
                    if sam_used else None
                ),
            },
            "segmentation_mode": (
                "sam_box_prompted_multi_object" if sam_used else "deeplabv3_person_baseline"
            ),
            "device": self.device,
            "score_threshold": self.score_threshold,
            "mask_threshold": self.mask_threshold,
            "mask_opacity": self.mask_opacity,
            "class_aware_nms_threshold": 0.45,
            "detections": self.detections,
            "objects": [instance.metadata() for instance in self.instances],
            "object_union_pixel_ratio": round(self.object_ratio, 6),
            "person_pixel_ratio": round(self.person_ratio, 6),
            "timing_seconds": {
                "detection": round(self.detection_seconds, 4),
                "deeplabv3": round(self.segmentation_seconds, 4),
                "sam": round(self.sam_seconds, 4),
                "total": round(self.inference_seconds, 4),
            },
            "mask_score_definition": (
                "sam_predicted_iou is SAM's own mask-quality prediction clipped to [0, 1] "
                "for display, not an accuracy measured against human annotations."
            ),
            "scope_note": (
                "SAM supplies generic per-object masks prompted by detector boxes; "
                "object names come from Faster R-CNN. These masks are not fashion-specific "
                "semantic parsing and require human ground truth for accuracy evaluation."
            ),
        }


def clamp_box(
    box: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = [float(value) for value in box]
    x1, x2 = sorted((max(0.0, min(x1, width - 1)), max(0.0, min(x2, width - 1))))
    y1, y2 = sorted((max(0.0, min(y1, height - 1)), max(0.0, min(y2, height - 1))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def box_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_w * intersection_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def class_aware_nms(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    """Suppress residual overlapping boxes of the same class after model NMS."""
    kept: list[dict] = []
    for candidate in sorted(detections, key=lambda item: item["score"], reverse=True):
        if any(
            candidate["label"] == other["label"]
            and box_iou(candidate["box"], other["box"]) > iou_threshold
            for other in kept
        ):
            continue
        kept.append(candidate)
    return kept


def _detect_fashion_objects(
    original: Image.Image,
    models: ModelBundle,
    score_threshold: float,
) -> tuple[list[dict], float]:
    start = perf_counter()
    with torch.inference_mode():
        detection_input = models.detection_transform(original).to(models.device)
        prediction = models.detection([detection_input])[0]
    elapsed = perf_counter() - start
    width, height = original.size
    detections: list[dict] = []
    boxes = prediction["boxes"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()

    for box, score, label_id in zip(boxes, scores, labels):
        label_id = int(label_id)
        if label_id >= len(models.detection_categories):
            continue
        label = models.detection_categories[label_id]
        if float(score) < score_threshold or label not in FASHION_LABELS:
            continue
        clamped = clamp_box(box, width, height)
        if clamped is None:
            continue
        detections.append(
            Detection(
                label=label,
                label_zh=LABEL_ZH.get(label, label),
                score=float(score),
                box=clamped,
            ).to_dict()
        )
    detections = class_aware_nms(detections, iou_threshold=0.45)
    for instance_id, detection in enumerate(detections, start=1):
        detection["instance_id"] = instance_id
    return detections, elapsed


def _person_baseline(
    original: Image.Image,
    models: ModelBundle,
    mask_threshold: float,
) -> tuple[np.ndarray, float]:
    start = perf_counter()
    with torch.inference_mode():
        segmentation_input = models.segmentation_transform(original).unsqueeze(0).to(models.device)
        logits = models.segmentation(segmentation_input)["out"][0]
        person_index = list(models.segmentation_categories).index("person")
        probabilities = torch.softmax(logits, dim=0)
        predicted_classes = logits.argmax(dim=0)
        person_mask_small = (
            (predicted_classes == person_index)
            & (probabilities[person_index] >= mask_threshold)
        )
        person_mask_small = person_mask_small.to(torch.uint8).cpu().numpy() * 255
    elapsed = perf_counter() - start
    mask_pil = Image.fromarray(person_mask_small, mode="L").resize(
        original.size,
        Image.Resampling.NEAREST,
    )
    return (np.asarray(mask_pil) > 0).astype(np.uint8), elapsed


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes while preserving exterior and disconnected parts."""
    binary = mask.astype(bool)
    height, width = binary.shape
    outside = np.zeros_like(binary, dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    def enqueue(y: int, x: int) -> None:
        if 0 <= y < height and 0 <= x < width and not binary[y, x] and not outside[y, x]:
            outside[y, x] = True
            queue.append((y, x))

    for x in range(width):
        enqueue(0, x)
        enqueue(height - 1, x)
    for y in range(height):
        enqueue(y, 0)
        enqueue(y, width - 1)
    while queue:
        y, x = queue.popleft()
        enqueue(y - 1, x)
        enqueue(y + 1, x)
        enqueue(y, x - 1)
        enqueue(y, x + 1)
    return (binary | (~binary & ~outside)).astype(np.uint8)


def _sam_instances(
    original: Image.Image,
    models: ModelBundle,
    detections: list[dict],
) -> tuple[list[InstanceMask], float]:
    if models.sam is None:
        raise RuntimeError("当前未加载 SAM。请使用 enable_sam=True 加载模型，或切换到 person 基线模式。")
    if not detections:
        return [], 0.0

    from segment_anything import SamPredictor

    start = perf_counter()
    predictor = SamPredictor(models.sam)
    with torch.inference_mode():
        predictor.set_image(np.asarray(original))
        instances: list[InstanceMask] = []
        for detection in detections:
            masks, scores, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=np.asarray(detection["box"], dtype=np.float32),
                multimask_output=True,
            )
            best_index = int(np.argmax(scores))
            mask = fill_mask_holes(masks[best_index].astype(np.uint8))
            instances.append(
                InstanceMask(
                    instance_id=int(detection["instance_id"]),
                    label=detection["label"],
                    label_zh=detection["label_zh"],
                    detection_score=float(detection["score"]),
                    box=tuple(float(value) for value in detection["box"]),
                    mask_score=float(np.clip(scores[best_index], 0.0, 1.0)),
                    mask=mask,
                    pixel_count=int(mask.sum()),
                )
            )
    return instances, perf_counter() - start


def run_inference(
    image: Image.Image,
    models: ModelBundle,
    score_threshold: float = 0.50,
    mask_threshold: float = 0.50,
    mask_opacity: float = 0.45,
    segmentation_mode: str = "sam",
) -> InferenceResult:
    """Detect every course target and optionally generate one SAM mask per box."""
    if not 0 <= score_threshold <= 1 or not 0 <= mask_threshold <= 1:
        raise ValueError("置信度阈值必须位于 0 到 1 之间。")
    if segmentation_mode not in {"sam", "person"}:
        raise ValueError("segmentation_mode 仅支持 sam 或 person。")
    original = image.convert("RGB")

    total_start = perf_counter()
    detections, detection_seconds = _detect_fashion_objects(
        original, models, score_threshold
    )
    raw_person_mask, segmentation_seconds = _person_baseline(
        original, models, mask_threshold
    )

    instances: list[InstanceMask] = []
    sam_seconds = 0.0
    if segmentation_mode == "sam":
        instances, sam_seconds = _sam_instances(original, models, detections)
        raw_mask = combine_instance_masks(instances, raw_person_mask.shape)
        mask_image = colorize_instance_masks(instances, original.size)
        overlay = overlay_instance_masks(original, instances, mask_opacity)
        object_ratio = float(raw_mask.mean())
    else:
        raw_mask = raw_person_mask
        mask_image = colorize_person_mask(raw_person_mask)
        overlay = overlay_person_mask(original, raw_person_mask, mask_opacity)
        object_ratio = 0.0

    detection_image = draw_detections(original, detections)
    person_mask_image = colorize_person_mask(raw_person_mask)
    person_overlay = draw_detections(
        overlay_person_mask(original, raw_person_mask, mask_opacity),
        detections,
    )
    overlay = draw_detections(overlay, detections)
    inference_seconds = perf_counter() - total_start

    return InferenceResult(
        original=original,
        detection_image=detection_image,
        mask_image=mask_image,
        binary_mask_image=mask_to_image(raw_mask),
        overlay=overlay,
        person_mask_image=person_mask_image,
        person_overlay=person_overlay,
        raw_mask=raw_mask,
        raw_person_mask=raw_person_mask,
        detections=detections,
        instances=instances,
        person_ratio=float(raw_person_mask.mean()),
        object_ratio=object_ratio,
        segmentation_mode=segmentation_mode,
        inference_seconds=inference_seconds,
        detection_seconds=detection_seconds,
        segmentation_seconds=segmentation_seconds,
        sam_seconds=sam_seconds,
        device=models.device_name,
        score_threshold=score_threshold,
        mask_threshold=mask_threshold,
        mask_opacity=mask_opacity,
    )
