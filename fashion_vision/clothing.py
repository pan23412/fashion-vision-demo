"""Fashion-specific semantic parsing, connected regions and overlay export."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
from torch import nn

from .models import resolve_device
from .visualize import get_font, mask_to_image

CLOTHING_MODEL_ID = "mattmdjaga/segformer_b2_clothes"
CLOTHING_MODEL_URL = "https://huggingface.co/mattmdjaga/segformer_b2_clothes"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"

CLOTHING_LABELS = {
    1: ("Hat", "帽子"),
    3: ("Sunglasses", "太阳镜"),
    4: ("Upper-clothes", "上衣"),
    5: ("Skirt", "裙子"),
    6: ("Pants", "裤子"),
    7: ("Dress", "连衣裙"),
    8: ("Belt", "腰带"),
    9: ("Left-shoe", "左鞋"),
    10: ("Right-shoe", "右鞋"),
    16: ("Bag", "包"),
    17: ("Scarf", "围巾"),
}
GARMENT_CLASS_IDS = (4, 5, 6, 7)
DEFAULT_CLOTHING_CLASS_IDS = tuple(CLOTHING_LABELS)
CLOTHING_COLORS = {
    "Hat": (239, 68, 68),
    "Sunglasses": (100, 116, 139),
    "Upper-clothes": (245, 158, 11),
    "Skirt": (236, 72, 153),
    "Pants": (59, 130, 246),
    "Dress": (168, 85, 247),
    "Belt": (180, 83, 9),
    "Left-shoe": (20, 184, 166),
    "Right-shoe": (6, 182, 212),
    "Bag": (219, 39, 119),
    "Scarf": (132, 204, 22),
}


@dataclass
class ClothingModelBundle:
    processor: Any
    model: nn.Module
    device: torch.device
    model_id: str = CLOTHING_MODEL_ID

    @property
    def device_name(self) -> str:
        if self.device.type == "cuda":
            return f"CUDA · {torch.cuda.get_device_name(self.device)}"
        return "CPU"


@dataclass
class ClothingRegion:
    """One connected component of one fashion-specific semantic class."""

    region_id: int
    class_id: int
    label: str
    label_zh: str
    mask: np.ndarray
    box: tuple[int, int, int, int]
    mean_probability: float
    pixel_count: int

    def metadata(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "class_id": self.class_id,
            "label": self.label,
            "label_zh": self.label_zh,
            "box": list(self.box),
            "box_source": "bounding box of this semantic-mask connected component",
            "mask_pixels": self.pixel_count,
            "mask_pixel_ratio": round(float(self.mask.mean()), 6),
            "mean_class_probability": round(self.mean_probability, 6),
            "region_source": "SegFormer semantic mask · 8-connected component",
        }


@dataclass
class ClothingResult:
    original: Image.Image
    overlay: Image.Image
    mask_image: Image.Image
    boxes_image: Image.Image
    binary_mask_image: Image.Image
    label_map: np.ndarray
    regions: list[ClothingRegion]
    coverage: float
    model_seconds: float
    inference_seconds: float
    device: str
    mask_opacity: float
    min_region_ratio: float
    selected_class_ids: tuple[int, ...]

    def metadata(self) -> dict[str, Any]:
        return {
            "image": {"width": self.original.width, "height": self.original.height},
            "model": {
                "id": CLOTHING_MODEL_ID,
                "card": CLOTHING_MODEL_URL,
                "task": "fashion-specific semantic segmentation",
            },
            "device": self.device,
            "selected_class_ids": list(self.selected_class_ids),
            "min_region_ratio": self.min_region_ratio,
            "mask_opacity": self.mask_opacity,
            "regions": [region.metadata() for region in self.regions],
            "region_count": len(self.regions),
            "class_count": len({region.class_id for region in self.regions}),
            "clothing_union_pixel_ratio": round(self.coverage, 6),
            "timing_seconds": {
                "model": round(self.model_seconds, 4),
                "total": round(self.inference_seconds, 4),
            },
            "score_definition": (
                "mean_class_probability is the model's mean softmax probability over a "
                "predicted region, not a detector confidence or human-annotation accuracy."
            ),
            "scope_note": (
                "SegFormer produces fashion-specific semantic masks. Connected components "
                "provide practical region masks, not guaranteed instance identities: touching "
                "same-class garments may merge and disconnected parts may split. Boxes are "
                "derived from masks, not from an object detector. No project mIoU is claimed."
            ),
        }


def load_clothing_model(device: str = "auto") -> ClothingModelBundle:
    """Load the 27.4M-parameter clothes parser, downloading about 110 MB once.

    Set FASHIONLENS_HF_ENDPOINT or HF_ENDPOINT to override the download endpoint.
    The default mirror helps networks that cannot directly reach Hugging Face.
    """
    endpoint = os.environ.get("FASHIONLENS_HF_ENDPOINT") or os.environ.get(
        "HF_ENDPOINT", DEFAULT_HF_ENDPOINT
    )
    os.environ["HF_ENDPOINT"] = endpoint
    from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

    resolved_device = resolve_device(device)
    processor = SegformerImageProcessor.from_pretrained(CLOTHING_MODEL_ID)
    model = AutoModelForSemanticSegmentation.from_pretrained(CLOTHING_MODEL_ID)
    configured_labels = {int(key): value for key, value in model.config.id2label.items()}
    for class_id, (label, _) in CLOTHING_LABELS.items():
        if configured_labels.get(class_id) != label:
            raise RuntimeError(
                f"模型类别映射发生变化：class {class_id} 应为 {label}，"
                f"实际为 {configured_labels.get(class_id)}。"
            )
    model.to(resolved_device).eval()
    return ClothingModelBundle(processor=processor, model=model, device=resolved_device)


def mask_bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the [left, top, right, bottom) box of a non-empty binary mask."""
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def extract_clothing_regions(
    label_map: np.ndarray,
    probabilities: np.ndarray,
    selected_class_ids: Iterable[int] = DEFAULT_CLOTHING_CLASS_IDS,
    min_region_ratio: float = 0.0002,
    min_region_pixels: int = 32,
) -> list[ClothingRegion]:
    """Split each selected semantic class into practical 8-connected regions."""
    if label_map.ndim != 2:
        raise ValueError("label_map 必须是二维类别图。")
    if probabilities.ndim != 3 or probabilities.shape[1:] != label_map.shape:
        raise ValueError("probabilities 必须为 [类别数, 高, 宽] 且与类别图尺寸一致。")
    if not 0 <= min_region_ratio <= 1:
        raise ValueError("min_region_ratio 必须位于 0 到 1 之间。")
    unknown = set(selected_class_ids) - set(CLOTHING_LABELS)
    if unknown:
        raise ValueError(f"不支持的服装类别 ID：{sorted(unknown)}")

    height, width = label_map.shape
    minimum = max(min_region_pixels, int(height * width * min_region_ratio))
    regions: list[ClothingRegion] = []
    structure = np.ones((3, 3), dtype=np.uint8)
    for class_id in selected_class_ids:
        class_mask = label_map == class_id
        components, component_count = ndimage.label(class_mask, structure=structure)
        for component_id in range(1, component_count + 1):
            mask = (components == component_id).astype(np.uint8)
            pixel_count = int(mask.sum())
            if pixel_count < minimum:
                continue
            box = mask_bounding_box(mask)
            if box is None:
                continue
            mean_probability = float(probabilities[class_id][mask.astype(bool)].mean())
            label, label_zh = CLOTHING_LABELS[class_id]
            regions.append(
                ClothingRegion(
                    region_id=0,
                    class_id=class_id,
                    label=label,
                    label_zh=label_zh,
                    mask=mask,
                    box=box,
                    mean_probability=mean_probability,
                    pixel_count=pixel_count,
                )
            )
    regions.sort(key=lambda item: (item.class_id, -item.pixel_count))
    for region_id, region in enumerate(regions, start=1):
        region.region_id = region_id
    return regions


def combine_clothing_masks(regions: Iterable[ClothingRegion], shape: tuple[int, int]) -> np.ndarray:
    combined = np.zeros(shape, dtype=np.uint8)
    for region in regions:
        if region.mask.shape != shape:
            raise ValueError("服装掩码尺寸与原图不一致。")
        combined |= region.mask.astype(bool).astype(np.uint8)
    return combined


def colorize_clothing_regions(
    regions: Iterable[ClothingRegion], size: tuple[int, int]
) -> Image.Image:
    width, height = size
    pixels = np.full((height, width, 3), (15, 23, 42), dtype=np.uint8)
    for region in regions:
        if region.mask.shape != (height, width):
            raise ValueError("服装掩码尺寸与原图不一致。")
        pixels[region.mask.astype(bool)] = CLOTHING_COLORS[region.label]
    return Image.fromarray(pixels, mode="RGB")


def overlay_clothing_regions(
    image: Image.Image,
    regions: Iterable[ClothingRegion],
    opacity: float = 0.55,
) -> Image.Image:
    if not 0 <= opacity <= 1:
        raise ValueError("opacity 必须位于 0 到 1 之间。")
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = base.shape[:2]
    ordered = sorted(regions, key=lambda item: item.pixel_count, reverse=True)
    for region in ordered:
        if region.mask.shape != (height, width):
            raise ValueError("服装掩码尺寸与原图不一致。")
        alpha = (region.mask.astype(np.float32) * float(opacity))[..., None]
        color = np.asarray(CLOTHING_COLORS[region.label], dtype=np.float32).reshape(1, 1, 3)
        base = base * (1 - alpha) + color * alpha
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def draw_clothing_boxes(image: Image.Image, regions: Iterable[ClothingRegion]) -> Image.Image:
    """Draw mask-derived boxes without presenting them as detector boxes."""
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font = get_font(max(14, min(22, output.width // 45)), bold=True)
    line_width = max(2, round(min(output.size) / 300))
    for region in regions:
        x1, y1, x2, y2 = region.box
        color = CLOTHING_COLORS[region.label]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        text = f"#{region.region_id} {region.label}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_width, text_height = right - left, bottom - top
        label_y = max(0, y1 - text_height - 14)
        draw.rounded_rectangle(
            (x1, label_y, min(output.width, x1 + text_width + 14), label_y + text_height + 10),
            radius=4,
            fill=color,
        )
        draw.text((x1 + 7, label_y + 5 - top), text, fill=(15, 23, 42), font=font)
    return output


def run_clothing_inference(
    image: Image.Image,
    models: ClothingModelBundle,
    selected_class_ids: Iterable[int] = DEFAULT_CLOTHING_CLASS_IDS,
    min_region_ratio: float = 0.0002,
    mask_opacity: float = 0.55,
) -> ClothingResult:
    """Parse clothes, extract connected regions, and render mask overlays."""
    original = image.convert("RGB")
    selected = tuple(selected_class_ids)
    total_start = perf_counter()
    inputs = models.processor(images=original, return_tensors="pt")
    inputs = {key: value.to(models.device) for key, value in inputs.items()}
    with torch.inference_mode():
        logits = models.model(**inputs).logits
        logits = torch.nn.functional.interpolate(
            logits,
            size=(original.height, original.width),
            mode="bilinear",
            align_corners=False,
        )
        probabilities = torch.softmax(logits, dim=1)[0]
        label_map = probabilities.argmax(dim=0).to(torch.uint8)
    model_seconds = perf_counter() - total_start
    probability_array = probabilities.float().cpu().numpy()
    label_array = label_map.cpu().numpy()
    regions = extract_clothing_regions(
        label_array,
        probability_array,
        selected_class_ids=selected,
        min_region_ratio=min_region_ratio,
    )
    union = combine_clothing_masks(regions, label_array.shape)
    overlay = overlay_clothing_regions(original, regions, mask_opacity)
    return ClothingResult(
        original=original,
        overlay=overlay,
        mask_image=colorize_clothing_regions(regions, original.size),
        boxes_image=draw_clothing_boxes(original, regions),
        binary_mask_image=mask_to_image(union),
        label_map=label_array,
        regions=regions,
        coverage=float(union.mean()),
        model_seconds=model_seconds,
        inference_seconds=perf_counter() - total_start,
        device=models.device_name,
        mask_opacity=mask_opacity,
        min_region_ratio=min_region_ratio,
        selected_class_ids=selected,
    )


def build_clothing_comparison(rows: list[dict], output_path: Path) -> None:
    """Create original / mask-box / class-mask / overlay comparison boards."""
    if not rows:
        return
    cell_w, cell_h, label_w, header_h, row_gap, margin = 300, 300, 200, 58, 18, 24
    width = margin * 2 + label_w + cell_w * 4
    height = margin * 2 + header_h + len(rows) * (cell_h + row_gap)
    canvas = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(19, bold=True)
    label_font = get_font(16, bold=True)
    headers = ("Original", "Mask-derived boxes", "Clothing masks", "Overlay")
    for col, header in enumerate(headers):
        x = margin + label_w + col * cell_w + 14
        draw.text((x, margin + 14), header, fill=(15, 23, 42), font=title_font)
    for row_index, row in enumerate(rows):
        y = margin + header_h + row_index * (cell_h + row_gap)
        draw.text((margin, y + 16), row["name"].replace("example_", ""), fill=(51, 65, 85), font=label_font)
        for col, key in enumerate(("original", "boxes", "mask", "overlay")):
            tile = Image.new("RGB", (cell_w - 10, cell_h), (226, 232, 240))
            image = row[key].convert("RGB")
            image.thumbnail((cell_w - 20, cell_h - 10), Image.Resampling.LANCZOS)
            tile.paste(image, ((tile.width - image.width) // 2, (tile.height - image.height) // 2))
            canvas.paste(tile, (margin + label_w + col * cell_w, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
