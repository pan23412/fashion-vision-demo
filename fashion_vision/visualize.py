"""Pillow-based visualizations; no desktop display is required."""

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .labels import LABEL_COLORS, PERSON_MASK_COLOR


def get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _field(instance: Any, name: str) -> Any:
    return instance[name] if isinstance(instance, dict) else getattr(instance, name)


def _instances_large_first(instances: Iterable[Any]) -> list[Any]:
    """Paint large regions first so smaller accessories remain visible."""
    return sorted(instances, key=lambda item: _field(item, "pixel_count"), reverse=True)


def draw_detections(image: Image.Image, detections: Iterable[dict]) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font_size = max(14, min(24, output.width // 45))
    font = get_font(font_size, bold=True)
    line_width = max(2, round(min(output.size) / 300))

    for detection in detections:
        label = detection["label"]
        score = detection["score"]
        x1, y1, x2, y2 = detection["box"]
        color = LABEL_COLORS.get(label, (34, 197, 94))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        prefix = f"#{detection['instance_id']} " if detection.get("instance_id") else ""
        text = f"{prefix}{label}  {score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_width = right - left
        text_height = bottom - top
        pad_x, pad_y = 7, 5
        label_y = max(0, y1 - text_height - 2 * pad_y - 4)
        label_right = min(output.width, x1 + text_width + 2 * pad_x)
        draw.rounded_rectangle(
            (x1, label_y, label_right, label_y + text_height + 2 * pad_y),
            radius=5,
            fill=color,
        )
        draw.text(
            (x1 + pad_x, label_y + pad_y - top),
            text,
            fill=(15, 23, 42),
            font=font,
        )
    return output


def colorize_person_mask(mask: np.ndarray) -> Image.Image:
    mask_u8 = (mask.astype(bool)).astype(np.uint8)
    pixels = np.zeros((*mask_u8.shape, 3), dtype=np.uint8)
    pixels[:] = (15, 23, 42)
    pixels[mask_u8 == 1] = PERSON_MASK_COLOR
    return Image.fromarray(pixels, mode="RGB")


def overlay_person_mask(
    image: Image.Image,
    mask: np.ndarray,
    opacity: float = 0.45,
) -> Image.Image:
    if not 0 <= opacity <= 1:
        raise ValueError("opacity 必须位于 0 到 1 之间。")
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    alpha = (mask.astype(bool).astype(np.float32) * float(opacity))[..., None]
    color = np.asarray(PERSON_MASK_COLOR, dtype=np.float32).reshape(1, 1, 3)
    blended = base * (1 - alpha) + color * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def combine_instance_masks(instances: Iterable[Any], shape: tuple[int, int]) -> np.ndarray:
    """Return the union of all per-object masks as a 0/1 array."""
    combined = np.zeros(shape, dtype=np.uint8)
    for instance in instances:
        mask = _field(instance, "mask")
        if mask.shape != shape:
            raise ValueError("实例掩码尺寸与原图不一致。")
        combined |= mask.astype(bool).astype(np.uint8)
    return combined


def colorize_instance_masks(
    instances: Iterable[Any],
    size: tuple[int, int],
) -> Image.Image:
    """Render every detected object with its category color."""
    width, height = size
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[:] = (15, 23, 42)
    for instance in _instances_large_first(instances):
        mask = _field(instance, "mask").astype(bool)
        if mask.shape != (height, width):
            raise ValueError("实例掩码尺寸与原图不一致。")
        color = LABEL_COLORS.get(_field(instance, "label"), (34, 197, 94))
        pixels[mask] = color
    return Image.fromarray(pixels, mode="RGB")


def overlay_instance_masks(
    image: Image.Image,
    instances: Iterable[Any],
    opacity: float = 0.45,
) -> Image.Image:
    """Blend per-object masks on the source image, preserving small items."""
    if not 0 <= opacity <= 1:
        raise ValueError("opacity 必须位于 0 到 1 之间。")
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = base.shape[:2]
    for instance in _instances_large_first(instances):
        mask = _field(instance, "mask").astype(bool)
        if mask.shape != (height, width):
            raise ValueError("实例掩码尺寸与原图不一致。")
        alpha = (mask.astype(np.float32) * float(opacity))[..., None]
        color = np.asarray(
            LABEL_COLORS.get(_field(instance, "label"), (34, 197, 94)),
            dtype=np.float32,
        ).reshape(1, 1, 3)
        base = base * (1 - alpha) + color * alpha
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def mask_to_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray((mask.astype(bool) * 255).astype(np.uint8), mode="L")


def build_comparison(rows: list[dict], output_path: Path) -> None:
    """Create a four-column result board for README and course presentation."""
    if not rows:
        return
    cell_w, cell_h = 300, 300
    label_w, header_h, row_gap = 200, 58, 18
    margin = 24
    width = margin * 2 + label_w + cell_w * 4
    height = margin * 2 + header_h + len(rows) * (cell_h + row_gap)
    canvas = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(19, bold=True)
    label_font = get_font(16, bold=True)
    headers = ("Original", "Detection", "Object masks", "Overlay")

    for col, header in enumerate(headers):
        x = margin + label_w + col * cell_w + 14
        draw.text((x, margin + 14), header, fill=(15, 23, 42), font=title_font)

    for row_index, row in enumerate(rows):
        y = margin + header_h + row_index * (cell_h + row_gap)
        draw.text((margin, y + 16), row["name"].replace("example_", ""), fill=(51, 65, 85), font=label_font)
        for col, key in enumerate(("original", "detection", "mask", "overlay")):
            tile = Image.new("RGB", (cell_w - 10, cell_h), (226, 232, 240))
            image = row[key].convert("RGB")
            image.thumbnail((cell_w - 20, cell_h - 10), Image.Resampling.LANCZOS)
            paste_x = (tile.width - image.width) // 2
            paste_y = (tile.height - image.height) // 2
            tile.paste(image, (paste_x, paste_y))
            x = margin + label_w + col * cell_w
            canvas.paste(tile, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
