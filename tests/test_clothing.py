import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import nn

from fashion_vision import (
    CLOTHING_LABELS,
    ClothingModelBundle,
    GARMENT_CLASS_IDS,
    run_clothing_inference,
)
from fashion_vision.clothing import (
    CLOTHING_COLORS,
    colorize_clothing_regions,
    combine_clothing_masks,
    extract_clothing_regions,
    mask_bounding_box,
    overlay_clothing_regions,
)


def test_garment_labels_match_model_card():
    assert GARMENT_CLASS_IDS == (4, 5, 6, 7)
    assert CLOTHING_LABELS[4] == ("Upper-clothes", "上衣")
    assert CLOTHING_LABELS[6] == ("Pants", "裤子")
    assert CLOTHING_LABELS[7] == ("Dress", "连衣裙")


def test_mask_bounding_box_uses_right_bottom_exclusive_coordinates():
    mask = np.zeros((12, 10), dtype=np.uint8)
    mask[2:8, 3:7] = 1
    assert mask_bounding_box(mask) == (3, 2, 7, 8)
    assert mask_bounding_box(np.zeros_like(mask)) is None


def test_connected_regions_are_split_and_tiny_noise_is_filtered():
    label_map = np.zeros((10, 12), dtype=np.uint8)
    label_map[1:3, 1:3] = 4
    label_map[5:9, 7:11] = 4
    label_map[0, 10] = 4
    probabilities = np.zeros((18, 10, 12), dtype=np.float32)
    probabilities[4, label_map == 4] = 0.9
    regions = extract_clothing_regions(
        label_map, probabilities, selected_class_ids=(4,), min_region_ratio=0, min_region_pixels=2
    )
    assert len(regions) == 2
    assert regions[0].pixel_count == 16
    assert regions[1].pixel_count == 4
    assert regions[0].box == (7, 5, 11, 9)
    assert abs(regions[0].mean_probability - 0.9) < 1e-6
    assert all(region.label == "Upper-clothes" for region in regions)


def test_region_visualization_and_union_match_input():
    label_map = np.zeros((12, 16), dtype=np.uint8)
    label_map[2:9, 3:12] = 6
    probabilities = np.zeros((18, 12, 16), dtype=np.float32)
    probabilities[6, label_map == 6] = 0.8
    regions = extract_clothing_regions(label_map, probabilities, (6,), 0, 2)
    image = Image.new("RGB", (16, 12), "white")
    assert colorize_clothing_regions(regions, image.size).size == image.size
    assert combine_clothing_masks(regions, label_map.shape).sum() == 63
    overlay = np.asarray(overlay_clothing_regions(image, regions, opacity=1.0))
    assert tuple(overlay[4, 5]) == CLOTHING_COLORS["Pants"]


def test_region_metadata_is_json_serializable_and_marks_box_source():
    label_map = np.zeros((8, 8), dtype=np.uint8)
    label_map[1:5, 2:6] = 7
    probabilities = np.zeros((18, 8, 8), dtype=np.float32)
    probabilities[7, label_map == 7] = 0.75
    region = extract_clothing_regions(label_map, probabilities, (7,), 0, 2)[0]
    metadata = region.metadata()
    assert metadata["box"] == [2, 1, 6, 5]
    assert "semantic-mask" in metadata["box_source"]
    assert "mask" not in metadata
    json.dumps(metadata)


class DummyProcessor:
    def __call__(self, images, return_tensors):
        return {"pixel_values": torch.zeros((1, 3, 8, 8), dtype=torch.float32)}


class DummyModel(nn.Module):
    def forward(self, pixel_values):
        height, width = pixel_values.shape[-2:]
        logits = torch.full((1, 18, height, width), -10.0)
        logits[:, 0] = 0
        logits[:, 4, : height // 2] = 8
        logits[:, 6, height // 2 :] = 8
        return SimpleNamespace(logits=logits)


def test_clothing_inference_end_to_end_with_fake_model():
    models = ClothingModelBundle(
        processor=DummyProcessor(), model=DummyModel(), device=torch.device("cpu")
    )
    result = run_clothing_inference(
        Image.new("RGB", (16, 16), "white"),
        models,
        selected_class_ids=(4, 6),
        min_region_ratio=0,
        mask_opacity=0.5,
    )
    assert len(result.regions) == 2
    assert {region.label for region in result.regions} == {"Upper-clothes", "Pants"}
    assert result.overlay.size == (16, 16)
    assert result.mask_image.size == (16, 16)
    assert result.boxes_image.size == (16, 16)
    assert result.coverage == 1.0
    json.dumps(result.metadata())


def test_invalid_region_ratio_is_rejected():
    label_map = np.zeros((4, 4), dtype=np.uint8)
    probabilities = np.zeros((18, 4, 4), dtype=np.float32)
    try:
        extract_clothing_regions(label_map, probabilities, (4,), min_region_ratio=1.2)
    except ValueError:
        return
    raise AssertionError("invalid region ratio should raise ValueError")
