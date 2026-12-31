import json

import numpy as np
from PIL import Image

from fashion_vision.labels import FASHION_LABELS, LABEL_COLORS
from fashion_vision.pipeline import InstanceMask, class_aware_nms, clamp_box, fill_mask_holes
from fashion_vision.visualize import (
    colorize_instance_masks,
    colorize_person_mask,
    combine_instance_masks,
    draw_detections,
    overlay_instance_masks,
    overlay_person_mask,
)


def make_instance(instance_id, label, mask, score=0.9):
    return InstanceMask(
        instance_id=instance_id,
        label=label,
        label_zh=label,
        detection_score=0.95,
        box=(0.0, 0.0, 20.0, 20.0),
        mask_score=score,
        mask=mask,
        pixel_count=int(mask.sum()),
    )


def test_course_labels_are_preserved():
    assert FASHION_LABELS == (
        "person", "backpack", "umbrella", "handbag", "tie", "suitcase", "bottle"
    )


def test_clamp_box_limits_coordinates():
    assert clamp_box(np.array([-5, -8, 50, 60]), width=40, height=50) == (0.0, 0.0, 39.0, 49.0)


def test_clamp_box_rejects_tiny_region():
    assert clamp_box(np.array([5, 5, 5, 5]), width=40, height=50) is None


def test_visualization_shapes_match_input():
    image = Image.new("RGB", (120, 80), "white")
    mask = np.zeros((80, 120), dtype=np.uint8)
    mask[10:60, 20:90] = 1
    detections = [{"label": "person", "score": 0.9, "box": (10, 5, 100, 75)}]
    instance = make_instance(1, "person", mask)
    assert draw_detections(image, detections).size == image.size
    assert colorize_person_mask(mask).size == image.size
    assert overlay_person_mask(image, mask, 0.45).size == image.size
    assert colorize_instance_masks([instance], image.size).size == image.size
    assert overlay_instance_masks(image, [instance], 0.45).size == image.size


def test_mask_overlay_opacity_validation():
    image = Image.new("RGB", (10, 10))
    mask = np.ones((10, 10), dtype=np.uint8)
    try:
        overlay_person_mask(image, mask, 1.2)
    except ValueError:
        return
    raise AssertionError("invalid opacity should raise ValueError")


def test_class_aware_nms_removes_only_same_class_overlap():
    detections = [
        {"label": "backpack", "score": 0.9, "box": (0, 0, 100, 100)},
        {"label": "backpack", "score": 0.8, "box": (2, 2, 102, 102)},
        {"label": "person", "score": 0.99, "box": (0, 0, 100, 100)},
    ]
    kept = class_aware_nms(detections)
    assert len(kept) == 2
    assert {item["label"] for item in kept} == {"backpack", "person"}
    assert kept[0]["label"] == "person"


def test_small_accessory_is_painted_after_person():
    image = Image.new("RGB", (20, 20), "white")
    person_mask = np.ones((20, 20), dtype=np.uint8)
    bag_mask = np.zeros((20, 20), dtype=np.uint8)
    bag_mask[8:12, 8:12] = 1
    person = make_instance(1, "person", person_mask)
    handbag = make_instance(2, "handbag", bag_mask)
    output = np.asarray(overlay_instance_masks(image, [person, handbag], opacity=1.0))
    assert tuple(output[10, 10]) == LABEL_COLORS["handbag"]
    assert tuple(output[2, 2]) == LABEL_COLORS["person"]


def test_combine_instance_masks_returns_union():
    person_mask = np.zeros((10, 12), dtype=np.uint8)
    bag_mask = np.zeros((10, 12), dtype=np.uint8)
    person_mask[1:8, 1:8] = 1
    bag_mask[6:9, 6:10] = 1
    union = combine_instance_masks(
        [make_instance(1, "person", person_mask), make_instance(2, "handbag", bag_mask)],
        (10, 12),
    )
    assert union.shape == (10, 12)
    assert int(union.sum()) == int(np.logical_or(person_mask, bag_mask).sum())


def test_instance_metadata_is_json_serializable():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1
    metadata = make_instance(3, "backpack", mask, score=0.87).metadata()
    assert metadata["instance_id"] == 3
    assert metadata["sam_predicted_iou"] == 0.87
    assert metadata["mask_pixels"] == 9
    assert "mask" not in metadata
    json.dumps(metadata)


def test_fill_mask_holes_preserves_exterior():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1
    mask[3, 3] = 0
    mask[0, 0] = 0
    filled = fill_mask_holes(mask)
    assert filled[3, 3] == 1
    assert filled[0, 0] == 0
    assert int(filled.sum()) == 25
