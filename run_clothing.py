"""Batch fashion-specific clothes segmentation and overlay export."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

from fashion_vision import (
    DEFAULT_CLOTHING_CLASS_IDS,
    GARMENT_CLASS_IDS,
    load_clothing_model,
    run_clothing_inference,
)
from fashion_vision.clothing import build_clothing_comparison
from fashion_vision.visualize import mask_to_image
from run_inference import collect_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SegFormer服装专用语义分割 + 连通区域外接框 + 独立掩码与叠加"
    )
    parser.add_argument("--input", required=True, help="输入图片或图片目录")
    parser.add_argument("--output", default="results_clothing", help="默认 results_clothing")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mask-opacity", type=float, default=0.55)
    parser.add_argument(
        "--min-region-ratio",
        type=float,
        default=0.0002,
        help="连通区域最小像素占比，默认0.0002（0.02%%）",
    )
    parser.add_argument(
        "--garments-only",
        action="store_true",
        help="只保留上衣、裙子、裤子、连衣裙，不输出鞋帽包等配饰",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_paths = collect_images(Path(args.input))
    if not image_paths:
        print("未找到可处理的图片。")
        return 1
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    models = load_clothing_model(args.device)
    selected = GARMENT_CLASS_IDS if args.garments_only else DEFAULT_CLOTHING_CLASS_IDS
    rows = []
    failed = 0

    for image_path in image_paths:
        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            result = run_clothing_inference(
                image,
                models,
                selected_class_ids=selected,
                min_region_ratio=args.min_region_ratio,
                mask_opacity=args.mask_opacity,
            )
            stem = image_path.stem
            result.overlay.save(output_dir / f"{stem}_clothing_overlay.png")
            result.mask_image.save(output_dir / f"{stem}_clothing_mask.png")
            result.boxes_image.save(output_dir / f"{stem}_clothing_boxes.png")
            result.binary_mask_image.save(output_dir / f"{stem}_clothing_binary_mask.png")
            (output_dir / f"{stem}_clothing_result.json").write_text(
                json.dumps(result.metadata(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            regions_dir = output_dir / f"{stem}_clothing_regions"
            regions_dir.mkdir(parents=True, exist_ok=True)
            for region in result.regions:
                mask_to_image(region.mask).save(
                    regions_dir / f"region_{region.region_id:02d}_{region.label}_mask.png"
                )
            rows.append({
                "name": stem,
                "original": result.original,
                "boxes": result.boxes_image,
                "mask": result.mask_image,
                "overlay": result.overlay,
            })
            labels = "、".join(region.label_zh for region in result.regions) or "无"
            print(
                f"[完成] {image_path.name} | 服装区域 {len(result.regions)} 个 | "
                f"覆盖率 {result.coverage:.2%} | 耗时 {result.inference_seconds:.2f}s | {labels}"
            )
        except Exception as exc:
            failed += 1
            print(f"[失败] {image_path.name}: {exc}")

    if rows:
        comparison_path = output_dir / "clothing_comparison.png"
        build_clothing_comparison(rows, comparison_path)
        print(f"服装对比图：{comparison_path}")
    print(f"结果目录：{output_dir.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
