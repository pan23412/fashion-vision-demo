"""Batch command-line inference for FashionLens multi-object segmentation."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

from fashion_vision import load_models, run_inference
from fashion_vision.visualize import build_comparison, mask_to_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Faster R-CNN 多目标检测 + SAM 逐物品分割 + DeepLabV3 人物基线 + 叠加"
    )
    parser.add_argument("--input", required=True, help="输入图片或图片目录")
    parser.add_argument("--output", default="results", help="输出目录，默认 results")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.50)
    parser.add_argument("--mask-threshold", type=float, default=0.50, help="DeepLabV3 人物概率阈值")
    parser.add_argument("--mask-opacity", type=float, default=0.45)
    parser.add_argument(
        "--segmentation-mode",
        choices=("sam", "person"),
        default="sam",
        help="sam=逐检测框生成多物品掩码；person=仅DeepLabV3人物基线",
    )
    return parser.parse_args()


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    raise FileNotFoundError(f"输入路径不存在：{input_path}")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    image_paths = collect_images(input_path)
    if not image_paths:
        print("未找到可处理的图片。")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    models = load_models(args.device, enable_sam=args.segmentation_mode == "sam")
    comparison_rows = []
    failed = 0

    for image_path in image_paths:
        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            result = run_inference(
                image=image,
                models=models,
                score_threshold=args.score_threshold,
                mask_threshold=args.mask_threshold,
                mask_opacity=args.mask_opacity,
                segmentation_mode=args.segmentation_mode,
            )
            stem = image_path.stem
            result.detection_image.save(output_dir / f"{stem}_detection.png")
            result.mask_image.save(output_dir / f"{stem}_mask.png")
            result.binary_mask_image.save(output_dir / f"{stem}_binary_mask.png")
            result.overlay.save(output_dir / f"{stem}_overlay.png")
            result.person_mask_image.save(output_dir / f"{stem}_person_mask.png")
            result.person_overlay.save(output_dir / f"{stem}_person_overlay.png")
            (output_dir / f"{stem}_result.json").write_text(
                json.dumps(result.metadata(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            if result.instances:
                objects_dir = output_dir / f"{stem}_objects"
                objects_dir.mkdir(parents=True, exist_ok=True)
                for instance in result.instances:
                    filename = (
                        f"object_{instance.instance_id:02d}_{instance.label}_mask.png"
                    )
                    mask_to_image(instance.mask).save(objects_dir / filename)

            comparison_rows.append({
                "name": stem,
                "original": result.original,
                "detection": result.detection_image,
                "mask": result.mask_image,
                "overlay": result.overlay,
            })
            print(
                f"[完成] {image_path.name} | 检测 {len(result.detections)} 个目标 | "
                f"实例掩码 {len(result.instances)} 个 | "
                f"多物品掩码占比 {result.object_ratio:.1%} | "
                f"耗时 {result.inference_seconds:.2f}s"
            )
        except Exception as exc:
            failed += 1
            print(f"[失败] {image_path.name}: {exc}")

    if comparison_rows:
        comparison_path = output_dir / "comparison.png"
        build_comparison(comparison_rows, comparison_path)
        print(f"对比图：{comparison_path}")
    print(f"结果目录：{output_dir.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
