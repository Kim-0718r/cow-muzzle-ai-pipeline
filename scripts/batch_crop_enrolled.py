import argparse
from pathlib import Path

from app.core.config import get_settings
from app.services.cropper import MuzzleCropper
from app.services.detector import MuzzleDetector


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch crop enrolled cow muzzle images with YOLO OBB.")
    parser.add_argument("--input", required=True, help="Directory containing raw enrolled cow images.")
    parser.add_argument("--output", default="data/enrolled_crops", help="Output crop directory.")
    parser.add_argument(
        "--model",
        default=None,
        help="YOLO OBB weight path. Defaults to YOLO_MODEL_PATH from .env.",
    )
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Read images recursively from the input directory.",
    )
    return parser.parse_args()


def iter_images(input_dir: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def main() -> None:
    args = parse_args()
    settings = get_settings()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    model_path = Path(args.model) if args.model else settings.yolo_model_path
    confidence = args.confidence if args.confidence is not None else settings.yolo_confidence

    output_dir.mkdir(parents=True, exist_ok=True)
    detector = MuzzleDetector(model_path=model_path, confidence=confidence)
    cropper = MuzzleCropper()

    image_paths = iter_images(input_dir, recursive=args.recursive)
    if not image_paths:
        raise SystemExit(f"No images found in {input_dir}")

    success = 0
    failed = 0
    for image_path in image_paths:
        output_path = output_dir / f"{image_path.stem}_muzzle.jpg"
        try:
            bbox = detector.detect(image_path)
            cropper.crop(image_path=image_path, bbox=bbox, output_path=output_path)
            success += 1
            print(f"ok: {image_path} -> {output_path} ({bbox.confidence:.3f})")
        except Exception as exc:
            failed += 1
            print(f"failed: {image_path}: {exc}")

    print(f"\nDone. success={success}, failed={failed}, output={output_dir}")


if __name__ == "__main__":
    main()
