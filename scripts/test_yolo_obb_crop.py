import argparse
from pathlib import Path

from app.core.config import get_settings
from app.services.cropper import MuzzleCropper
from app.services.detector import MuzzleDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test YOLOv8m-OBB detection and muzzle crop.")
    parser.add_argument("--image", required=True, help="Input cow image path.")
    parser.add_argument(
        "--model",
        default=None,
        help="YOLOv8m-OBB weight path. Defaults to YOLO_MODEL_PATH from .env.",
    )
    parser.add_argument(
        "--output",
        default="data/crops/test_obb_crop.jpg",
        help="Output crop image path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    image_path = Path(args.image)
    model_path = Path(args.model) if args.model else settings.yolo_model_path
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    detector = MuzzleDetector(model_path=model_path, confidence=settings.yolo_confidence)
    cropper = MuzzleCropper()

    bbox = detector.detect(image_path)
    cropper.crop(image_path=image_path, bbox=bbox, output_path=output_path)

    print(f"confidence: {bbox.confidence:.4f}")
    print("points:")
    for point in bbox.points:
        print(f"  {point.x:.1f}, {point.y:.1f}")
    print(f"crop saved: {output_path}")


if __name__ == "__main__":
    main()
