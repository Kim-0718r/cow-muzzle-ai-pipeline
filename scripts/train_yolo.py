import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO OBB muzzle detector.")
    parser.add_argument("--data", default="datasets/muzzle_yolo/data.yaml")
    parser.add_argument("--model", default="yolov8m-obb.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", default="runs/muzzle")
    parser.add_argument("--name", default="yolov8m_obb")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device",
        default=None,
        help="Training device, for example 0, cpu, mps. Leave empty for Ultralytics auto.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast local test: yolov8n-obb, 1 epoch, small image size, 10 percent data.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.model = "yolov8n-obb.pt"
        args.epochs = 1
        args.imgsz = 416
        args.batch = 2
        args.name = "yolov8n_obb_smoke"
        args.fraction = 0.1
        args.workers = 0

    dataset_yaml = Path(args.data)
    if not dataset_yaml.exists():
        raise SystemExit(f"Dataset config not found: {dataset_yaml}")

    model = YOLO(args.model)
    train_kwargs = dict(
        data=str(dataset_yaml),
        task="obb",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=args.patience,
        fraction=args.fraction,
        workers=args.workers,
    )
    if args.device:
        train_kwargs["device"] = args.device
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
