import argparse
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate YOLO OBB dataset structure.")
    parser.add_argument("--root", default="datasets/muzzle_yolo")
    return parser.parse_args()


def files_by_stem(path: Path, suffixes: set[str]) -> dict[str, Path]:
    if not path.exists():
        return {}
    return {
        file.stem: file
        for file in path.iterdir()
        if file.is_file() and file.suffix.lower() in suffixes
    }


def validate_label_file(path: Path) -> list[str]:
    errors = []
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        return []
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 9:
            errors.append(f"{path}:{line_number}: expected 9 YOLO OBB values, got {len(parts)}")
            continue
        try:
            [float(part) for part in parts]
        except ValueError:
            errors.append(f"{path}:{line_number}: non-numeric label value")
    return errors


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    all_errors = []

    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        images = files_by_stem(image_dir, IMAGE_SUFFIXES)
        labels = files_by_stem(label_dir, {".txt"})

        missing_labels = sorted(set(images) - set(labels))
        missing_images = sorted(set(labels) - set(images))
        label_errors = []
        for label_path in labels.values():
            label_errors.extend(validate_label_file(label_path))

        print(f"{split}: {len(images)} images, {len(labels)} labels")
        if missing_labels:
            all_errors.append(f"{split}: {len(missing_labels)} images without labels")
        if missing_images:
            all_errors.append(f"{split}: {len(missing_images)} labels without images")
        all_errors.extend(label_errors[:20])

    if all_errors:
        print("\nProblems:")
        for error in all_errors[:50]:
            print(f"- {error}")
        raise SystemExit(1)

    print("\nDataset looks valid for YOLO OBB training.")


if __name__ == "__main__":
    main()
