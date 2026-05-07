import argparse
from pathlib import Path

import faiss
import numpy as np

from app.services.embedder import DinoV2Embedder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index from enrolled muzzle crops.")
    parser.add_argument("--input", required=True, help="Directory containing enrolled muzzle crops.")
    parser.add_argument("--output-index", required=True, help="FAISS index output path.")
    parser.add_argument("--output-ids", required=True, help="NumPy cow id array output path.")
    parser.add_argument(
        "--model-name",
        default="dinov2_vitb14",
        help="DINOv2 model name loaded through torch.hub.",
    )
    return parser.parse_args()


def cow_id_from_filename(path: Path) -> int:
    # Expected filename example: 10023_front_muzzle.jpg -> cow_id 10023.
    return int(path.stem.split("_")[0])


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    image_paths = sorted(
        path for path in input_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise SystemExit(f"No image files found in {input_dir}")

    embedder = DinoV2Embedder(args.model_name)
    vectors = []
    cow_ids = []
    for image_path in image_paths:
        vectors.append(embedder.embed(image_path)[0])
        cow_ids.append(cow_id_from_filename(image_path))

    matrix = np.vstack(vectors).astype("float32")
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    output_index = Path(args.output_index)
    output_ids = Path(args.output_ids)
    output_index.parent.mkdir(parents=True, exist_ok=True)
    output_ids.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_index))
    np.save(output_ids, np.array(cow_ids, dtype=np.int64))

    print(f"indexed {len(cow_ids)} vectors")
    print(f"index: {output_index}")
    print(f"ids: {output_ids}")


if __name__ == "__main__":
    main()
