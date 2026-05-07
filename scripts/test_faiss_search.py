import argparse
from pathlib import Path

from app.core.config import get_settings
from app.services.embedder import DinoV2Embedder
from app.services.vector_store import FaissVectorSearch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test DINOv2 embedding and FAISS search.")
    parser.add_argument("--image", required=True, help="Query muzzle crop image path.")
    parser.add_argument("--top-k", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()

    embedder = DinoV2Embedder(settings.dino_model_name)
    vector_search = FaissVectorSearch(settings.faiss_index_path, settings.faiss_ids_path)

    embedding = embedder.embed(Path(args.image))
    results = vector_search.search(embedding, top_k=args.top_k or settings.faiss_top_k)

    print("Top matches:")
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. cow_id={result.cow_id}, score={result.score:.6f}")


if __name__ == "__main__":
    main()
