from pathlib import Path

import faiss
import numpy as np


class FaissSearchResult:
    def __init__(self, cow_id: int, score: float) -> None:
        self.cow_id = cow_id
        self.score = score


class FaissVectorSearch:
    def __init__(self, index_path: Path, ids_path: Path) -> None:
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index file not found: {index_path}")
        if not ids_path.exists():
            raise FileNotFoundError(f"FAISS cow id file not found: {ids_path}")

        self.index = faiss.read_index(str(index_path))
        self.cow_ids = np.load(ids_path)

        if self.index.ntotal != len(self.cow_ids):
            raise ValueError(
                f"FAISS index count({self.index.ntotal}) != cow id count({len(self.cow_ids)})"
            )

    def search(self, embedding: np.ndarray, top_k: int) -> list[FaissSearchResult]:
        scores, indices = self.index.search(embedding.astype("float32"), top_k)
        results: list[FaissSearchResult] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            results.append(
                FaissSearchResult(cow_id=int(self.cow_ids[index]), score=float(score))
            )
        return results
