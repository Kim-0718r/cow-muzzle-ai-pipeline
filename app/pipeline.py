from pathlib import Path

from app.db import Database
from app.schemas import CowMatch, IdentifyResponse
from app.services.cropper import MuzzleCropper
from app.services.detector import MuzzleDetector
from app.services.embedder import DinoV2Embedder
from app.services.storage import ImageStorage
from app.services.vector_store import FaissVectorSearch


class IdentificationPipeline:
    def __init__(
        self,
        storage: ImageStorage,
        detector: MuzzleDetector,
        cropper: MuzzleCropper,
        embedder: DinoV2Embedder,
        vector_search: FaissVectorSearch,
        database: Database,
        top_k: int,
    ) -> None:
        self.storage = storage
        self.detector = detector
        self.cropper = cropper
        self.embedder = embedder
        self.vector_search = vector_search
        self.database = database
        self.top_k = top_k

    def identify(self, image_path: Path) -> IdentifyResponse:
        bbox = self.detector.detect(image_path)
        crop_path = self.cropper.crop(
            image_path=image_path,
            bbox=bbox,
            output_path=self.storage.new_crop_path(image_path),
        )
        embedding = self.embedder.embed(crop_path)
        search_results = self.vector_search.search(embedding, top_k=self.top_k)

        cow_ids = [result.cow_id for result in search_results]
        cow_map = self.database.fetch_cows_by_ids(cow_ids)

        matches: list[CowMatch] = []
        for result in search_results:
            cow = cow_map.get(result.cow_id, {})
            birth_date = cow.get("birth_date")
            matches.append(
                CowMatch(
                    cow_id=result.cow_id,
                    score=result.score,
                    cow_code=cow.get("cow_code"),
                    breed=cow.get("breed"),
                    birth_date=str(birth_date) if birth_date else None,
                    owner_name=cow.get("owner_name"),
                )
            )

        top = matches[0] if matches else None
        self.database.insert_identification_log(
            request_image_path=str(image_path),
            crop_path=str(crop_path),
            top_cow_id=top.cow_id if top else None,
            top_score=top.score if top else None,
        )

        return IdentifyResponse(
            request_image_path=str(image_path),
            crop_path=str(crop_path),
            bbox=bbox,
            matches=matches,
        )
