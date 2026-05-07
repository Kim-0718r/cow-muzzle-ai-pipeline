from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.core.config import get_settings
from app.db import Database
from app.pipeline import IdentificationPipeline
from app.schemas import IdentifyResponse
from app.services.cropper import MuzzleCropper
from app.services.detector import MuzzleDetector
from app.services.embedder import DinoV2Embedder
from app.services.storage import ImageStorage
from app.services.vector_store import FaissVectorSearch


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    database = Database(settings.database_url)
    database.open()

    storage = ImageStorage(settings.upload_dir, settings.crop_dir)
    app.state.pipeline = IdentificationPipeline(
        storage=storage,
        detector=MuzzleDetector(settings.yolo_model_path, settings.yolo_confidence),
        cropper=MuzzleCropper(),
        embedder=DinoV2Embedder(settings.dino_model_name),
        vector_search=FaissVectorSearch(settings.faiss_index_path, settings.faiss_ids_path),
        database=database,
        top_k=settings.faiss_top_k,
    )

    try:
        yield
    finally:
        database.close()


app = FastAPI(title=get_settings().app_name, lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/identify", response_model=IdentifyResponse)
async def identify(file: UploadFile = File(...)) -> IdentifyResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported.")

    pipeline: IdentificationPipeline = app.state.pipeline
    image_path = await pipeline.storage.save_upload(file)

    try:
        return pipeline.identify(image_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
