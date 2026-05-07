from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "cow-muzzle-ai"
    upload_dir: Path = Path("./data/uploads")
    crop_dir: Path = Path("./data/crops")

    yolo_model_path: Path = Path("./runs/muzzle/yolov8m_obb/weights/best.pt")
    yolo_confidence: float = 0.25

    dino_model_name: str = "dinov2_vitb14"

    faiss_index_path: Path = Path("./data/faiss/cow_muzzle.index")
    faiss_ids_path: Path = Path("./data/faiss/cow_ids.npy")
    faiss_top_k: int = 5

    database_url: str = "postgresql://postgres:postgres@localhost:5432/cowdb"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
