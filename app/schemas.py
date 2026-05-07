from pydantic import BaseModel, Field


class Point(BaseModel):
    x: float
    y: float


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    points: list[Point] = Field(
        default_factory=list,
        description="Four OBB corner points when using YOLO OBB.",
    )


class CowMatch(BaseModel):
    cow_id: int
    score: float = Field(description="Cosine similarity score. Higher is more similar.")
    cow_code: str | None = None
    breed: str | None = None
    birth_date: str | None = None
    owner_name: str | None = None


class IdentifyResponse(BaseModel):
    request_image_path: str
    crop_path: str
    bbox: BoundingBox
    matches: list[CowMatch]
