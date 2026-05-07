from pathlib import Path

from ultralytics import YOLO

from app.schemas import BoundingBox, Point


class MuzzleDetector:
    def __init__(self, model_path: Path, confidence: float) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO model file not found: {model_path}")
        self.model = YOLO(str(model_path))
        self.confidence = confidence

    def detect(self, image_path: Path) -> BoundingBox:
        results = self.model.predict(
            source=str(image_path),
            conf=self.confidence,
            verbose=False,
        )
        obb = results[0].obb
        if obb is None or len(obb) == 0:
            raise ValueError("No muzzle region detected.")

        best_index = int(obb.conf.argmax().item())
        points = obb.xyxyxyxy[best_index].reshape(4, 2).tolist()
        conf = float(obb.conf[best_index].item())
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]

        return BoundingBox(
            x1=min(xs),
            y1=min(ys),
            x2=max(xs),
            y2=max(ys),
            confidence=conf,
            points=[Point(x=float(x), y=float(y)) for x, y in points],
        )
