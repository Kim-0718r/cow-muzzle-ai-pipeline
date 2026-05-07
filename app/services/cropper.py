from pathlib import Path
from math import hypot

from PIL import Image

from app.schemas import BoundingBox, Point


class MuzzleCropper:
    def crop(self, image_path: Path, bbox: BoundingBox, output_path: Path) -> Path:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if len(bbox.points) == 4:
                self._crop_obb(image, bbox.points, output_path)
                return output_path

            width, height = image.size
            box = (
                max(0, int(bbox.x1)),
                max(0, int(bbox.y1)),
                min(width, int(bbox.x2)),
                min(height, int(bbox.y2)),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"Invalid crop box: {box}")
            image.crop(box).save(output_path, quality=95)
        return output_path

    def _crop_obb(self, image: Image.Image, points: list[Point], output_path: Path) -> None:
        ordered = self._order_points(points)
        top_left, top_right, bottom_right, bottom_left = ordered

        crop_width = int(
            max(
                hypot(top_right.x - top_left.x, top_right.y - top_left.y),
                hypot(bottom_right.x - bottom_left.x, bottom_right.y - bottom_left.y),
            )
        )
        crop_height = int(
            max(
                hypot(bottom_left.x - top_left.x, bottom_left.y - top_left.y),
                hypot(bottom_right.x - top_right.x, bottom_right.y - top_right.y),
            )
        )
        if crop_width <= 0 or crop_height <= 0:
            raise ValueError("Invalid OBB crop size.")

        quad = (
            top_left.x,
            top_left.y,
            bottom_left.x,
            bottom_left.y,
            bottom_right.x,
            bottom_right.y,
            top_right.x,
            top_right.y,
        )
        crop = image.transform(
            (crop_width, crop_height),
            Image.Transform.QUAD,
            quad,
            resample=Image.Resampling.BICUBIC,
        )
        crop.save(output_path, quality=95)

    def _order_points(self, points: list[Point]) -> tuple[Point, Point, Point, Point]:
        # Normalize arbitrary OBB point order to top-left, top-right, bottom-right, bottom-left.
        top_left = min(points, key=lambda point: point.x + point.y)
        bottom_right = max(points, key=lambda point: point.x + point.y)
        top_right = min(points, key=lambda point: point.y - point.x)
        bottom_left = max(points, key=lambda point: point.y - point.x)
        return top_left, top_right, bottom_right, bottom_left
