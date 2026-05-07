from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile


class ImageStorage:
    def __init__(self, upload_dir: Path, crop_dir: Path) -> None:
        self.upload_dir = upload_dir
        self.crop_dir = crop_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.crop_dir.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, file: UploadFile) -> Path:
        suffix = Path(file.filename or "").suffix.lower() or ".jpg"
        target = self.upload_dir / f"{uuid4().hex}{suffix}"
        content = await file.read()
        target.write_bytes(content)
        return target

    def new_crop_path(self, source_path: Path) -> Path:
        return self.crop_dir / f"{source_path.stem}_muzzle.jpg"
