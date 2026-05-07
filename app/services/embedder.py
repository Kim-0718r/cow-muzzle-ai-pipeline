from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


class DinoV2Embedder:
    def __init__(self, model_name: str) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    @torch.inference_mode()
    def embed(self, image_path: Path) -> np.ndarray:
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        vector = self.model(tensor).detach().cpu().numpy().astype("float32")
        vector = vector.reshape(1, -1)
        norm = np.linalg.norm(vector, axis=1, keepdims=True)
        return vector / np.clip(norm, a_min=1e-12, a_max=None)
