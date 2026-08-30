import numpy as np
from PIL import Image
from typing import Tuple
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger("VisionPreprocessing")

class ImagePreprocessor:
    """Loads, resizes, normalizes, and pre-processes machine component inspection images."""

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size

    def load_and_preprocess_image(self, image_path: Path) -> np.ndarray:
        """Loads image file, resizes to target_size, normalizes pixel values to [0, 1]."""
        if isinstance(image_path, str):
            image_path = Path(image_path)
            
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found at {image_path}")

        img = Image.open(image_path).convert("RGB")
        img = img.resize(self.target_size)
        img_array = np.array(img, dtype=np.float32) / 255.0
        return img_array

    def preprocess_pil_image(self, img: Image.Image) -> np.ndarray:
        """Resizes and normalizes an uploaded PIL Image object."""
        img = img.convert("RGB").resize(self.target_size)
        img_array = np.array(img, dtype=np.float32) / 255.0
        return img_array
