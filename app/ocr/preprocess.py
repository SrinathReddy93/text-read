from typing import Iterable, List

import cv2
import numpy as np
from PIL import Image, ImageEnhance


def _to_cv(image: Image.Image) -> np.ndarray:
    arr = np.array(image)
    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


def _to_pil(arr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def to_grayscale(image: Image.Image) -> Image.Image:
    return image.convert("L").convert("RGB")


def increase_contrast(image: Image.Image, factor: float = 1.5) -> Image.Image:
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)


def threshold(image: Image.Image) -> Image.Image:
    cv_img = _to_cv(image)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_bgr = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
    return _to_pil(th_bgr)


def denoise(image: Image.Image, ksize: int = 3) -> Image.Image:
    cv_img = _to_cv(image)
    den = cv2.medianBlur(cv_img, ksize)
    return _to_pil(den)


def resize(image: Image.Image, scale: float = 1.5) -> Image.Image:
    w, h = image.size
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return image.resize((new_w, new_h), Image.LANCZOS)


def deskew(image: Image.Image) -> Image.Image:
    cv_img = _to_cv(image)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if coords.size == 0:
        return image
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = cv_img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(cv_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return _to_pil(rotated)


def apply_preprocess_pipeline(image: Image.Image, steps: Iterable[str]) -> Image.Image:
    current = image
    normalized_steps: List[str] = [s.lower() for s in steps]
    for step in normalized_steps:
        if step == "grayscale":
            current = to_grayscale(current)
        elif step.startswith("contrast"):
            # e.g., contrast or contrast=1.8
            parts = step.split("=", 1)
            factor = float(parts[1]) if len(parts) == 2 else 1.5
            current = increase_contrast(current, factor=factor)
        elif step in ("binarize", "threshold"):
            current = threshold(current)
        elif step.startswith("resize"):
            # e.g., resize=2.0
            parts = step.split("=", 1)
            scale = float(parts[1]) if len(parts) == 2 else 1.5
            current = resize(current, scale=scale)
        elif step == "denoise":
            current = denoise(current)
        elif step == "deskew":
            current = deskew(current)
        else:
            # Unknown step is ignored to keep endpoint robust
            continue
    return current


