import os
from dataclasses import dataclass
from typing import Optional

from PIL import Image


def _normalize_language_for_easyocr(language: str) -> str:
    if language in ("en", "eng"):
        return "en"
    # Fallback: best-effort mapping by stripping to 2 letters
    return language[:2]


def _normalize_language_for_tesseract(language: str) -> str:
    return language or "eng"


def _normalize_language_for_paddle(language: str) -> str:
    if language in ("en", "eng"):
        return "en"
    return language[:2]


@dataclass
class OCREngine:
    backend: str = "tesseract"
    language: str = "eng"
    tesseract_cmd: Optional[str] = None

    def __post_init__(self):
        self.backend_name = self.backend.lower()
        if self.backend_name not in ("tesseract", "easyocr", "paddle"):
            raise ValueError(f"Unsupported backend '{self.backend}'. Use 'tesseract', 'easyocr', or 'paddle'.")
        if self.backend_name == "tesseract":
            self._setup_tesseract()
        elif self.backend_name == "easyocr":
            self._setup_easyocr()
        elif self.backend_name == "paddle":
            self._setup_paddle()

    # --- Tesseract ---
    def _setup_tesseract(self):
        try:
            import pytesseract  # noqa: F401
            from pytesseract import pytesseract as pyt
        except Exception as e:
            raise ValueError(f"pytesseract not available: {e}")
        if self.tesseract_cmd:
            pyt.tesseract_cmd = self.tesseract_cmd
        elif os.getenv("TESSERACT_CMD"):
            pyt.tesseract_cmd = os.getenv("TESSERACT_CMD", "")
        self._tesseract = True

    # --- EasyOCR ---
    def _setup_easyocr(self):
        try:
            import easyocr  # noqa: F401
        except Exception as e:
            raise ValueError(f"easyocr not available: {e}")
        self._easyocr_reader = None

    # --- PaddleOCR ---
    def _setup_paddle(self):
        try:
            from paddleocr import PaddleOCR  # noqa: F401
        except Exception as e:
            raise ValueError(f"paddleocr not available: {e}")
        self._paddle_ocr = None

    def extract_text(self, image: Image.Image, whitelist: Optional[str] = None) -> str:
        if self.backend_name == "tesseract":
            return self._extract_with_tesseract(image, whitelist)
        if self.backend_name == "easyocr":
            return self._extract_with_easyocr(image)
        if self.backend_name == "paddle":
            return self._extract_with_paddle(image)
        raise ValueError(f"Unsupported backend '{self.backend_name}'")

    # --- Implementations ---
    def _extract_with_tesseract(self, image: Image.Image, whitelist: Optional[str]) -> str:
        import pytesseract

        lang = _normalize_language_for_tesseract(self.language)
        config_parts = []
        # Speed/accuracy tradeoff: LSTM engine only
        config_parts.append("--oem 1")
        config_parts.append("--psm 6")  # Assume a uniform block of text
        if whitelist:
            config_parts.append(f"-c tessedit_char_whitelist={whitelist}")
        config = " ".join(config_parts)
        text = pytesseract.image_to_string(image, lang=lang, config=config)
        return text.strip()

    def _extract_with_easyocr(self, image: Image.Image) -> str:
        import easyocr
        import numpy as np

        if self._easyocr_reader is None:
            lang = _normalize_language_for_easyocr(self.language)
            self._easyocr_reader = easyocr.Reader([lang], gpu=False)
        np_img = np.array(image)
        results = self._easyocr_reader.readtext(np_img, detail=1, paragraph=True)
        lines = []
        for item in results:
            # item: (bbox, text, confidence)
            lines.append(item[1])
        return "\n".join(lines).strip()

    def _extract_with_paddle(self, image: Image.Image) -> str:
        from paddleocr import PaddleOCR
        import numpy as np

        if self._paddle_ocr is None:
            lang = _normalize_language_for_paddle(self.language)
            # Use detection+recognition; enable angle classification.
            self._paddle_ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
        np_img = np.array(image)
        result = self._paddle_ocr.ocr(np_img, cls=True)
        lines = []
        for page in result:
            for line in page:
                text = line[1][0]
                lines.append(text)
        return "\n".join(lines).strip()


