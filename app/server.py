import io
import os
import time
from typing import List, Optional, Tuple

from flask import Flask, jsonify, request
from PIL import Image

from app.ocr.engine import OCREngine
from app.ocr.preprocess import apply_preprocess_pipeline


app = Flask(__name__)


def _load_image_from_request() -> Tuple[Optional[Image.Image], Optional[str]]:
    if "image" not in request.files:
        return None, "Missing file field 'image'"
    file = request.files["image"]
    if file.filename == "":
        return None, "Empty filename"
    content = file.read()
    if not content:
        return None, "Empty file content"
    try:
        image = Image.open(io.BytesIO(content))
        image = image.convert("RGB")
        return image, None
    except Exception:
        return None, "Invalid image. Expected PNG or JPEG"


@app.post("/extract-text")
def extract_text():
    start_time = time.time()
    image, err = _load_image_from_request()
    if err:
        return jsonify({"error": err}), 400

    backend = (request.form.get("backend") or os.getenv("OCR_BACKEND") or "tesseract").lower()
    language = (request.form.get("lang") or os.getenv("OCR_LANG") or "eng").lower()
    whitelist = request.form.get("whitelist")  # Optional whitelist for OCR (e.g., A-Za-z0-9)

    preprocess_spec = request.form.get("preprocess", "").strip()
    preprocess_steps: List[str] = [s.strip() for s in preprocess_spec.split(",") if s.strip()] if preprocess_spec else []

    preprocess_started = time.time()
    if preprocess_steps:
        image = apply_preprocess_pipeline(image, preprocess_steps)
    preprocess_ms = int((time.time() - preprocess_started) * 1000)

    engine = OCREngine(
        backend=backend,
        language=language,
        tesseract_cmd=os.getenv("TESSERACT_CMD") or None,
    )

    ocr_started = time.time()
    try:
        text = engine.extract_text(image, whitelist=whitelist)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"OCR failed: {e}"}), 500
    ocr_ms = int((time.time() - ocr_started) * 1000)

    total_ms = int((time.time() - start_time) * 1000)
    return jsonify(
        {
            "text": text,
            "backend": engine.backend_name,
            "language": language,
            "preprocess": preprocess_steps,
            "timings": {"preprocess_ms": preprocess_ms, "ocr_ms": ocr_ms, "total_ms": total_ms},
        }
    )


if __name__ == "__main__":
    # For local development. In production, use a WSGI server (e.g., gunicorn).
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)


