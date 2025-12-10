# Local OCR Text Extraction (Alphanumeric) - Flask API

This project provides a local-only OCR service that extracts alphanumeric text from images using open-source OCR engines. It ships with Tesseract as the default backend and supports optional EasyOCR and PaddleOCR backends.

## Features
- Flask API endpoint: `POST /extract-text` (multipart form upload)
- Default backend: Tesseract (pytesseract)
- Optional backends: EasyOCR, PaddleOCR (install only if needed)
- Image preprocessing pipeline (grayscale, contrast, threshold, denoise, deskew, resize)
- Language selection (default `eng`)
- Optional character whitelist (e.g., restrict to A-Z, a-z, 0-9)
- Everything runs locally; no cloud dependencies

---

## Project Structure

```
text-read/
├─ app/
│  ├─ __init__.py
│  ├─ server.py                # Flask app and /extract-text endpoint
│  └─ ocr/
│     ├─ __init__.py
│     ├─ engine.py             # OCR engine wrapper (Tesseract/EasyOCR/PaddleOCR)
│     └─ preprocess.py         # Image preprocessing utilities
├─ requirements.txt
└─ README.md
```

---

## Installation

1) Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

2) Install the Tesseract binary

- macOS (Homebrew / Apple Silicon default path):

```bash
brew install tesseract
which tesseract  # typically /opt/homebrew/bin/tesseract
```

- Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
which tesseract  # typically /usr/bin/tesseract
```

- Windows (Chocolatey):

```bash
choco install tesseract
```

If Tesseract is not on your PATH or you used a non-default installation, set the path for the app:

```bash
# macOS Homebrew (Apple Silicon)
export TESSERACT_CMD=/opt/homebrew/bin/tesseract

# macOS Intel Homebrew
export TESSERACT_CMD=/usr/local/bin/tesseract

# Ubuntu/Debian
export TESSERACT_CMD=/usr/bin/tesseract
```

3) Optional: Install other OCR backends

Only if you intend to use them:

```bash
pip install easyocr

# CPU-only Paddle (Linux/macOS)
pip install "paddlepaddle>=2.6.0" paddleocr
```

Notes:
- PaddleOCR with GPU requires a CUDA-matching `paddlepaddle-gpu` build; see Paddle docs.
- EasyOCR and PaddleOCR models will be downloaded locally on first use.

---

## Running the API

```bash
# Inside the project root and with the virtualenv activated
export FLASK_APP=app.server:app
flask run --host 127.0.0.1 --port 5000
```

Or use the built-in runner:

```bash
python -m app.server
```

Environment variables (optional):
- `OCR_BACKEND` (`tesseract` | `easyocr` | `paddle`) – default: `tesseract`
- `OCR_LANG` – default: `eng`
- `TESSERACT_CMD` – absolute path to the `tesseract` binary if not on PATH
- `FLASK_HOST`, `FLASK_PORT`, `FLASK_DEBUG` – server parameters

---

## API Usage

Endpoint:
- `POST /extract-text`

Content type:
- `multipart/form-data`

Fields:
- `image` (file, required): PNG/JPEG
- `backend` (string, optional): `tesseract` | `easyocr` | `paddle`
- `lang` (string, optional): OCR language code (default `eng`)
- `whitelist` (string, optional): Restrict recognized characters, e.g. `A-Za-z0-9`
- `preprocess` (string, optional): Comma-separated steps. Supported:
  - `grayscale`
  - `contrast` or `contrast=1.8`
  - `threshold` (alias `binarize`)
  - `denoise`
  - `deskew`
  - `resize` or `resize=2.0`

Example with `curl`:

```bash
curl -X POST http://127.0.0.1:5000/extract-text \
  -F "image=@/path/to/your/image.png" \
  -F "backend=tesseract" \
  -F "lang=eng" \
  -F "whitelist=A-Za-z0-9" \
  -F "preprocess=grayscale,contrast=1.6,threshold,denoise"
```

Example JSON response:

```json
{
  "text": "ABC12345",
  "backend": "tesseract",
  "language": "eng",
  "preprocess": ["grayscale", "contrast=1.6", "threshold", "denoise"],
  "timings": {"preprocess_ms": 12, "ocr_ms": 48, "total_ms": 62}
}
```

---

## Tips for Accuracy (Alphanumeric)

- Increase DPI: upscale the image (`resize=2.0`) before OCR for small text.
- Binarize and denoise: `threshold, denoise` often helps on low-contrast scans.
- Contrast: `contrast=1.5`–`2.0` improves character separation.
- Deskew: `deskew` if the text lines are tilted.
- Language packs: ensure the correct language is installed for Tesseract.
- Whitelist: restrict characters to alphanumerics with `whitelist=A-Za-z0-9`.
- Page segmentation mode (PSM): code defaults to `--psm 6` for uniform blocks; try `--psm 7` for single lines by editing the Tesseract config in `app/ocr/engine.py`.

---

## Fine-tuning / Custom Training

### Tesseract (recommended for alphanumeric)

High-level steps (see Tesseract docs for details):
1. Install `tesstrain` and Tesseract development tools.
2. Collect training images and create corresponding ground-truth `.gt.txt` files.
3. Generate training data (box files, lstm files).
4. Train or fine-tune a language model (e.g., `eng`) using `tesstrain`.
5. Produce a `.traineddata` file and place it in your Tesseract `tessdata` directory.
6. Use your custom language code via request `lang=<your_lang>` or set `OCR_LANG`.

References:
- Tesseract training docs: `https://tesseract-ocr.github.io/tessdoc/`
- Tesstrain repo: `https://github.com/tesseract-ocr/tesstrain`

### EasyOCR

EasyOCR supports training custom recognition models:
1. Prepare labeled datasets (images + text labels).
2. Choose or create a model architecture and config.
3. Train with EasyOCR tooling until convergence.
4. Point the reader to your custom model weights.

Docs: `https://www.jaided.ai/easyocr/`

### PaddleOCR

PaddleOCR provides end-to-end pipelines for detection and recognition:
1. Select recognition model (e.g., `rec_en`).
2. Prepare datasets in PaddleOCR format.
3. Train detection and/or recognition with provided configs.
4. Use the generated inference model in the API.

Docs: `https://github.com/PaddlePaddle/PaddleOCR`

---

## Notes
- By default, the project uses Tesseract; it requires the Tesseract binary installed locally.
- EasyOCR and PaddleOCR are optional; enable them only if needed.
- This API is intended for local use; do not expose it publicly without appropriate security measures.

---

## Development

Run with live reload:
```bash
export FLASK_APP=app.server:app
export FLASK_DEBUG=1
flask run
```

Run a quick test:
```bash
python - <<'PY'
from PIL import Image, ImageDraw, ImageFont
im = Image.new("RGB", (400, 120), "white")
draw = ImageDraw.Draw(im)
draw.text((20, 40), "ABC123", fill="black")
im.save("sample.png")
print("Wrote sample.png")
PY

curl -X POST http://127.0.0.1:5000/extract-text \
  -F "image=@sample.png" \
  -F "whitelist=A-Za-z0-9" \
  -F "preprocess=threshold"
```


