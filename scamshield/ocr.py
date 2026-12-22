"""Read the message text out of a screenshot (SMS / WhatsApp).

Two engines:
  * Local OCR (RapidOCR, offline, models bundled with the package) - English and
    Roman Urdu (Latin script). Used by default.
  * Gemini vision - used when a Gemini API key is given; also reads Urdu script.
The extracted text is only an input: the ML model still makes the decision.
"""
import io
import logging
import os
import re
from functools import lru_cache

# chat-app clutter that is not part of the message itself
_NOISE = [
    re.compile(r"^\s*\d{1,2}[:.]\d{2}\s*(am|pm)?\s*[✓✔√]*\s*$", re.I),          # 10:42 PM
    re.compile(r"^\s*(today|yesterday|aaj|kal|read|delivered|seen|sent|online|typing\.*)\s*$", re.I),
    re.compile(r"^\s*last seen.*$", re.I),
    re.compile(r"^\s*\d{3,6}\s*$"),                                                 # SMS short codes (8877)
    re.compile(r"^\s*(\+?92|0)[\d\s-]{9,14}\s*$"),                                  # sender number only
    re.compile(r"^\s*\d{1,3}\s*%?\s*$"),                                            # battery / counters
    re.compile(r"^\s*(text message|sms|imessage|message|type a message|reply)\s*$", re.I),
]


def _clean(lines):
    out = [l.strip() for l in lines if l and l.strip() and not any(p.match(l) for p in _NOISE)]
    return " ".join(out).replace(" ,", ",").strip()


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR          # pip install rapidocr onnxruntime
    logging.disable(logging.INFO)          # silence model-loading logs
    try:
        eng = RapidOCR()
    finally:
        logging.disable(logging.NOTSET)
    logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    return eng


def local_available() -> bool:
    try:
        import rapidocr  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def ocr_local(image_bytes: bytes) -> str:
    import numpy as np
    from PIL import Image
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if max(img.size) > 2000:                       # phone screenshots can be huge
        img.thumbnail((2000, 2000))
    res = _engine()(np.array(img))
    lines = list(res.txts or []) if hasattr(res, "txts") else [r[1] for r in (res[0] or [])]
    return _clean(lines)


def ocr_gemini(image_bytes: bytes, mime: str, api_key: str) -> str:
    from google import genai
    from google.genai import types
    from .explain import DEFAULT_MODEL, FALLBACK_MODELS
    client = genai.Client(api_key=api_key)
    prompt = ("This is a screenshot of an SMS or chat message. Copy the text of the received message(s) "
              "exactly as written (English, Roman Urdu or Urdu script). Leave out times, sender names, "
              "phone status bar and app buttons. Output only the message text, nothing else.")
    last = None
    for model in [DEFAULT_MODEL, *[m for m in FALLBACK_MODELS if m != DEFAULT_MODEL]]:
        try:
            r = client.models.generate_content(
                model=model, contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime), prompt])
            return r.text.strip()
        except Exception as e:
            last = e
    raise RuntimeError(f"Gemini OCR failed: {last}")


def extract_text(image_bytes: bytes, mime: str = "image/png", api_key: str | None = None):
    """Returns (text, engine). engine is 'gemini', 'local' or 'none'."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if key:
        try:
            return ocr_gemini(image_bytes, mime, key), "gemini"
        except Exception as e:
            print("Gemini OCR unavailable, using local OCR:", e)
    if local_available():
        return ocr_local(image_bytes), "local"
    return "", "none"


if __name__ == "__main__":
    import sys
    p = sys.argv[1]
    print(extract_text(open(p, "rb").read()))
