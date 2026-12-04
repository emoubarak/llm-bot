"""People's reference photos, and the caption laid on a meme.

The owner gives the bot one photo per person ("c'est Karim", with a photo). generate_image then uses it as a
reference when that person is named, so a meme about a friend has their face without anyone digging the photo up
again (owner, 2026-12-04). The photo is copied out of the attachments: those are deleted after
ATTACHMENT_RETENTION_DAYS, and when their author deletes the message.

The caption is drawn in code, not asked of the image model: a model misspells the text it draws."""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

FONT = Path(__file__).parent / "fonts" / "Anton-Regular.ttf"
CAPTION_CHARS = 80


def faces_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "people"


def save_face(data_dir: Path, key: str, data: bytes, content_type: str) -> Path:
    folder = faces_dir(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    ext = {"image/png": "png", "image/webp": "webp", "image/gif": "gif"}.get(content_type, "jpg")
    stem = hashlib.sha1(key.encode()).hexdigest()[:16]
    for old in folder.glob(stem + ".*"):
        old.unlink(missing_ok=True)
    path = folder / f"{stem}.{ext}"
    path.write_bytes(data)
    return path


def clean_caption(text) -> str:
    """The caption as the font can draw it: Anton has Latin letters, digits and punctuation, no emoji (drawn as
    empty boxes)."""
    import unicodedata
    keep = [ch for ch in str(text or "") if ch.isspace() or (ord(ch) < 0x2100 and unicodedata.category(ch)[0] in "LNPZ")
            or ch in "€’«»"]
    return " ".join("".join(keep).split())


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and draw.textlength(lines[-1] + " " + word, font=font) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def caption(data: bytes, top: str = "", bottom: str = "") -> tuple[bytes, str]:
    """The classic meme caption: white capitals, black outline, at the top and the bottom. Returns JPEG."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    margin = max(4, w // 25)
    for text, at_top in ((top, True), (bottom, False)):
        text = clean_caption(text).upper()
        if not text:
            continue
        size = max(10, h // 9)
        while True:
            font = ImageFont.truetype(str(FONT), size)
            lines = _wrap(draw, text, font, w - 2 * margin)
            line_h = int(size * 1.15)
            fits = all(draw.textlength(l, font=font) <= w - 2 * margin for l in lines)
            if fits and line_h * len(lines) <= h * 0.3 or size <= 10:
                break
            size = int(size * 0.9)
        stroke = max(1, size // 14)
        y = margin if at_top else h - margin - line_h * len(lines)
        for line in lines:
            x = (w - draw.textlength(line, font=font)) / 2
            draw.text((x, y), line, font=font, fill="white", stroke_width=stroke, stroke_fill="black")
            y += line_h
    out = io.BytesIO()
    img.save(out, "JPEG", quality=92)
    return out.getvalue(), "image/jpeg"


async def add_caption(data: bytes, top: str = "", bottom: str = "") -> tuple[bytes, str] | None:
    try:
        return await asyncio.to_thread(caption, data, top, bottom)
    except Exception:
        logger.exception("caption failed")
        return None
