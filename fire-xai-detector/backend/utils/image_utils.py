import base64
import io
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ── Raw bytes read ─────────────────────────────────────────────────────────────
def read_image_bytes(data: bytes) -> tuple[np.ndarray, bytes]:
    """
    Returns:
      img_bgr  — OpenCV BGR numpy array for model inference
      raw_bytes — original upload bytes untouched (for lossless original display)
    """
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Supported: JPEG, PNG, BMP, WEBP.")
    return img, data


def read_image_from_bytes(data: bytes) -> np.ndarray:
    """Legacy: returns only BGR array."""
    img, _ = read_image_bytes(data)
    return img


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def encode_image_base64(img: np.ndarray) -> str:
    """
    Encode BGR numpy → PNG base64 (lossless, no quality loss).
    PNG is larger than JPEG but pixel-perfect.
    """
    success, buf = cv2.imencode(".png", img)
    if not success:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buf).decode("utf-8")


def encode_raw_base64(raw_bytes: bytes) -> str:
    """Encode original upload bytes as-is — zero re-encoding loss."""
    return base64.b64encode(raw_bytes).decode("utf-8")


def encode_pil_base64(pil_img: Image.Image) -> str:
    """Encode PIL image → PNG base64 (lossless)."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def save_image(img: np.ndarray, directory: str, prefix: str = "img") -> str:
    Path(directory).mkdir(parents=True, exist_ok=True)
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    path = Path(directory) / filename
    cv2.imwrite(str(path), img)
    return filename


# ── Color palette ──────────────────────────────────────────────────────────────
_COLORS = {
    "fire":    (220,  50,  50),
    "smoke":   ( 70, 130, 200),
    "default": ( 40, 190,  80),
}

def _get_color(label: str, source: str) -> tuple:
    return _COLORS.get(label.lower(), _COLORS["default"])


def _try_load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_boxes_pil(img_bgr: np.ndarray, boxes: list[dict]) -> Image.Image:
    """
    Draw high-quality bounding boxes using PIL on the full-resolution image.
    Returns a PIL Image (RGBA → converted to RGB PNG for encoding).

    - No resize at any point
    - PIL anti-aliased drawing
    - Rounded label background with semi-transparent box fill
    - Label flips inside box if near top edge
    - Font and thickness scale with image size
    """
    # BGR numpy → PIL RGB
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")
    W, H = base.size

    if not boxes:
        return base.convert("RGB")

    # Scale with image size
    long_side  = max(W, H)
    scale      = long_side / 900.0
    box_thick  = max(2, int(3 * scale))
    font_size  = max(13, int(17 * scale))
    pad        = max(5, int(7 * scale))
    radius     = max(4, int(5 * scale))

    font = _try_load_font(font_size)

    # We draw on a fresh RGBA overlay per box, composite, then add text
    for box in boxes:
        label  = box.get("label", "unknown")
        conf   = box.get("confidence", 0.0)
        source = box.get("source", "")

        x1 = max(0, int(box["x1"]))
        y1 = max(0, int(box["y1"]))
        x2 = min(W - 1, int(box["x2"]))
        y2 = min(H - 1, int(box["y2"]))

        r, g, b  = _get_color(label, source)
        solid    = (r, g, b, 255)
        box_fill = (r, g, b, 35)    # very light fill inside bbox

        # ── Draw bbox on overlay ─────────────────────────────────────────
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
        dov = ImageDraw.Draw(ov)
        dov.rectangle([x1, y1, x2, y2], outline=solid, width=box_thick, fill=box_fill)
        base = Image.alpha_composite(base, ov)

        # ── Label background ──────────────────────────────────────────────
        text = f" {label.upper()}  {conf * 100:.1f}% "
        bb   = font.getbbox(text)
        tw   = bb[2] - bb[0]
        th   = bb[3] - bb[1]
        lh   = th + pad * 2

        # Place above box; if not enough space, place inside top of box
        if y1 - lh >= 0:
            bg_y1, bg_y2 = y1 - lh, y1
            txt_y        = bg_y1 + pad - bb[1]
        else:
            bg_y1, bg_y2 = y1, y1 + lh
            txt_y        = bg_y1 + pad - bb[1]

        bg_x1 = x1
        bg_x2 = min(x1 + tw, W - 1)

        lv = Image.new("RGBA", base.size, (0, 0, 0, 0))
        dlv = ImageDraw.Draw(lv)
        dlv.rounded_rectangle([bg_x1, bg_y1, bg_x2, bg_y2], radius=radius, fill=solid)
        base = Image.alpha_composite(base, lv)

        # ── White text on top ─────────────────────────────────────────────
        dtxt = ImageDraw.Draw(base)
        dtxt.text((bg_x1 - bb[0], txt_y), text, font=font, fill=(255, 255, 255, 255))

    return base.convert("RGB")


def draw_boxes(img_bgr: np.ndarray, boxes: list[dict]) -> np.ndarray:
    """
    Convenience wrapper — returns BGR numpy array.
    Used by backend routes that still need numpy output.
    """
    pil_out = draw_boxes_pil(img_bgr, boxes)
    rgb_arr = np.array(pil_out)
    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
