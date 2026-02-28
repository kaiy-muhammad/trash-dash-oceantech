"""
model.py — Plastic detection via Roboflow serverless API.

Public contract (keep this stable so app.py never needs to change):
    detect_plastic(image, api_key, chunk_size, progress_callback, tile_callback) -> mask

    Input:  image             np.ndarray  (H, W, 3) uint8 RGB
            api_key           str         Roboflow API key
            chunk_size        int         tile side-length in pixels (default 1000)
            progress_callback callable    optional fn(float 0‥1) called after each chunk
            tile_callback     callable    optional fn(x0, y0, x1, y1, preds) called after
                                          each chunk; preds have bbox coords already scaled
                                          back to original image pixel space

    Output: mask              np.ndarray  (H, W) uint8, 1 = plastic, 0 = background

Bounding boxes from the API are painted as filled rectangles into the mask so
downstream area / mass maths in app.py stay unchanged.
"""

import io

import numpy as np
import requests
from PIL import Image

_API_URL = "https://serverless.roboflow.com/marine-debris-yolo-shuft/1"
_THUMB_MAX = 800   # Roboflow recommended max side-length


def detect_plastic(
    image: np.ndarray,
    api_key: str,
    chunk_size: int = 1000,
    progress_callback=None,
    tile_callback=None,
) -> np.ndarray:
    """
    Tile *image* into chunks, run inference on each via the Roboflow API,
    and return a binary mask with detected plastic regions filled in.
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pil_img = Image.fromarray(image)

    ys = list(range(0, h, chunk_size))
    xs = list(range(0, w, chunk_size))
    total = len(ys) * len(xs)
    done = 0

    for y in ys:
        for x in xs:
            x1 = min(x + chunk_size, w)
            y1 = min(y + chunk_size, h)
            chunk = pil_img.crop((x, y, x1, y1))

            # Thumbnail to API-friendly size; track scale to undo later
            orig_w = chunk.width
            thumb = chunk.copy()
            thumb.thumbnail((_THUMB_MAX, _THUMB_MAX))
            scale = thumb.width / orig_w   # < 1 when downscaled

            result = _call_api(thumb, api_key)

            # Scale all predictions back to original image pixel space once,
            # then reuse for both the mask and the tile_callback.
            scaled_preds = []
            for pred in result.get("predictions", []):
                bx = pred["x"] / scale
                by = pred["y"] / scale
                bw = pred["width"] / scale
                bh = pred["height"] / scale

                gx0 = max(0, int(x + bx - bw / 2))
                gy0 = max(0, int(y + by - bh / 2))
                gx1 = min(w, int(x + bx + bw / 2))
                gy1 = min(h, int(y + by + bh / 2))

                mask[gy0:gy1, gx0:gx1] = 1
                scaled_preds.append({**pred, "x": x + bx, "y": y + by, "width": bw, "height": bh})

            if tile_callback:
                tile_callback(x, y, x1, y1, scaled_preds)

            done += 1
            if progress_callback:
                progress_callback(done / total)

    return mask


def _call_api(chunk: Image.Image, api_key: str) -> dict:
    buf = io.BytesIO()
    chunk.save(buf, format="JPEG", quality=80)
    buf.seek(0)
    response = requests.post(
        _API_URL,
        params={"api_key": api_key},
        files={"file": ("img.jpg", buf, "image/jpeg")},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()
