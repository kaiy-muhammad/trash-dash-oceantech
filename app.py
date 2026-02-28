"""
app.py — Marine Debris Quantification
Streamlit front-end for detecting and measuring plastic debris in drone imagery.
"""

import io
import os

from dotenv import load_dotenv

load_dotenv()

import matplotlib.pyplot as plt
import requests
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from model import detect_plastic

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Marine Debris Quantification",
    page_icon="🌊",
    layout="wide",
)

st.title("TRASH DASH")
st.header("Marine Debris Quantification")
st.caption("Upload a drone image to detect and quantify marine plastic debris.")

# ---------------------------------------------------------------------------
# Sidebar — inputs
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Image")
    uploaded_file = st.file_uploader(
        "Drone image", type=["jpg", "jpeg", "png", "tiff", "tif"]
    )

    st.header("Survey Parameters")
    gsd = st.number_input(
        "GSD — ground sample distance (cm/pixel)",
        min_value=0.01,
        value=0.5,
        step=0.01,
        format="%.2f",
        help="How many centimetres on the ground each image pixel represents.",
    )
    altitude = st.number_input(
        "Drone altitude (m)",
        min_value=1.0,
        value=50.0,
        step=1.0,
        format="%.1f",
    )
    weight_per_cm2 = st.number_input(
        "Plastic surface density (g/cm²)",
        min_value=0.001,
        value=0.48,
        step=0.001,
        format="%.3f",
        help="Average mass of plastic per unit area — used to estimate total mass.",
    )

    st.header("Model")
    chunk_size = st.number_input(
        "Tile size (px)",
        min_value=200,
        max_value=4000,
        value=1000,
        step=100,
        help="Image is split into square tiles of this size before sending to the API.",
    )

    st.header("Visualisation")
    grid_size = st.slider(
        "Heatmap row height (px)",
        min_value=20,
        max_value=500,
        value=100,
        step=10,
        help="Height of each full-width density band. Smaller = more rows; larger = broader zones.",
    )
    overlay_alpha = st.slider(
        "Overlay opacity",
        min_value=0.1,
        max_value=1.0,
        value=0.55,
        step=0.05,
    )

    run = st.button("Detect Plastic", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_image(file_obj) -> np.ndarray:
    """Decode an uploaded file to an RGB numpy array.

    Uses PIL instead of cv2.imdecode to avoid the CV_IO_MAX_IMAGE_PIXELS
    ceiling introduced in OpenCV 4.13 — large drone TIFFs would otherwise
    trigger an assertion failure before any pixels are read.
    """
    try:
        image = Image.open(file_obj).convert("RGB")
    except Exception as e:
        raise ValueError(f"Could not decode image. Try a different file. ({e})")
    return np.asarray(image)


def density_grid(mask: np.ndarray, row_height: int) -> np.ndarray:
    """
    Return a 1-D array of plastic density values, one per full-width horizontal strip.
    Each value is the fraction of pixels in that strip that are plastic (0–1).
    """
    h = mask.shape[0]
    rows = max(1, h // row_height)
    grid = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        grid[r] = mask[r * row_height : (r + 1) * row_height, :].mean()
    return grid


def build_overlay(
    image: np.ndarray, mask: np.ndarray, row_height: int, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Blend a YlOrRd density heatmap onto the original image as full-width
    horizontal bands — one colour per strip so viewers can identify which
    zone of the beach/island to prioritise.

    Returns:
        overlay:  RGB uint8 image with heatmap blended in
        grid:     raw 1-D density array (one value per strip)
    """
    h, w = image.shape[:2]
    grid = density_grid(mask, row_height)

    # Map every row to its strip's density value; broadcast across all columns.
    row_idx = np.minimum(np.arange(h) // row_height, len(grid) - 1)
    density_full = np.tile(grid[row_idx, np.newaxis], (1, w))   # (h, w)

    # Normalise to [0, 1] for the colormap
    max_val = density_full.max()
    density_norm = density_full / max_val if max_val > 0 else density_full

    # Apply YlOrRd colormap → RGBA → RGB uint8
    cmap = plt.cm.YlOrRd
    heatmap_rgb = (cmap(density_norm)[:, :, :3] * 255).astype(np.uint8)

    # Only blend pixels that actually contain plastic
    plastic_pixels = density_full > 0
    overlay = image.copy()
    overlay[plastic_pixels] = (
        (1.0 - alpha) * image[plastic_pixels] + alpha * heatmap_rgb[plastic_pixels]
    ).astype(np.uint8)

    return overlay, grid


def image_to_png_bytes(rgb_array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

if uploaded_file is None:
    st.info("Upload a drone image in the sidebar, then click **Detect Plastic**.")
    st.stop()

# Preview the raw upload before analysis
uploaded_file.seek(0)
preview = load_image(uploaded_file)

if not run:
    st.image(preview, caption="Uploaded image — ready for analysis.", use_container_width=True)
    st.stop()

_API_KEY = os.environ["ROBOFLOW_API_KEY"]

# --- Run analysis -----------------------------------------------------------

uploaded_file.seek(0)
image = load_image(uploaded_file)

# --- Live results placeholder -----------------------------------------------

st.subheader("Results")
metrics_placeholder = st.empty()


def render_metrics(area_cm2, mass_g, plastic_px=None):
    a_m2 = area_cm2 / 10_000
    m_kg = mass_g / 1_000
    with metrics_placeholder.container():
        col1, col2 = st.columns(2)
        col1.metric("Plastic area", f"{a_m2:,.2f} m²")
        col2.metric("Estimated mass", f"{m_kg:,.3f} kg")
        if plastic_px is not None:
            st.caption(
                f"GSD: {gsd} cm/px · Altitude: {altitude} m · "
                f"Surface density: {weight_per_cm2} g/cm² · "
                f"Plastic pixels: {plastic_px:,}"
            )


render_metrics(0, 0)

# --- Live tile display — cap resolution so updates are fast over the websocket

_LIVE_MAX = 1200
_live_pil = Image.fromarray(image)
_live_scale = min(1.0, _LIVE_MAX / max(_live_pil.width, _live_pil.height))
_live_w = int(_live_pil.width * _live_scale)
_live_h = int(_live_pil.height * _live_scale)
_draw = ImageDraw.Draw(_live_pil)

tile_display = st.empty()
tile_display.image(
    _live_pil.resize((_live_w, _live_h)),
    caption="Scanning tiles…",
    use_container_width=True,
)
progress_bar = st.progress(0, text="Processing tiles…")

_running_area_cm2 = [0.0]


def _on_tile(x0, y0, x1, y1, preds):
    # Accumulate area from bbox dimensions (width × height in original px space)
    for pred in preds:
        _running_area_cm2[0] += pred["width"] * pred["height"] * (gsd ** 2)
    render_metrics(_running_area_cm2[0], _running_area_cm2[0] * weight_per_cm2)

    # Shade the processed tile so unscanned regions stay visually distinct
    _draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 255, 255), width=6)
    for pred in preds:
        bx, by = pred["x"], pred["y"]
        bw, bh = pred["width"], pred["height"]
        _draw.rectangle(
            [bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2],
            outline=(255, 50, 50),
            width=3,
        )
    tile_display.image(
        _live_pil.resize((_live_w, _live_h)),
        caption="Scanning tiles…",
        use_container_width=True,
    )


try:
    mask = detect_plastic(
        image,
        _API_KEY,
        chunk_size=int(chunk_size),
        progress_callback=lambda p: progress_bar.progress(
            p, text=f"Processing tiles… {p:.0%}"
        ),
        tile_callback=_on_tile,
    )
except requests.HTTPError as e:
    progress_bar.empty()
    tile_display.empty()
    st.error(f"API error ({e})")
    st.stop()

progress_bar.empty()
tile_display.empty()

# Pixel → real-world conversions
pixel_area_cm2 = gsd**2                          # cm² per pixel
plastic_pixels = int(mask.sum())
area_cm2 = plastic_pixels * pixel_area_cm2
area_m2 = area_cm2 / 10_000
mass_g = area_cm2 * weight_per_cm2
mass_kg = mass_g / 1_000

# Build heatmap overlay
overlay, grid = build_overlay(image, mask, row_height=grid_size, alpha=overlay_alpha)

# Final authoritative metrics from the mask (replaces the live running total)
render_metrics(area_cm2, mass_g, plastic_px=plastic_pixels)

# ---------------------------------------------------------------------------
# Heatmap overlay
# ---------------------------------------------------------------------------

st.subheader("Plastic Density Heatmap")

st.image(overlay, use_container_width=True)

# Horizontal colorbar legend
fig, ax = plt.subplots(figsize=(5, 0.35))
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.5, top=1.0)
plt.colorbar(
    plt.cm.ScalarMappable(cmap="YlOrRd"),
    cax=ax,
    orientation="horizontal",
)
ax.set_xlabel("Plastic density  (low → high)", fontsize=8)
ax.tick_params(labelsize=7)
st.pyplot(fig, use_container_width=False)
plt.close(fig)

# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

st.download_button(
    label="⬇ Download heatmap image (PNG)",
    data=image_to_png_bytes(overlay),
    file_name="plastic_heatmap.png",
    mime="image/png",
)
