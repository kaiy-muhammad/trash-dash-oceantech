"""
app.py — Marine Debris Quantification
Streamlit front-end for detecting and measuring plastic debris in drone imagery.
"""

import io

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from model import detect_plastic

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Marine Debris Quantification",
    page_icon="🌊",
    layout="wide",
)

st.title("Marine Debris Quantification")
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

    st.header("Visualisation")
    grid_size = st.slider(
        "Heatmap grid cell size (px)",
        min_value=10,
        max_value=100,
        value=30,
        step=5,
        help="Smaller = finer density grid; larger = smoother heatmap.",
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


def density_grid(mask: np.ndarray, cell: int) -> np.ndarray:
    """
    Return a 2-D array of plastic density values, one per grid cell.
    Each value is the fraction of pixels in that cell that are plastic (0–1).
    """
    h, w = mask.shape
    rows, cols = h // cell, w // cell
    grid = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            patch = mask[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            grid[r, c] = patch.mean()
    return grid


def build_overlay(
    image: np.ndarray, mask: np.ndarray, cell: int, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Blend a YlOrRd density heatmap onto the original image.

    Returns:
        overlay:  RGB uint8 image with heatmap blended in
        grid:     raw density grid (for downstream use)
    """
    h, w = image.shape[:2]
    grid = density_grid(mask, cell)

    # Map every pixel to its grid cell using index arithmetic.
    # Clamping handles the partial cells at the right/bottom edges, ensuring
    # density_full is always exactly (h, w) regardless of divisibility.
    row_idx = np.minimum(np.arange(h) // cell, grid.shape[0] - 1)
    col_idx = np.minimum(np.arange(w) // cell, grid.shape[1] - 1)
    density_full = grid[np.ix_(row_idx, col_idx)]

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

# --- Run analysis -----------------------------------------------------------

uploaded_file.seek(0)
image = load_image(uploaded_file)

with st.spinner("Detecting plastic…"):
    mask = detect_plastic(image)

# Pixel → real-world conversions
pixel_area_cm2 = gsd**2                          # cm² per pixel
plastic_pixels = int(mask.sum())
area_cm2 = plastic_pixels * pixel_area_cm2
area_m2 = area_cm2 / 10_000
mass_g = area_cm2 * weight_per_cm2
mass_kg = mass_g / 1_000

# Build heatmap overlay
overlay, grid = build_overlay(image, mask, cell=grid_size, alpha=overlay_alpha)

# ---------------------------------------------------------------------------
# Results — metrics
# ---------------------------------------------------------------------------

st.subheader("Results")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Plastic area", f"{area_cm2:,.0f} cm²")
col2.metric("Plastic area", f"{area_m2:,.2f} m²")
col3.metric("Estimated mass", f"{mass_g:,.0f} g")
col4.metric("Estimated mass", f"{mass_kg:,.3f} kg")

st.caption(
    f"GSD: {gsd} cm/px · Altitude: {altitude} m · "
    f"Surface density: {weight_per_cm2} g/cm² · "
    f"Plastic pixels: {plastic_pixels:,}"
)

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
