"""Image preprocessing and feature extraction, shared by the notebook and the GUI."""

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

IMG_SIZE = 64
HIST_BINS = (8, 4, 4)  # Hue, Saturation, Value


def load_image(image):
    """Fix phone rotation, convert to RGB and fit inside IMG_SIZE (keeps aspect ratio)."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.contain(image, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.LANCZOS)


def _pad(image):
    """Center the image on a white IMG_SIZE x IMG_SIZE square."""
    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
    canvas.paste(image, ((IMG_SIZE - image.width) // 2, (IMG_SIZE - image.height) // 2))
    return canvas


def preprocess_image(image):
    """Return a (IMG_SIZE, IMG_SIZE, 3) float32 array with values in [0, 1]."""
    return np.asarray(_pad(load_image(image)), dtype=np.float32) / 255.0


def extract_features(image):
    """HOG (shape) + HSV color histogram (color) as one 1-D float32 vector."""
    content = load_image(image)

    gray = np.asarray(_pad(content).convert("L"), dtype=np.float32) / 255.0
    shape_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )

    # The histogram uses the unpadded image, so the white border is not counted.
    hsv = np.asarray(content.convert("HSV"), dtype=np.float32).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=HIST_BINS, range=[(0, 256)] * 3)
    color_features = hist.ravel() / hist.sum()

    return np.concatenate([shape_features, color_features]).astype(np.float32)
