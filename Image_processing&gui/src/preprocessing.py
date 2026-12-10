import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

IMG_SIZE = 64
CNN_IMG_SIZE = 96
FEATURE_SIZE = 96
HIST_BINS = (8, 4, 4)
SPATIAL_GRID_SIZE = 2
THUMBNAIL_SIZE = 16


def load_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.contain(image, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.LANCZOS)


def _square_canvas(image, size):
    content = ImageOps.contain(image, (size, size), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    left = (size - content.width) // 2
    top = (size - content.height) // 2
    canvas.paste(content, (left, top))
    mask = np.zeros((size, size), dtype=bool)
    mask[top : top + content.height, left : left + content.width] = True
    return canvas, mask


def preprocess_image(image):
    canvas, _ = _square_canvas(load_image(image), IMG_SIZE)
    return np.asarray(canvas, dtype=np.float32) / 255.0


def load_cnn_uint8(image, size=CNN_IMG_SIZE):
    """Apply EXIF correction, RGB conversion, and deterministic resize for the CNN."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8).copy()
    return np.transpose(arr, (2, 0, 1))


def preprocess_cnn_image(image, size=CNN_IMG_SIZE, mean=None, std=None):
    """Convert an image into a normalized (C, H, W) float32 array for CNN inference."""
    arr = load_cnn_uint8(image, size=size).astype(np.float32) / 255.0
    if mean is not None and std is not None:
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
        arr = (arr - mean_arr) / std_arr
    return arr


def extract_features(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    shape_canvas, _ = _square_canvas(image, FEATURE_SIZE)
    gray = np.asarray(shape_canvas.convert("L"), dtype=np.float32) / 255.0
    shape_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )

    color_canvas, content_mask = _square_canvas(image, IMG_SIZE)
    hsv = np.asarray(color_canvas.convert("HSV"), dtype=np.float32)
    color_features = []
    global_hist, _ = np.histogramdd(
        hsv[content_mask], bins=HIST_BINS, range=[(0, 256)] * 3
    )
    color_features.extend(global_hist.ravel() / global_hist.sum())

    cell_size = IMG_SIZE // SPATIAL_GRID_SIZE
    for row in range(SPATIAL_GRID_SIZE):
        for column in range(SPATIAL_GRID_SIZE):
            y_start, y_stop = row * cell_size, (row + 1) * cell_size
            x_start, x_stop = column * cell_size, (column + 1) * cell_size
            cell_mask = content_mask[y_start:y_stop, x_start:x_stop]
            cell_pixels = hsv[y_start:y_stop, x_start:x_stop][cell_mask]
            cell_hist, _ = np.histogramdd(
                cell_pixels, bins=HIST_BINS, range=[(0, 256)] * 3
            )
            total = cell_hist.sum()
            color_features.extend(
                cell_hist.ravel() / total if total else np.zeros(cell_hist.size)
            )

    thumbnail = np.asarray(
        color_canvas.resize(
            (THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ).ravel() / 255.0
    return np.concatenate([shape_features, color_features, thumbnail]).astype(
        np.float32
    )


def whiten_pca_features(features, variances, exponent=0.5):
    features = np.asarray(features)
    variances = np.asarray(variances, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError("PCA features must be a two-dimensional array.")
    if variances.ndim != 1 or variances.size > features.shape[1]:
        raise ValueError("PCA variances must match the selected feature dimensions.")

    scale = np.maximum(variances, np.finfo(np.float32).tiny) ** (exponent / 2)
    return features[:, : variances.size] / scale