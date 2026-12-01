import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

IMG_SIZE = 64
HIST_BINS = (8, 4, 4)


def load_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.contain(image, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.LANCZOS)


def _pad(image):
    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
    canvas.paste(image, ((IMG_SIZE - image.width) // 2, (IMG_SIZE - image.height) // 2))
    return canvas


def preprocess_image(image):
    return np.asarray(_pad(load_image(image)), dtype=np.float32) / 255.0


def extract_features(image):
    content = load_image(image)

    gray = np.asarray(_pad(content).convert("L"), dtype=np.float32) / 255.0
    shape_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )

    hsv = np.asarray(content.convert("HSV"), dtype=np.float32).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=HIST_BINS, range=[(0, 256)] * 3)
    color_features = hist.ravel() / hist.sum()

    return np.concatenate([shape_features, color_features]).astype(np.float32)