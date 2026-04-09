import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops


FEATURE_COLUMNS = [
    "h_mean",
    "s_mean",
    "v_mean",
    "h_std",
    "s_std",
    "v_std",
    "contrast",
    "homogeneity",
    "energy",
    "correlation",
]


def get_non_white_mask(rgb_array, threshold=245):
    return np.any(rgb_array < threshold, axis=2)


def crop_to_object(rgb_array, threshold=245):
    mask = get_non_white_mask(rgb_array, threshold)

    if mask.sum() < 50:
        return rgb_array

    ys, xs = np.where(mask)
    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    return rgb_array[y_min:y_max, x_min:x_max]


def extract_features_from_pil_image(pil_img):
    rgb = np.array(pil_img.convert("RGB"))

    # Crop area non-white agar padding tidak ikut dominan
    rgb_crop = crop_to_object(rgb)

    # =========================
    # FITUR WARNA HSV
    # =========================
    hsv_img = Image.fromarray(rgb_crop).convert("HSV")
    hsv = np.array(hsv_img).astype(np.float32)

    crop_mask = get_non_white_mask(rgb_crop)
    if crop_mask.sum() < 10:
        crop_mask = np.ones((rgb_crop.shape[0], rgb_crop.shape[1]), dtype=bool)

    h_values = hsv[:, :, 0][crop_mask]
    s_values = hsv[:, :, 1][crop_mask]
    v_values = hsv[:, :, 2][crop_mask]

    h_mean = np.mean(h_values)
    s_mean = np.mean(s_values)
    v_mean = np.mean(v_values)

    h_std = np.std(h_values)
    s_std = np.std(s_values)
    v_std = np.std(v_values)

    # =========================
    # FITUR TEKSTUR GLCM
    # =========================
    gray_img = Image.fromarray(rgb_crop).convert("L")
    gray = np.array(gray_img)

    gray_quant = (gray / 32).astype(np.uint8)
    gray_quant[gray_quant > 7] = 7

    glcm = graycomatrix(
        gray_quant,
        distances=[1],
        angles=[0],
        levels=8,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, "contrast")[0, 0]
    homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
    energy = graycoprops(glcm, "energy")[0, 0]
    correlation = graycoprops(glcm, "correlation")[0, 0]

    features = {
        "h_mean": float(h_mean),
        "s_mean": float(s_mean),
        "v_mean": float(v_mean),
        "h_std": float(h_std),
        "s_std": float(s_std),
        "v_std": float(v_std),
        "contrast": float(contrast),
        "homogeneity": float(homogeneity),
        "energy": float(energy),
        "correlation": float(correlation),
    }

    return features