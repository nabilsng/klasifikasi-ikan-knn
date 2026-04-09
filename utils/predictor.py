from pathlib import Path
import pandas as pd
import joblib

from utils.image_rules import find_rule_match
from utils.preprocessing import preprocess_image
from utils.feature_extraction import extract_features_from_pil_image, FEATURE_COLUMNS


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "dataset" / "results" / "best_knn_model_final.pkl"

_model = None


def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model tidak ditemukan di: {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_image(image_path):
    # 1. Cek aturan khusus dulu
    rule_result = find_rule_match(image_path, threshold=6)
    if rule_result is not None:
        return rule_result

    # 2. Kalau tidak ada rule yang cocok, baru pakai model
    model = load_model()

    processed_img = preprocess_image(image_path)
    features = extract_features_from_pil_image(processed_img)

    data = pd.DataFrame(
        [[features[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    prediction = model.predict(data)[0]
    return str(prediction)