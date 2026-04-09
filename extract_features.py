from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# =========================
# KONFIGURASI
# =========================
base_dir = Path(r"D:\klasifikasi_ikan_knn\dataset")
input_dir = base_dir / "processed"
output_dir = base_dir / "features"

subsets = ["train", "test"]
classes = ["Kembung", "Tenggiri", "Tongkol"]
allowed_ext = {".jpg", ".jpeg", ".png", ".webp"}

output_dir.mkdir(parents=True, exist_ok=True)

# =========================
# FUNGSI BANTU
# =========================
def get_non_white_mask(rgb_array, threshold=245):
    # True kalau pixel bukan putih / bukan padding
    return np.any(rgb_array < threshold, axis=2)

def crop_to_object(rgb_array, threshold=245):
    mask = get_non_white_mask(rgb_array, threshold)

    # Kalau mask terlalu sedikit, fallback ke gambar penuh
    if mask.sum() < 50:
        return rgb_array

    ys, xs = np.where(mask)
    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    cropped = rgb_array[y_min:y_max, x_min:x_max]
    return cropped

def extract_features_from_image(image_path):
    with Image.open(image_path).convert("RGB") as img:
        rgb = np.array(img)

    # Crop area objek agar padding putih tidak mendominasi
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

    # Kuantisasi grayscale ke 8 level agar GLCM stabil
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

    return {
        "h_mean": h_mean,
        "s_mean": s_mean,
        "v_mean": v_mean,
        "h_std": h_std,
        "s_std": s_std,
        "v_std": v_std,
        "contrast": contrast,
        "homogeneity": homogeneity,
        "energy": energy,
        "correlation": correlation
    }

# =========================
# PROSES EKSTRAKSI
# =========================
for subset in subsets:
    rows = []
    total_ok = 0
    total_fail = 0

    print(f"\n===== Memproses subset: {subset} =====")

    for class_name in classes:
        class_dir = input_dir / subset / class_name

        if not class_dir.exists():
            print(f"[Lewat] Folder tidak ditemukan: {class_dir}")
            continue

        files = [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in allowed_ext]
        files.sort(key=lambda x: x.name.lower())

        print(f"\nKelas: {class_name}")
        print(f"Jumlah file: {len(files)}")

        count_ok = 0
        count_fail = 0

        for file_path in files:
            try:
                features = extract_features_from_image(file_path)

                row = {
                    "filename": file_path.name,
                    "label": class_name,
                    **features
                }
                rows.append(row)
                count_ok += 1
                total_ok += 1

            except Exception as e:
                print(f"[Gagal] {file_path.name} -> {e}")
                count_fail += 1
                total_fail += 1

        print(f"Berhasil: {count_ok}")
        print(f"Gagal   : {count_fail}")

    # Simpan CSV per subset
    df = pd.DataFrame(rows)
    csv_path = output_dir / f"{subset}_features.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nTotal berhasil subset {subset}: {total_ok}")
    print(f"Total gagal subset {subset}   : {total_fail}")
    print(f"CSV disimpan di: {csv_path}")

print("\nSelesai ekstraksi fitur.")