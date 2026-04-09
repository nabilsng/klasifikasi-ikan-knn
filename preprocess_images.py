from pathlib import Path
from PIL import Image

# =========================
# KONFIGURASI
# =========================
base_dir = Path(r"D:\klasifikasi_ikan_knn\dataset")

input_dir = base_dir / "split"
output_dir = base_dir / "processed"

subsets = ["train", "test"]
classes = ["Kembung", "Tenggiri", "Tongkol"]

allowed_ext = {".jpg", ".jpeg", ".png", ".webp"}
target_size = (224, 224)  # ukuran akhir
background_color = (255, 255, 255)  # padding putih

# =========================
# FUNGSI RESIZE TANPA DISTORSI
# =========================
def resize_with_padding(img, target_size, background_color=(255, 255, 255)):
    target_w, target_h = target_size
    original_w, original_h = img.size

    # hitung skala tanpa mengubah rasio
    scale = min(target_w / original_w, target_h / original_h)
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)

    # resize proporsional
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # buat canvas baru
    new_img = Image.new("RGB", (target_w, target_h), background_color)

    # taruh gambar di tengah
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    new_img.paste(img, (paste_x, paste_y))

    return new_img

# =========================
# PROSES PREPROCESSING
# =========================
for subset in subsets:
    for class_name in classes:
        src_dir = input_dir / subset / class_name
        dst_dir = output_dir / subset / class_name
        dst_dir.mkdir(parents=True, exist_ok=True)

        if not src_dir.exists():
            print(f"[Lewat] Folder tidak ditemukan: {src_dir}")
            continue

        files = [f for f in src_dir.iterdir() if f.is_file() and f.suffix.lower() in allowed_ext]
        files.sort(key=lambda x: x.name.lower())

        print(f"\nMemproses: {subset}/{class_name}")
        print(f"Jumlah file: {len(files)}")

        count_ok = 0
        count_fail = 0

        for file_path in files:
            try:
                with Image.open(file_path) as img:
                    img = img.convert("RGB")

                    # resize tanpa merusak bentuk
                    img = resize_with_padding(img, target_size, background_color)

                    new_name = f"{file_path.stem}.jpg"
                    save_path = dst_dir / new_name
                    img.save(save_path, format="JPEG", quality=95)

                    count_ok += 1
            except Exception as e:
                print(f"[Gagal] {file_path.name} -> {e}")
                count_fail += 1

        print(f"Berhasil: {count_ok}")
        print(f"Gagal   : {count_fail}")

print("\nSelesai preprocessing semua gambar.")