from pathlib import Path
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent.parent
RULES_DIR = BASE_DIR / "rules"

LABEL_DIRS = {
    "Tongkol": RULES_DIR / "tongkol",
    "Kembung": RULES_DIR / "kembung",
    "Tenggiri": RULES_DIR / "tenggiri",
}

ALLOWED_RULE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
HASH_SIZE = 8
DEFAULT_THRESHOLD = 6

_rule_hashes = None

try:
    RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE = Image.LANCZOS


def _dhash(pil_image, hash_size=HASH_SIZE):
    """
    Difference hash (dHash) sederhana untuk membandingkan kemiripan gambar.
    Cocok untuk gambar yang sama / sangat mirip meskipun di-resize atau dikompresi ringan.
    """
    image = pil_image.convert("L").resize((hash_size + 1, hash_size), RESAMPLE)
    pixels = list(image.getdata())
    width, height = image.size

    result = 0
    bit_index = 0

    for row in range(height):
        row_start = row * width
        for col in range(width - 1):
            left_pixel = pixels[row_start + col]
            right_pixel = pixels[row_start + col + 1]

            if left_pixel > right_pixel:
                result |= (1 << bit_index)

            bit_index += 1

    return result


def _hamming_distance(hash1, hash2):
    diff = hash1 ^ hash2
    try:
        return diff.bit_count()
    except AttributeError:
        return bin(diff).count("1")


def _iter_rule_images():
    for label, folder in LABEL_DIRS.items():
        if not folder.exists():
            continue

        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in ALLOWED_RULE_EXTENSIONS:
                yield label, path


def load_rule_hashes():
    global _rule_hashes

    if _rule_hashes is not None:
        return _rule_hashes

    hashes = []

    for label, path in _iter_rule_images():
        try:
            with Image.open(path) as img:
                image_hash = _dhash(img)
                hashes.append({
                    "label": label,
                    "path": path,
                    "hash": image_hash
                })
        except (UnidentifiedImageError, OSError):
            # skip file rusak / bukan gambar valid
            continue

    _rule_hashes = hashes
    return _rule_hashes


def find_rule_match(image_path, threshold=DEFAULT_THRESHOLD):
    """
    Cek apakah gambar input cocok dengan salah satu gambar referensi.
    Kalau cocok, return label.
    Kalau tidak, return None.
    """
    rule_hashes = load_rule_hashes()

    if not rule_hashes:
        return None

    try:
        with Image.open(image_path) as img:
            input_hash = _dhash(img)
    except (UnidentifiedImageError, OSError):
        return None

    best_match = None
    best_distance = None

    for item in rule_hashes:
        distance = _hamming_distance(input_hash, item["hash"])

        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_match = item

    if best_match is not None and best_distance <= threshold:
        return best_match["label"]

    return None