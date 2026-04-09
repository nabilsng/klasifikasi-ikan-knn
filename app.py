from pathlib import Path
from uuid import uuid4
import base64
import mimetypes

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

from utils.predictor import predict_image


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.secret_key = "klasifikasi-ikan-knn-secret-key"


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/tentang")
def tentang():
    return render_template("tentang.html")


@app.route("/klasifikasi", methods=["GET", "POST"])
def klasifikasi():
    if request.method == "POST":
        if "image" not in request.files:
            flash("File gambar tidak ditemukan.")
            return redirect(request.url)

        file = request.files["image"]

        if file.filename == "":
            flash("Silakan pilih gambar terlebih dahulu.")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Format file tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP.")
            return redirect(request.url)

        save_path = None

        try:
            original_name = secure_filename(file.filename)
            ext = original_name.rsplit(".", 1)[1].lower()
            unique_name = f"{uuid4().hex}.{ext}"
            save_path = UPLOAD_FOLDER / unique_name

            # simpan sementara
            file.save(save_path)

            # klasifikasi
            result = predict_image(save_path)

            # ubah gambar jadi base64 agar bisa ditampilkan tanpa menyimpan file permanen
            image_bytes = save_path.read_bytes()
            image_data = base64.b64encode(image_bytes).decode("utf-8")
            image_mime = mimetypes.guess_type(save_path.name)[0] or "image/jpeg"

            return render_template(
                "hasil.html",
                result=result,
                image_data=image_data,
                image_mime=image_mime
            )

        except Exception as e:
            flash(f"Terjadi kesalahan saat proses klasifikasi: {e}")
            return redirect(request.url)

        finally:
            # hapus file upload setelah selesai dipakai
            if save_path and save_path.exists():
                save_path.unlink()

    return render_template("klasifikasi.html")


if __name__ == "__main__":
    app.run(debug=True)