from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =========================
# KONFIGURASI
# =========================
base_dir = Path(r"D:\klasifikasi_ikan_knn\dataset")
features_dir = base_dir / "features"

train_csv = features_dir / "train_features.csv"
test_csv = features_dir / "test_features.csv"

output_dir = base_dir / "results"
output_dir.mkdir(parents=True, exist_ok=True)

random_state = 42

# File final yang ingin dipertahankan
model_path = output_dir / "best_knn_model_final.pkl"
cm_path = output_dir / "confusion_matrix_final.png"
summary_path = output_dir / "evaluation_summary_final.txt"

# =========================
# BERSIHKAN FOLDER RESULTS
# =========================
# Hapus semua file lama di folder results
for item in output_dir.iterdir():
    if item.is_file():
        item.unlink()

# =========================
# LOAD DATA
# =========================
train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)

feature_cols = [col for col in train_df.columns if col not in ["filename", "label"]]

X_train = train_df[feature_cols]
y_train = train_df["label"]

X_test = test_df[feature_cols]
y_test = test_df["label"]

print("\nKolom fitur yang dipakai:")
for col in feature_cols:
    print("-", col)

# =========================
# PIPELINE
# =========================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", "passthrough"),
    ("knn", KNeighborsClassifier())
])

# =========================
# GRID SEARCH
# =========================
param_grid_no_pca = {
    "scaler": [StandardScaler(), MinMaxScaler()],
    "pca": ["passthrough"],
    "knn__n_neighbors": [1, 3, 5, 7, 9, 11],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"]
}

param_grid_with_pca = {
    "scaler": [StandardScaler(), MinMaxScaler()],
    "pca": [PCA()],
    "pca__n_components": [5, 7, 9],
    "knn__n_neighbors": [1, 3, 5, 7, 9, 11],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"]
}

param_grid = [param_grid_no_pca, param_grid_with_pca]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

print("\n=== Menjalankan Grid Search KNN + Scaler + PCA ===")
grid_search.fit(X_train, y_train)

print("\n=== HASIL GRID SEARCH ===")
print("Best Acc :", round(grid_search.best_score_, 4))

# =========================
# MODEL TERBAIK
# =========================
best_model = grid_search.best_estimator_
joblib.dump(best_model, model_path)

# =========================
# EVALUASI DI DATA TEST
# =========================
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print("\n=== HASIL EVALUASI TEST ===")
print(f"Akurasi  : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")

# =========================
# CONFUSION MATRIX
# =========================
labels = sorted(y_train.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

print("\nLabel urutan confusion matrix:", labels)
print("\nConfusion Matrix:")
print(cm)

fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm)

ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("Confusion Matrix - KNN Final")

for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig(cm_path, dpi=300)
plt.close()

# =========================
# CLASSIFICATION REPORT
# =========================
report = classification_report(y_test, y_pred, zero_division=0)

print("\n=== Classification Report ===")
print(report)

# =========================
# SIMPAN RINGKASAN HASIL
# =========================
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("=== HASIL FINAL GRID SEARCH KNN ===\n")
    f.write(f"Best Accuracy        : {grid_search.best_score_:.4f}\n\n")

    f.write("=== HASIL EVALUASI TEST ===\n")
    f.write(f"Akurasi test            : {accuracy:.4f}\n")
    f.write(f"Precision test          : {precision:.4f}\n")
    f.write(f"Recall test             : {recall:.4f}\n")
    f.write(f"F1-Score test           : {f1:.4f}\n\n")

    f.write("=== Classification Report ===\n")
    f.write(report)
    f.write("\n=== Label Confusion Matrix ===\n")
    f.write(str(labels))
    f.write("\n\n=== Confusion Matrix ===\n")
    f.write(str(cm))

print(f"\nFile hasil disimpan di: {output_dir}")
print("File final yang dibuat:")
print("-", model_path.name)
print("-", cm_path.name)
print("-", summary_path.name)
print("Selesai training dan evaluasi KNN final.")