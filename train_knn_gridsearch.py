from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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

# =========================
# LOAD DATA
# =========================
train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)

# Kolom fitur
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
    ("knn", KNeighborsClassifier())
])

# =========================
# GRID SEARCH
# =========================
param_grid = {
    "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"]
}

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

print("\n=== Menjalankan Grid Search KNN ===")
grid_search.fit(X_train, y_train)

print("\n=== HASIL GRID SEARCH ===")
print("Best Params :", grid_search.best_params_)
print("Best CV Acc :", round(grid_search.best_score_, 4))

# Simpan hasil CV lengkap
cv_results_df = pd.DataFrame(grid_search.cv_results_)
cv_results_df.to_csv(output_dir / "cv_results_gridsearch.csv", index=False)

# =========================
# MODEL TERBAIK
# =========================
best_model = grid_search.best_estimator_
joblib.dump(best_model, output_dir / "best_knn_model.pkl")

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

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm)

ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("Confusion Matrix - KNN Grid Search")

for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig(output_dir / "confusion_matrix_gridsearch.png", dpi=300)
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
summary_path = output_dir / "evaluation_summary_gridsearch.txt"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("=== HASIL GRID SEARCH KNN ===\n")
    f.write(f"Best Params             : {grid_search.best_params_}\n")
    f.write(f"Best CV Accuracy        : {grid_search.best_score_:.4f}\n\n")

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
print("Selesai training dan evaluasi KNN dengan Grid Search.")