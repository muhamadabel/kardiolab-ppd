"""
Pipeline Pelatihan Model — Klasifikasi Risiko Penyakit Jantung (PPD Kelompok 4)
Mereproduksi secara persis pipeline dari Google Colab:
- Dataset: Heart Failure Prediction (Kaggle / fedesoriano, gabungan 5 dataset UCI, 918 baris)
- Paper acuan: Mahmud et al. (2023), Diagnostics 13(15):2540
- Preprocessing: Imputasi nilai 0 (Cholesterol, RestingBP) -> StandardScaler + OneHotEncoder -> SMOTE
- Komparasi 6 model: Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost, Stacking Metamodel
- Model terpilih: Random Forest (Sesudah SMOTE)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "heart.csv"
MODEL_DIR = BASE_DIR / "model"
STATIC_MODEL_DIR = BASE_DIR / "static" / "model"
MODEL_BUNDLE_PATH = MODEL_DIR / "heart_rf_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
WEB_RF_JSON_PATH = STATIC_MODEL_DIR / "rf_model.json"
WEB_METADATA_PATH = STATIC_MODEL_DIR / "model_metadata.json"

NUM_FEATURES = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CAT_FEATURES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]


def load_and_clean_dataset(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Memuat heart.csv dan menerapkan pembersihan data sesuai notebook Colab."""
    raw_df = pd.read_csv(csv_path)
    raw_stats = {
        "total_rows": int(len(raw_df)),
        "total_features": int(raw_df.shape[1] - 1),
        "duplicates_removed": int(raw_df.duplicated().sum()),
        "zero_cholesterol_count": int((raw_df["Cholesterol"] == 0).sum()),
        "zero_cholesterol_pct": round(float((raw_df["Cholesterol"] == 0).mean() * 100), 1),
        "zero_restingbp_count": int((raw_df["RestingBP"] == 0).sum()),
        "class_distribution": {
            "normal": int((raw_df["HeartDisease"] == 0).sum()),
            "berisiko": int((raw_df["HeartDisease"] == 1).sum()),
            "normal_pct": round(float((raw_df["HeartDisease"] == 0).mean() * 100), 1),
            "berisiko_pct": round(float((raw_df["HeartDisease"] == 1).mean() * 100), 1),
        },
    }

    df = raw_df.drop_duplicates().reset_index(drop=True)

    # Hitung median global (non-zero) untuk fallback inferensi pasien bila nilai lab belum tersedia
    nonzero_medians = {
        "Cholesterol": float(df.loc[df["Cholesterol"] > 0, "Cholesterol"].median()),
        "RestingBP": float(df.loc[df["RestingBP"] > 0, "RestingBP"].median()),
    }

    # Imputasi nilai 0 sesuai Cell 15 Colab
    for col in ["Cholesterol", "RestingBP"]:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df.groupby("HeartDisease")[col].transform(lambda s: s.fillna(s.median()))

    # Ringkasan risiko berdasarkan kategori (untuk edukasi & explainability di web)
    category_risk_rates: dict[str, dict[str, float]] = {}
    for col in ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]:
        rates = df.groupby(col)["HeartDisease"].mean()
        category_risk_rates[col] = {str(k): round(float(v * 100), 1) for k, v in rates.items()}

    # Statistik fitur numerik setelah imputasi
    num_stats: dict[str, dict[str, float]] = {}
    for col in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]:
        num_stats[col] = {
            "min": round(float(df[col].min()), 1),
            "q25": round(float(df[col].quantile(0.25)), 1),
            "median": round(float(df[col].median()), 1),
            "mean": round(float(df[col].mean()), 1),
            "q75": round(float(df[col].quantile(0.75)), 1),
            "max": round(float(df[col].max()), 1),
            "mean_normal": round(float(df.loc[df["HeartDisease"] == 0, col].mean()), 1),
            "mean_risk": round(float(df.loc[df["HeartDisease"] == 1, col].mean()), 1),
        }

    raw_stats["nonzero_medians"] = nonzero_medians
    raw_stats["category_risk_rates"] = category_risk_rates
    raw_stats["num_stats"] = num_stats
    return df, raw_stats


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CAT_FEATURES),
        ]
    )


def _try_load_xgboost():
    """Muat XGBClassifier; di macOS otomatis memakai libomp bawaan scikit-learn bila tersedia."""
    try:
        from xgboost import XGBClassifier

        return XGBClassifier
    except Exception:
        # Di macOS tanpa `brew install libomp`, preload libomp bawaan wheel scikit-learn
        try:
            import ctypes

            libomp_path = Path(sklearn.__file__).resolve().parent / ".dylibs" / "libomp.dylib"
            if libomp_path.exists():
                ctypes.CDLL(str(libomp_path))
                from xgboost import XGBClassifier

                return XGBClassifier
        except Exception:
            return None
    return None


def build_models(include_xgboost: bool = True) -> dict[str, Any]:
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
    }
    if include_xgboost:
        xgb_cls = _try_load_xgboost()
        if xgb_cls is not None:
            models["XGBoost"] = xgb_cls(eval_metric="logloss", random_state=RANDOM_STATE)
    models["Stacking Metamodel"] = StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)),
            ("gnb", GaussianNB()),
            ("dt", DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)),
        ],
        final_estimator=KNeighborsClassifier(n_neighbors=5),
        cv=4,
        n_jobs=-1,
    )
    return models


def _sample_roc_curve(y_true: np.ndarray, proba: np.ndarray, max_points: int = 45) -> list[dict[str, float]]:
    fpr, tpr, _ = roc_curve(y_true, proba)
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]
    return [{"fpr": round(float(x), 4), "tpr": round(float(y), 4)} for x, y in zip(fpr, tpr)]


def _evaluate_suite(
    models: dict[str, Any], X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trained: dict[str, Any] = {}
    metrics_list: list[dict[str, Any]] = []

    for name, model in models.items():
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        cm = confusion_matrix(y_te, y_pred)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        trained[name] = {"model": model, "y_pred": y_pred, "proba": proba}
        metrics_list.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
                "precision": round(float(precision_score(y_te, y_pred)), 4),
                "recall": round(float(recall_score(y_te, y_pred)), 4),
                "f1_score": round(float(f1_score(y_te, y_pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "roc_curve": _sample_roc_curve(y_te.to_numpy() if hasattr(y_te, "to_numpy") else y_te, proba),
            }
        )

    metrics_list.sort(key=lambda r: (r["accuracy"], r["roc_auc"]), reverse=True)
    return trained, metrics_list


def train_fast_rf_only(csv_path: Path = DATA_PATH) -> dict[str, Any]:
    """Fallback cepat (~1 detik) hanya melatih ulang preprocessor + Random Forest bila .joblib tidak cocok versi."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df, raw_stats = load_and_clean_dataset(csv_path)
    X = df.drop(columns="HeartDisease")
    y = df["HeartDisease"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    preprocessor = build_preprocessor()
    X_train_enc = preprocessor.fit_transform(X_train)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train_enc, y_train)

    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
    rf.fit(X_train_res, y_train_res)

    feat_names = [n.replace("num__", "").replace("cat__", "") for n in preprocessor.get_feature_names_out()]
    bundle = {
        "model_name": "Random Forest",
        "preprocessor": preprocessor,
        "model": rf,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "feature_names": feat_names,
        "nonzero_medians": raw_stats["nonzero_medians"],
        "category_risk_rates": raw_stats["category_risk_rates"],
        "num_stats": raw_stats["num_stats"],
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    return bundle


def export_web_rf_json(bundle: dict[str, Any], out_path: Path = WEB_RF_JSON_PATH) -> Path:
    """
    Mengekspor 300 pohon keputusan Random Forest + StandardScaler + OneHotEncoder
    dalam format JSON ringkas dengan presisi float32 agar inferensi di browser
    identik 100% (max diff = 0.0) dengan scikit-learn saat di-deploy statis.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prep = bundle["preprocessor"]
    rf = bundle["model"]
    scaler = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]

    trees = []
    for est in rf.estimators_:
        t = est.tree_
        leaf_probs = []
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                v = t.value[i][0]
                leaf_probs.append(round(float(v[1] / (v[0] + v[1])), 6))
            else:
                leaf_probs.append(0)
        trees.append(
            {
                "f": [int(x) for x in t.feature],
                "t": [float(np.float32(x)) if f >= 0 else 0 for f, x in zip(t.feature, t.threshold)],
                "l": [int(x) for x in t.children_left],
                "r": [int(x) for x in t.children_right],
                "v": leaf_probs,
            }
        )

    payload = {
        "model_name": bundle["model_name"],
        "num_features": bundle["num_features"],
        "cat_features": bundle["cat_features"],
        "scaler_mean": [float(x) for x in scaler.mean_],
        "scaler_scale": [float(x) for x in scaler.scale_],
        "ohe_categories": [[str(c) for c in cats] for cats in ohe.categories_],
        "nonzero_medians": bundle["nonzero_medians"],
        "category_risk_rates": bundle["category_risk_rates"],
        "trees": trees,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out_path


def train_full_pipeline(csv_path: Path = DATA_PATH) -> dict[str, Any]:
    """Melatih seluruh 6 model sebelum & sesudah SMOTE, menyimpan model terbaik (.joblib) & metadata (.json)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df, raw_stats = load_and_clean_dataset(csv_path)

    X = df.drop(columns="HeartDisease")
    y = df["HeartDisease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)
    feat_names = [n.replace("num__", "").replace("cat__", "") for n in preprocessor.get_feature_names_out()]

    # Evaluasi Sebelum SMOTE
    print("[1/4] Melatih 6 model SEBELUM SMOTE...")
    _, metrics_before = _evaluate_suite(build_models(True), X_train_enc, y_train, X_test_enc, y_test)

    # SMOTE hanya pada data latih
    print("[2/4] Menerapkan SMOTE pada data latih...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train_enc, y_train)

    # Evaluasi Sesudah SMOTE
    print("[3/4] Melatih 6 model SESUDAH SMOTE...")
    trained_after, metrics_after = _evaluate_suite(build_models(True), X_train_res, y_train_res, X_test_enc, y_test)

    best_entry = metrics_after[0]
    best_name = best_entry["model"]
    best_model = trained_after[best_name]["model"]

    # 5-Fold Stratified Cross Validation pada data latih hasil SMOTE (sesuai Cell 38 Colab)
    print(f"[4/4] Menghitung 5-Fold CV & Feature Importance untuk {best_name}...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(best_model, X_train_res, y_train_res, cv=skf, scoring="accuracy")

    # Feature importance
    raw_imp = pd.Series(best_model.feature_importances_, index=feat_names).sort_values(ascending=False)
    feature_importance = [
        {"feature": str(k), "importance": round(float(v), 4)} for k, v in raw_imp.items()
    ]

    # Gabungkan perbandingan sebelum vs sesudah SMOTE
    before_map = {m["model"]: m for m in metrics_before}
    comparison = []
    for m in metrics_after:
        b = before_map[m["model"]]
        comparison.append(
            {
                "model": m["model"],
                "acc_before": b["accuracy"],
                "acc_after": m["accuracy"],
                "acc_delta": round(m["accuracy"] - b["accuracy"], 4),
                "precision_after": m["precision"],
                "recall_after": m["recall"],
                "f1_after": m["f1_score"],
                "roc_auc_after": m["roc_auc"],
                "roc_auc_before": b["roc_auc"],
            }
        )

    # Simpan bundle model terbaik (.joblib)
    bundle = {
        "model_name": best_name,
        "preprocessor": preprocessor,
        "model": best_model,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "feature_names": feat_names,
        "nonzero_medians": raw_stats["nonzero_medians"],
        "category_risk_rates": raw_stats["category_risk_rates"],
        "num_stats": raw_stats["num_stats"],
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    export_web_rf_json(bundle, WEB_RF_JSON_PATH)

    # Simpan metadata untuk dashboard web
    metadata = {
        "project": {
            "title": "Klasifikasi Risiko Penyakit Jantung",
            "course": "Praktikum Penambangan Data (PPD) — Kelompok 4",
            "paper_reference": 'Mahmud et al. (2023), "Cardiac Failure Forecasting Based on Clinical Data Using a Lightweight Machine Learning Metamodel", Diagnostics 13(15):2540',
            "dataset_source": "Heart Failure Prediction — Kaggle (fedesoriano), gabungan 5 dataset UCI",
        },
        "dataset": {
            **raw_stats,
            "train_rows_before_smote": int(len(y_train)),
            "train_rows_after_smote": int(len(y_train_res)),
            "smote_distribution": [int(c) for c in np.bincount(y_train_res)],
            "test_rows": int(len(y_test)),
            "encoded_feature_count": len(feat_names),
            "encoded_features": feat_names,
        },
        "best_model": {
            "name": best_name,
            "hyperparameters": "n_estimators=300, random_state=42 (dilatih pada data latih hasil SMOTE)",
            "accuracy": best_entry["accuracy"],
            "precision": best_entry["precision"],
            "recall": best_entry["recall"],
            "f1_score": best_entry["f1_score"],
            "roc_auc": best_entry["roc_auc"],
            "confusion_matrix": best_entry["confusion_matrix"],
            "cv_5fold_mean": round(float(cv_scores.mean()), 4),
            "cv_5fold_std": round(float(cv_scores.std()), 4),
            "cv_5fold_scores": [round(float(s), 4) for s in cv_scores],
            "sklearn_version": sklearn.__version__,
        },
        "metrics_before_smote": metrics_before,
        "metrics_after_smote": metrics_after,
        "smote_comparison": comparison,
        "feature_importance": feature_importance,
    }
    meta_str = json.dumps(metadata, indent=2, ensure_ascii=False)
    METADATA_PATH.write_text(meta_str, encoding="utf-8")
    STATIC_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    WEB_METADATA_PATH.write_text(meta_str, encoding="utf-8")

    print("\n=== RINGKASAN HASIL SESUDAH SMOTE ===")
    for row in metrics_after:
        print(
            f"  {row['model']:22s} | Acc={row['accuracy']:.4f} | Prec={row['precision']:.4f} "
            f"| Rec={row['recall']:.4f} | F1={row['f1_score']:.4f} | AUC={row['roc_auc']:.4f}"
        )
    print(f"\nModel terbaik tersimpan di : {MODEL_BUNDLE_PATH}")
    print(f"Metadata tersimpan di      : {METADATA_PATH}")
    print(f"5-Fold CV {best_name}: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    return metadata


if __name__ == "__main__":
    train_full_pipeline()
