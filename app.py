"""
CardioScreen PPD — Backend FastAPI untuk Deployment Model Random Forest
Klasifikasi Risiko Penyakit Jantung (Praktikum Penambangan Data — Kelompok 4)

Menyediakan:
- Serving aplikasi web statis (HTML/CSS/JS) di `/`
- REST API prediksi individual + explainability kontribusi fitur lokal di `/api/predict`
- REST API skrining massal berbasis CSV di `/api/predict-batch`
- Unduh template/contoh CSV pasien di `/api/sample-csv`
- Metadata evaluasi 6 model (sebelum & sesudah SMOTE), ROC, Confusion Matrix, Feature Importance di `/api/model-info`
"""

from __future__ import annotations

import io
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from train_model import (
    CAT_FEATURES,
    DATA_PATH,
    METADATA_PATH,
    MODEL_BUNDLE_PATH,
    NUM_FEATURES,
    train_fast_rf_only,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="CardioScreen — Sistem Skrining Risiko Penyakit Jantung",
    description="Clinical Decision Support System (CDSS) berbasis Random Forest (SMOTE) — PPD Kelompok 4",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# State global model
MODEL_BUNDLE: dict[str, Any] = {}
MODEL_METADATA: dict[str, Any] = {}

# Label Bahasa Indonesia yang ramah klinis untuk tiap fitur
FEATURE_LABELS: dict[str, str] = {
    "Age": "Usia Pasien",
    "Sex": "Jenis Kelamin",
    "ChestPainType": "Tipe Nyeri Dada",
    "RestingBP": "Tekanan Darah Istirahat",
    "Cholesterol": "Kolesterol Total",
    "FastingBS": "Gula Darah Puasa",
    "RestingECG": "Hasil EKG Istirahat",
    "MaxHR": "Detak Jantung Maksimum",
    "ExerciseAngina": "Angina Saat Aktivitas",
    "Oldpeak": "Depresi Segmen ST (Oldpeak)",
    "ST_Slope": "Kemiringan Segmen ST",
}

CHEST_PAIN_LABELS = {
    "TA": "Typical Angina (Nyeri dada khas jantung)",
    "ATA": "Atypical Angina (Nyeri dada atipikal)",
    "NAP": "Non-Anginal Pain (Nyeri non-angina)",
    "ASY": "Asymptomatic (Tanpa gejala nyeri khas)",
}

ECG_LABELS = {
    "Normal": "Normal",
    "ST": "Kelainan Gelombang ST-T",
    "LVH": "Hipertrofi Ventrikel Kiri (LVH)",
}

SLOPE_LABELS = {
    "Up": "Upsloping (Menanjak — cenderung normal)",
    "Flat": "Flat (Datar — indikator risiko tinggi)",
    "Down": "Downsloping (Menurun — indikator risiko)",
}

# Referensi profil klinis sehat untuk menghitung kontribusi lokal (counterfactual)
HEALTHY_REFERENCE: dict[str, Any] = {
    "Age": 42,
    "Sex": "F",
    "ChestPainType": "ATA",
    "RestingBP": 120,
    "Cholesterol": 195,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 168,
    "ExerciseAngina": "N",
    "Oldpeak": 0.0,
    "ST_Slope": "Up",
}

DEMO_PRESETS = [
    {
        "id": "low_risk",
        "label": "Normal",
        "badge": "Normal",
        "description": "Pria 38 thn, EKG normal, ST Slope menanjak, tanpa angina saat olahraga",
        "patient_name": "Budi Santoso",
        "data": {
            "Age": 38,
            "Sex": "M",
            "ChestPainType": "ATA",
            "RestingBP": 120,
            "Cholesterol": 198,
            "FastingBS": 0,
            "RestingECG": "Normal",
            "MaxHR": 176,
            "ExerciseAngina": "N",
            "Oldpeak": 0.0,
            "ST_Slope": "Up",
        },
    },
    {
        "id": "moderate_risk",
        "label": "Perbatasan",
        "badge": "Perbatasan",
        "description": "Wanita 56 thn, nyeri non-angina, kolesterol tinggi, ST Slope datar, tanpa angina",
        "patient_name": "Siti Rahmawati",
        "data": {
            "Age": 56,
            "Sex": "F",
            "ChestPainType": "NAP",
            "RestingBP": 138,
            "Cholesterol": 258,
            "FastingBS": 0,
            "RestingECG": "Normal",
            "MaxHR": 146,
            "ExerciseAngina": "N",
            "Oldpeak": 0.8,
            "ST_Slope": "Flat",
        },
    },
    {
        "id": "high_risk",
        "label": "Risiko Tinggi",
        "badge": "Risiko Tinggi",
        "description": "Pria 61 thn, ASY, hipertensi, angina saat aktivitas, Oldpeak 2.2, ST Slope datar",
        "patient_name": "Hendra Wijaya",
        "data": {
            "Age": 61,
            "Sex": "M",
            "ChestPainType": "ASY",
            "RestingBP": 152,
            "Cholesterol": 286,
            "FastingBS": 1,
            "RestingECG": "ST",
            "MaxHR": 112,
            "ExerciseAngina": "Y",
            "Oldpeak": 2.2,
            "ST_Slope": "Flat",
        },
    },
]

SAMPLE_BATCH_ROWS = [
    {"PatientID": "PS-001", "Age": 40, "Sex": "M", "ChestPainType": "ATA", "RestingBP": 128, "Cholesterol": 210, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 172, "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up"},
    {"PatientID": "PS-002", "Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 148, "Cholesterol": 274, "FastingBS": 1, "RestingECG": "ST", "MaxHR": 116, "ExerciseAngina": "Y", "Oldpeak": 2.0, "ST_Slope": "Flat"},
    {"PatientID": "PS-003", "Age": 47, "Sex": "F", "ChestPainType": "NAP", "RestingBP": 124, "Cholesterol": 195, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 162, "ExerciseAngina": "N", "Oldpeak": 0.2, "ST_Slope": "Up"},
    {"PatientID": "PS-004", "Age": 63, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 160, "Cholesterol": 302, "FastingBS": 1, "RestingECG": "LVH", "MaxHR": 108, "ExerciseAngina": "Y", "Oldpeak": 2.6, "ST_Slope": "Down"},
    {"PatientID": "PS-005", "Age": 52, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 132, "Cholesterol": 230, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 150, "ExerciseAngina": "N", "Oldpeak": 0.6, "ST_Slope": "Flat"},
    {"PatientID": "PS-006", "Age": 34, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 114, "Cholesterol": 182, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 180, "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up"},
    {"PatientID": "PS-007", "Age": 65, "Sex": "M", "ChestPainType": "TA", "RestingBP": 145, "Cholesterol": 255, "FastingBS": 0, "RestingECG": "LVH", "MaxHR": 125, "ExerciseAngina": "Y", "Oldpeak": 1.8, "ST_Slope": "Flat"},
    {"PatientID": "PS-008", "Age": 49, "Sex": "M", "ChestPainType": "NAP", "RestingBP": 136, "Cholesterol": 240, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 144, "ExerciseAngina": "N", "Oldpeak": 1.0, "ST_Slope": "Flat"},
    {"PatientID": "PS-009", "Age": 55, "Sex": "F", "ChestPainType": "ASY", "RestingBP": 142, "Cholesterol": 0, "FastingBS": 1, "RestingECG": "ST", "MaxHR": 118, "ExerciseAngina": "Y", "Oldpeak": 1.5, "ST_Slope": "Flat"},
    {"PatientID": "PS-010", "Age": 43, "Sex": "M", "ChestPainType": "NAP", "RestingBP": 122, "Cholesterol": 204, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 168, "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up"},
]


class PatientInput(BaseModel):
    patient_name: str | None = Field(default="", max_length=100, description="Nama atau ID pasien (opsional)")
    Age: int = Field(..., ge=18, le=100, description="Usia pasien (tahun)")
    Sex: Literal["M", "F"] = Field(..., description="Jenis kelamin: M (Laki-laki) atau F (Perempuan)")
    ChestPainType: Literal["TA", "ATA", "NAP", "ASY"] = Field(..., description="Tipe nyeri dada")
    RestingBP: float = Field(..., ge=0, le=260, description="Tekanan darah istirahat (mmHg)")
    Cholesterol: float = Field(..., ge=0, le=700, description="Kolesterol total (mg/dL)")
    FastingBS: Literal[0, 1] = Field(..., description="Gula darah puasa > 120 mg/dL (1=Ya, 0=Tidak)")
    RestingECG: Literal["Normal", "ST", "LVH"] = Field(..., description="Hasil EKG istirahat")
    MaxHR: int = Field(..., ge=50, le=230, description="Detak jantung maksimum (bpm)")
    ExerciseAngina: Literal["Y", "N"] = Field(..., description="Angina saat olahraga (Y/N)")
    Oldpeak: float = Field(..., ge=-3.0, le=7.0, description="Depresi segmen ST (mm)")
    ST_Slope: Literal["Up", "Flat", "Down"] = Field(..., description="Kemiringan segmen ST puncak latihan")
    cholesterol_unknown: bool = Field(default=False, description="Gunakan estimasi median bila belum cek kolesterol")
    resting_bp_unknown: bool = Field(default=False, description="Gunakan estimasi median bila tekanan darah tidak tersedia")


def load_artifacts() -> None:
    """Memuat bundle model Random Forest & metadata; melatih ulang cepat bila ada ketidakcocokan versi."""
    global MODEL_BUNDLE, MODEL_METADATA

    loaded = False
    if MODEL_BUNDLE_PATH.exists():
        try:
            MODEL_BUNDLE = joblib.load(MODEL_BUNDLE_PATH)
            # Uji cepat inferensi agar yakin tidak ada error kompatibilitas versi sklearn
            sample_df = pd.DataFrame([HEALTHY_REFERENCE])[NUM_FEATURES + CAT_FEATURES]
            enc = MODEL_BUNDLE["preprocessor"].transform(sample_df)
            _ = MODEL_BUNDLE["model"].predict_proba(enc)
            loaded = True
        except Exception as exc:
            print(f"[WARN] Gagal memuat {MODEL_BUNDLE_PATH} ({exc}). Melatih ulang model Random Forest...")

    if not loaded:
        MODEL_BUNDLE = train_fast_rf_only(DATA_PATH)
        print("[OK] Model Random Forest berhasil dilatih ulang sesuai lingkungan lokal.")

    if METADATA_PATH.exists():
        MODEL_METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        MODEL_METADATA = {}


def _format_feature_value(feat: str, val: Any) -> str:
    if feat == "Age":
        return f"{int(val)} tahun"
    if feat == "Sex":
        return "Laki-laki" if val == "M" else "Perempuan"
    if feat == "ChestPainType":
        return f"{val} ({CHEST_PAIN_LABELS.get(val, val).split(' (')[0]})"
    if feat == "RestingBP":
        return f"{int(round(float(val)))} mmHg"
    if feat == "Cholesterol":
        return f"{int(round(float(val)))} mg/dL"
    if feat == "FastingBS":
        return "> 120 mg/dL (Tinggi)" if int(val) == 1 else "≤ 120 mg/dL (Normal)"
    if feat == "RestingECG":
        return ECG_LABELS.get(str(val), str(val))
    if feat == "MaxHR":
        return f"{int(val)} bpm"
    if feat == "ExerciseAngina":
        return "Ya (Nyeri saat aktivitas)" if val == "Y" else "Tidak"
    if feat == "Oldpeak":
        return f"{float(val):.1f} mm"
    if feat == "ST_Slope":
        return f"{val} ({'Datar' if val == 'Flat' else 'Menanjak' if val == 'Up' else 'Menurun'})"
    return str(val)


def _classify_triage(prob: float) -> dict[str, Any]:
    if prob >= 0.65:
        return {
            "level": "high",
            "label": "Risiko Tinggi",
            "short_label": "Tinggi",
            "color": "#9F1239",
            "summary": "Probabilitas klinis tinggi. Disarankan rujukan ke dokter spesialis jantung (Sp.JP) untuk evaluasi lanjutan.",
        }
    if prob >= 0.35:
        return {
            "level": "moderate",
            "label": "Zona Perbatasan",
            "short_label": "Sedang",
            "color": "#9A3412",
            "summary": "Berada di area perbatasan. Perlu pemeriksaan ulang EKG, profil lipid lengkap, dan konsultasi dokter.",
        }
    return {
        "level": "low",
        "label": "Risiko Rendah",
        "short_label": "Rendah",
        "color": "#166534",
        "summary": "Indikator klinis berada pada rentang risiko rendah. Tetap lakukan pemeriksaan kesehatan secara berkala.",
    }


def _clinical_flag(feat: str, val: Any) -> str:
    """Status klinis berbasis pedoman medis & pola dataset."""
    if feat == "ST_Slope":
        return "high" if val in ("Flat", "Down") else "normal"
    if feat == "ExerciseAngina":
        return "high" if val == "Y" else "normal"
    if feat == "ChestPainType":
        return "high" if val == "ASY" else ("watch" if val == "TA" else "normal")
    if feat == "Oldpeak":
        v = float(val)
        return "high" if v >= 1.5 else ("watch" if v >= 0.8 else "normal")
    if feat == "MaxHR":
        v = int(val)
        return "high" if v < 120 else ("watch" if v < 140 else "normal")
    if feat == "Cholesterol":
        v = float(val)
        return "high" if v >= 240 else ("watch" if v >= 200 else "normal")
    if feat == "RestingBP":
        v = float(val)
        return "high" if v >= 140 else ("watch" if v >= 130 else "normal")
    if feat == "FastingBS":
        return "watch" if int(val) == 1 else "normal"
    if feat == "RestingECG":
        return "watch" if val in ("ST", "LVH") else "normal"
    if feat == "Age":
        v = int(val)
        return "watch" if v >= 55 else "normal"
    return "normal"


def _compute_local_explanations(record: dict[str, Any], base_prob: float) -> list[dict[str, Any]]:
    """
    Menghitung kontribusi lokal tiap fitur menggunakan analisis counterfactual:
    selisih probabilitas pasien saat fitur i dipertahankan vs diubah ke referensi sehat.
    Dijalankan dalam 1 batch predict_proba() sehingga sangat cepat (~15 ms).
    """
    all_features = NUM_FEATURES + CAT_FEATURES
    counterfactual_rows = []
    for feat in all_features:
        modified = dict(record)
        modified[feat] = HEALTHY_REFERENCE[feat]
        counterfactual_rows.append(modified)

    cf_df = pd.DataFrame(counterfactual_rows)[all_features]
    cf_enc = MODEL_BUNDLE["preprocessor"].transform(cf_df)
    cf_probs = MODEL_BUNDLE["model"].predict_proba(cf_enc)[:, 1]

    cat_rates = MODEL_BUNDLE.get("category_risk_rates", {})
    factors = []
    for feat, cf_p in zip(all_features, cf_probs):
        delta = float(base_prob - cf_p)
        impact_pct = round(delta * 100, 1)
        val = record[feat]
        flag = _clinical_flag(feat, val)

        # Catatan konteks berbasis data latih
        note = ""
        if feat in cat_rates and str(val) in cat_rates[feat]:
            rate = cat_rates[feat][str(val)]
            note = f"{rate:.1f}% pasien di dataset dengan nilai ini termasuk kategori berisiko."
        elif feat == "Oldpeak" and float(val) >= 1.0:
            note = "Depresi segmen ST ≥ 1,0 mm sering berkaitan dengan iskemia miokard."
        elif feat == "MaxHR" and int(val) < 130:
            note = "Detak jantung maksimum rendah (< 130 bpm) dapat mengindikasikan intoleransi beban."
        elif feat == "Cholesterol" and float(val) >= 240:
            note = "Kolesterol total ≥ 240 mg/dL termasuk kategori tinggi secara klinis."
        elif feat == "RestingBP" and float(val) >= 140:
            note = "Tekanan darah istirahat ≥ 140 mmHg menunjukkan indikasi hipertensi."
        elif feat == "Age" and int(val) >= 55:
            note = "Risiko kardiovaskular meningkat seiring bertambahnya usia (≥ 55 tahun)."

        direction = "increase" if impact_pct >= 1.0 else ("decrease" if impact_pct <= -1.0 else "neutral")
        factors.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "value": val,
                "display_value": _format_feature_value(feat, val),
                "impact_pct": impact_pct,
                "direction": direction,
                "clinical_status": flag,
                "note": note,
            }
        )

    factors.sort(
        key=lambda item: (
            2 if item["clinical_status"] == "high" else (1 if item["clinical_status"] == "watch" else 0),
            abs(item["impact_pct"]),
        ),
        reverse=True,
    )
    return factors


def _build_recommendations(record: dict[str, Any], triage_level: str, notes: list[str]) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []

    if triage_level == "high":
        recs.append(
            {
                "priority": "urgent",
                "title": "Rujukan & Evaluasi Spesialis Jantung (Sp.JP)",
                "detail": "Jadwalkan konsultasi kardiologi segera untuk evaluasi EKG 12-lead, ekokardiografi, atau uji beban lanjutan sesuai penilaian dokter.",
            }
        )
    elif triage_level == "moderate":
        recs.append(
            {
                "priority": "warning",
                "title": "Evaluasi Klinis Lanjutan di Poli Umum / Penyakit Dalam",
                "detail": "Lakukan pemeriksaan ulang faktor risiko dalam 2–4 minggu dan pertimbangkan pemeriksaan profil lipid lengkap serta EKG serial.",
            }
        )
    else:
        recs.append(
            {
                "priority": "info",
                "title": "Pertahankan Gaya Hidup Kardioprotektif",
                "detail": "Aktivitas fisik aerobik ≥ 150 menit/minggu, pola makan rendah lemak jenuh & garam, tidak merokok, serta medical check-up tahunan.",
            }
        )

    if record["ST_Slope"] in ("Flat", "Down") or float(record["Oldpeak"]) >= 1.0:
        recs.append(
            {
                "priority": "warning",
                "title": "Waspadai Temuan Segmen ST pada EKG",
                "detail": f"Temuan ST Slope '{record['ST_Slope']}' dan Oldpeak {float(record['Oldpeak']):.1f} mm merupakan prediktor terkuat pada model Random Forest; verifikasi dengan dokter pemeriksa.",
            }
        )

    if record["ChestPainType"] == "ASY" and triage_level != "low":
        recs.append(
            {
                "priority": "warning",
                "title": "Perhatikan Risiko Silent Ischemia (Asimtomatik)",
                "detail": "Pada dataset pelatihan, 79,0% pasien dengan tipe nyeri dada ASY masuk kategori berisiko meski tanpa keluhan nyeri dada khas.",
            }
        )

    if record["ExerciseAngina"] == "Y":
        recs.append(
            {
                "priority": "warning",
                "title": "Hindari Aktivitas Fisik Berat Sebelum Evaluasi Medis",
                "detail": "Adanya angina saat aktivitas fisik (Exercise Angina = Ya) berkaitan dengan 85,2% kasus berisiko; batasi olahraga intensitas tinggi hingga diperiksa dokter.",
            }
        )

    if float(record["RestingBP"]) >= 140:
        recs.append(
            {
                "priority": "info",
                "title": "Kontrol Tekanan Darah (Hipertensi)",
                "detail": f"Tekanan darah tercatat {int(round(float(record['RestingBP'])))} mmHg (≥ 140 mmHg). Pantau tekanan darah harian dan kurangi asupan natrium.",
            }
        )

    if float(record["Cholesterol"]) >= 240:
        recs.append(
            {
                "priority": "info",
                "title": "Evaluasi Profil Lipid Lengkap (LDL, HDL, Trigliserida)",
                "detail": f"Kolesterol total {int(round(float(record['Cholesterol'])))} mg/dL berada di atas ambang tinggi (≥ 240 mg/dL).",
            }
        )

    if int(record["FastingBS"]) == 1:
        recs.append(
            {
                "priority": "info",
                "title": "Pemantauan Gula Darah & HbA1c",
                "detail": "Gula darah puasa > 120 mg/dL merupakan faktor risiko metabolik penyakit jantung koroner; pertimbangkan cek HbA1c.",
            }
        )

    if notes:
        recs.append(
            {
                "priority": "info",
                "title": "Lengkapi Data Laboratorium yang Masih Diestimasi",
                "detail": " ".join(notes),
            }
        )

    return recs


def _run_single_inference(payload: PatientInput) -> dict[str, Any]:
    medians = MODEL_BUNDLE["nonzero_medians"]
    imputation_notes: list[str] = []

    resting_bp = float(payload.RestingBP)
    cholesterol = float(payload.Cholesterol)

    if payload.resting_bp_unknown or resting_bp <= 0:
        resting_bp = float(medians["RestingBP"])
        imputation_notes.append(
            f"Tekanan darah diisi otomatis menggunakan median dataset ({int(resting_bp)} mmHg) karena belum tersedia."
        )

    if payload.cholesterol_unknown or cholesterol <= 0:
        cholesterol = float(medians["Cholesterol"])
        imputation_notes.append(
            f"Kolesterol diisi otomatis menggunakan median non-nol dataset ({int(cholesterol)} mg/dL) karena belum tersedia."
        )

    record = {
        "Age": int(payload.Age),
        "Sex": payload.Sex,
        "ChestPainType": payload.ChestPainType,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": int(payload.FastingBS),
        "RestingECG": payload.RestingECG,
        "MaxHR": int(payload.MaxHR),
        "ExerciseAngina": payload.ExerciseAngina,
        "Oldpeak": float(payload.Oldpeak),
        "ST_Slope": payload.ST_Slope,
    }

    all_features = NUM_FEATURES + CAT_FEATURES
    df_row = pd.DataFrame([record])[all_features]
    X_enc = MODEL_BUNDLE["preprocessor"].transform(df_row)

    rf_model = MODEL_BUNDLE["model"]
    proba_risk = float(rf_model.predict_proba(X_enc)[0, 1])
    prediction = int(proba_risk >= 0.5)

    # Hitung berapa dari 300 decision tree di Random Forest yang memilih kelas Berisiko (1)
    tree_votes_risk = int(sum(int(est.predict(X_enc)[0]) for est in rf_model.estimators_))
    total_trees = len(rf_model.estimators_)

    triage = _classify_triage(proba_risk)
    factors = _compute_local_explanations(record, proba_risk)
    recommendations = _build_recommendations(record, triage["level"], imputation_notes)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "patient_name": (payload.patient_name or "").strip() or "Pasien Anonim",
        "model_used": MODEL_BUNDLE.get("model_name", "Random Forest"),
        "prediction": prediction,
        "prediction_label": "Berisiko Penyakit Jantung" if prediction == 1 else "Normal (Tidak Berisiko)",
        "risk_probability": round(proba_risk, 4),
        "risk_percentage": round(proba_risk * 100, 1),
        "normal_percentage": round((1.0 - proba_risk) * 100, 1),
        "tree_consensus": {
            "risk_votes": tree_votes_risk,
            "normal_votes": total_trees - tree_votes_risk,
            "total_trees": total_trees,
        },
        "triage": triage,
        "factors": factors,
        "top_risk_drivers": [f for f in factors if f["direction"] == "increase"][:4],
        "top_protective_factors": [f for f in factors if f["direction"] == "decrease"][:3],
        "recommendations": recommendations,
        "imputation_notes": imputation_notes,
        "processed_input": record,
    }


@app.on_event("startup")
def on_startup() -> None:
    load_artifacts()


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": bool(MODEL_BUNDLE.get("model")),
        "model_name": MODEL_BUNDLE.get("model_name", "Random Forest"),
        "sklearn_version": MODEL_BUNDLE.get("sklearn_version"),
    }


@app.get("/api/model-info")
def get_model_info() -> dict[str, Any]:
    return {
        "metadata": MODEL_METADATA,
        "presets": DEMO_PRESETS,
        "nonzero_medians": MODEL_BUNDLE.get("nonzero_medians", {}),
        "feature_labels": FEATURE_LABELS,
    }


@app.post("/api/predict")
def predict_single(payload: PatientInput) -> dict[str, Any]:
    try:
        return _run_single_inference(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menjalankan prediksi: {exc}") from exc


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File harus berformat CSV (.csv).")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"File CSV tidak dapat dibaca: {exc}") from exc

    required_cols = NUM_FEATURES + CAT_FEATURES
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom wajib tidak ditemukan di CSV: {', '.join(missing_cols)}. Unduh template CSV untuk format yang sesuai.",
        )

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="File CSV tidak memiliki baris data pasien.")
    if len(df) > 500:
        raise HTTPException(status_code=400, detail="Maksimal 500 baris pasien per unggahan batch.")

    medians = MODEL_BUNDLE["nonzero_medians"]
    work_df = df[required_cols].copy()

    imputed_chol_count = 0
    imputed_bp_count = 0

    for col in NUM_FEATURES:
        work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

    if work_df["Cholesterol"].isna().any() or (work_df["Cholesterol"] <= 0).any():
        mask = work_df["Cholesterol"].isna() | (work_df["Cholesterol"] <= 0)
        imputed_chol_count = int(mask.sum())
        work_df.loc[mask, "Cholesterol"] = medians["Cholesterol"]

    if work_df["RestingBP"].isna().any() or (work_df["RestingBP"] <= 0).any():
        mask = work_df["RestingBP"].isna() | (work_df["RestingBP"] <= 0)
        imputed_bp_count = int(mask.sum())
        work_df.loc[mask, "RestingBP"] = medians["RestingBP"]

    # Validasi nilai kosong lainnya
    if work_df.isna().any().any():
        bad_cols = [c for c in required_cols if work_df[c].isna().any()]
        raise HTTPException(
            status_code=400,
            detail=f"Terdapat nilai kosong atau tidak valid pada kolom: {', '.join(bad_cols)}.",
        )

    X_enc = MODEL_BUNDLE["preprocessor"].transform(work_df)
    probs = MODEL_BUNDLE["model"].predict_proba(X_enc)[:, 1]
    preds = (probs >= 0.5).astype(int)

    id_col = None
    for candidate in ("PatientID", "patient_id", "Nama", "Name", "ID", "id"):
        if candidate in df.columns:
            id_col = candidate
            break

    rows_out = []
    counts = {"high": 0, "moderate": 0, "low": 0, "berisiko": 0, "normal": 0}
    for idx in range(len(work_df)):
        p = float(probs[idx])
        if math.isnan(p):
            p = 0.0
        pred = int(preds[idx])
        triage = _classify_triage(p)
        counts[triage["level"]] += 1
        counts["berisiko" if pred == 1 else "normal"] += 1

        patient_id = str(df.iloc[idx][id_col]) if id_col else f"Pasien-{idx + 1:03d}"
        row_data = work_df.iloc[idx]
        rows_out.append(
            {
                "row_number": idx + 1,
                "patient_id": patient_id,
                "Age": int(row_data["Age"]),
                "Sex": str(row_data["Sex"]),
                "ChestPainType": str(row_data["ChestPainType"]),
                "RestingBP": int(round(float(row_data["RestingBP"]))),
                "Cholesterol": int(round(float(row_data["Cholesterol"]))),
                "FastingBS": int(row_data["FastingBS"]),
                "RestingECG": str(row_data["RestingECG"]),
                "MaxHR": int(row_data["MaxHR"]),
                "ExerciseAngina": str(row_data["ExerciseAngina"]),
                "Oldpeak": round(float(row_data["Oldpeak"]), 1),
                "ST_Slope": str(row_data["ST_Slope"]),
                "risk_percentage": round(p * 100, 1),
                "prediction": pred,
                "prediction_label": "Berisiko" if pred == 1 else "Normal",
                "triage_level": triage["level"],
                "triage_label": triage["short_label"],
            }
        )

    return {
        "filename": file.filename,
        "total_patients": len(rows_out),
        "summary": {
            **counts,
            "avg_risk_percentage": round(float(np.mean(probs) * 100), 1),
            "imputed_cholesterol_rows": imputed_chol_count,
            "imputed_restingbp_rows": imputed_bp_count,
        },
        "results": rows_out,
    }


@app.get("/api/sample-csv")
def download_sample_csv() -> Response:
    sample_df = pd.DataFrame(SAMPLE_BATCH_ROWS)
    csv_text = sample_df.to_csv(index=False)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="contoh_pasien_skrining.csv"'},
    )


# Mount static files di root (setelah seluruh route /api/* agar relative paths bekerja di FastAPI maupun deploy statis)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    print("=" * 60)
    print("  KardioLab — Skrining Risiko Penyakit Jantung (PPD Kel. 4)")
    print(f"  Buka browser di: http://{host}:{port}")
    print("=" * 60)
    uvicorn.run("app:app", host=host, port=port, reload=False)
