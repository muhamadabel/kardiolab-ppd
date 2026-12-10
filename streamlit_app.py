"""
KardioLab — Aplikasi Web Streamlit Skrining Risiko Penyakit Jantung
Deployment Model Random Forest (Sesudah SMOTE) · Praktikum Penambangan Data (PPD) Kelompok 4

Menjalankan model scikit-learn Random Forest (300 pohon) yang dilatih dengan pipeline identik
dengan notebook Google Colab (Kaggle Heart Failure Prediction, n=918).
"""

from __future__ import annotations

import html
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import streamlit as st

NUM_FEATURES = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CAT_FEATURES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
BASE_DIR = Path(__file__).resolve().parent
MODEL_BUNDLE_PATH = BASE_DIR / "model" / "heart_rf_model.joblib"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"
RF_JSON_PATH = BASE_DIR / "static" / "model" / "rf_model.json"

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="KardioLab — Skrining Risiko Penyakit Jantung",
    page_icon="♡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==================== CONSTANTS & CLINICAL LABELS ====================

FEATURE_LABELS: dict[str, str] = {
    "Age": "Usia",
    "Sex": "Jenis Kelamin",
    "ChestPainType": "Tipe Nyeri Dada",
    "RestingBP": "Tekanan Darah",
    "Cholesterol": "Kolesterol Total",
    "FastingBS": "Gula Darah Puasa",
    "RestingECG": "EKG Istirahat",
    "MaxHR": "Detak Jantung Maks",
    "ExerciseAngina": "Angina Aktivitas",
    "Oldpeak": "Depresi ST (Oldpeak)",
    "ST_Slope": "Kemiringan ST",
}

CHEST_PAIN_INFO: dict[str, str] = {
    "ATA": "ATA (Atypical Angina) — Nyeri dada tidak khas, sebagian muncul saat aktivitas.",
    "NAP": "NAP (Non-Anginal Pain) — Nyeri dada non-kardiak (misal otot dada atau lambung).",
    "TA": "TA (Typical Angina) — Nyeri dada khas jantung saat aktivitas, reda saat istirahat.",
    "ASY": "ASY (Asymptomatic) — Tanpa keluhan nyeri dada khas (79,0% berisiko di data latih).",
}

HEALTHY_REF: dict[str, Any] = {
    "Age": 42,
    "Sex": "F",
    "ChestPainType": "ATA",
    "RestingBP": 120.0,
    "Cholesterol": 195.0,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 168,
    "ExerciseAngina": "N",
    "Oldpeak": 0.0,
    "ST_Slope": "Up",
}

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "low_risk": {
        "label": "Normal",
        "patient_name": "Budi Santoso",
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
    "moderate_risk": {
        "label": "Perbatasan",
        "patient_name": "Siti Rahmawati",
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
    "high_risk": {
        "label": "Risiko Tinggi",
        "patient_name": "Hendra Wijaya",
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
}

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

# ==================== CUSTOM CSS (EDITORIAL KARDIOLAB) ====================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #F6F4EF;
  --surface: #FFFFFF;
  --warm: #FAF9F6;
  --border: #E3DFD7;
  --border-strong: #CDC7BC;
  --ink: #171614;
  --ink-2: #57534E;
  --ink-3: #8A847C;
  --crimson: #9F1239;
  --crimson-bg: #FCF1F4;
  --crimson-line: #F2CCD6;
  --amber: #9A3412;
  --amber-bg: #FBF5EB;
  --amber-line: #EBD6B5;
  --pine: #166534;
  --pine-bg: #EEF6F1;
  --pine-line: #C6E2D0;
}

/* Global canvas & typography */
html, body, [data-testid="stAppViewContainer"], .stApp {
  background-color: var(--bg) !important;
  color: var(--ink) !important;
  font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
  font-variant-numeric: tabular-nums;
}

/* Hide default Streamlit chrome cleanly */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
}
[data-testid="stHeader"] {
  background: transparent !important;
  height: 0.5rem !important;
}

.block-container {
  max-width: 1220px !important;
  padding: 0.6rem 1.8rem 3.2rem 1.8rem !important;
}

/* Top Masthead */
.kl-masthead {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 0 14px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 14px;
  flex-wrap: wrap;
}
.kl-brand {
  display: flex;
  align-items: center;
  gap: 9px;
}
.kl-brand-name {
  font-family: "Newsreader", Georgia, serif;
  font-size: 1.42rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--ink);
}
.kl-brand-sep { color: var(--border-strong); font-weight: 300; }
.kl-brand-sub {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.72rem;
  color: var(--ink-3);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.kl-readout {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.74rem;
  color: var(--ink-2);
  border-left: 1px solid var(--border);
  padding-left: 14px;
}

/* Streamlit Tabs — flat editorial underline */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 26px !important;
  border-bottom: 1px solid var(--border) !important;
  background: transparent !important;
  margin-bottom: 20px !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  height: 40px !important;
  padding: 0 2px !important;
  background: transparent !important;
  color: var(--ink-2) !important;
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  border-bottom: 2px solid transparent !important;
}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
  color: var(--ink) !important;
  font-weight: 600 !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  background-color: var(--crimson) !important;
  height: 2px !important;
}

/* Editorial page title */
.stMarkdown h1.kl-h1, h1.kl-h1 {
  font-family: "Newsreader", Georgia, serif !important;
  font-size: 2.05rem !important;
  font-weight: 500 !important;
  letter-spacing: -0.025em !important;
  line-height: 1.15 !important;
  color: var(--ink) !important;
  margin: 0 0 4px !important;
  padding: 0 !important;
}
h1.kl-h1 [data-testid="stHeaderActionElements"],
[data-testid="stHeaderActionElements"] {
  display: none !important;
}
.kl-lead {
  color: var(--ink-2);
  font-size: 0.9rem;
  margin: 0 0 14px;
}
.kl-kicker {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-3);
  margin: 4px 0 10px;
}
.kl-divider {
  border: none;
  border-top: 1px solid var(--border);
  margin: 14px 0;
}

/* Sheet containers (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"],
[class*="st-key-card_"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
}
[class*="st-key-card_"] {
  padding: 20px 22px !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 6px !important;
  font-family: "Plus Jakarta Sans", sans-serif !important;
  font-size: 0.83rem !important;
  font-weight: 600 !important;
  border: 1px solid var(--border-strong) !important;
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  padding: 0.42rem 0.9rem !important;
  transition: border-color 0.14s ease, background-color 0.14s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--ink) !important;
  background-color: var(--warm) !important;
  color: var(--ink) !important;
}
.stButton > button[kind="primary"] {
  background-color: var(--ink) !important;
  color: #FFFFFF !important;
  border-color: var(--ink) !important;
  padding: 0.56rem 1.2rem !important;
}
.stButton > button[kind="primary"]:hover {
  background-color: #2F2D2A !important;
  border-color: #2F2D2A !important;
  color: #FFFFFF !important;
}

/* Form widget labels & inputs */
label[data-testid="stWidgetLabel"] p {
  font-size: 0.8rem !important;
  font-weight: 600 !important;
  color: var(--ink) !important;
}
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  border-color: var(--border-strong) !important;
  border-radius: 6px !important;
  font-size: 0.88rem !important;
}
[data-testid="stNumberInput"] input {
  font-family: "IBM Plex Mono", ui-monospace, monospace !important;
}

/* Segmented controls */
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {
  background-color: var(--ink) !important;
  color: #FFFFFF !important;
  border-color: var(--ink) !important;
}
[data-testid="stSegmentedControl"] button {
  font-size: 0.8rem !important;
  border-color: var(--border-strong) !important;
}

.kl-caption {
  font-size: 0.77rem;
  color: var(--ink-2);
  margin: -6px 0 8px;
}

/* Diagnostic Report Sheet */
.kl-report {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
}
.kl-report-bar { height: 3px; width: 100%; }
.kl-report-body { padding: 22px 24px 18px; }
.kl-report-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 16px;
}
.kl-report-meta {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.7rem;
  color: var(--ink-3);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kl-report-patient {
  font-family: "Newsreader", Georgia, serif;
  font-size: 1.48rem;
  font-weight: 500;
  color: var(--ink);
  margin: 2px 0 0;
  line-height: 1.2;
}
.kl-verdict {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.71rem;
  font-weight: 600;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  padding: 4px 10px;
  border-radius: 4px;
  border: 1px solid transparent;
  white-space: nowrap;
}
.kl-verdict.high { color: var(--crimson); background: var(--crimson-bg); border-color: var(--crimson-line); }
.kl-verdict.moderate { color: var(--amber); background: var(--amber-bg); border-color: var(--amber-line); }
.kl-verdict.low { color: var(--pine); background: var(--pine-bg); border-color: var(--pine-line); }

.kl-score-row {
  display: flex;
  align-items: baseline;
  gap: 20px;
  margin-bottom: 14px;
}
.kl-score-num {
  font-family: "Newsreader", Georgia, serif;
  font-size: 3.3rem;
  font-weight: 500;
  line-height: 1;
  letter-spacing: -0.03em;
  flex-shrink: 0;
}
.kl-score-lbl {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.69rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--ink-3);
  margin-bottom: 4px;
}
.kl-score-p {
  margin: 0;
  font-size: 0.82rem;
  color: var(--ink-2);
  line-height: 1.45;
}

/* Risk spectrum bar */
.kl-spec-track {
  position: relative;
  height: 8px;
  display: flex;
  border-radius: 999px;
  background: #ECE9E1;
}
.kl-zone-low  { width: 35%; background: #C6E2D0; border-radius: 999px 0 0 999px; }
.kl-zone-mod  { width: 30%; background: #EBD6B5; }
.kl-zone-high { width: 35%; background: #F2CCD6; border-radius: 0 999px 999px 0; }
.kl-spec-pin {
  position: absolute;
  top: -5px;
  width: 3px;
  height: 18px;
  background: var(--ink);
  border-radius: 2px;
  transform: translateX(-50%);
}
.kl-spec-ticks {
  position: relative;
  display: flex;
  justify-content: space-between;
  margin: 6px 0 16px;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.68rem;
  color: var(--ink-3);
}
.kl-spec-ticks span[style] {
  position: absolute;
  transform: translateX(-50%);
}

/* 3-col readout strip */
.kl-readout-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  padding: 14px 0;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  margin-bottom: 14px;
}
.kl-rk {
  display: block;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.66rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ink-3);
  margin-bottom: 2px;
}
.kl-rv { font-size: 0.84rem; font-weight: 600; color: var(--ink); }
.kl-mono { font-family: "IBM Plex Mono", ui-monospace, monospace; }

.kl-notice {
  padding: 9px 12px;
  margin-bottom: 14px;
  background: var(--warm);
  border: 1px solid var(--border);
  border-left: 3px solid var(--ink-2);
  font-size: 0.78rem;
  color: var(--ink-2);
}

.kl-params {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  font-size: 0.78rem;
  color: var(--ink-2);
  padding: 10px 0;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
}
.kl-params strong { color: var(--ink); }

/* Hairline factor table */
.kl-ftable {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.81rem;
  margin-bottom: 16px;
}
.kl-ftable th {
  text-align: left;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.67rem;
  font-weight: 500;
  text-transform: uppercase;
  color: var(--ink-3);
  padding: 6px 0;
  border-bottom: 1px solid var(--border-strong);
}
.kl-ftable td {
  padding: 8px 6px 8px 0;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
}
.kl-ftable tr:last-child td { border-bottom: none; }
.kl-fsub { display: block; font-size: 0.71rem; color: var(--ink-3); margin-top: 1px; }
.kl-num { text-align: right !important; }
.kl-imp-wrap {
  display: inline-flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  min-width: 96px;
}
.kl-imp-bar {
  width: 44px;
  height: 4px;
  background: #ECE9E1;
  border-radius: 2px;
  overflow: hidden;
}
.kl-imp-bar i { display: block; height: 100%; }
.kl-imp-val {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.76rem;
  font-weight: 600;
  min-width: 44px;
  text-align: right;
}

.kl-rec {
  padding: 6px 0 6px 12px;
  border-left: 2px solid var(--border-strong);
  margin-bottom: 8px;
}
.kl-rec.urgent  { border-left-color: var(--crimson); }
.kl-rec.warning { border-left-color: var(--amber); }
.kl-rec strong { display: block; font-size: 0.82rem; color: var(--ink); }
.kl-rec p { margin: 2px 0 0; font-size: 0.78rem; color: var(--ink-2); }

.kl-disclaimer {
  margin: 14px 0 0;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  font-size: 0.73rem;
  color: var(--ink-3);
  line-height: 1.45;
}

/* Metric strips (4-col & 5-col) */
.kl-mstrip {
  display: grid;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  margin-bottom: 18px;
}
.kl-mstrip.four { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.kl-mstrip.five { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.kl-mcell {
  padding: 15px 18px;
  border-right: 1px solid var(--border);
}
.kl-mcell:last-child { border-right: none; }
.kl-mlbl {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--ink-3);
}
.kl-mval {
  font-family: "Newsreader", Georgia, serif;
  font-size: 1.9rem;
  font-weight: 500;
  line-height: 1.15;
  margin-top: 4px;
  color: var(--ink);
}
.kl-msub { font-size: 0.74rem; color: var(--ink-2); margin-top: 2px; }

/* Benchmark HTML table */
.kl-table-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  margin: 16px 0 20px;
}
.kl-table-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 13px 18px;
  border-bottom: 1px solid var(--border);
}
.kl-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
}
.kl-table th {
  text-align: left;
  padding: 9px 14px;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.68rem;
  font-weight: 500;
  text-transform: uppercase;
  color: var(--ink-3);
  background: var(--warm);
  border-bottom: 1px solid var(--border);
}
.kl-table td {
  padding: 10px 14px;
  border-bottom: 1px solid var(--border);
}
.kl-table tr:last-child td { border-bottom: none; }
.kl-table tr.best { background: #FCFAF7; }
.kl-table tr.best td:first-child { box-shadow: inset 3px 0 0 var(--crimson); }
.kl-tag-active {
  display: inline-block;
  margin-left: 7px;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.65rem;
  font-weight: 600;
  text-transform: uppercase;
  color: var(--crimson);
  background: var(--crimson-bg);
  padding: 1px 6px;
  border-radius: 3px;
}

/* ST Slope visual guide strip */
.kl-slope-guide {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-top: -2px;
  margin-bottom: 10px;
}
.kl-slope-pill {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 6px 8px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--warm);
  font-size: 0.74rem;
  color: var(--ink-2);
}
.kl-slope-pill.active {
  border-color: var(--ink);
  background: var(--surface);
  color: var(--ink);
  font-weight: 600;
}

.kl-footer {
  margin-top: 28px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 0.76rem;
  color: var(--ink-3);
}
</style>
"""


# ==================== MODEL LOADING (CACHED) ====================
class _ExportedTree:
    """Adapter satu pohon keputusan hasil ekspor float32 agar antarmuka identik dengan sklearn."""

    def __init__(self, tree_dict: dict[str, Any]) -> None:
        self.f = tree_dict["f"]
        self.t = tree_dict["t"]
        self.l = tree_dict["l"]
        self.r = tree_dict["r"]
        self.v = tree_dict["v"]

    def predict_prob_row(self, x: np.ndarray) -> float:
        node = 0
        while self.l[node] != -1:
            node = self.l[node] if x[self.f[node]] <= self.t[node] else self.r[node]
        return float(self.v[node])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([1 if self.predict_prob_row(row) >= 0.5 else 0 for row in X], dtype=int)


class _ExportedPreprocessor:
    def __init__(self, data: dict[str, Any]) -> None:
        self.num_features = data["num_features"]
        self.cat_features = data["cat_features"]
        self.mean = data["scaler_mean"]
        self.scale = data["scaler_scale"]
        self.ohe_categories = data["ohe_categories"]

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        rows = []
        for i in range(len(df)):
            rec = df.iloc[i]
            vec = []
            for j, col in enumerate(self.num_features):
                vec.append(np.float32((float(rec[col]) - float(self.mean[j])) / float(self.scale[j])))
            for j, col in enumerate(self.cat_features):
                val = str(rec[col])
                for cat in self.ohe_categories[j][1:]:
                    vec.append(np.float32(1.0 if val == cat else 0.0))
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


class _ExportedRFModel:
    def __init__(self, data: dict[str, Any]) -> None:
        self.estimators_ = [_ExportedTree(tr) for tr in data["trees"]]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = []
        n = len(self.estimators_)
        for row in X:
            p1 = sum(est.predict_prob_row(row) for est in self.estimators_) / n
            out.append([1.0 - p1, p1])
        return np.asarray(out, dtype=np.float64)


@st.cache_resource(show_spinner="Memuat model Random Forest...")
def load_model_bundle() -> dict[str, Any]:
    if MODEL_BUNDLE_PATH.exists():
        try:
            bundle = joblib.load(MODEL_BUNDLE_PATH)
            probe = pd.DataFrame([HEALTHY_REF])[NUM_FEATURES + CAT_FEATURES]
            _ = bundle["model"].predict_proba(bundle["preprocessor"].transform(probe))
            return bundle
        except Exception:
            pass

    # Fallback lintas-versi scikit-learn / Python 3.14: muat ekspor tepat 300 pohon RF (max diff = 0.0)
    if RF_JSON_PATH.exists():
        data = json.loads(RF_JSON_PATH.read_text(encoding="utf-8"))
        return {
            "model_name": data.get("model_name", "Random Forest"),
            "preprocessor": _ExportedPreprocessor(data),
            "model": _ExportedRFModel(data),
            "nonzero_medians": data["nonzero_medians"],
            "category_risk_rates": data.get("category_risk_rates", {}),
        }

    from train_model import DATA_PATH, train_fast_rf_only

    return train_fast_rf_only(DATA_PATH)


@st.cache_data
def load_metadata() -> dict[str, Any]:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


# ==================== INFERENCE & EXPLAINABILITY ====================
def fmt_pct(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}".replace(".", ",") + "%"


def fmt_dec(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


def _format_val(feat: str, val: Any) -> str:
    if feat == "Age":
        return f"{int(val)} thn"
    if feat == "Sex":
        return "Laki-laki" if val == "M" else "Perempuan"
    if feat == "RestingBP":
        return f"{int(round(float(val)))} mmHg"
    if feat == "Cholesterol":
        return f"{int(round(float(val)))} mg/dL"
    if feat == "FastingBS":
        return "> 120 mg/dL" if int(val) == 1 else "≤ 120 mg/dL"
    if feat == "MaxHR":
        return f"{int(val)} bpm"
    if feat == "ExerciseAngina":
        return "Ya" if val == "Y" else "Tidak"
    if feat == "Oldpeak":
        return f"{float(val):.1f} mm"
    if feat == "ST_Slope":
        return "Flat (Datar)" if val == "Flat" else ("Up (Naik)" if val == "Up" else "Down (Turun)")
    return str(val)


def _clinical_flag(feat: str, val: Any) -> str:
    if feat == "ST_Slope":
        return "high" if val in ("Flat", "Down") else "normal"
    if feat == "ExerciseAngina":
        return "high" if val == "Y" else "normal"
    if feat == "ChestPainType":
        return "high" if val == "ASY" else ("watch" if val == "TA" else "normal")
    if feat == "Oldpeak":
        return "high" if float(val) >= 1.5 else ("watch" if float(val) >= 0.8 else "normal")
    if feat == "MaxHR":
        return "high" if int(val) < 120 else ("watch" if int(val) < 140 else "normal")
    if feat == "Cholesterol":
        return "high" if float(val) >= 240 else ("watch" if float(val) >= 200 else "normal")
    if feat == "RestingBP":
        return "high" if float(val) >= 140 else ("watch" if float(val) >= 130 else "normal")
    if feat == "FastingBS":
        return "watch" if int(val) == 1 else "normal"
    if feat == "RestingECG":
        return "watch" if val in ("ST", "LVH") else "normal"
    if feat == "Age":
        return "watch" if int(val) >= 55 else "normal"
    return "normal"


def _classify_triage(prob: float) -> dict[str, str]:
    if prob >= 0.65:
        return {
            "level": "high",
            "label": "Risiko Tinggi",
            "short": "Tinggi",
            "color": "#9F1239",
            "summary": "Probabilitas klinis tinggi. Disarankan rujukan ke dokter spesialis jantung (Sp.JP) untuk evaluasi lanjutan.",
        }
    if prob >= 0.35:
        return {
            "level": "moderate",
            "label": "Zona Perbatasan",
            "short": "Sedang",
            "color": "#9A3412",
            "summary": "Berada di area perbatasan. Perlu pemeriksaan ulang EKG, profil lipid lengkap, dan konsultasi dokter.",
        }
    return {
        "level": "low",
        "label": "Risiko Rendah",
        "short": "Rendah",
        "color": "#166534",
        "summary": "Indikator klinis berada pada rentang risiko rendah. Tetap lakukan pemeriksaan kesehatan secara berkala.",
    }


def _build_recommendations(rec: dict[str, Any], level: str, imp_notes: list[str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if level == "high":
        out.append({
            "priority": "urgent",
            "title": "Rujuk ke Spesialis Jantung (Sp.JP)",
            "detail": "Lakukan konfirmasi EKG 12-lead, ekokardiografi, atau uji latih lanjutan sesuai arahan dokter.",
        })
    elif level == "moderate":
        out.append({
            "priority": "warning",
            "title": "Jadwalkan Evaluasi Ulang (2–4 Minggu)",
            "detail": "Cek ulang tekanan darah, profil lipid (LDL/HDL/Trigliserida), dan konsultasikan ke dokter umum.",
        })
    else:
        out.append({
            "priority": "info",
            "title": "Kontrol Rutin & Pola Hidup Sehat",
            "detail": "Aktivitas aerobik rutin, batasi garam serta lemak jenuh, hindari rokok, dan cek kesehatan tahunan.",
        })

    if rec["ST_Slope"] in ("Flat", "Down") or float(rec["Oldpeak"]) >= 1.0:
        out.append({
            "priority": "warning",
            "title": "Tindak Lanjut Temuan Segmen ST",
            "detail": f"ST Slope {rec['ST_Slope']} dan Oldpeak {float(rec['Oldpeak']):.1f} mm merupakan indikator paling berpengaruh di model.",
        })
    if rec["ChestPainType"] == "ASY" and level != "low":
        out.append({
            "priority": "warning",
            "title": "Waspadai Silent Ischemia (ASY)",
            "detail": "79,0% kasus asimtomatik di data latih masuk kategori berisiko meski tanpa keluhan nyeri dada khas.",
        })
    if rec["ExerciseAngina"] == "Y":
        out.append({
            "priority": "warning",
            "title": "Batasi Aktivitas Berat Sementara",
            "detail": "Angina saat aktivitas (85,2% berisiko di dataset) perlu dievaluasi sebelum olahraga intensitas tinggi.",
        })
    if float(rec["RestingBP"]) >= 140:
        out.append({
            "priority": "info",
            "title": "Pantau Tekanan Darah",
            "detail": f"Tekanan darah {int(round(float(rec['RestingBP'])))} mmHg berada di rentang hipertensi (≥ 140 mmHg).",
        })
    if float(rec["Cholesterol"]) >= 240:
        out.append({
            "priority": "info",
            "title": "Cek Profil Lipid Lengkap",
            "detail": f"Kolesterol total {int(round(float(rec['Cholesterol'])))} mg/dL melewati batas tinggi (≥ 240 mg/dL).",
        })
    if int(rec["FastingBS"]) == 1:
        out.append({
            "priority": "info",
            "title": "Evaluasi Gula Darah & HbA1c",
            "detail": "Gula darah puasa > 120 mg/dL meningkatkan risiko kardiovaskular metabolik.",
        })
    if imp_notes:
        out.append({
            "priority": "info",
            "title": "Lengkapi Nilai Lab yang Diestimasi",
            "detail": " ".join(imp_notes),
        })
    return out


def run_single_inference(
    bundle: dict[str, Any],
    patient_name: str,
    raw_input: dict[str, Any],
    bp_unknown: bool = False,
    chol_unknown: bool = False,
) -> dict[str, Any]:
    medians = bundle["nonzero_medians"]
    imp_notes: list[str] = []

    bp = float(raw_input["RestingBP"])
    chol = float(raw_input["Cholesterol"])
    if bp_unknown or bp <= 0:
        bp = float(medians["RestingBP"])
        imp_notes.append(f"Tekanan darah diestimasi memakai median dataset ({int(round(bp))} mmHg).")
    if chol_unknown or chol <= 0:
        chol = float(medians["Cholesterol"])
        imp_notes.append(f"Kolesterol diestimasi memakai median non-nol dataset ({int(round(chol))} mg/dL).")

    rec = {
        "Age": int(raw_input["Age"]),
        "Sex": str(raw_input["Sex"]),
        "ChestPainType": str(raw_input["ChestPainType"]),
        "RestingBP": bp,
        "Cholesterol": chol,
        "FastingBS": int(raw_input["FastingBS"]),
        "RestingECG": str(raw_input["RestingECG"]),
        "MaxHR": int(raw_input["MaxHR"]),
        "ExerciseAngina": str(raw_input["ExerciseAngina"]),
        "Oldpeak": float(raw_input["Oldpeak"]),
        "ST_Slope": str(raw_input["ST_Slope"]),
    }

    all_feats = NUM_FEATURES + CAT_FEATURES
    X_enc = bundle["preprocessor"].transform(pd.DataFrame([rec])[all_feats])
    rf = bundle["model"]
    prob = float(rf.predict_proba(X_enc)[0, 1])
    pred = int(prob >= 0.5)
    votes = int(sum(int(est.predict(X_enc)[0]) for est in rf.estimators_))
    total_trees = len(rf.estimators_)
    triage = _classify_triage(prob)

    # Counterfactual local explanations (1 batched predict_proba call)
    cf_rows = [{**rec, feat: HEALTHY_REF[feat]} for feat in all_feats]
    cf_probs = rf.predict_proba(bundle["preprocessor"].transform(pd.DataFrame(cf_rows)[all_feats]))[:, 1]
    cat_rates = bundle.get("category_risk_rates", {})

    factors = []
    for feat, cf_p in zip(all_feats, cf_probs):
        impact = round(float(prob - cf_p) * 100, 1)
        val = rec[feat]
        flag = _clinical_flag(feat, val)
        note = ""
        if feat in cat_rates and str(val) in cat_rates[feat]:
            note = f"{cat_rates[feat][str(val)]:.1f}% pasien di data latih dengan nilai ini berisiko"
        elif feat == "Oldpeak" and float(val) >= 1.0:
            note = "Depresi ST ≥ 1,0 mm berkaitan dengan iskemia miokard"
        elif feat == "MaxHR" and int(val) < 130:
            note = "Detak jantung maks rendah (< 130 bpm)"
        elif feat == "RestingBP" and float(val) >= 140:
            note = "Tekanan darah ≥ 140 mmHg (indikasi hipertensi)"
        elif feat == "Cholesterol" and float(val) >= 240:
            note = "Kolesterol ≥ 240 mg/dL (kategori tinggi)"
        factors.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "display_value": _format_val(feat, val),
            "impact_pct": impact,
            "status": flag,
            "note": note,
        })

    rank_map = {"high": 2, "watch": 1, "normal": 0}
    factors.sort(key=lambda f: (rank_map[f["status"]], abs(f["impact_pct"])), reverse=True)

    return {
        "timestamp": datetime.now().strftime("%d %b, %H:%M"),
        "patient_name": patient_name.strip() or "Pasien Tanpa Nama",
        "prediction": pred,
        "risk_pct": round(prob * 100, 1),
        "votes": votes,
        "total_trees": total_trees,
        "triage": triage,
        "factors": factors,
        "recommendations": _build_recommendations(rec, triage["level"], imp_notes),
        "imputation_notes": imp_notes,
        "input": rec,
    }


def build_printable_report_html(res: dict[str, Any]) -> str:
    """Menghasilkan laporan skrining HTML bersih yang siap dibuka & dicetak sebagai PDF."""
    inp = res["input"]
    t = res["triage"]
    factors_html = "".join(
        f"<tr><td><strong>{html.escape(f['label'])}</strong></td>"
        f"<td>{html.escape(f['display_value'])}</td>"
        f"<td style='text-align:right;font-family:monospace'>{'+' if f['impact_pct']>0 else ''}{f['impact_pct']:.1f}%</td></tr>"
        for f in res["factors"][:6]
    )
    recs_html = "".join(
        f"<li><strong>{html.escape(r['title'])}:</strong> {html.escape(r['detail'])}</li>"
        for r in res["recommendations"]
    )
    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><title>Laporan Skrining — {html.escape(res['patient_name'])}</title>
<style>
body{{font-family:-apple-system,Segoe UI,sans-serif;max-width:740px;margin:32px auto;color:#171614;line-height:1.5}}
h1{{font-family:Georgia,serif;margin:0 0 4px}} .meta{{color:#57534E;font-size:13px;margin-bottom:20px}}
.box{{border-top:3px solid {t['color']};border-bottom:1px solid #E3DFD7;padding:16px 0;margin-bottom:18px}}
.pct{{font-family:Georgia,serif;font-size:42px;color:{t['color']};font-weight:600}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0 18px}}
th,td{{padding:7px 4px;border-bottom:1px solid #E3DFD7;text-align:left}}
.disc{{font-size:12px;color:#57534E;margin-top:20px;border-top:1px dashed #CDC7BC;padding-top:10px}}
</style></head><body>
<h1>KardioLab — Laporan Skrining Risiko Penyakit Jantung</h1>
<div class="meta">Pasien: <strong>{html.escape(res['patient_name'])}</strong> · Waktu: {html.escape(res['timestamp'])} · Model: Random Forest (300 Pohon, SMOTE)</div>
<div class="box">
  <div class="pct">{fmt_pct(res['risk_pct'], 1)} — {html.escape(t['label'])}</div>
  <p>{html.escape(t['summary'])}</p>
  <div>Klasifikasi (≥50%): <strong>{'Berisiko (1)' if res['prediction']==1 else 'Normal (0)'}</strong> · Voting Random Forest: <strong>{res['votes']} / {res['total_trees']} pohon</strong></div>
</div>
<h3>Parameter Klinis</h3>
<p>Usia {inp['Age']} thn · JK {inp['Sex']} · Nyeri Dada {inp['ChestPainType']} · TD {int(round(inp['RestingBP']))} mmHg · Kolesterol {int(round(inp['Cholesterol']))} mg/dL · Gula Puasa {'>120' if inp['FastingBS']==1 else '≤120'} · EKG {inp['RestingECG']} · MaxHR {inp['MaxHR']} bpm · Angina Olahraga {inp['ExerciseAngina']} · Oldpeak {inp['Oldpeak']} mm · ST Slope {inp['ST_Slope']}</p>
<h3>Faktor Penggerak Prediksi</h3>
<table><thead><tr><th>Parameter</th><th>Nilai</th><th style="text-align:right">Delta Probabilitas</th></tr></thead><tbody>{factors_html}</tbody></table>
<h3>Catatan Tindak Lanjut</h3><ul>{recs_html}</ul>
<div class="disc">Disclaimer: Hasil ini merupakan alat bantu skrining berbasis machine learning (PPD Kelompok 4), bukan diagnosis medis final pengganti pemeriksaan dokter.</div>
</body></html>"""


# ==================== EDITORIAL MATPLOTLIB CHARTS (CACHED) ====================
@st.cache_data
def render_smote_png(meta: dict[str, Any]) -> bytes:
    rows = sorted(meta["smote_comparison"], key=lambda r: r["acc_after"])
    models = [r["model"].replace("Stacking Metamodel", "Stacking\nMetamodel").replace("Logistic Regression", "Logistic\nRegression") for r in rows]
    before = [r["acc_before"] * 100 for r in rows]
    after = [r["acc_after"] * 100 for r in rows]
    x = np.arange(len(models))
    w = 0.35

    fig, ax = plt.subplots(figsize=(6.8, 3.85), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.yaxis.grid(True, linestyle="-", color="#ECE9E1", zorder=0)
    ax.set_axisbelow(True)

    b1 = ax.bar(x - w / 2 - 0.015, before, width=w, color="#D5D0C7", zorder=2)
    b2 = ax.bar(x + w / 2 + 0.015, after, width=w, color=["#9F1239" if r["model"] == "Random Forest" else "#292524" for r in rows], zorder=2)

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=8, color="#8A847C")
    for rect, r in zip(b2, rows):
        h = rect.get_height()
        c = "#9F1239" if r["model"] == "Random Forest" else "#171614"
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=c)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.8)
    for tick, r in zip(ax.get_xticklabels(), rows):
        if r["model"] == "Random Forest":
            tick.set_color("#9F1239")
            tick.set_fontweight("bold")
    ax.set_ylim(72, 93.5)
    ax.set_ylabel("Accuracy (%)", fontsize=9, color="#57534E")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CDC7BC")
    ax.legend(
        handles=[
            Patch(facecolor="#D5D0C7", label="Sebelum SMOTE"),
            Patch(facecolor="#292524", label="Sesudah SMOTE"),
            Patch(facecolor="#9F1239", label="Random Forest"),
        ],
        loc="upper left", frameon=False, ncol=3, fontsize=8.4,
    )
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data
def render_fi_png(meta: dict[str, Any]) -> bytes:
    items = meta["feature_importance"][:10][::-1]
    feats = [x["feature"] for x in items]
    imps = [x["importance"] * 100 for x in items]
    y = np.arange(len(feats))
    max_v = max(imps) * 1.18

    fig, ax = plt.subplots(figsize=(6.8, 3.85), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.barh(y, [max_v] * len(feats), height=0.56, color="#F4F2EC", zorder=1)
    ax.barh(y, imps, height=0.56, color=["#9F1239" if i >= len(feats) - 3 else "#292524" for i in range(len(feats))], zorder=2)

    for yi, v, idx in zip(y, imps, range(len(feats))):
        c = "#9F1239" if idx >= len(feats) - 3 else "#171614"
        ax.text(v + 0.35, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=c)

    ax.set_yticks(y)
    ax.set_yticklabels(feats, fontsize=9, family="monospace")
    for tick, idx in zip(ax.get_yticklabels(), range(len(feats))):
        tick.set_color("#9F1239" if idx >= len(feats) - 3 else "#171614")
        if idx >= len(feats) - 3:
            tick.set_fontweight("bold")
    ax.set_xlim(0, max_v + 1.8)
    ax.set_xlabel("Importance (%)", fontsize=9, color="#57534E")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CDC7BC")
    ax.tick_params(axis="y", length=0)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data
def render_roc_png(meta: dict[str, Any]) -> bytes:
    models = meta["metrics_after_smote"]
    palette = ["#9F1239", "#171614", "#1D4ED8", "#9A3412", "#6D28D9", "#8A847C"]

    fig, ax = plt.subplots(figsize=(6.2, 4.1), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, color="#ECE9E1", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.plot([0, 1], [0, 1], "--", color="#B8B2A7", linewidth=1.1, label="Random (0,500)")

    for i, m in enumerate(models):
        fpr = [p["fpr"] for p in m["roc_curve"]]
        tpr = [p["tpr"] for p in m["roc_curve"]]
        is_best = i == 0
        ax.plot(
            fpr, tpr,
            color=palette[i % len(palette)],
            linewidth=2.5 if is_best else 1.4,
            alpha=1.0 if is_best else 0.8,
            label=f"{m['model']} (AUC {m['roc_auc']:.4f})",
            zorder=5 if is_best else 3,
        )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=9, color="#57534E")
    ax.set_ylabel("True Positive Rate", fontsize=9, color="#57534E")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#CDC7BC")
    ax.spines["left"].set_color("#CDC7BC")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E3DFD7", fontsize=8.2)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ==================== RENDER REPORT CARD HTML ====================
def _clean_html(markup: str) -> str:
    """Hilangkan indentasi tiap baris agar CommonMark tidak pernah menganggap HTML sebagai code block."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render_report_html(res: dict[str, Any]) -> str:
    t = res["triage"]
    inp = res["input"]
    pct = max(0.0, min(100.0, res["risk_pct"]))

    imp_html = ""
    if res["imputation_notes"]:
        imp_html = (
            f'<div class="kl-notice"><strong>Imputasi otomatis:</strong> '
            f'{html.escape(" ".join(res["imputation_notes"]))}</div>'
        )

    params = [
        ("Usia", f"{inp['Age']} thn"),
        ("JK", inp["Sex"]),
        ("Nyeri", inp["ChestPainType"]),
        ("TD", f"{int(round(inp['RestingBP']))} mmHg"),
        ("Kol", f"{int(round(inp['Cholesterol']))} mg/dL"),
        ("Gula", ">120" if inp["FastingBS"] == 1 else "≤120"),
        ("EKG", inp["RestingECG"]),
        ("MaxHR", f"{inp['MaxHR']} bpm"),
        ("Angina", inp["ExerciseAngina"]),
        ("Oldpeak", f"{inp['Oldpeak']} mm"),
        ("Slope", inp["ST_Slope"]),
    ]
    params_html = "".join(f"<span>{k} <strong>{html.escape(str(v))}</strong></span>" for k, v in params)

    top_f = res["factors"][:6]
    max_abs = max([abs(f["impact_pct"]) for f in top_f] + [10.0])
    factor_rows = []
    for f in top_f:
        val = f["impact_pct"]
        sign = "+" if val > 0 else ""
        col = "#9F1239" if val >= 1 else ("#166534" if val <= -1 else "#8A847C")
        bar_w = min(100, int(round(abs(val) / max_abs * 100)))
        txt = f"{sign}{val:.1f}".replace(".", ",") + "%" if abs(val) >= 0.5 else "0,0%"
        note_html = f'<span class="kl-fsub">{html.escape(f["note"])}</span>' if f["note"] else ""
        factor_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(f['label'])}</strong>{note_html}</td>"
            f"<td>{html.escape(f['display_value'])}</td>"
            f'<td class="kl-num"><div class="kl-imp-wrap">'
            f'<span class="kl-imp-bar"><i style="width:{bar_w}%;background:{col}"></i></span>'
            f'<span class="kl-imp-val" style="color:{col}">{txt}</span>'
            f"</div></td></tr>"
        )

    recs_html = "".join(
        f'<div class="kl-rec {html.escape(r["priority"])}">'
        f'<strong>{html.escape(r["title"])}</strong>'
        f'<p>{html.escape(r["detail"])}</p></div>'
        for r in res["recommendations"]
    )

    bin_txt = "Berisiko (1)" if res["prediction"] == 1 else "Normal (0)"
    bin_col = "#9F1239" if res["prediction"] == 1 else "#166534"

    return _clean_html(f"""
    <div class="kl-report">
      <div class="kl-report-bar" style="background:{t['color']}"></div>
      <div class="kl-report-body">
        <div class="kl-report-head">
          <div>
            <div class="kl-report-meta">{html.escape(res['timestamp'])} · RANDOM FOREST (SMOTE)</div>
            <div class="kl-report-patient">{html.escape(res['patient_name'])}</div>
          </div>
          <span class="kl-verdict {t['level']}">{html.escape(t['label'])}</span>
        </div>
        <div class="kl-score-row">
          <div class="kl-score-num" style="color:{t['color']}">{fmt_pct(pct, 1)}</div>
          <div>
            <div class="kl-score-lbl">Probabilitas Risiko Jantung</div>
            <p class="kl-score-p">{html.escape(t['summary'])}</p>
          </div>
        </div>
        <div class="kl-spec-track">
          <div class="kl-zone-low"></div>
          <div class="kl-zone-mod"></div>
          <div class="kl-zone-high"></div>
          <div class="kl-spec-pin" style="left:{pct:.1f}%"></div>
        </div>
        <div class="kl-spec-ticks">
          <span>0%</span>
          <span style="left:35%">35%</span>
          <span style="left:50%">50%</span>
          <span style="left:65%">65%</span>
          <span>100%</span>
        </div>
        <div class="kl-readout-grid">
          <div>
            <span class="kl-rk">Klasifikasi (≥50%)</span>
            <span class="kl-rv" style="color:{bin_col}">{bin_txt}</span>
          </div>
          <div>
            <span class="kl-rk">Voting 300 Pohon</span>
            <span class="kl-rv kl-mono">{res['votes']} / {res['total_trees']} pohon</span>
          </div>
          <div>
            <span class="kl-rk">Engine Inferensi</span>
            <span class="kl-rv kl-mono" style="white-space:nowrap;">RF · joblib</span>
          </div>
        </div>
        {imp_html}
        <div class="kl-kicker" style="margin-top:0">Parameter Tercatat</div>
        <div class="kl-params">{params_html}</div>
        <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
          <span class="kl-kicker" style="margin:0">Faktor Penggerak Prediksi</span>
          <span style="font-size:0.72rem;color:#8A847C;">Delta probabilitas vs referensi normal</span>
        </div>
        <table class="kl-ftable">
          <thead><tr><th>Parameter</th><th>Nilai</th><th class="kl-num">Dampak</th></tr></thead>
          <tbody>{"".join(factor_rows)}</tbody>
        </table>
        <div class="kl-kicker">Catatan Tindak Lanjut</div>
        {recs_html}
        <p class="kl-disclaimer">
          Hasil ini merupakan keluaran model machine learning untuk skrining awal dan keperluan akademik, bukan diagnosis medis pengganti pemeriksaan dokter.
        </p>
      </div>
    </div>
    """)


# ==================== SESSION STATE INITIALIZATION ====================
def init_state() -> None:
    defaults = {
        "patient_name": "",
        "Age": 54,
        "Sex": "Laki-laki",
        "RestingBP": 130,
        "bp_unknown": False,
        "Cholesterol": 225,
        "chol_unknown": False,
        "FastingBS": "Normal (≤ 120)",
        "ChestPainType": "ATA",
        "ExerciseAngina": "Tidak (N)",
        "RestingECG": "Normal",
        "MaxHR": 150,
        "Oldpeak": 0.5,
        "ST_Slope": "Up",
        "last_result": None,
        "history": [],
        "batch_df": None,
        "batch_meta": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(preset_key: str, bundle: dict[str, Any]) -> None:
    p = DEMO_PRESETS[preset_key]
    st.session_state["patient_name"] = p["patient_name"]
    st.session_state["Age"] = p["Age"]
    st.session_state["Sex"] = "Laki-laki" if p["Sex"] == "M" else "Perempuan"
    st.session_state["RestingBP"] = p["RestingBP"]
    st.session_state["bp_unknown"] = False
    st.session_state["Cholesterol"] = p["Cholesterol"]
    st.session_state["chol_unknown"] = False
    st.session_state["FastingBS"] = "Tinggi (> 120)" if p["FastingBS"] == 1 else "Normal (≤ 120)"
    st.session_state["ChestPainType"] = p["ChestPainType"]
    st.session_state["ExerciseAngina"] = "Ya (Y)" if p["ExerciseAngina"] == "Y" else "Tidak (N)"
    st.session_state["RestingECG"] = p["RestingECG"]
    st.session_state["MaxHR"] = p["MaxHR"]
    st.session_state["Oldpeak"] = float(p["Oldpeak"])
    st.session_state["ST_Slope"] = p["ST_Slope"]

    res = run_single_inference(bundle, p["patient_name"], p, False, False)
    st.session_state["last_result"] = res
    st.session_state["history"].insert(0, res)
    st.session_state["history"] = st.session_state["history"][:50]


def _reset_form() -> None:
    st.session_state["patient_name"] = ""
    st.session_state["Age"] = 54
    st.session_state["Sex"] = "Laki-laki"
    st.session_state["RestingBP"] = 130
    st.session_state["bp_unknown"] = False
    st.session_state["Cholesterol"] = 225
    st.session_state["chol_unknown"] = False
    st.session_state["FastingBS"] = "Normal (≤ 120)"
    st.session_state["ChestPainType"] = "ATA"
    st.session_state["ExerciseAngina"] = "Tidak (N)"
    st.session_state["RestingECG"] = "Normal"
    st.session_state["MaxHR"] = 150
    st.session_state["Oldpeak"] = 0.5
    st.session_state["ST_Slope"] = "Up"


def _process_batch_df(df: pd.DataFrame, filename: str, bundle: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    required = NUM_FEATURES + CAT_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan di CSV: {', '.join(missing)}")
    if len(df) == 0:
        raise ValueError("File CSV tidak memiliki baris data.")
    if len(df) > 500:
        raise ValueError("Maksimal 500 baris pasien per unggahan.")

    medians = bundle["nonzero_medians"]
    work = df[required].copy()
    for col in NUM_FEATURES:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    chol_mask = work["Cholesterol"].isna() | (work["Cholesterol"] <= 0)
    bp_mask = work["RestingBP"].isna() | (work["RestingBP"] <= 0)
    imp_chol = int(chol_mask.sum())
    imp_bp = int(bp_mask.sum())
    work.loc[chol_mask, "Cholesterol"] = medians["Cholesterol"]
    work.loc[bp_mask, "RestingBP"] = medians["RestingBP"]

    if work.isna().any().any():
        bad = [c for c in required if work[c].isna().any()]
        raise ValueError(f"Ada nilai kosong/tidak valid pada kolom: {', '.join(bad)}")

    X_enc = bundle["preprocessor"].transform(work)
    probs = bundle["model"].predict_proba(X_enc)[:, 1]

    id_col = next((c for c in ("PatientID", "patient_id", "Nama", "Name", "ID", "id") if c in df.columns), None)
    out = work.copy()
    out.insert(0, "PatientID", df[id_col].astype(str).values if id_col else [f"Pasien-{i+1:03d}" for i in range(len(work))])
    out["RestingBP"] = out["RestingBP"].round().astype(int)
    out["Cholesterol"] = out["Cholesterol"].round().astype(int)
    out["Risiko (%)"] = np.round(probs * 100, 1)
    out["Prediksi"] = np.where(probs >= 0.5, "Berisiko", "Normal")
    out["Triase"] = [
        "Tinggi" if p >= 0.65 else ("Sedang" if p >= 0.35 else "Rendah")
        for p in probs
    ]

    summary = {
        "filename": filename,
        "total": len(out),
        "high": int((probs >= 0.65).sum()),
        "moderate": int(((probs >= 0.35) & (probs < 0.65)).sum()),
        "low": int((probs < 0.35).sum()),
        "avg_risk": round(float(np.mean(probs) * 100), 1),
        "imp_chol": imp_chol,
        "imp_bp": imp_bp,
        "medians": medians,
    }
    return out, summary


# ==================== MAIN APPLICATION ====================
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()

    bundle = load_model_bundle()
    meta = load_metadata()
    best_acc = meta.get("best_model", {}).get("accuracy", 0.8913) * 100

    # Top Masthead
    st.markdown(
        f"""
        <div class="kl-masthead">
          <div class="kl-brand">
            <svg width="26" height="18" viewBox="0 0 28 20" fill="none">
              <path d="M1 11h5.2l2.4-7.5 3.4 13.5 3.1-9.2 2 3.2H27" stroke="#9F1239" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <span class="kl-brand-name">KardioLab</span>
            <span class="kl-brand-sep">/</span>
            <span class="kl-brand-sub">PPD Kel. 4</span>
          </div>
          <div class="kl-readout">RF-300 (Streamlit · joblib) · {fmt_pct(best_acc, 1)} Acc</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hist_len = len(st.session_state["history"])
    tab_screen, tab_batch, tab_hist, tab_eval = st.tabs(
        ["Skrining", "Batch CSV", f"Riwayat ({hist_len})", "Evaluasi Model"]
    )

    # ==================== TAB 1: SKRINING ====================
    with tab_screen:
        head_l, head_r = st.columns([1.25, 0.95], vertical_alignment="bottom")
        with head_l:
            st.markdown(
                '<h1 class="kl-h1">Skrining Risiko Jantung</h1>'
                '<p class="kl-lead">Penilaian probabilitas penyakit jantung berbasis tanda vital, gejala angina, dan parameter EKG.</p>',
                unsafe_allow_html=True,
            )
        with head_r:
            st.markdown('<div class="kl-kicker" style="margin-bottom:6px;">Uji Contoh Kasus</div>', unsafe_allow_html=True)
            pb1, pb2, pb3, pb4 = st.columns([1, 1.15, 1.25, 0.85])
            pb1.button("Normal", on_click=_apply_preset, args=("low_risk", bundle), use_container_width=True)
            pb2.button("Perbatasan", on_click=_apply_preset, args=("moderate_risk", bundle), use_container_width=True)
            pb3.button("Risiko Tinggi", on_click=_apply_preset, args=("high_risk", bundle), use_container_width=True)
            pb4.button("Reset", on_click=_reset_form, use_container_width=True)

        st.markdown('<hr class="kl-divider" style="margin-top:4px;margin-bottom:18px;"/>', unsafe_allow_html=True)

        col_form, col_report = st.columns([1.05, 0.95], gap="large")

        with col_form:
            with st.container(border=True, key="card_intake"):
                st.markdown('<div class="kl-kicker" style="margin-top:0">01 / Data Pasien &amp; Lab Dasar</div>', unsafe_allow_html=True)
                r1a, r1b = st.columns([1.35, 1])
                with r1a:
                    patient_name = st.text_input("Nama / No. RM (opsional)", key="patient_name", placeholder="Tn. Ahmad / RM-041")
                with r1b:
                    sex_ui = st.segmented_control("Jenis Kelamin", ["Laki-laki", "Perempuan"], key="Sex") or "Laki-laki"

                r2a, r2b, r2c = st.columns(3)
                with r2a:
                    age = st.number_input("Usia (thn)", min_value=18, max_value=100, step=1, key="Age")
                with r2b:
                    resting_bp = st.number_input(
                        "Tekanan Darah (mmHg)", min_value=60, max_value=250, step=1,
                        key="RestingBP", disabled=st.session_state["bp_unknown"],
                    )
                with r2c:
                    cholesterol = st.number_input(
                        "Kolesterol (mg/dL)", min_value=80, max_value=650, step=1,
                        key="Cholesterol", disabled=st.session_state["chol_unknown"],
                    )

                na1, na2, na3 = st.columns(3)
                with na2:
                    bp_unknown = st.checkbox("TD N/A (median)", key="bp_unknown")
                with na3:
                    chol_unknown = st.checkbox("Kol. N/A (median)", key="chol_unknown")

                fbs_ui = st.segmented_control(
                    "Gula Darah Puasa (FastingBS)", ["Normal (≤ 120)", "Tinggi (> 120)"], key="FastingBS"
                ) or "Normal (≤ 120)"

                st.markdown('<hr class="kl-divider"/>', unsafe_allow_html=True)
                st.markdown('<div class="kl-kicker">02 / Anamnesis Gejala Dada</div>', unsafe_allow_html=True)

                cp_ui = st.segmented_control(
                    "Tipe Nyeri Dada (ChestPainType)", ["ATA", "NAP", "TA", "ASY"], key="ChestPainType"
                ) or "ATA"
                st.markdown(f'<div class="kl-caption">{html.escape(CHEST_PAIN_INFO[cp_ui])}</div>', unsafe_allow_html=True)

                angina_ui = st.segmented_control(
                    "Angina Saat Aktivitas / Olahraga (ExerciseAngina)", ["Tidak (N)", "Ya (Y)"], key="ExerciseAngina"
                ) or "Tidak (N)"

                st.markdown('<hr class="kl-divider"/>', unsafe_allow_html=True)
                st.markdown('<div class="kl-kicker">03 / Rekam EKG &amp; Tes Beban</div>', unsafe_allow_html=True)

                ecg_ui = st.segmented_control(
                    "EKG Istirahat (RestingECG)", ["Normal", "ST", "LVH"], key="RestingECG"
                ) or "Normal"

                r3a, r3b = st.columns(2)
                with r3a:
                    max_hr = st.number_input("Detak Jantung Maks. (bpm)", min_value=50, max_value=230, step=1, key="MaxHR")
                with r3b:
                    oldpeak = st.number_input("Depresi ST / Oldpeak (mm)", min_value=-2.6, max_value=6.2, step=0.1, format="%.1f", key="Oldpeak")

                slope_ui = st.segmented_control(
                    "Kemiringan Segmen ST (ST_Slope)", ["Up", "Flat", "Down"], key="ST_Slope"
                ) or "Up"
                st.markdown(
                    f"""
                    <div class="kl-slope-guide">
                      <div class="kl-slope-pill {'active' if slope_ui=='Up' else ''}">
                        <svg width="24" height="12" viewBox="0 0 28 14" fill="none"><path d="M1 12 L10 11 L27 2" stroke="{'#9F1239' if slope_ui=='Up' else '#8A847C'}" stroke-width="1.8" stroke-linecap="round"/></svg>
                        <span>Up · Menanjak</span>
                      </div>
                      <div class="kl-slope-pill {'active' if slope_ui=='Flat' else ''}">
                        <svg width="24" height="12" viewBox="0 0 28 14" fill="none"><path d="M1 7 L27 7" stroke="{'#9F1239' if slope_ui=='Flat' else '#8A847C'}" stroke-width="1.8" stroke-linecap="round"/></svg>
                        <span>Flat · Datar</span>
                      </div>
                      <div class="kl-slope-pill {'active' if slope_ui=='Down' else ''}">
                        <svg width="24" height="12" viewBox="0 0 28 14" fill="none"><path d="M1 2 L10 3 L27 12" stroke="{'#9F1239' if slope_ui=='Down' else '#8A847C'}" stroke-width="1.8" stroke-linecap="round"/></svg>
                        <span>Down · Menurun</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                submit_clicked = st.button("Hitung Risiko", type="primary", use_container_width=True)
                if submit_clicked:
                    payload = {
                        "Age": int(age),
                        "Sex": "M" if sex_ui == "Laki-laki" else "F",
                        "ChestPainType": cp_ui,
                        "RestingBP": float(resting_bp),
                        "Cholesterol": float(cholesterol),
                        "FastingBS": 1 if "Tinggi" in fbs_ui else 0,
                        "RestingECG": ecg_ui,
                        "MaxHR": int(max_hr),
                        "ExerciseAngina": "Y" if "Ya" in angina_ui else "N",
                        "Oldpeak": float(oldpeak),
                        "ST_Slope": slope_ui,
                    }
                    res = run_single_inference(bundle, patient_name, payload, bp_unknown, chol_unknown)
                    st.session_state["last_result"] = res
                    st.session_state["history"].insert(0, res)
                    st.session_state["history"] = st.session_state["history"][:50]
                    st.rerun()

        with col_report:
            res = st.session_state.get("last_result")
            if res is None:
                st.markdown(
                    """
                    <div class="kl-report">
                      <div class="kl-report-body" style="padding:32px 26px;">
                        <div class="kl-kicker" style="margin-top:0">Laporan Skrining</div>
                        <div class="kl-report-patient" style="margin-bottom:8px;">Belum ada hasil pemeriksaan</div>
                        <p class="kl-score-p" style="margin-bottom:20px;">
                          Lengkapi parameter klinis di sebelah kiri lalu klik <strong>Hitung Risiko</strong>, atau pilih salah satu contoh kasus di atas untuk melihat estimasi probabilitas dan kontribusi fitur dari model Random Forest.
                        </p>
                        <div style="border-top:1px solid #E3DFD7;padding-top:14px;font-size:0.8rem;color:#57534E;display:grid;gap:7px;">
                          <div><strong class="kl-mono" style="color:#166534;display:inline-block;width:64px;">&lt; 35%</strong> Risiko rendah (profil cenderung normal)</div>
                          <div><strong class="kl-mono" style="color:#9A3412;display:inline-block;width:64px;">35–64%</strong> Zona perbatasan, disarankan evaluasi ulang</div>
                          <div><strong class="kl-mono" style="color:#9F1239;display:inline-block;width:64px;">≥ 65%</strong> Risiko tinggi, prioritas rujukan Sp.JP</div>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(render_report_html(res), unsafe_allow_html=True)
                st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
                st.download_button(
                    label="Unduh Laporan Skrining (.html siap cetak PDF)",
                    data=build_printable_report_html(res).encode("utf-8"),
                    file_name=f"laporan_kardiolab_{res['patient_name'].lower().replace(' ', '_')}.html",
                    mime="text/html",
                    use_container_width=True,
                )

    # ==================== TAB 2: BATCH CSV ====================
    with tab_batch:
        bh1, bh2, bh3 = st.columns([1.6, 0.7, 0.8], vertical_alignment="bottom")
        with bh1:
            st.markdown(
                '<h1 class="kl-h1">Skrining Massal (CSV)</h1>'
                '<p class="kl-lead">Proses antrean poli atau hasil medical check-up hingga 500 pasien dalam sekali unggah.</p>',
                unsafe_allow_html=True,
            )
        sample_csv_bytes = pd.DataFrame(SAMPLE_BATCH_ROWS).to_csv(index=False).encode("utf-8")
        with bh2:
            st.download_button(
                "Unduh Template CSV",
                data=sample_csv_bytes,
                file_name="contoh_pasien_skrining.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with bh3:
            if st.button("Muat Demo 10 Pasien", type="primary", use_container_width=True):
                demo_df = pd.DataFrame(SAMPLE_BATCH_ROWS)
                out_df, summary = _process_batch_df(demo_df, "contoh_pasien_skrining.csv", bundle)
                st.session_state["batch_df"] = out_df
                st.session_state["batch_meta"] = summary

        uploaded = st.file_uploader(
            "Unggah berkas CSV pasien (kolom wajib: Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope)",
            type=["csv"],
        )
        if uploaded is not None:
            try:
                raw_csv = pd.read_csv(uploaded)
                out_df, summary = _process_batch_df(raw_csv, uploaded.name, bundle)
                st.session_state["batch_df"] = out_df
                st.session_state["batch_meta"] = summary
            except Exception as exc:
                st.error(f"Gagal memproses CSV: {exc}")

        bdf = st.session_state.get("batch_df")
        bmeta = st.session_state.get("batch_meta")
        if bdf is not None and bmeta is not None:
            st.markdown(
                f"""
                <div class="kl-mstrip four">
                  <div class="kl-mcell">
                    <div class="kl-mlbl">Total Pasien</div>
                    <div class="kl-mval">{bmeta['total']}</div>
                    <div class="kl-msub">Rata-rata risiko {fmt_pct(bmeta['avg_risk'], 1)}</div>
                  </div>
                  <div class="kl-mcell">
                    <div class="kl-mlbl">Risiko Tinggi</div>
                    <div class="kl-mval" style="color:#9F1239">{bmeta['high']}</div>
                    <div class="kl-msub">Probabilitas ≥ 65%</div>
                  </div>
                  <div class="kl-mcell">
                    <div class="kl-mlbl">Zona Perbatasan</div>
                    <div class="kl-mval" style="color:#9A3412">{bmeta['moderate']}</div>
                    <div class="kl-msub">Probabilitas 35–64%</div>
                  </div>
                  <div class="kl-mcell">
                    <div class="kl-mlbl">Risiko Rendah</div>
                    <div class="kl-mval" style="color:#166534">{bmeta['low']}</div>
                    <div class="kl-msub">Probabilitas &lt; 35%</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            imp_msgs = []
            if bmeta["imp_chol"] > 0:
                imp_msgs.append(f"{bmeta['imp_chol']} baris kolesterol bernilai 0/kosong diisi median ({int(round(bmeta['medians']['Cholesterol']))} mg/dL).")
            if bmeta["imp_bp"] > 0:
                imp_msgs.append(f"{bmeta['imp_bp']} baris tekanan darah bernilai 0/kosong diisi median ({int(round(bmeta['medians']['RestingBP']))} mmHg).")
            if imp_msgs:
                st.markdown(f'<div class="kl-notice"><strong>Imputasi otomatis:</strong> {html.escape(" ".join(imp_msgs))}</div>', unsafe_allow_html=True)

            fc1, fc2, fc3 = st.columns([1.4, 1.0, 0.8], vertical_alignment="bottom")
            with fc1:
                triage_filter = st.segmented_control("Filter Triase", ["Semua", "Tinggi", "Sedang", "Rendah"], default="Semua") or "Semua"
            with fc2:
                q_search = st.text_input("Cari ID Pasien", placeholder="PS-002")
            with fc3:
                st.download_button(
                    "Ekspor Hasil CSV",
                    data=bdf.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_batch_kardiolab.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            view_df = bdf.copy()
            if triage_filter != "Semua":
                view_df = view_df[view_df["Triase"] == triage_filter]
            if q_search.strip():
                view_df = view_df[view_df["PatientID"].str.contains(q_search.strip(), case=False, na=False)]

            st.dataframe(
                view_df[["PatientID", "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "ST_Slope", "Risiko (%)", "Triase"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Risiko (%)": st.column_config.ProgressColumn("Risiko (%)", format="%.1f%%", min_value=0.0, max_value=100.0),
                },
            )

            # Deep-dive inspect any patient from batch right below
            with st.expander("Inspeksi Detail Faktor Risiko per Pasien Batch"):
                chosen_pid = st.selectbox("Pilih ID Pasien dari hasil batch", options=bdf["PatientID"].tolist())
                if chosen_pid:
                    row = bdf[bdf["PatientID"] == chosen_pid].iloc[0].to_dict()
                    detail_res = run_single_inference(bundle, chosen_pid, row, False, False)
                    st.markdown(render_report_html(detail_res), unsafe_allow_html=True)

    # ==================== TAB 3: RIWAYAT ====================
    with tab_hist:
        hh1, hh2, hh3 = st.columns([1.8, 0.7, 0.6], vertical_alignment="bottom")
        with hh1:
            st.markdown(
                '<h1 class="kl-h1">Riwayat Sesi</h1>'
                '<p class="kl-lead">Rekam hasil skrining pasien yang dianalisis selama sesi ini berlangsung.</p>',
                unsafe_allow_html=True,
            )
        hist = st.session_state["history"]
        if hist:
            hist_rows = [
                {
                    "Waktu": h["timestamp"],
                    "Pasien": h["patient_name"],
                    "Usia": h["input"]["Age"],
                    "JK": h["input"]["Sex"],
                    "Nyeri": h["input"]["ChestPainType"],
                    "ST_Slope": h["input"]["ST_Slope"],
                    "Oldpeak": h["input"]["Oldpeak"],
                    "Risiko (%)": h["risk_pct"],
                    "Triase": h["triage"]["short"],
                }
                for h in hist
            ]
            hist_df = pd.DataFrame(hist_rows)
            with hh2:
                st.download_button(
                    "Ekspor CSV",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="riwayat_kardiolab.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with hh3:
                if st.button("Hapus Semua", use_container_width=True):
                    st.session_state["history"] = []
                    st.rerun()

            st.dataframe(
                hist_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Risiko (%)": st.column_config.ProgressColumn("Risiko (%)", format="%.1f%%", min_value=0.0, max_value=100.0),
                },
            )
        else:
            st.markdown(
                '<div class="kl-report"><div class="kl-report-body" style="text-align:center;color:#57534E;padding:34px;">'
                'Belum ada catatan skrining. Jalankan analisis pada tab <strong>Skrining</strong> untuk mulai merekam hasil.'
                "</div></div>",
                unsafe_allow_html=True,
            )

    # ==================== TAB 4: EVALUASI MODEL ====================
    with tab_eval:
        st.markdown(
            '<h1 class="kl-h1">Evaluasi &amp; Perbandingan Model</h1>'
            '<p class="kl-lead">Benchmark enam algoritma klasifikasi sebelum dan sesudah SMOTE pada dataset Heart Failure Prediction (n = 918, data uji = 184).</p>',
            unsafe_allow_html=True,
        )

        if meta:
            best = meta["best_model"]
            st.markdown(
                f"""
                <div class="kl-mstrip five">
                  <div class="kl-mcell">
                    <div class="kl-mlbl">Accuracy (Uji)</div>
                    <div class="kl-mval" style="color:#9F1239">{fmt_pct(best['accuracy']*100, 2)}</div>
                    <div class="kl-msub">Random Forest · terbaik</div>
                  </div>
                  <div class="kl-mcell">
                    <div class="kl-mlbl">Precision</div>
                    <div class="kl-mval">{fmt_pct(best['precision']*100, 2)}</div>
                    <div class="kl-msub">Kelas berisiko</div>
                  </div>
                  <div class="kl-mcell">
                    <div class="kl-mlbl">Recall</div>
                    <div class="kl-mval">{fmt_pct(best['recall']*100, 2)}</div>
                    <div class="kl-msub">92 / 102 kasus terdeteksi</div>
                  </div>
                  <div class="kl-mcell">
                    <div class="kl-mlbl">ROC-AUC</div>
                    <div class="kl-mval">{fmt_dec(best['roc_auc'], 4)}</div>
                    <div class="kl-msub">Tertinggi dari 6 model</div>
                  </div>
                  <div class="kl-mcell">
                    <div class="kl-mlbl">5-Fold CV</div>
                    <div class="kl-mval">{fmt_pct(best['cv_5fold_mean']*100, 2)}</div>
                    <div class="kl-msub">± {fmt_pct(best['cv_5fold_std']*100, 2)} (SMOTE)</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            ec1, ec2 = st.columns(2, gap="medium")
            with ec1:
                with st.container(border=True, key="card_smote"):
                    st.markdown('<div class="kl-kicker" style="margin-top:0">Akurasi Sebelum vs Sesudah SMOTE (6 Model)</div>', unsafe_allow_html=True)
                    st.image(render_smote_png(meta), use_container_width=True)
            with ec2:
                with st.container(border=True, key="card_fi"):
                    st.markdown('<div class="kl-kicker" style="margin-top:0">Top-10 Feature Importance (Random Forest)</div>', unsafe_allow_html=True)
                    st.image(render_fi_png(meta), use_container_width=True)

            # Benchmark 6 model HTML table
            t_rows = []
            for idx, r in enumerate(meta["smote_comparison"]):
                is_best = idx == 0
                d_val = r["acc_delta"] * 100
                d_txt = f"+{d_val:.2f}%" if d_val > 0 else f"{d_val:.2f}%"
                d_col = "#166534" if d_val > 0 else ("#9F1239" if d_val < 0 else "#8A847C")
                tag = '<span class="kl-tag-active">Aktif</span>' if is_best else ""
                t_rows.append(
                    f'<tr class="{"best" if is_best else ""}">'
                    f'<td class="kl-mono">{idx+1}</td>'
                    f'<td><strong>{html.escape(r["model"])}</strong>{tag}</td>'
                    f'<td class="kl-num kl-mono">{fmt_pct(r["acc_before"]*100, 2)}</td>'
                    f'<td class="kl-num kl-mono"><strong>{fmt_pct(r["acc_after"]*100, 2)}</strong></td>'
                    f'<td class="kl-num kl-mono" style="color:{d_col}">{d_txt}</td>'
                    f'<td class="kl-num kl-mono">{fmt_pct(r["precision_after"]*100, 2)}</td>'
                    f'<td class="kl-num kl-mono">{fmt_pct(r["recall_after"]*100, 2)}</td>'
                    f'<td class="kl-num kl-mono">{fmt_pct(r["f1_after"]*100, 2)}</td>'
                    f'<td class="kl-num kl-mono"><strong>{fmt_dec(r["roc_auc_after"], 4)}</strong></td>'
                    f"</tr>"
                )
            st.markdown(
                f"""
                <div class="kl-table-card">
                  <div class="kl-table-head">
                    <strong>Benchmark Enam Model (Sesudah SMOTE)</strong>
                    <span style="font-size:0.76rem;color:#8A847C;">Diurutkan berdasarkan Accuracy &amp; ROC-AUC</span>
                  </div>
                  <table class="kl-table">
                    <thead>
                      <tr>
                        <th>#</th><th>Algoritma</th>
                        <th class="kl-num">Pra-SMOTE</th><th class="kl-num">Pasca-SMOTE</th>
                        <th class="kl-num">Selisih</th><th class="kl-num">Precision</th>
                        <th class="kl-num">Recall</th><th class="kl-num">F1-Score</th>
                        <th class="kl-num">ROC-AUC</th>
                      </tr>
                    </thead>
                    <tbody>{"".join(t_rows)}</tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            ec3, ec4 = st.columns(2, gap="medium")
            with ec3:
                with st.container(border=True, key="card_cm"):
                    st.markdown('<div class="kl-kicker" style="margin-top:0">Confusion Matrix Interaktif (Data Uji, n = 184)</div>', unsafe_allow_html=True)
                    model_names = [m["model"] for m in meta["metrics_after_smote"]]
                    sel_model = st.selectbox("Pilih Algoritma", model_names, label_visibility="collapsed")
                    chosen = next(m for m in meta["metrics_after_smote"] if m["model"] == sel_model)
                    cm = chosen["confusion_matrix"]
                    total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
                    st.markdown(
                        f"""
                        <div style="display:grid;grid-template-columns:80px 1fr 1fr;gap:6px;margin:8px 0 12px;">
                          <div></div>
                          <div style="text-align:center;font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#8A847C;">Pred: Normal (0)</div>
                          <div style="text-align:center;font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#8A847C;">Pred: Berisiko (1)</div>
                          <div style="display:flex;align-items:center;justify-content:flex-end;padding-right:6px;font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#8A847C;text-align:right;">Aktual:<br/>Normal</div>
                          <div style="background:#FAF9F6;border:1px solid #CDC7BC;border-radius:6px;padding:18px 10px;text-align:center;">
                            <div style="font-family:Newsreader,Georgia,serif;font-size:2rem;">{cm['tn']}</div>
                            <div style="font-size:0.73rem;color:#57534E;">True Negative</div>
                          </div>
                          <div style="background:#FCF1F4;border:1px solid #F2CCD6;border-radius:6px;padding:18px 10px;text-align:center;">
                            <div style="font-family:Newsreader,Georgia,serif;font-size:2rem;color:#9F1239;">{cm['fp']}</div>
                            <div style="font-size:0.73rem;color:#57534E;">False Positive</div>
                          </div>
                          <div style="display:flex;align-items:center;justify-content:flex-end;padding-right:6px;font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#8A847C;text-align:right;">Aktual:<br/>Berisiko</div>
                          <div style="background:#FCF1F4;border:1px solid #F2CCD6;border-radius:6px;padding:18px 10px;text-align:center;">
                            <div style="font-family:Newsreader,Georgia,serif;font-size:2rem;color:#9F1239;">{cm['fn']}</div>
                            <div style="font-size:0.73rem;color:#57534E;">False Negative</div>
                          </div>
                          <div style="background:#FAF9F6;border:1px solid #CDC7BC;border-radius:6px;padding:18px 10px;text-align:center;">
                            <div style="font-family:Newsreader,Georgia,serif;font-size:2rem;">{cm['tp']}</div>
                            <div style="font-size:0.73rem;color:#57534E;">True Positive</div>
                          </div>
                        </div>
                        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;padding-top:10px;border-top:1px solid #E3DFD7;font-size:0.79rem;color:#57534E;">
                          <span>Prediksi tepat: <strong class="kl-mono">{cm['tn']+cm['tp']}/{total}</strong> ({fmt_pct((cm['tn']+cm['tp'])/total*100, 2)})</span>
                          <span>Recall: <strong class="kl-mono">{cm['tp']}/{cm['tp']+cm['fn']}</strong> ({fmt_pct(chosen['recall']*100, 2)})</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            with ec4:
                with st.container(border=True, key="card_roc"):
                    st.markdown('<div class="kl-kicker" style="margin-top:0">Kurva ROC — Perbandingan 6 Model (Sesudah SMOTE)</div>', unsafe_allow_html=True)
                    st.image(render_roc_png(meta), use_container_width=True)

            # Rationale & Pipeline
            ds = meta["dataset"]
            st.markdown(
                f"""
                <div class="kl-report" style="margin-top:18px;">
                  <div class="kl-report-body" style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:28px;">
                    <div>
                      <div class="kl-kicker" style="margin-top:0">Alasan Pemilihan Random Forest</div>
                      <ol style="margin:0;padding-left:18px;display:grid;gap:9px;font-size:0.84rem;color:#57534E;">
                        <li><strong style="color:#171614;">Performa tertinggi di data uji:</strong> Akurasi 89,13% dan ROC-AUC 0,9406, unggul di atas XGBoost, Logistic Regression, SVM, Stacking Metamodel, dan Decision Tree.</li>
                        <li><strong style="color:#171614;">Sensitivitas medis seimbang:</strong> Precision dan Recall 90,20% (hanya 10 False Negative dari 102 pasien berisiko), krusial agar kasus jantung tidak terlewat.</li>
                        <li><strong style="color:#171614;">Generalisasi konsisten:</strong> 5-Fold Stratified Cross-Validation rata-rata 87,19% (± 2,24%) pada data latih SMOTE.</li>
                        <li><strong style="color:#171614;">Selaras secara klinis:</strong> Fitur paling dominan (<span class="kl-mono">ST_Slope</span>, <span class="kl-mono">MaxHR</span>, <span class="kl-mono">Oldpeak</span>, <span class="kl-mono">Cholesterol</span>, <span class="kl-mono">ExerciseAngina</span>) sesuai indikator kardiologi.</li>
                      </ol>
                    </div>
                    <div style="border-left:1px solid #E3DFD7;padding-left:24px;">
                      <div class="kl-kicker" style="margin-top:0">Ringkasan Pipeline &amp; Acuan</div>
                      <div style="display:grid;gap:7px;font-size:0.8rem;color:#57534E;margin-bottom:12px;">
                        <div><span class="kl-mono" style="color:#8A847C;">01</span> <strong style="color:#171614;">Dataset:</strong> {ds['total_rows']} pasien ({ds['class_distribution']['normal']} Normal · {ds['class_distribution']['berisiko']} Berisiko)</div>
                        <div><span class="kl-mono" style="color:#8A847C;">02</span> <strong style="color:#171614;">Cleaning:</strong> Imputasi median untuk {ds['zero_cholesterol_count']} Kolesterol=0 &amp; {ds['zero_restingbp_count']} RestingBP=0</div>
                        <div><span class="kl-mono" style="color:#8A847C;">03</span> <strong style="color:#171614;">Encoding:</strong> Split 80/20 ({ds['train_rows_before_smote']}/{ds['test_rows']}), StandardScaler + OneHotEncoder ({ds['encoded_feature_count']} fitur)</div>
                        <div><span class="kl-mono" style="color:#8A847C;">04</span> <strong style="color:#171614;">SMOTE:</strong> Penyeimbangan data latih saja ({ds['train_rows_before_smote']} → {ds['train_rows_after_smote']} baris, 406:406)</div>
                        <div><span class="kl-mono" style="color:#8A847C;">05</span> <strong style="color:#171614;">Deploy:</strong> Random Forest (300 pohon, joblib) disajikan langsung di Streamlit</div>
                      </div>
                      <div style="padding-top:10px;border-top:1px solid #E3DFD7;font-size:0.75rem;color:#8A847C;">
                        <strong>Acuan:</strong> {html.escape(meta['project']['paper_reference'])}
                      </div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Footer
    st.markdown(
        """
        <div class="kl-footer">
          <span>KardioLab — Deployment Streamlit Model Random Forest · Praktikum Penambangan Data Kelompok 4</span>
          <span>Acuan: Mahmud et al. (2023), <em>Diagnostics</em> 13(15):2540 · Dataset Kaggle Heart Failure (n = 918)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
