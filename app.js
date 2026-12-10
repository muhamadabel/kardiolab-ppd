/* KardioLab — Hybrid Client Controller (FastAPI API + Exact Browser RF Fallback) */

const HISTORY_KEY = "kardiolab_ppd_history_v2";

const CHEST_PAIN_INFO = {
  ATA: "ATA (Atypical Angina) — Nyeri dada tidak khas, sebagian muncul saat aktivitas.",
  NAP: "NAP (Non-Anginal Pain) — Nyeri dada non-kardiak (misal otot dada atau lambung).",
  TA:  "TA (Typical Angina) — Nyeri dada khas jantung saat aktivitas, reda saat istirahat.",
  ASY: "ASY (Asymptomatic) — Tanpa keluhan nyeri dada khas (79,0% berisiko di data latih).",
};

const state = {
  apiAvailable: false,
  modelInfo: null,
  presets: [],
  medians: { Cholesterol: 237, RestingBP: 130 },
  batchData: null,
  batchFilter: "all",
  batchSearch: "",
  history: [],
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtPct(v, digits = 1) {
  return `${Number(v).toFixed(digits).replace(".", ",")}%`;
}

function fmtDec(v, digits = 4) {
  return Number(v).toFixed(digits).replace(".", ",");
}

function triageClass(level) {
  return level === "high" ? "triage-high" : level === "moderate" ? "triage-moderate" : "triage-low";
}

function triageColor(level) {
  return level === "high" ? "#9F1239" : level === "moderate" ? "#9A3412" : "#166534";
}

function formatTime(iso) {
  try {
    return new Date(iso).toLocaleString("id-ID", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

function switchTab(name) {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    const active = b.dataset.tab === name;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${name}`);
  });
}

// ==================== INIT (HYBRID API / STATIC) ====================
async function init() {
  loadHistory();
  bindEvents();

  // Cek apakah FastAPI backend aktif; bila statis (GitHub Pages / Vercel) pakai KardioRF
  try {
    const res = await fetch("./api/model-info");
    if (res.ok && res.headers.get("content-type")?.includes("application/json")) {
      const data = await res.json();
      state.apiAvailable = true;
      state.modelInfo = data.metadata;
      state.presets = data.presets || window.KardioRF.DEMO_PRESETS;
      if (data.nonzero_medians) state.medians = data.nonzero_medians;
    }
  } catch {
    state.apiAvailable = false;
  }

  if (!state.apiAvailable) {
    try {
      const [metaRes, rfObj] = await Promise.all([
        fetch("./model/model_metadata.json"),
        window.KardioRF.ensureLoaded(),
      ]);
      state.modelInfo = await metaRes.json();
      state.presets = window.KardioRF.DEMO_PRESETS;
      if (rfObj?.nonzero_medians) state.medians = rfObj.nonzero_medians;
    } catch (err) {
      console.error("Gagal memuat model statis:", err);
    }
  }

  renderHeaderReadout();
  renderPresets();
  renderModelEvaluationTab();
}

function renderHeaderReadout() {
  const best = state.modelInfo?.best_model;
  if (!best) return;
  const mode = state.apiAvailable ? "API" : "Web";
  $("header-model-text").textContent = `RF-300 (${mode}) · ${fmtPct(best.accuracy * 100, 1)}`;
}

function renderPresets() {
  const host = $("preset-buttons");
  host.innerHTML = "";
  const shortLabels = {
    low_risk: "Normal",
    moderate_risk: "Perbatasan",
    high_risk: "Risiko Tinggi",
  };
  state.presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-btn";
    btn.textContent = shortLabels[p.id] || p.label;
    btn.addEventListener("click", () => {
      fillForm(p.data, p.patient_name);
      submitScreening();
    });
    host.appendChild(btn);
  });
}

// ==================== FORM & INFERENCE ====================
function setRadio(name, val) {
  const el = document.querySelector(`input[name="${name}"][value="${val}"]`);
  if (el) el.checked = true;
}

function updateChestPainCaption() {
  const checked = document.querySelector('input[name="ChestPainType"]:checked');
  if (checked && CHEST_PAIN_INFO[checked.value]) {
    $("chest-pain-caption").textContent = CHEST_PAIN_INFO[checked.value];
  }
}

function fillForm(data, name = "") {
  $("patient_name").value = name || "";
  $("Age").value = data.Age;
  setRadio("Sex", data.Sex);
  setRadio("ChestPainType", data.ChestPainType);
  updateChestPainCaption();

  $("resting_bp_unknown").checked = false;
  $("RestingBP").disabled = false;
  $("RestingBP").value = data.RestingBP;

  $("cholesterol_unknown").checked = false;
  $("Cholesterol").disabled = false;
  $("Cholesterol").value = data.Cholesterol;

  setRadio("FastingBS", String(data.FastingBS));
  setRadio("RestingECG", data.RestingECG);
  $("MaxHR").value = data.MaxHR;
  setRadio("ExerciseAngina", data.ExerciseAngina);
  $("Oldpeak").value = data.Oldpeak;
  setRadio("ST_Slope", data.ST_Slope);
}

function collectPayload() {
  const fd = new FormData($("screening-form"));
  const bpUnknown = $("resting_bp_unknown").checked;
  const cholUnknown = $("cholesterol_unknown").checked;

  return {
    patient_name: (fd.get("patient_name") || "").toString().trim(),
    Age: parseInt(fd.get("Age"), 10),
    Sex: fd.get("Sex"),
    ChestPainType: fd.get("ChestPainType"),
    RestingBP: bpUnknown ? 0 : parseFloat($("RestingBP").value),
    Cholesterol: cholUnknown ? 0 : parseFloat($("Cholesterol").value),
    FastingBS: parseInt(fd.get("FastingBS"), 10),
    RestingECG: fd.get("RestingECG"),
    MaxHR: parseInt(fd.get("MaxHR"), 10),
    ExerciseAngina: fd.get("ExerciseAngina"),
    Oldpeak: parseFloat(fd.get("Oldpeak")),
    ST_Slope: fd.get("ST_Slope"),
    resting_bp_unknown: bpUnknown,
    cholesterol_unknown: cholUnknown,
  };
}

function validatePayload(p) {
  if (Number.isNaN(p.Age) || p.Age < 18 || p.Age > 100) return "Usia harus di antara 18–100 tahun.";
  if (!p.resting_bp_unknown && (Number.isNaN(p.RestingBP) || p.RestingBP < 60 || p.RestingBP > 250)) {
    return "Tekanan darah harus 60–250 mmHg (atau centang N/A).";
  }
  if (!p.cholesterol_unknown && (Number.isNaN(p.Cholesterol) || p.Cholesterol < 80 || p.Cholesterol > 650)) {
    return "Kolesterol total harus 80–650 mg/dL (atau centang N/A).";
  }
  if (Number.isNaN(p.MaxHR) || p.MaxHR < 50 || p.MaxHR > 230) return "Detak jantung maks harus 50–230 bpm.";
  if (Number.isNaN(p.Oldpeak) || p.Oldpeak < -3.0 || p.Oldpeak > 7.0) return "Oldpeak harus -3,0 hingga 7,0 mm.";
  return null;
}

async function submitScreening() {
  const errBox = $("form-error");
  errBox.hidden = true;

  const payload = collectPayload();
  const errMsg = validatePayload(payload);
  if (errMsg) {
    errBox.textContent = errMsg;
    errBox.hidden = false;
    return;
  }

  const btn = $("btn-submit");
  btn.disabled = true;
  btn.textContent = "Menghitung...";

  try {
    let data;
    if (state.apiAvailable) {
      const resp = await fetch("./api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Gagal memproses prediksi.");
    } else {
      data = await window.KardioRF.predictSingle(payload);
    }

    renderResult(data);
    addToHistory(data);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Hitung Risiko";
  }
}

function renderResult(res) {
  $("result-empty").hidden = true;
  $("result-card").hidden = false;

  const color = triageColor(res.triage.level);
  $("report-accent").style.background = color;
  $("res-meta").textContent = `${formatTime(res.timestamp)} · RANDOM FOREST (SMOTE)`;
  $("res-patient-name").textContent = res.patient_name;

  const pill = $("res-triage-pill");
  pill.textContent = res.triage.label;
  pill.className = `verdict-tag ${triageClass(res.triage.level)}`;

  const pct = Math.max(0, Math.min(100, res.risk_percentage));
  const fig = $("res-risk-pct");
  fig.textContent = fmtPct(pct, 1);
  fig.style.color = color;
  $("spectrum-pin").style.left = `${pct}%`;

  $("res-triage-summary").textContent = res.triage.summary;

  const bin = $("res-binary-label");
  bin.textContent = res.prediction === 1 ? "Berisiko (1)" : "Normal (0)";
  bin.style.color = res.prediction === 1 ? "#9F1239" : "#166534";

  $("res-tree-votes").textContent = `${res.tree_consensus.risk_votes} / ${res.tree_consensus.total_trees} pohon`;
  $("res-engine-mode").textContent = state.apiAvailable ? "FastAPI · joblib" : "RF-300 · Browser";

  const impBox = $("res-imputation-notice");
  if (res.imputation_notes?.length) {
    impBox.innerHTML = `<strong>Imputasi otomatis:</strong> ${escapeHtml(res.imputation_notes.join(" "))}`;
    impBox.hidden = false;
  } else {
    impBox.hidden = true;
  }

  const inp = res.processed_input;
  const items = [
    ["Usia", `${inp.Age} thn`],
    ["JK", inp.Sex],
    ["Nyeri", inp.ChestPainType],
    ["TD", `${Math.round(inp.RestingBP)} mmHg`],
    ["Kol", `${Math.round(inp.Cholesterol)} mg/dL`],
    ["Gula", inp.FastingBS === 1 ? ">120" : "≤120"],
    ["EKG", inp.RestingECG],
    ["MaxHR", `${inp.MaxHR} bpm`],
    ["Angina", inp.ExerciseAngina],
    ["Oldpeak", `${inp.Oldpeak} mm`],
    ["Slope", inp.ST_Slope],
  ];
  $("res-vital-chips").innerHTML = items
    .map(([k, v]) => `<span>${k} <strong>${escapeHtml(v)}</strong></span>`)
    .join("");

  const topFactors = (res.factors || []).slice(0, 6);
  const maxAbs = Math.max(...topFactors.map((f) => Math.abs(f.impact_pct)), 10);
  $("res-factor-list").innerHTML = topFactors
    .map((f) => {
      const sign = f.impact_pct > 0 ? "+" : "";
      const cls = f.impact_pct >= 1 ? "impact-up" : f.impact_pct <= -1 ? "impact-down" : "impact-flat";
      const barColor = f.impact_pct >= 1 ? "#9F1239" : f.impact_pct <= -1 ? "#166534" : "#8A847C";
      const barW = Math.min(100, Math.round((Math.abs(f.impact_pct) / maxAbs) * 100));
      const txt = Math.abs(f.impact_pct) >= 0.5 ? `${sign}${f.impact_pct.toFixed(1).replace(".", ",")}%` : "0,0%";
      return `
        <tr>
          <td>
            <strong>${escapeHtml(f.label)}</strong>
            ${f.note ? `<span class="factor-sub">${escapeHtml(f.note)}</span>` : ""}
          </td>
          <td>${escapeHtml(f.display_value)}</td>
          <td class="num">
            <div class="impact-wrap">
              <span class="impact-bar"><i style="width:${barW}%;background:${barColor}"></i></span>
              <span class="impact-num ${cls}">${txt}</span>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");

  $("res-rec-list").innerHTML = (res.recommendations || [])
    .map(
      (r) => `
      <div class="rec-row ${escapeHtml(r.priority)}">
        <strong>${escapeHtml(r.title)}</strong>
        <p>${escapeHtml(r.detail)}</p>
      </div>
    `
    )
    .join("");
}

// ==================== BATCH CSV ====================
async function uploadBatchFile(file) {
  const errBox = $("batch-error");
  errBox.hidden = true;

  try {
    let data;
    if (state.apiAvailable) {
      const fd = new FormData();
      fd.append("file", file);
      const resp = await fetch("./api/predict-batch", { method: "POST", body: fd });
      data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Gagal memproses CSV.");
    } else {
      data = await window.KardioRF.predictBatchCsv(file);
    }

    state.batchData = data;
    state.batchFilter = "all";
    state.batchSearch = "";
    $("batch-search").value = "";
    document.querySelectorAll("#batch-filters .filter-link").forEach((el) => {
      el.classList.toggle("active", el.dataset.filter === "all");
    });
    renderBatchResults();
  } catch (err) {
    errBox.textContent = err.message;
    errBox.hidden = false;
  }
}

async function runSampleBatchDemo() {
  const btn = $("btn-run-sample-batch");
  btn.disabled = true;
  btn.textContent = "Memproses...";
  try {
    const resp = await fetch("./contoh_pasien_skrining.csv");
    const blob = await resp.blob();
    const file = new File([blob], "contoh_pasien_skrining.csv", { type: "text/csv" });
    await uploadBatchFile(file);
  } finally {
    btn.disabled = false;
    btn.textContent = "Muat Demo 10 Pasien";
  }
}

function renderBatchResults() {
  const d = state.batchData;
  if (!d) return;

  $("batch-results-area").hidden = false;
  $("batch-table-title").textContent = `${d.filename} (${d.total_patients} pasien)`;

  const s = d.summary;
  $("batch-kpi-grid").innerHTML = `
    <div class="m-cell">
      <div class="m-label">Total Pasien</div>
      <div class="m-val">${d.total_patients}</div>
      <div class="m-sub">Rata-rata risiko ${fmtPct(s.avg_risk_percentage, 1)}</div>
    </div>
    <div class="m-cell">
      <div class="m-label">Risiko Tinggi</div>
      <div class="m-val" style="color:#9F1239">${s.high}</div>
      <div class="m-sub">Probabilitas ≥ 65%</div>
    </div>
    <div class="m-cell">
      <div class="m-label">Zona Perbatasan</div>
      <div class="m-val" style="color:#9A3412">${s.moderate}</div>
      <div class="m-sub">Probabilitas 35–64%</div>
    </div>
    <div class="m-cell">
      <div class="m-label">Risiko Rendah</div>
      <div class="m-val" style="color:#166534">${s.low}</div>
      <div class="m-sub">Probabilitas &lt; 35%</div>
    </div>
  `;

  const notes = [];
  if (s.imputed_cholesterol_rows > 0) {
    notes.push(`${s.imputed_cholesterol_rows} baris kolesterol bernilai 0/kosong diisi median (${Math.round(state.medians.Cholesterol)} mg/dL).`);
  }
  if (s.imputed_restingbp_rows > 0) {
    notes.push(`${s.imputed_restingbp_rows} baris tekanan darah bernilai 0/kosong diisi median (${Math.round(state.medians.RestingBP)} mmHg).`);
  }
  const imp = $("batch-imputation-notice");
  if (notes.length) {
    imp.innerHTML = `<strong>Imputasi otomatis:</strong> ${escapeHtml(notes.join(" "))}`;
    imp.hidden = false;
  } else {
    imp.hidden = true;
  }

  renderBatchRows();
}

function renderBatchRows() {
  const d = state.batchData;
  if (!d) return;
  const q = state.batchSearch.toLowerCase();
  const rows = d.results.filter((r) => {
    const fOk = state.batchFilter === "all" || r.triage_level === state.batchFilter;
    const qOk = !q || r.patient_id.toLowerCase().includes(q) || r.ChestPainType.toLowerCase().includes(q);
    return fOk && qOk;
  });

  const tbody = $("batch-table-body");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" style="text-align:center;color:#8A847C;padding:24px;">Tidak ada pasien yang cocok.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td class="mono"><strong>${escapeHtml(r.patient_id)}</strong></td>
        <td>${r.Age} / ${r.Sex}</td>
        <td>${escapeHtml(r.ChestPainType)}</td>
        <td class="mono">${r.RestingBP} / ${r.Cholesterol}</td>
        <td class="mono">${r.MaxHR}</td>
        <td class="mono">${r.Oldpeak}</td>
        <td>${escapeHtml(r.ST_Slope)}</td>
        <td class="mono" style="font-weight:600;color:${triageColor(r.triage_level)}">${fmtPct(r.risk_percentage, 1)}</td>
        <td><span class="verdict-tag ${triageClass(r.triage_level)}">${escapeHtml(r.triage_label)}</span></td>
        <td class="num"><button type="button" class="text-btn" data-inspect-row="${r.row_number}">Detail →</button></td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll("[data-inspect-row]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const row = d.results.find((item) => item.row_number === parseInt(btn.dataset.inspectRow, 10));
      if (!row) return;
      fillForm(row, row.patient_id);
      switchTab("screening");
      submitScreening();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });
}

function exportCsv(filename, headers, rows) {
  const lines = [headers.join(",")];
  rows.forEach((r) => {
    lines.push(
      r
        .map((c) => {
          const s = String(c ?? "");
          return s.includes(",") || s.includes('"') ? `"${s.replace(/"/g, '""')}"` : s;
        })
        .join(",")
    );
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ==================== HISTORY ====================
function loadHistory() {
  try {
    state.history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    state.history = [];
  }
  renderHistory();
}

function saveHistory() {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(0, 50)));
  } catch {}
}

function addToHistory(res) {
  state.history.unshift({
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    timestamp: res.timestamp,
    patient_name: res.patient_name,
    risk_percentage: res.risk_percentage,
    prediction_label: res.prediction_label,
    triage_level: res.triage.level,
    triage_label: res.triage.short_label,
    input: res.processed_input,
    full_result: res,
  });
  if (state.history.length > 50) state.history.pop();
  saveHistory();
  renderHistory();
}

function renderHistory() {
  $("history-count").textContent = String(state.history.length);
  const empty = $("history-empty");
  const wrap = $("history-table-wrap");
  if (!state.history.length) {
    empty.hidden = false;
    wrap.hidden = true;
    return;
  }
  empty.hidden = true;
  wrap.hidden = false;
  $("history-table-body").innerHTML = state.history
    .map(
      (h) => `
      <tr>
        <td class="mono">${escapeHtml(formatTime(h.timestamp))}</td>
        <td><strong>${escapeHtml(h.patient_name)}</strong></td>
        <td>${h.input.Age} / ${h.input.Sex}</td>
        <td>${escapeHtml(h.input.ChestPainType)}</td>
        <td class="mono">${escapeHtml(h.input.ST_Slope)} · ${h.input.Oldpeak} mm</td>
        <td class="mono" style="font-weight:600;color:${triageColor(h.triage_level)}">${fmtPct(h.risk_percentage, 1)}</td>
        <td><span class="verdict-tag ${triageClass(h.triage_level)}">${escapeHtml(h.triage_label)}</span></td>
        <td class="num">
          <button type="button" class="text-btn" data-open-history="${h.id}">Buka</button>
          <button type="button" class="text-btn" data-del-history="${h.id}">Hapus</button>
        </td>
      </tr>
    `
    )
    .join("");

  $("history-table-body").querySelectorAll("[data-open-history]").forEach((b) => {
    b.addEventListener("click", () => {
      const item = state.history.find((x) => x.id === b.dataset.openHistory);
      if (!item) return;
      fillForm(item.input, item.patient_name);
      renderResult(item.full_result);
      switchTab("screening");
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });
  $("history-table-body").querySelectorAll("[data-del-history]").forEach((b) => {
    b.addEventListener("click", () => {
      state.history = state.history.filter((x) => x.id !== b.dataset.delHistory);
      saveHistory();
      renderHistory();
    });
  });
}

// ==================== MODEL EVALUATION TAB ====================
function renderModelEvaluationTab() {
  const m = state.modelInfo;
  if (!m) return;
  const best = m.best_model;

  $("model-hero-kpis").innerHTML = `
    <div class="m-cell">
      <div class="m-label">Accuracy (Uji)</div>
      <div class="m-val" style="color:#9F1239">${fmtPct(best.accuracy * 100, 2)}</div>
      <div class="m-sub">Random Forest · terbaik</div>
    </div>
    <div class="m-cell">
      <div class="m-label">Precision</div>
      <div class="m-val">${fmtPct(best.precision * 100, 2)}</div>
      <div class="m-sub">Kelas berisiko</div>
    </div>
    <div class="m-cell">
      <div class="m-label">Recall</div>
      <div class="m-val">${fmtPct(best.recall * 100, 2)}</div>
      <div class="m-sub">92 / 102 kasus terdeteksi</div>
    </div>
    <div class="m-cell">
      <div class="m-label">ROC-AUC</div>
      <div class="m-val">${fmtDec(best.roc_auc, 4)}</div>
      <div class="m-sub">Tertinggi dari 6 model</div>
    </div>
    <div class="m-cell">
      <div class="m-label">5-Fold CV</div>
      <div class="m-val">${fmtPct(best.cv_5fold_mean * 100, 2)}</div>
      <div class="m-sub">± ${fmtPct(best.cv_5fold_std * 100, 2)} (SMOTE)</div>
    </div>
  `;

  renderSmoteChart(m.smote_comparison || []);
  renderFeatureImportanceChart((m.feature_importance || []).slice(0, 10));
  renderModelTable(m.smote_comparison || []);
  initConfusionMatrix(m.metrics_after_smote || []);
  renderRocChart(m.metrics_after_smote || []);
  renderPipeline(m);
}

function renderSmoteChart(rows) {
  const W = 520;
  const H = 278;
  const pad = { top: 28, right: 16, bottom: 68, left: 42 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;
  const yScale = (v) => pad.top + innerH * (1 - (v - 0.7) / 0.24);

  const ordered = [...rows].sort((a, b) => a.acc_after - b.acc_after);
  const gw = innerW / ordered.length;
  const bw = Math.min(24, gw * 0.34);

  let grid = "";
  [0.70, 0.75, 0.80, 0.85, 0.90].forEach((t) => {
    const y = yScale(t);
    grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#ECE9E1"/>`;
    grid += `<text x="${pad.left - 8}" y="${y + 3.5}" text-anchor="end" font-family="IBM Plex Mono,monospace" font-size="9.5" fill="#8A847C">${Math.round(t * 100)}%</text>`;
  });

  let bars = "";
  const base = pad.top + innerH;
  ordered.forEach((r, i) => {
    const cx = pad.left + gw * i + gw / 2;
    const yb = yScale(r.acc_before);
    const ya = yScale(r.acc_after);
    const isBest = r.model === "Random Forest";
    bars += `
      <rect x="${cx - bw - 1.5}" y="${yb}" width="${bw}" height="${Math.max(2, base - yb)}" rx="2" fill="#D5D0C7"/>
      <text x="${cx - bw / 2 - 1.5}" y="${yb - 5}" text-anchor="middle" font-family="IBM Plex Mono,monospace" font-size="9" fill="#8A847C">${(r.acc_before * 100).toFixed(1)}</text>
      <rect x="${cx + 1.5}" y="${ya}" width="${bw}" height="${Math.max(2, base - ya)}" rx="2" fill="${isBest ? "#9F1239" : "#292524"}"/>
      <text x="${cx + bw / 2 + 1.5}" y="${ya - 5}" text-anchor="middle" font-family="IBM Plex Mono,monospace" font-size="9" font-weight="600" fill="${isBest ? "#9F1239" : "#171614"}">${(r.acc_after * 100).toFixed(1)}</text>
      <text x="${cx}" y="${base + 14}" text-anchor="end" transform="rotate(-17 ${cx} ${base + 14})" font-size="10.2" font-weight="${isBest ? "700" : "500"}" fill="${isBest ? "#9F1239" : "#57534E"}">${escapeHtml(r.model)}</text>
    `;
  });

  $("chart-smote-compare").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <rect x="${pad.left}" y="5" width="10" height="10" rx="2" fill="#D5D0C7"/>
      <text x="${pad.left + 15}" y="13.5" font-size="10.5" fill="#57534E">Sebelum SMOTE</text>
      <rect x="${pad.left + 118}" y="5" width="10" height="10" rx="2" fill="#292524"/>
      <text x="${pad.left + 133}" y="13.5" font-size="10.5" fill="#57534E">Sesudah SMOTE</text>
      <rect x="${pad.left + 236}" y="5" width="10" height="10" rx="2" fill="#9F1239"/>
      <text x="${pad.left + 251}" y="13.5" font-size="10.5" font-weight="600" fill="#9F1239">Random Forest</text>
      ${grid}
      <line x1="${pad.left}" y1="${base}" x2="${W - pad.right}" y2="${base}" stroke="#CDC7BC"/>
      ${bars}
    </svg>
  `;
}

function renderFeatureImportanceChart(items) {
  const W = 520;
  const rowH = 26;
  const pad = { top: 6, right: 50, bottom: 8, left: 138 };
  const H = pad.top + pad.bottom + items.length * rowH;
  const innerW = W - pad.left - pad.right;
  const maxImp = Math.max(...items.map((x) => x.importance), 0.18);

  const rows = items
    .map((item, idx) => {
      const y = pad.top + idx * rowH;
      const bw = (item.importance / maxImp) * innerW;
      const fill = idx < 3 ? "#9F1239" : "#292524";
      return `
        <text x="${pad.left - 10}" y="${y + 15}" text-anchor="end" font-family="IBM Plex Mono,monospace" font-size="10.5" font-weight="${idx < 3 ? "600" : "400"}" fill="${idx < 3 ? "#171614" : "#57534E"}">${escapeHtml(item.feature)}</text>
        <rect x="${pad.left}" y="${y + 6}" width="${innerW}" height="10" rx="2" fill="#F1EFE9"/>
        <rect x="${pad.left}" y="${y + 6}" width="${bw}" height="10" rx="2" fill="${fill}" fill-opacity="${idx < 3 ? 0.92 : 0.72}"/>
        <text x="${pad.left + bw + 7}" y="${y + 15}" font-family="IBM Plex Mono,monospace" font-size="10" font-weight="600" fill="#171614">${(item.importance * 100).toFixed(1)}%</text>
      `;
    })
    .join("");

  $("chart-feature-importance").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${rows}</svg>`;
}

function renderModelTable(rows) {
  $("model-comparison-body").innerHTML = rows
    .map((r, i) => {
      const best = i === 0;
      const d = (r.acc_delta * 100).toFixed(2);
      const dTxt = r.acc_delta > 0 ? `+${d}%` : `${d}%`;
      const dCol = r.acc_delta > 0 ? "#166534" : r.acc_delta < 0 ? "#9F1239" : "#8A847C";
      return `
        <tr class="${best ? "best-row" : ""}">
          <td class="mono">${i + 1}</td>
          <td><strong>${escapeHtml(r.model)}</strong>${best ? '<span class="model-tag">Aktif</span>' : ""}</td>
          <td class="num mono">${fmtPct(r.acc_before * 100, 2)}</td>
          <td class="num mono"><strong>${fmtPct(r.acc_after * 100, 2)}</strong></td>
          <td class="num mono" style="color:${dCol}">${dTxt}</td>
          <td class="num mono">${fmtPct(r.precision_after * 100, 2)}</td>
          <td class="num mono">${fmtPct(r.recall_after * 100, 2)}</td>
          <td class="num mono">${fmtPct(r.f1_after * 100, 2)}</td>
          <td class="num mono"><strong>${fmtDec(r.roc_auc_after, 4)}</strong></td>
        </tr>
      `;
    })
    .join("");
}

function initConfusionMatrix(list) {
  const sel = $("cm-model-select");
  sel.innerHTML = list.map((m) => `<option value="${escapeHtml(m.model)}">${escapeHtml(m.model)}</option>`).join("");

  const draw = () => {
    const item = list.find((m) => m.model === sel.value) || list[0];
    if (!item) return;
    const cm = item.confusion_matrix;
    const total = cm.tn + cm.fp + cm.fn + cm.tp;
    $("cm-host").innerHTML = `
      <div class="cm-grid">
        <div></div>
        <div class="cm-ch">Pred: Normal (0)</div>
        <div class="cm-ch">Pred: Berisiko (1)</div>

        <div class="cm-rh">Aktual:<br/>Normal</div>
        <div class="cm-box ok">
          <div class="cm-val">${cm.tn}</div>
          <div class="cm-cap">True Negative</div>
        </div>
        <div class="cm-box err">
          <div class="cm-val" style="color:#9F1239">${cm.fp}</div>
          <div class="cm-cap">False Positive</div>
        </div>

        <div class="cm-rh">Aktual:<br/>Berisiko</div>
        <div class="cm-box err">
          <div class="cm-val" style="color:#9F1239">${cm.fn}</div>
          <div class="cm-cap">False Negative</div>
        </div>
        <div class="cm-box ok">
          <div class="cm-val">${cm.tp}</div>
          <div class="cm-cap">True Positive</div>
        </div>
      </div>
      <div class="cm-summary">
        <span>Prediksi tepat: <strong class="mono">${cm.tn + cm.tp}/${total}</strong> (${fmtPct(((cm.tn + cm.tp) / total) * 100, 2)})</span>
        <span>Sensitivitas (Recall): <strong class="mono">${cm.tp}/${cm.tp + cm.fn}</strong> (${fmtPct(item.recall * 100, 2)})</span>
      </div>
    `;
  };

  sel.addEventListener("change", draw);
  draw();
}

function renderRocChart(list) {
  const W = 520;
  const H = 296;
  const pad = { top: 14, right: 16, bottom: 42, left: 46 };
  const size = Math.min(W - pad.left - pad.right - 166, H - pad.top - pad.bottom);
  const x0 = pad.left;
  const y0 = pad.top;
  const xs = (v) => x0 + v * size;
  const ys = (v) => y0 + (1 - v) * size;
  const palette = ["#9F1239", "#171614", "#1D4ED8", "#9A3412", "#6D28D9", "#8A847C"];

  let grid = "";
  [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
    grid += `<line x1="${xs(t)}" y1="${y0}" x2="${xs(t)}" y2="${y0 + size}" stroke="#ECE9E1"/>`;
    grid += `<line x1="${x0}" y1="${ys(t)}" x2="${x0 + size}" y2="${ys(t)}" stroke="#ECE9E1"/>`;
    grid += `<text x="${xs(t)}" y="${y0 + size + 15}" text-anchor="middle" font-family="IBM Plex Mono,monospace" font-size="9.2" fill="#8A847C">${t.toFixed(2)}</text>`;
    grid += `<text x="${x0 - 8}" y="${ys(t) + 3.5}" text-anchor="end" font-family="IBM Plex Mono,monospace" font-size="9.2" fill="#8A847C">${t.toFixed(2)}</text>`;
  });

  let paths = "";
  let legend = "";
  const lx = x0 + size + 18;
  list.forEach((m, i) => {
    const col = palette[i % palette.length];
    const pts = (m.roc_curve || []).map((p) => `${xs(p.fpr).toFixed(1)},${ys(p.tpr).toFixed(1)}`).join(" ");
    const best = i === 0;
    paths += `<polyline fill="none" stroke="${col}" stroke-width="${best ? 2.6 : 1.5}" stroke-opacity="${best ? 1 : 0.78}" points="${pts}"/>`;

    const ly = y0 + 16 + i * 28;
    legend += `
      <line x1="${lx}" y1="${ly}" x2="${lx + 14}" y2="${ly}" stroke="${col}" stroke-width="${best ? 2.6 : 1.8}"/>
      <text x="${lx + 20}" y="${ly + 3.5}" font-size="10.2" font-weight="${best ? "700" : "500"}" fill="${best ? "#9F1239" : "#171614"}">${escapeHtml(m.model)}</text>
      <text x="${lx + 20}" y="${ly + 15}" font-family="IBM Plex Mono,monospace" font-size="9" fill="#8A847C">AUC ${m.roc_auc.toFixed(4)}</text>
    `;
  });

  $("chart-roc-curve").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      ${grid}
      <line x1="${x0}" y1="${y0 + size}" x2="${x0 + size}" y2="${y0}" stroke="#B8B2A7" stroke-dasharray="4 4"/>
      ${paths}
      <rect x="${x0}" y="${y0}" width="${size}" height="${size}" fill="none" stroke="#CDC7BC"/>
      <text x="${x0 + size / 2}" y="${y0 + size + 32}" text-anchor="middle" font-size="10.5" fill="#57534E">False Positive Rate</text>
      <text x="12" y="${y0 + size / 2}" text-anchor="middle" transform="rotate(-90 12 ${y0 + size / 2})" font-size="10.5" fill="#57534E">True Positive Rate</text>
      ${legend}
    </svg>
  `;
}

function renderPipeline(m) {
  const ds = m.dataset;
  const rows = [
    ["01", "Dataset", `${ds.total_rows} pasien (${ds.class_distribution.normal} Normal · ${ds.class_distribution.berisiko} Berisiko)`],
    ["02", "Cleaning", `Imputasi median untuk ${ds.zero_cholesterol_count} Kolesterol=0 dan ${ds.zero_restingbp_count} RestingBP=0`],
    ["03", "Encoding", `Split 80/20 (${ds.train_rows_before_smote}/${ds.test_rows}), StandardScaler + OneHotEncoder (${ds.encoded_feature_count} fitur)`],
    ["04", "SMOTE", `Penyeimbangan data latih saja: ${ds.train_rows_before_smote} → ${ds.train_rows_after_smote} baris (${ds.smote_distribution[0]}:${ds.smote_distribution[1]})`],
    ["05", "Deployment", `${m.best_model.name} (300 pohon) — tersedia via FastAPI & ekspor presisi float32`],
  ];

  $("pipeline-steps-host").innerHTML = rows
    .map(([i, k, v]) => `<div class="pipe-row"><span>${i}</span><div><strong>${k}:</strong> ${escapeHtml(v)}</div></div>`)
    .join("");

  $("citation-box").innerHTML = `<strong>Referensi:</strong> ${escapeHtml(m.project.paper_reference)} · Dataset Kaggle Heart Failure (fedesoriano).`;
}

// ==================== EVENTS ====================
function bindEvents() {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.addEventListener("click", () => switchTab(b.dataset.tab));
  });

  document.querySelectorAll('input[name="ChestPainType"]').forEach((r) => {
    r.addEventListener("change", updateChestPainCaption);
  });

  $("screening-form").addEventListener("submit", (e) => {
    e.preventDefault();
    submitScreening();
  });

  $("btn-reset-form").addEventListener("click", () => {
    $("screening-form").reset();
    $("RestingBP").disabled = false;
    $("Cholesterol").disabled = false;
    $("form-error").hidden = true;
    updateChestPainCaption();
  });

  $("resting_bp_unknown").addEventListener("change", (e) => {
    $("RestingBP").disabled = e.target.checked;
    if (e.target.checked) $("RestingBP").value = Math.round(state.medians.RestingBP || 130);
  });

  $("cholesterol_unknown").addEventListener("change", (e) => {
    $("Cholesterol").disabled = e.target.checked;
    if (e.target.checked) $("Cholesterol").value = Math.round(state.medians.Cholesterol || 237);
  });

  $("btn-print-report").addEventListener("click", () => window.print());

  const dz = $("csv-dropzone");
  const fi = $("csv-file-input");
  $("btn-choose-csv").addEventListener("click", (e) => {
    e.stopPropagation();
    fi.click();
  });
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.[0]) uploadBatchFile(e.dataTransfer.files[0]);
  });
  fi.addEventListener("change", () => {
    if (fi.files?.[0]) {
      uploadBatchFile(fi.files[0]);
      fi.value = "";
    }
  });

  $("btn-run-sample-batch").addEventListener("click", runSampleBatchDemo);

  document.querySelectorAll("#batch-filters .filter-link").forEach((el) => {
    el.addEventListener("click", () => {
      state.batchFilter = el.dataset.filter;
      document.querySelectorAll("#batch-filters .filter-link").forEach((x) => x.classList.remove("active"));
      el.classList.add("active");
      renderBatchRows();
    });
  });

  $("batch-search").addEventListener("input", (e) => {
    state.batchSearch = e.target.value.trim();
    renderBatchRows();
  });

  $("btn-export-batch-csv").addEventListener("click", () => {
    if (!state.batchData) return;
    const h = ["PatientID", "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope", "RiskPercentage", "Prediction", "Triage"];
    const rows = state.batchData.results.map((r) => [
      r.patient_id, r.Age, r.Sex, r.ChestPainType, r.RestingBP, r.Cholesterol, r.FastingBS,
      r.RestingECG, r.MaxHR, r.ExerciseAngina, r.Oldpeak, r.ST_Slope,
      r.risk_percentage, r.prediction_label, r.triage_label,
    ]);
    exportCsv("hasil_batch_kardiolab.csv", h, rows);
  });

  $("btn-export-history").addEventListener("click", () => {
    if (!state.history.length) return;
    const h = ["Timestamp", "PatientName", "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "ST_Slope", "RiskPercentage", "Prediction", "Triage"];
    const rows = state.history.map((x) => [
      x.timestamp, x.patient_name, x.input.Age, x.input.Sex, x.input.ChestPainType,
      x.input.RestingBP, x.input.Cholesterol, x.input.MaxHR, x.input.Oldpeak, x.input.ST_Slope,
      x.risk_percentage, x.prediction_label, x.triage_label,
    ]);
    exportCsv("riwayat_kardiolab.csv", h, rows);
  });

  $("btn-clear-history").addEventListener("click", () => {
    if (!state.history.length) return;
    state.history = [];
    saveHistory();
    renderHistory();
  });
}

document.addEventListener("DOMContentLoaded", init);
