/*
 * KardioLab RF Engine — Exact Client-Side Execution of Exported 300-Tree scikit-learn RandomForest
 * Uses IEEE-754 float32 comparison (Math.fround) to guarantee 0.0 probability diff vs Python sklearn.
 * Used automatically when deployed statically (GitHub Pages / Vercel / Cloudflare Pages).
 */

window.KardioRF = (() => {
  let rfData = null;

  const FEATURE_LABELS = {
    Age: "Usia",
    Sex: "Jenis Kelamin",
    ChestPainType: "Tipe Nyeri Dada",
    RestingBP: "Tekanan Darah",
    Cholesterol: "Kolesterol Total",
    FastingBS: "Gula Darah Puasa",
    RestingECG: "EKG Istirahat",
    MaxHR: "Detak Jantung Maks",
    ExerciseAngina: "Angina Aktivitas",
    Oldpeak: "Depresi ST (Oldpeak)",
    ST_Slope: "Kemiringan ST",
  };

  const HEALTHY_REF = {
    Age: 42,
    Sex: "F",
    ChestPainType: "ATA",
    RestingBP: 120,
    Cholesterol: 195,
    FastingBS: 0,
    RestingECG: "Normal",
    MaxHR: 168,
    ExerciseAngina: "N",
    Oldpeak: 0.0,
    ST_Slope: "Up",
  };

  const DEMO_PRESETS = [
    {
      id: "low_risk",
      label: "Normal",
      patient_name: "Budi Santoso",
      data: {
        Age: 38, Sex: "M", ChestPainType: "ATA", RestingBP: 120, Cholesterol: 198,
        FastingBS: 0, RestingECG: "Normal", MaxHR: 176, ExerciseAngina: "N", Oldpeak: 0.0, ST_Slope: "Up",
      },
    },
    {
      id: "moderate_risk",
      label: "Perbatasan",
      patient_name: "Siti Rahmawati",
      data: {
        Age: 56, Sex: "F", ChestPainType: "NAP", RestingBP: 138, Cholesterol: 258,
        FastingBS: 0, RestingECG: "Normal", MaxHR: 146, ExerciseAngina: "N", Oldpeak: 0.8, ST_Slope: "Flat",
      },
    },
    {
      id: "high_risk",
      label: "Risiko Tinggi",
      patient_name: "Hendra Wijaya",
      data: {
        Age: 61, Sex: "M", ChestPainType: "ASY", RestingBP: 152, Cholesterol: 286,
        FastingBS: 1, RestingECG: "ST", MaxHR: 112, ExerciseAngina: "Y", Oldpeak: 2.2, ST_Slope: "Flat",
      },
    },
  ];

  async function ensureLoaded() {
    if (rfData) return rfData;
    const resp = await fetch("./model/rf_model.json");
    if (!resp.ok) throw new Error("Gagal memuat file model Random Forest.");
    rfData = await resp.json();
    return rfData;
  }

  function encodeRecord(rec) {
    const x = new Float32Array(15);
    let idx = 0;
    for (let i = 0; i < rfData.num_features.length; i++) {
      const col = rfData.num_features[i];
      x[idx++] = Math.fround((Number(rec[col]) - rfData.scaler_mean[i]) / rfData.scaler_scale[i]);
    }
    for (let i = 0; i < rfData.cat_features.length; i++) {
      const col = rfData.cat_features[i];
      const val = String(rec[col]);
      const cats = rfData.ohe_categories[i];
      for (let j = 1; j < cats.length; j++) {
        x[idx++] = val === cats[j] ? 1.0 : 0.0;
      }
    }
    return x;
  }

  function predictRaw(rec) {
    const x = encodeRecord(rec);
    let sumProb = 0;
    let riskVotes = 0;
    const trees = rfData.trees;

    for (let i = 0; i < trees.length; i++) {
      const tr = trees[i];
      let node = 0;
      while (tr.l[node] !== -1) {
        node = x[tr.f[node]] <= tr.t[node] ? tr.l[node] : tr.r[node];
      }
      const p = tr.v[node];
      sumProb += p;
      if (p >= 0.5) riskVotes += 1;
    }

    return {
      prob: sumProb / trees.length,
      riskVotes,
      totalTrees: trees.length,
    };
  }

  function formatVal(feat, val) {
    if (feat === "Age") return `${val} thn`;
    if (feat === "Sex") return val === "M" ? "Laki-laki" : "Perempuan";
    if (feat === "RestingBP") return `${Math.round(val)} mmHg`;
    if (feat === "Cholesterol") return `${Math.round(val)} mg/dL`;
    if (feat === "FastingBS") return Number(val) === 1 ? "> 120 mg/dL" : "≤ 120 mg/dL";
    if (feat === "MaxHR") return `${val} bpm`;
    if (feat === "ExerciseAngina") return val === "Y" ? "Ya" : "Tidak";
    if (feat === "Oldpeak") return `${Number(val).toFixed(1)} mm`;
    if (feat === "ST_Slope") return val === "Flat" ? "Flat (Datar)" : val === "Up" ? "Up (Naik)" : "Down (Turun)";
    return String(val);
  }

  function clinicalFlag(feat, val) {
    if (feat === "ST_Slope") return val === "Flat" || val === "Down" ? "high" : "normal";
    if (feat === "ExerciseAngina") return val === "Y" ? "high" : "normal";
    if (feat === "ChestPainType") return val === "ASY" ? "high" : val === "TA" ? "watch" : "normal";
    if (feat === "Oldpeak") return Number(val) >= 1.5 ? "high" : Number(val) >= 0.8 ? "watch" : "normal";
    if (feat === "MaxHR") return Number(val) < 120 ? "high" : Number(val) < 140 ? "watch" : "normal";
    if (feat === "Cholesterol") return Number(val) >= 240 ? "high" : Number(val) >= 200 ? "watch" : "normal";
    if (feat === "RestingBP") return Number(val) >= 140 ? "high" : Number(val) >= 130 ? "watch" : "normal";
    if (feat === "FastingBS") return Number(val) === 1 ? "watch" : "normal";
    if (feat === "RestingECG") return val === "ST" || val === "LVH" ? "watch" : "normal";
    if (feat === "Age") return Number(val) >= 55 ? "watch" : "normal";
    return "normal";
  }

  function classifyTriage(prob) {
    if (prob >= 0.65) {
      return {
        level: "high",
        label: "Risiko Tinggi",
        short_label: "Tinggi",
        summary: "Probabilitas klinis tinggi. Disarankan rujukan ke dokter spesialis jantung (Sp.JP) untuk evaluasi lanjutan.",
      };
    }
    if (prob >= 0.35) {
      return {
        level: "moderate",
        label: "Zona Perbatasan",
        short_label: "Sedang",
        summary: "Berada di area perbatasan. Perlu pemeriksaan ulang EKG, profil lipid lengkap, dan konsultasi dokter.",
      };
    }
    return {
      level: "low",
      label: "Risiko Rendah",
      short_label: "Rendah",
      summary: "Indikator klinis berada pada rentang risiko rendah. Tetap lakukan pemeriksaan kesehatan secara berkala.",
    };
  }

  function buildRecommendations(rec, level, impNotes) {
    const out = [];
    if (level === "high") {
      out.push({
        priority: "urgent",
        title: "Rujuk ke Spesialis Jantung (Sp.JP)",
        detail: "Lakukan konfirmasi EKG 12-lead, ekokardiografi, atau uji latih lanjutan sesuai arahan dokter.",
      });
    } else if (level === "moderate") {
      out.push({
        priority: "warning",
        title: "Jadwalkan Evaluasi Ulang (2–4 Minggu)",
        detail: "Cek ulang tekanan darah, profil lipid (LDL/HDL/Trigliserida), dan konsultasikan ke dokter umum.",
      });
    } else {
      out.push({
        priority: "info",
        title: "Kontrol Rutin & Pola Hidup Sehat",
        detail: "Aktivitas aerobik rutin, batasi garam serta lemak jenuh, hindari rokok, dan cek kesehatan tahunan.",
      });
    }

    if (rec.ST_Slope === "Flat" || rec.ST_Slope === "Down" || rec.Oldpeak >= 1.0) {
      out.push({
        priority: "warning",
        title: "Tindak Lanjut Temuan Segmen ST",
        detail: `ST Slope ${rec.ST_Slope} dan Oldpeak ${Number(rec.Oldpeak).toFixed(1)} mm merupakan indikator paling berpengaruh di model.`,
      });
    }
    if (rec.ChestPainType === "ASY" && level !== "low") {
      out.push({
        priority: "warning",
        title: "Waspadai Silent Ischemia (ASY)",
        detail: "79,0% kasus asimtomatik di data latih masuk kategori berisiko meski tanpa keluhan nyeri dada khas.",
      });
    }
    if (rec.ExerciseAngina === "Y") {
      out.push({
        priority: "warning",
        title: "Batasi Aktivitas Berat Sementara",
        detail: "Angina saat aktivitas (85,2% berisiko di dataset) perlu dievaluasi sebelum olahraga intensitas tinggi.",
      });
    }
    if (rec.RestingBP >= 140) {
      out.push({
        priority: "info",
        title: "Pantau Tekanan Darah",
        detail: `Tekanan darah ${Math.round(rec.RestingBP)} mmHg berada di rentang hipertensi (≥ 140 mmHg).`,
      });
    }
    if (rec.Cholesterol >= 240) {
      out.push({
        priority: "info",
        title: "Cek Profil Lipid Lengkap",
        detail: `Kolesterol total ${Math.round(rec.Cholesterol)} mg/dL melewati batas tinggi (≥ 240 mg/dL).`,
      });
    }
    if (rec.FastingBS === 1) {
      out.push({
        priority: "info",
        title: "Evaluasi Gula Darah & HbA1c",
        detail: "Gula darah puasa > 120 mg/dL meningkatkan risiko kardiovaskular metabolik.",
      });
    }
    if (impNotes.length > 0) {
      out.push({
        priority: "info",
        title: "Lengkapi Nilai Lab yang Diestimasi",
        detail: impNotes.join(" "),
      });
    }
    return out;
  }

  async function predictSingle(payload) {
    await ensureLoaded();
    const medians = rfData.nonzero_medians;
    const impNotes = [];

    let bp = Number(payload.RestingBP);
    let chol = Number(payload.Cholesterol);
    if (payload.resting_bp_unknown || !bp || bp <= 0) {
      bp = medians.RestingBP;
      impNotes.push(`Tekanan darah diestimasi memakai median dataset (${Math.round(bp)} mmHg).`);
    }
    if (payload.cholesterol_unknown || !chol || chol <= 0) {
      chol = medians.Cholesterol;
      impNotes.push(`Kolesterol diestimasi memakai median non-nol dataset (${Math.round(chol)} mg/dL).`);
    }

    const record = {
      Age: Number(payload.Age),
      Sex: payload.Sex,
      ChestPainType: payload.ChestPainType,
      RestingBP: bp,
      Cholesterol: chol,
      FastingBS: Number(payload.FastingBS),
      RestingECG: payload.RestingECG,
      MaxHR: Number(payload.MaxHR),
      ExerciseAngina: payload.ExerciseAngina,
      Oldpeak: Number(payload.Oldpeak),
      ST_Slope: payload.ST_Slope,
    };

    const { prob, riskVotes, totalTrees } = predictRaw(record);
    const pred = prob >= 0.5 ? 1 : 0;
    const triage = classifyTriage(prob);

    const allFeats = [...rfData.num_features, ...rfData.cat_features];
    const catRates = rfData.category_risk_rates || {};
    const factors = allFeats.map((feat) => {
      const cf = { ...record, [feat]: HEALTHY_REF[feat] };
      const cfProb = predictRaw(cf).prob;
      const impactPct = Number(((prob - cfProb) * 100).toFixed(1));
      const val = record[feat];
      const flag = clinicalFlag(feat, val);
      let note = "";
      if (catRates[feat] && catRates[feat][String(val)] !== undefined) {
        note = `${catRates[feat][String(val)].toFixed(1)}% pasien di data latih dengan nilai ini berisiko`;
      }
      return {
        feature: feat,
        label: FEATURE_LABELS[feat],
        value: val,
        display_value: formatVal(feat, val),
        impact_pct: impactPct,
        direction: impactPct >= 1 ? "increase" : impactPct <= -1 ? "decrease" : "neutral",
        clinical_status: flag,
        note,
      };
    });

    factors.sort((a, b) => {
      const rank = (s) => (s === "high" ? 2 : s === "watch" ? 1 : 0);
      return rank(b.clinical_status) - rank(a.clinical_status) || Math.abs(b.impact_pct) - Math.abs(a.impact_pct);
    });

    return {
      timestamp: new Date().toISOString().slice(0, 19),
      patient_name: (payload.patient_name || "").trim() || "Pasien Tanpa Nama",
      model_used: rfData.model_name || "Random Forest",
      prediction: pred,
      prediction_label: pred === 1 ? "Berisiko Penyakit Jantung" : "Normal",
      risk_probability: Number(prob.toFixed(4)),
      risk_percentage: Number((prob * 100).toFixed(1)),
      normal_percentage: Number(((1 - prob) * 100).toFixed(1)),
      tree_consensus: {
        risk_votes: riskVotes,
        normal_votes: totalTrees - riskVotes,
        total_trees: totalTrees,
      },
      triage,
      factors,
      recommendations: buildRecommendations(record, triage.level, impNotes),
      imputation_notes: impNotes,
      processed_input: record,
    };
  }

  function parseCsv(text) {
    const lines = text.trim().split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) throw new Error("File CSV tidak memiliki baris data.");
    const headers = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
    return lines.slice(1).map((line) => {
      const cols = line.split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
      const obj = {};
      headers.forEach((h, i) => {
        obj[h] = cols[i] ?? "";
      });
      return obj;
    });
  }

  async function predictBatchCsv(file) {
    await ensureLoaded();
    const text = await file.text();
    const rows = parseCsv(text);
    const required = [...rfData.num_features, ...rfData.cat_features];
    const missing = required.filter((col) => !(col in rows[0]));
    if (missing.length > 0) {
      throw new Error(`Kolom wajib tidak ada di CSV: ${missing.join(", ")}`);
    }
    if (rows.length > 500) {
      throw new Error("Maksimal 500 baris pasien per unggahan.");
    }

    const medians = rfData.nonzero_medians;
    const idKey = ["PatientID", "patient_id", "Nama", "Name", "ID", "id"].find((k) => k in rows[0]);

    let impChol = 0;
    let impBp = 0;
    let sumProb = 0;
    const counts = { high: 0, moderate: 0, low: 0, berisiko: 0, normal: 0 };

    const results = rows.map((raw, idx) => {
      let chol = Number(raw.Cholesterol);
      let bp = Number(raw.RestingBP);
      if (Number.isNaN(chol) || chol <= 0) {
        chol = medians.Cholesterol;
        impChol++;
      }
      if (Number.isNaN(bp) || bp <= 0) {
        bp = medians.RestingBP;
        impBp++;
      }

      const rec = {
        Age: Number(raw.Age),
        Sex: String(raw.Sex),
        ChestPainType: String(raw.ChestPainType),
        RestingBP: bp,
        Cholesterol: chol,
        FastingBS: Number(raw.FastingBS),
        RestingECG: String(raw.RestingECG),
        MaxHR: Number(raw.MaxHR),
        ExerciseAngina: String(raw.ExerciseAngina),
        Oldpeak: Number(raw.Oldpeak),
        ST_Slope: String(raw.ST_Slope),
      };

      const { prob } = predictRaw(rec);
      sumProb += prob;
      const pred = prob >= 0.5 ? 1 : 0;
      const triage = classifyTriage(prob);
      counts[triage.level]++;
      counts[pred === 1 ? "berisiko" : "normal"]++;

      return {
        row_number: idx + 1,
        patient_id: idKey ? String(raw[idKey]) : `Pasien-${String(idx + 1).padStart(3, "0")}`,
        ...rec,
        RestingBP: Math.round(bp),
        Cholesterol: Math.round(chol),
        risk_percentage: Number((prob * 100).toFixed(1)),
        prediction: pred,
        prediction_label: pred === 1 ? "Berisiko" : "Normal",
        triage_level: triage.level,
        triage_label: triage.short_label,
      };
    });

    return {
      filename: file.name,
      total_patients: results.length,
      summary: {
        ...counts,
        avg_risk_percentage: Number(((sumProb / results.length) * 100).toFixed(1)),
        imputed_cholesterol_rows: impChol,
        imputed_restingbp_rows: impBp,
      },
      results,
    };
  }

  return {
    DEMO_PRESETS,
    ensureLoaded,
    predictSingle,
    predictBatchCsv,
  };
})();
