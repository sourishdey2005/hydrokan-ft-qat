const FEATURE_DISPLAY = {
  temp: { label: "Temperature", group: "core", step: "0.1", basis: "CPCB Surface Thermal Standard" },
  do: { label: "Dissolved Oxygen (D.O.)", group: "core", step: "0.1", basis: "CPCB Class-A Drinking Source (>= 6.0 mg/L)" },
  ph: { label: "pH Level", group: "core", step: "0.05", basis: "BIS IS 10500:2012 Acceptable Range" },
  conductivity: { label: "Conductivity (EC)", group: "core", step: "1", basis: "BIS IS 10500:2012 TDS-Equivalent Limit" },
  bod: { label: "B.O.D. (5-Day)", group: "core", step: "0.1", basis: "CPCB Class-A Drinking Source (<= 2.0 mg/L)" },
  nitrate: { label: "Nitrate (NO3-N)", group: "core", step: "0.1", basis: "BIS IS 10500:2012 (No Relaxation)" },
  fecal_coliform: { label: "Fecal Coliform", group: "core", step: "1", basis: "BIS IS 10500:2012 Pathogen Zero-Tolerance" },
  total_coliform: { label: "Total Coliform", group: "core", step: "1", basis: "CPCB Class-A Source Standard" },

  hardness: { label: "Total Hardness", group: "chem", step: "1", basis: "BIS IS 10500:2012 Acceptable Limit (as CaCO3)" },
  solids: { label: "Total Dissolved Solids", group: "chem", step: "1", basis: "BIS IS 10500:2012 Acceptable Limit" },
  chloramines: { label: "Chloramines", group: "chem", step: "0.1", basis: "BIS IS 10500:2012 / WHO Disinfectant Limit" },
  sulfate: { label: "Sulfate (SO4)", group: "chem", step: "1", basis: "BIS IS 10500:2012 Acceptable Limit" },
  organic_carbon: { label: "Total Organic Carbon", group: "chem", step: "0.1", basis: "TOC Water Treatment Reference" },
  trihalomethanes: { label: "Trihalomethanes (THM)", group: "chem", step: "0.5", basis: "BIS / WHO Disinfection Byproduct Limit" },
  turbidity: { label: "Turbidity", group: "chem", step: "0.05", basis: "BIS IS 10500:2012 Acceptable Limit" },

  fluoride: { label: "Fluoride (F-)", group: "geo", step: "0.05", basis: "BIS IS 10500:2012 Geogenic Limit" },
  arsenic: { label: "Arsenic (As)", group: "geo", step: "0.001", basis: "BIS IS 10500:2012 (No Relaxation)" },
  iron: { label: "Iron (Fe)", group: "geo", step: "0.01", basis: "BIS IS 10500:2012 Acceptable Limit" },
};

const EXTRA_INDIAN_ARCHETYPES = [
  {
    name: "Gangetic Arsenic & Nitrate Plume",
    values: { temp: 27.5, ph: 7.4, conductivity: 980, nitrate: 68.0, arsenic: 0.045, iron: 0.85, fecal_coliform: 0 },
  },
  {
    name: "Deccan Fluoride & Saline Borewell",
    values: { temp: 29.0, ph: 8.3, conductivity: 1620, hardness: 410, solids: 1120, fluoride: 2.35 },
  },
];

let bundle = null;
let session = null;
let lastInputVectors = null;

async function bootstrap() {
  const page = document.body.getAttribute("data-page") || "triage";

  try {
    const res = await fetch("./hydrokan_web_bundle.json");
    if (res.ok) {
      bundle = await res.json();
    }
  } catch (e) {
    console.warn("Bundle fetch skipped or unavailable:", e);
  }

  if (page === "triage") {
    await initTriagePage();
  } else if (page === "validation") {
    initLightbox();
  } else if (page === "architecture") {
    initArchitectureTable();
  }
}

/* ==================== PAGE 1: LIVE TRIAGE TERMINAL ==================== */
async function initTriagePage() {
  if (typeof ort !== "undefined") {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  }

  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const statusMeta = document.getElementById("statusMeta");

  try {
    if (!bundle) throw new Error("Missing hydrokan_web_bundle.json");

    if (bundle.benchmark_metrics) {
      document.getElementById("kpiIndianAcc").textContent = `${bundle.benchmark_metrics.indian_oof_accuracy_pct}%`;
      document.getElementById("kpiSynAcc").textContent = `${bundle.benchmark_metrics.synthetic_10k_int8_accuracy_pct}%`;
      document.getElementById("kpiConformalQ").textContent = `Threshold q̂ = ${bundle.conformal_q_hat.toFixed(4)}`;
    }

    renderSensorInputs(bundle);
    renderPresetButtons(bundle);

    statusText.textContent = "LOADING INT8 ONNX WEIGHTS...";
    session = await ort.InferenceSession.create(`./${bundle.model_file}`, {
      executionProviders: ["wasm"],
    });

    statusDot.className = "status-dot ready";
    statusText.textContent = "INT8 ONNX ENGINE READY (WASM)";
    statusMeta.textContent = `${bundle.model_file} | 18 Sensors + Conformal q̂=${bundle.conformal_q_hat.toFixed(4)}`;

    if (bundle.presets && bundle.presets.length > 0) {
      applyPreset(bundle.presets[0].values);
      await executeInference();
    }
  } catch (err) {
    console.error(err);
    statusDot.className = "status-dot error";
    statusText.textContent = "MODEL LOAD ERROR";
    statusMeta.textContent = "Run: python -m http.server 8888 --bind 127.0.0.1";
  }

  document.getElementById("sensorForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    await executeInference();
  });

  document.getElementById("btnClearAll")?.addEventListener("click", () => applyPreset({}));
  document.getElementById("btnComputeXAI")?.addEventListener("click", async () => computeLocalXAI());
}

function renderSensorInputs(b) {
  const grids = {
    core: document.getElementById("gridCore"),
    chem: document.getElementById("gridChem"),
    geo: document.getElementById("gridGeogenic"),
  };

  b.canonical_features.forEach((feat) => {
    const meta = FEATURE_DISPLAY[feat] || { label: feat, group: "chem", step: "0.01" };
    const unit = b.feature_units[feat] || "";
    const [lo, hi] = b.bis_limits[feat];

    const wrapper = document.createElement("div");
    wrapper.className = "sensor-field";
    wrapper.id = `field_${feat}`;

    wrapper.innerHTML = `
      <div class="sensor-label-row">
        <label class="sensor-name" for="inp_${feat}">${meta.label}</label>
        <span class="sensor-unit">${unit}</span>
      </div>
      <input type="number" step="${meta.step}" class="sensor-input" id="inp_${feat}" name="${feat}" placeholder="Unmeasured" />
      <span class="sensor-bis-hint">BIS Limit: ${lo} – ${hi} ${unit}</span>
    `;

    grids[meta.group].appendChild(wrapper);
    wrapper.querySelector("input").addEventListener("input", () => updateFieldHighlights());
  });
}

function renderPresetButtons(b) {
  const container = document.getElementById("presetButtons");
  const allPresets = [...(b.presets || []), ...EXTRA_INDIAN_ARCHETYPES];

  allPresets.forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-preset";
    btn.textContent = preset.name;
    btn.addEventListener("click", async () => {
      applyPreset(preset.values);
      await executeInference();
    });
    container.appendChild(btn);
  });
}

function applyPreset(valuesObj) {
  bundle.canonical_features.forEach((feat) => {
    const el = document.getElementById(`inp_${feat}`);
    el.value = valuesObj[feat] !== undefined && valuesObj[feat] !== null ? valuesObj[feat] : "";
  });
  updateFieldHighlights();
}

function updateFieldHighlights() {
  if (!bundle) return;
  let activeCount = 0;

  bundle.canonical_features.forEach((feat) => {
    const el = document.getElementById(`inp_${feat}`);
    const card = document.getElementById(`field_${feat}`);
    const raw = el.value.trim();

    card.classList.remove("has-value", "is-violation");
    if (raw !== "" && !Number.isNaN(Number(raw))) {
      activeCount++;
      const val = Number(raw);
      const [lo, hi] = bundle.bis_limits[feat];
      card.classList.add(val < lo || val > hi ? "is-violation" : "has-value");
    }
  });

  document.getElementById("activeSensorCount").textContent = String(activeCount);
}

async function executeInference() {
  if (!session || !bundle) return;

  const D = bundle.canonical_features.length;
  const rawFeatures = new Float32Array(D);
  const availabilityMask = new Float32Array(D);
  const auditRows = [];

  bundle.canonical_features.forEach((feat, idx) => {
    const rawStr = document.getElementById(`inp_${feat}`).value.trim();
    if (rawStr !== "" && !Number.isNaN(Number(rawStr))) {
      const val = Number(rawStr);
      rawFeatures[idx] = val;
      availabilityMask[idx] = 1.0;
      const [lo, hi] = bundle.bis_limits[feat];
      auditRows.push({
        feature: feat,
        label: FEATURE_DISPLAY[feat]?.label || feat,
        value: val,
        unit: bundle.feature_units[feat],
        range: `${lo} – ${hi}`,
        passed: val >= lo && val <= hi,
      });
    } else {
      rawFeatures[idx] = 0.0;
      availabilityMask[idx] = 0.0;
    }
  });

  const t0 = performance.now();
  const outputs = await session.run({
    raw_features: new ort.Tensor("float32", rawFeatures, [1, D]),
    availability_mask: new ort.Tensor("float32", availabilityMask, [1, D]),
  });
  const elapsedMs = performance.now() - t0;

  const potProb = Number(outputs.potability_prob.data[0]);
  const unpProb = 1.0 - potProb;
  const hazProbs = Array.from(outputs.hazard_probs.data);
  const bisSeverity = Number(outputs.bis_severity.data[0]);

  lastInputVectors = { rawFeatures, availabilityMask, basePotProb: potProb };
  document.getElementById("btnComputeXAI").disabled = false;
  document.getElementById("inferenceLatency").textContent = `Latency: ${elapsedMs.toFixed(1)} ms`;

  renderResults({ potProb, unpProb, hazProbs, bisSeverity, auditRows });
}

function renderResults({ potProb, unpProb, hazProbs, bisSeverity, auditRows }) {
  const qHat = bundle.conformal_q_hat;
  const conformalSet = [];
  if (1.0 - potProb <= qHat) conformalSet.push("Potable");
  if (1.0 - unpProb <= qHat) conformalSet.push("Non-Potable");

  const verdictBox = document.getElementById("verdictBox");
  const verdictTitle = document.getElementById("verdictTitle");
  const verdictSub = document.getElementById("verdictSub");
  const setTag = document.getElementById("conformalSetTag");

  setTag.textContent = `Conformal Set: { ${conformalSet.join(", ") || "Empty"} }`;
  const violations = auditRows.filter((r) => !r.passed);
  verdictBox.className = "verdict-box";

  if (conformalSet.length === 1 && conformalSet[0] === "Potable" && violations.length === 0) {
    verdictBox.classList.add("safe");
    verdictTitle.textContent = "Potable — Conformal & BIS Verified";
    verdictSub.textContent = "Sample satisfies BIS IS 10500:2012 acceptable limits with high conformal certainty (95% empirical coverage).";
  } else if (conformalSet.length === 1 && conformalSet[0] === "Non-Potable") {
    verdictBox.classList.add("unsafe");
    verdictTitle.textContent = "Unsafe / Non-Potable — Intervention Required";
    verdictSub.textContent =
      violations.length > 0
        ? `Detected ${violations.length} BIS IS 10500:2012 threshold violation(s). Do not consume without targeted treatment.`
        : "Multi-parameter chemical interaction indicates non-potable risk within 95% conformal set.";
  } else {
    verdictBox.classList.add("uncertain");
    verdictTitle.textContent = "Borderline / Uncertain — Escalate to NABL Lab";
    verdictSub.textContent = "Both classes remain inside the 95% conformal prediction set. Collect full laboratory assay before distribution.";
  }

  document.getElementById("potabilityPercent").textContent = `${(potProb * 100).toFixed(2)}%`;
  document.getElementById("potabilityBar").style.width = `${Math.min(100, Math.max(0, potProb * 100))}%`;
  document.getElementById("bisSeverityVal").textContent = bisSeverity.toFixed(3);
  document.getElementById("severityBar").style.width = `${Math.min(100, (bisSeverity / 3.0) * 100)}%`;

  document.getElementById("hazardList").innerHTML = bundle.hazard_labels
    .map((label, i) => {
      const riskPct = (hazProbs[i] * 100).toFixed(1);
      const fillClass = hazProbs[i] >= 0.5 ? "rust" : "teal";
      return `
        <div class="hazard-row">
          <div class="hazard-meta"><span>${label}</span><span>${riskPct}%</span></div>
          <div class="progress-track"><div class="progress-fill ${fillClass}" style="width: ${riskPct}%"></div></div>
        </div>
      `;
    })
    .join("");

  const auditContainer = document.getElementById("bisAuditContainer");
  if (auditRows.length === 0) {
    auditContainer.innerHTML = `<div class="empty-note">No active sensor readings provided.</div>`;
  } else {
    const sorted = [...auditRows].sort((a, b) => Number(a.passed) - Number(b.passed));
    auditContainer.innerHTML = `
      <table class="audit-table">
        <thead><tr><th>Parameter</th><th>Measured</th><th>BIS Acceptable</th><th>Status</th></tr></thead>
        <tbody>
          ${sorted
            .map(
              (r) => `
            <tr>
              <td><strong>${r.label}</strong></td>
              <td><code>${r.value} ${r.unit}</code></td>
              <td><code>${r.range}</code></td>
              <td><span class="${r.passed ? "pill-pass" : "pill-viol"}">${r.passed ? "PASS" : "VIOLATION"}</span></td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  document.getElementById("xaiContainer").innerHTML =
    `<div class="empty-note">Click "Compute Sensor Sensitivity" to run leave-one-sensor-out attribution on this sample.</div>`;
}

async function computeLocalXAI() {
  if (!lastInputVectors || !session || !bundle) return;
  const { rawFeatures, availabilityMask, basePotProb } = lastInputVectors;
  const D = bundle.canonical_features.length;
  const impacts = [];

  for (let i = 0; i < D; i++) {
    if (availabilityMask[i] > 0.5) {
      const maskedCopy = new Float32Array(availabilityMask);
      maskedCopy[i] = 0.0;
      const out = await session.run({
        raw_features: new ort.Tensor("float32", rawFeatures, [1, D]),
        availability_mask: new ort.Tensor("float32", maskedCopy, [1, D]),
      });
      const deltaPct = (basePotProb - Number(out.potability_prob.data[0])) * 100.0;
      impacts.push({
        label: FEATURE_DISPLAY[bundle.canonical_features[i]]?.label || bundle.canonical_features[i],
        deltaPct,
      });
    }
  }

  impacts.sort((a, b) => Math.abs(b.deltaPct) - Math.abs(a.deltaPct));
  document.getElementById("xaiContainer").innerHTML = `
    <table class="audit-table">
      <thead><tr><th>Active Sensor</th><th>Marginal Potability Shift (ΔP)</th><th>Direction</th></tr></thead>
      <tbody>
        ${impacts
          .map((item) => {
            const sign = item.deltaPct >= 0 ? "+" : "";
            const isPos = item.deltaPct >= 0;
            return `
              <tr>
                <td><strong>${item.label}</strong></td>
                <td><code>${sign}${item.deltaPct.toFixed(2)}%</code></td>
                <td><span class="${isPos ? "pill-pass" : "pill-viol"}">${isPos ? "SUPPORTS SAFE" : "DRIVES RISK"}</span></td>
              </tr>
            `;
          })
          .join("")}
      </tbody>
    </table>
  `;
}

/* ==================== PAGE 2: LIGHTBOX ZOOM VIEWER ==================== */
function initLightbox() {
  const modal = document.getElementById("lightboxModal");
  const modalImg = document.getElementById("lightboxImg");
  const modalCap = document.getElementById("lightboxCaption");
  const closeBtn = document.getElementById("btnCloseLightbox");

  function openLightbox(src, caption) {
    modalImg.src = src;
    modalCap.textContent = caption || "Diagnostic Plate";
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
  }

  function closeLightbox() {
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
  }

  document.querySelectorAll(".zoom-trigger").forEach((btn) => {
    btn.addEventListener("click", () => openLightbox(btn.dataset.img, btn.dataset.caption));
  });

  document.querySelectorAll(".zoomable-img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.src, img.dataset.caption));
  });

  closeBtn?.addEventListener("click", closeLightbox);
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal?.classList.contains("open")) closeLightbox();
  });
}

/* ==================== PAGE 3: BIS IS 10500:2012 TABLE ==================== */
function initArchitectureTable() {
  const tbody = document.getElementById("bisReferenceBody");
  if (!tbody || !bundle) return;

  tbody.innerHTML = bundle.canonical_features
    .map((feat) => {
      const meta = FEATURE_DISPLAY[feat] || { label: feat, basis: "BIS IS 10500:2012" };
      const unit = bundle.feature_units[feat] || "";
      const [lo, hi] = bundle.bis_limits[feat];
      return `
        <tr>
          <td><code>${feat}</code></td>
          <td><strong>${meta.label}</strong></td>
          <td><code>${unit}</code></td>
          <td><code>${lo}</code></td>
          <td><code>${hi}</code></td>
          <td>${meta.basis}</td>
        </tr>
      `;
    })
    .join("");
}

window.addEventListener("DOMContentLoaded", bootstrap);