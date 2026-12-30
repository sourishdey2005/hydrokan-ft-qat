import * as ort from "onnxruntime-web";

let cachedSession = null;
let cachedBundle = null;

export async function loadHydroKAN(basePath = "/models") {
  if (!cachedBundle) {
    const res = await fetch(`${basePath}/hydrokan_web_bundle.json`);
    cachedBundle = await res.json();
  }
  if (!cachedSession) {
    cachedSession = await ort.InferenceSession.create(
      `${basePath}/${cachedBundle.model_file}`,
      { executionProviders: ["wasm"] }
    );
  }
  return { session: cachedSession, bundle: cachedBundle };
}

export async function analyzeWaterSample(sensorReadings, basePath = "/models") {
  const { session, bundle } = await loadHydroKAN(basePath);
  const D = bundle.canonical_features.length;
  const rawFeatures = new Float32Array(D);
  const availabilityMask = new Float32Array(D);
  const bisViolations = [];

  bundle.canonical_features.forEach((feat, idx) => {
    const val = sensorReadings[feat];
    const isValid = val !== undefined && val !== null && val !== "" && !Number.isNaN(Number(val));
    if (isValid) {
      const numVal = Number(val);
      rawFeatures[idx] = numVal;
      availabilityMask[idx] = 1.0;

      const [lo, hi] = bundle.bis_limits[feat];
      if (numVal < lo || numVal > hi) {
        bisViolations.push({
          parameter: feat,
          value: numVal,
          unit: bundle.feature_units[feat],
          acceptableRange: `${lo} - ${hi}`,
        });
      }
    } else {
      rawFeatures[idx] = 0.0;
      availabilityMask[idx] = 0.0;
    }
  });

  const feeds = {
    raw_features: new ort.Tensor("float32", rawFeatures, [1, D]),
    availability_mask: new ort.Tensor("float32", availabilityMask, [1, D]),
  };

  const outputs = await session.run(feeds);
  const potProb = outputs.potability_prob.data[0];
  const unpProb = 1.0 - potProb;
  const hazProbs = Array.from(outputs.hazard_probs.data);
  const bisSeverity = outputs.bis_severity.data[0];

  // Split Conformal Prediction Set (95% Marginal Coverage)
  const conformalSet = [];
  if (1.0 - potProb <= bundle.conformal_q_hat) conformalSet.push("Potable");
  if (1.0 - unpProb <= bundle.conformal_q_hat) conformalSet.push("Non-Potable");

  let triageStatus = "Uncertain — Escalate to NABL/BIS Laboratory";
  if (conformalSet.length === 1) {
    triageStatus =
      conformalSet[0] === "Potable"
        ? "Potable (95% Conformal Verified)"
        : "Unsafe / Non-Potable (95% Conformal Verified)";
  }

  return {
    potabilityPercent: Number((potProb * 100).toFixed(2)),
    triageStatus,
    conformalSet,
    bisSeverityIndex: Number(bisSeverity.toFixed(3)),
    hazards: bundle.hazard_labels.map((label, i) => ({
      category: label,
      riskPercent: Number((hazProbs[i] * 100).toFixed(1)),
    })),
    bisViolations,
  };
}
