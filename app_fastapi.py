import json
from typing import Dict, Optional
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="HydroKAN-FT-QAT Indian Water Quality API", version="1.0.0")

with open("hydrokan_web_bundle.json", "r") as f:
    BUNDLE = json.load(f)

SESSION = ort.InferenceSession(BUNDLE["model_file"], providers=["CPUExecutionProvider"])

class WaterSampleRequest(BaseModel):
    readings: Dict[str, Optional[float]]

@app.post("/api/v1/water-triage")
def triage_water(payload: WaterSampleRequest):
    feats = BUNDLE["canonical_features"]
    x = np.zeros((1, len(feats)), dtype=np.float32)
    m = np.zeros((1, len(feats)), dtype=np.float32)
    violations = []

    for i, name in enumerate(feats):
        val = payload.readings.get(name)
        if val is not None:
            x[0, i] = float(val)
            m[0, i] = 1.0
            lo, hi = BUNDLE["bis_limits"][name]
            if val < lo or val > hi:
                violations.append({"parameter": name, "value": val, "acceptable_range": [lo, hi]})

    pot_p, haz_p, sev = SESSION.run(None, {"raw_features": x, "availability_mask": m})
    p_safe = float(pot_p[0])
    q_hat = BUNDLE["conformal_q_hat"]

    c_set = []
    if (1.0 - p_safe) <= q_hat:
        c_set.append("Potable")
    if p_safe <= q_hat:
        c_set.append("Non-Potable")

    return {
        "potability_probability": round(p_safe, 4),
        "conformal_set": c_set,
        "bis_severity": round(float(sev[0]), 4),
        "hazards": dict(zip(BUNDLE["hazard_labels"], [round(float(v), 4) for v in haz_p[0]])),
        "bis_violations": violations,
    }
