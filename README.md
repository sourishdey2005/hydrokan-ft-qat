# HydroKAN-FT-QAT: Neuro-Symbolic Indian Groundwater Quality & BIS IS 10500:2012 Triage Engine

[![Fellowship](https://img.shields.io/badge/TERRE%20Policy%20Centre-Dr.%20A.P.J.%20Abdul%20Kalam%20Fellowship-0B6E6E?style=flat-square)](https://terrepolicycentre.com/)
[![Standard](https://img.shields.io/badge/Regulatory%20Compliance-BIS%20IS%2010500%3A2012%20%26%20CPCB-11161A?style=flat-square)](#regulatory-alignment)
[![Architecture](https://img.shields.io/badge/Architecture-Periodic%20FT--Transformer%20%2B%20RBF--KAN-0B6E6E?style=flat-square)](#model-architecture)
[![Quantization](https://img.shields.io/badge/ONNX%20Runtime-INT8%20Dynamic%20(1.95%20MB)-B57614?style=flat-square)](#quantization--runtime-benchmarks)
[![Deployment](https://img.shields.io/badge/Inference-Client--Side%20WebAssembly%20(Zero%20Server)-11161A?style=flat-square)](#deployment--local-execution)
[![License](https://img.shields.io/badge/License-MIT-4A555E?style=flat-square)](#license)

**HydroKAN-FT-QAT** is an uncertainty-calibrated, neuro-symbolic tabular deep learning system and client-side WebAssembly diagnostic terminal built for rapid groundwater and surface water potability screening across India. Developed for the **Dr. A.P.J. Abdul Kalam Young Research Fellowship (TERRE Policy Centre)**, it combines multi-scale periodic feature tokenization, cross-chemical Transformer attention, ONNX-native Radial Basis Function Kolmogorov-Arnold Network (RBF-KAN) decision heads, Split Conformal Prediction, and a deterministic **BIS IS 10500:2012 / CPCB Class-A** rule engine inside a `1.95 MB` INT8 ONNX model running directly in the browser.

---

## Key Capabilities & Scientific Highlights

- **Partial-Sensor Resilience (Availability-Masked Tokenization):** Field water testing kits in rural India rarely measure all 18 laboratory parameters simultaneously. HydroKAN-FT-QAT encodes an explicit binary availability mask alongside each sensor input, maintaining reliable inference even when only 3–4 basic parameters (e.g., `pH`, `Conductivity`, `B.O.D.`, `Fecal Coliform`) are entered.
- **Zero-Drop Mixed-Precision INT8 Quantization:** Trained with a two-stage curriculum (`135` FP32 epochs + `35` Straight-Through Estimator QAT epochs) and exported with sensitivity-guided selective quantization—preserving periodic boundary embeddings in FP32 while quantizing internal Transformer and KAN weights to INT8 (`1,952.9 KB`, `64.4%` size reduction, `99.95%` classification agreement with FP32).
- **Distribution-Free Uncertainty Quantification:** Calibrated via Split Conformal Prediction ($1 - \alpha = 95\%$, $\hat{q}_{0.95} = 0.2243$), achieving `95.01%` empirical marginal coverage and resolving `95.81%` of samples as high-confidence singletons (`99.17%` accuracy) while flagging borderline samples for NABL laboratory verification.
- **Mechanistic Risk Decomposition & Local XAI:** Outputs multi-label hazard probabilities across four failure modes (*Salinity & Mineralization*, *Organic & Biological Contamination*, *Nutrient & Disinfectant Toxicity*, and *Geogenic Trace-Element Hazard*) plus real-time leave-one-sensor-out sensitivity attributions.
- **Zero-Backend Edge Deployment:** Bundles median imputation, 8 ionic/thermodynamic feature ratios, `RobustScaler` normalization, and the 5-fold ensemble inside a single ONNX computation graph executed via `onnxruntime-web` (WASM).

---

## Experimental & Benchmark Results

Evaluated via **5-Fold Station-Grouped Stratified Cross-Validation** (grouped by monitoring station and location to prevent spatial leakage) across `7,660` harmonized samples (`1,984` Indian CPCB/CGWB station records + reference corpora) and a `10,000`-sample multi-regime synthetic Indian hydrological stress benchmark:

| Evaluation Metric | Result | Technical Notes |
| :--- | :--- | :--- |
| **Indian Monitoring Stations OOF Accuracy** | **99.50%** | ROC-AUC **0.9987**, PR-AUC **0.9463**, Brier Score **0.0057** (`n = 1,984`) |
| **5-Fold Station-Grouped Validation Accuracy** | **98.82% ± 0.26%** | Mean Train Accuracy **99.20% ± 0.25%** (Generalization Gap: **0.37%**) |
| **10,000-Sample Synthetic Stress Benchmark (INT8)** | **98.06%** | ROC-AUC **0.9976**, Balanced Acc **98.09%**, F1-Score **0.9823** |
| **Quantization Accuracy Retention (INT8 vs. FP32)** | **100.16%** | `+0.160%` delta on 10k synthetic benchmark; `99.95%` corpus agreement |
| **Split Conformal Singleton Accuracy** | **99.17%** | `95.81%` autonomous singleton rate at `95.01%` empirical coverage |

### Per-Regime Breakdown on 10,000-Sample Indian Hydrogeochemical Stress Test (INT8)

| Indian Hydrogeochemical Regime | Samples | INT8 Accuracy | Primary Contamination Mechanism |
| :--- | :---: | :---: | :--- |
| **Himalayan Clean Surface Water** | 2,500 | **99.88%** | High D.O., low EC, zero fecal coliform baseline |
| **BIS-Compliant Municipal Supply** | 2,500 | **99.84%** | Treated supply within BIS IS 10500:2012 limits |
| **Deccan Hard-Rock Fluoride & Saline Aquifers** | 1,500 | **99.80%** | Geogenic Fluoride (`> 1.0 mg/L`) & high TDS/Hardness |
| **Urban River Sewage & Coliform Plumes** | 1,000 | **99.70%** | Elevated B.O.D. (`> 2.0 mg/L`), low D.O., fecal coliform |
| **Indo-Gangetic Alluvial Arsenic & Nitrate** | 1,500 | **95.60%** | Trace Arsenic (`> 0.01 mg/L`) & agricultural Nitrate (`> 45 mg/L`) |
| **Borderline BIS Threshold Stress Cases** | 1,000 | **88.50%** | Parameters perturbed ±8% around statutory cutoffs |

---

## Model Architecture

```text
Raw Sensor Inputs x ∈ ℝ¹⁸ + Availability Mask m ∈ {0, 1}¹⁸
  │
  ├─► In-Graph Preprocessing: Median Imputation + 8 Thermodynamic/Ionic Ratios + RobustScaler (26-D)
  │
  ├─► Multi-Scale Periodic Feature Tokenizer (Fourier Sin/Cos Bases + Mask Fusion → ℝ²⁶ˣ⁸⁰)
  │     └─► 3× Pre-LN Multi-Head Self-Attention Blocks (d_model = 80, 4 Heads, QAT-Linear FFN)
  │
  ├─► Direct Masked Skip Pathway (Preserves Sharp Single-Pollutant BIS Threshold Cutoffs)
  │
  └─► Feature Fusion (ℝ¹²⁰) ─► RBF-KAN Trunk (8 Gaussian Spline Grids)
        ├─► Head 1: RBF-KAN Potability Logit ──► Split Conformal Prediction Set C₀.₉₅(x)
        ├─► Head 2: 4-Class Mechanistic Hazard Probabilities (Salinity, Bio, Chemical, Geogenic)
        └─► Head 3: Cumulative BIS IS 10500:2012 Severity Index

```

---

## Repository Structure

```text
hydrokan-ft-qat/
├── index.html                           # Page 1: Interactive Live Triage & Conformal Screening Terminal
├── validation.html                      # Page 2: Full-Resolution Validation Figures, Lightbox & Quantization Audit
├── architecture.html                    # Page 3: Mathematical Formulation & BIS IS 10500:2012 Specification Table
├── dossier.html                         # Page 4: TERRE Policy Centre Fellowship Proposal & Impact Dossier
├── styles.css                           # Editorial Swiss Scientific Instrument Stylesheet
├── app.js                               # Client-Side ONNX Runtime Web Inference Engine, XAI & Lightbox Controller
├── hydrokan_ft_int8_dynamic.onnx        # Production Quantized 5-Fold Ensemble Graph (1.95 MB)
├── hydrokan_web_bundle.json             # BIS Limits, Conformal Quantile (q̂), Units & Real Indian Station Presets
├── eda_corpus_overview.png              # Fig 1: Multi-Corpus Sensor Completeness & BIS Class Distribution
├── overfitting_underfitting_audit.png   # Fig 2: 5-Fold Learning Trajectories & Bias-Variance Generalization Audit
├── synthetic_evaluation_curves.png      # Fig 3: Confusion Matrix, FP32 vs. INT8 ROC & Calibration Reliability Curve
├── app_fastapi.py                       # Optional Zero-PyTorch FastAPI REST Microservice
├── vercel.json                          # Vercel Edge MIME & Immutable Caching Headers for .onnx Binaries
└── README.md                            # Project Documentation

```

---

## Deployment & Local Execution

### 1. Run Locally (Zero Build Step)

Because modern browsers restrict `fetch()` requests for `.onnx` and `.json` files over `file://`, serve the directory over a local HTTP server:

```powershell
python -m http.server 8888 --bind 127.0.0.1

```

Open **`http://127.0.0.1:8888/index.html`** in your browser.

### 2. Deploy to Vercel (Free Static Hosting)

The entire multi-page application and `1.95 MB` ONNX model deploy cleanly as static assets on Vercel:

```powershell
npm install -g vercel
vercel --prod

```

---

## Regulatory Alignment

All deterministic compliance checks and multi-task physics constraints are calibrated against:

1. **BIS IS 10500:2012 (Second Revision):** Indian Standard Drinking Water Specification (*Acceptable Limits* for `pH`, `TDS`, `Total Hardness`, `Chloramines`, `Sulfate`, `Trihalomethanes`, `Turbidity`, `Nitrate`, `Fluoride`, `Arsenic`, `Iron`, and `Fecal Coliform`).
2. **CPCB Designated Best Use (Class-A Drinking Water Source):** Surface water criteria for `Dissolved Oxygen` ($\ge 6.0\text{ mg/L}$), `B.O.D.` ($\le 2.0\text{ mg/L}$), and `Total Coliform` ($\le 50\text{ MPN/100ml}$).

---

## Author & Fellowship Context

* **Author:** Sourish Dey (B.Tech. Computer Science & Engineering, KIIT Deemed to be University, Bhubaneswar, India)
* **GitHub:** [@sourishdey2005](https://github.com/sourishdey2005) | **ORCID:** [0009-0007-5558-4436](https://orcid.org/0009-0007-5558-4436)
* **Submission Program:** Dr. A.P.J. Abdul Kalam Young Research Fellowship — **TERRE Policy Centre**

## License

This project is released under the [MIT License](https://www.google.com/search?q=LICENSE).

```

```
