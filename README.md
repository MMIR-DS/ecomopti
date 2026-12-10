# 🚀 EcomOpti: Telco Churn & CLV Optimization Platform

**A six-phase ML research and prototype platform for churn analysis, CLV estimation, and retention-campaign workflow exploration. Decision-grade uplift-policy use is not validated; see the Phase 3 research status below.**

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Phase Guide](#phase-guide)
- [Directory Structure](#directory-structure)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Project Overview

EcomOpti is a research and prototype platform for churn analysis, survival-based CLV proxy estimation, causal-uplift experimentation, and synthetic retention-economics simulation. The current Phase 3 policy is NO-GO, Phase 4 is restricted to known-synthetic-truth engineering simulations, and the API/dashboard are not yet a validated campaign decision-support system.

**Current capabilities and limits:**
- **Phase 1**: Data preprocessing with leakage prevention & stratified splitting
- **Phase 2**: Survival analysis (Cox/RSF) + CLV modeling
- **Phase 3**: Experimental causal-uplift research; the evaluated S-Learner/LCB decision policy is currently NO-GO for decision-grade use
- **Phase 4**: Six-month synthetic economic simulation with ID-keyed inputs, risk-only baseline, greedy approximation, and exact ILP oracle diagnostic. It is not a campaign recommender.
- **Phase 5**: FastAPI microservice for pipeline orchestration
- **Phase 6**: Interactive Dash dashboard with click-to-filter, scenario analysis & CRM exports


## ⚠️ Phase 3 Research Status — NO-GO for the Current Policy

**Research status: closed for the current design.** The tested S-Learner / lower-confidence-bound (LCB) policy-selection procedure did not establish reliable superiority over the deployable risk-priority baseline. It must not be presented or used as a validated treatment-targeting policy.

This is a scoped result for the tested estimator, policy rule, data-generating processes, estimands, and comparator. It is **not** a rejection of uplift modeling in general and does not invalidate the entire EcomOpti platform. A redesigned method would require a new, pre-specified protocol and independent confirmation before decision-grade use.

### Evidence supporting the decision

- **Expanded OC pilot v0.3:** 30 bootstrap-resampled Telco contexts, 9 response families, and 7,110 successful context/family/effect/training-fraction records; zero runtime failures. Under the exact null, point selection occurred in 19/30, 21/30, and 22/30 contexts at 50%, 75%, and 100% training fractions. LCB selection was lower (3/30, 1/30, and 2/30), but selected actions in the reported exact-null cases still had negative locked-test value. The LCB policy did not reliably outperform risk priority across tested response families.
- **Nested cross-fit sensitivity v0.1:** 30 simulation contexts × 4 scenarios, with all 7,043 Telco customers represented in each context and zero runtime failures. At +2 percentage points, no context beat risk priority in either constant or heterogeneous scenarios. At +3 points, only 3/30 contexts beat risk priority; mean policy advantage was −523 synthetic units per 1,000 customers, with substantial regret.
- **Interpretation limits:** These are exploratory semi-synthetic experiments conditional on the declared Telco covariate population and specified mechanisms. They do not establish formal confirmatory false-positive rate, power, external-population generalization, or real campaign effectiveness. Synthetic units are not observed revenue, margin, profit, CLV, or ROI.

### Reproducibility references

- OC pilot v0.3: [GitHub Actions run](https://github.com/MMIR-DS/ecomopti/actions/runs/48626065238); artifact ID `16450436714`; SHA-256 `f42fb673a4c1ef0660f9a512132aa1e3b7eefeb94d772d3bee401adecfe6c4af`.
- Nested cross-fit sensitivity v0.1: [GitHub Actions run](https://github.com/MMIR-DS/ecomopti/actions/runs/48633689444); artifact ID `16451331383`; SHA-256 `64cc8abad452b35f6c5144b4da40610012e6f271cc7a48b6d660239ba531b9af`.

The experimental Phase 3 build command and outputs documented below are retained for reproducibility and software exploration; their existence does not override this NO-GO decision.

---

## 🏗️ Architecture

```mermaid
graph LR
    A[Raw Data] --> B[Phase 1: Preprocess];
    B --> C[Phase 2: Survival & CLV];
    C --> D[Phase 3: Uplift];
    D --> E[Phase 4: Optimize];
    E --> F[Phase 5: FastAPI];
    F --> G[Phase 6: Dashboard];
    G --> H[CRM Campaign];
```

**Current safe flow**: Raw CSV → Phase 1 → Phase 2 proxy → explicit known-synthetic-truth input → Phase 4 synthetic simulation. Phase 3 remains NO-GO for policy use; API/dashboard/CRM integration is not yet remediated.

---

## ⚙️ Installation

### **Prerequisites**
- Python 3.9+
- pip or conda
- Windows/Linux/macOS

### **1. Clone & Setup**
```bash
git clone <repository-url>
cd ecomopti
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

### **2. Install Dependencies**
```bash
# Core ML pipeline (Phases 1-4)
pip install -r requirements.txt

# Phase 5 API
pip install fastapi>=0.104.0 uvicorn[standard]>=0.24.0 pydantic>=2.0.0 python-multipart==0.0.6 requests>=2.28.0

# Phase 6 Dashboard
pip install dash==2.14.2 dash-bootstrap-components==1.5.0 plotly==5.18.0
```

### **3. Verify installation**
```bash
python -c "import sksurv; import lifelines; print('✅ Core ML OK')"
python -c "import fastapi; import uvicorn; print('✅ API OK')"
python -c "import dash; import plotly; print('✅ Dashboard OK')"
```

---

## 🚀 Quick Start

### **Step 1: Start API (Terminal 1)**
```bash
python run_api.py
```
**Expected**: Swagger UI at `http://localhost:8000/docs`

### **Step 2: Start Dashboard (Terminal 2)**
```bash
python run_dashboard.py
```
**Expected**: Dashboard at `http://localhost:8050`

### **Step 3: Phase 4 synthetic simulation**
The old dashboard-driven campaign optimization flow is not supported. Phase 4 requires a versioned, customer-ID-keyed known-synthetic-truth CSV; it does not consume legacy Phase 3 uplift arrays or export CRM targets. See [Phase 4 input contract](docs/phase4_input_contract.md).

---

## 📚 Phase Guide

### **Phase 1: Data Foundation**
```bash
python -m src.ecomopti.phase1.pipeline
```
**Output**: `data/splits/{train,val,test}.csv`, `artifacts/phase1/*`

### **Phase 2: Survival & CLV**
```bash
python -m src.ecomopti.phase2.build
```
**Output**: Cox/RSF models, CLV predictions, `models/phase2/*`

### **Phase 3: Uplift Research — Current Policy NO-GO**
```bash
python -m src.ecomopti.phase3.build --model ensemble
```
**Output**: `models/phase3/ensemble_pred_*.npy` (experimental predictions only; not a validated treatment policy). See [Phase 3 Research Status](#-phase-3-research-status--no-go-for-the-current-policy).

### **Phase 4: Synthetic economic simulation**
```bash
PYTHONPATH=src python -m ecomopti.phase4.build --split val --predictions-artifact path/to/known_synthetic_truth_val.csv --margin-rate 0.25 --budget 2500
```
**Output**: risk-only and greedy selections, an exact ILP oracle upper-bound diagnostic, repeated random baseline summary, and a JSON report under `data/phase4/` and `reports/phase4/`. Every result is marked `decision_grade: false` and uses synthetic value units. See [the complete input contract](docs/phase4_input_contract.md).

### **Phase 5: API Service**
```bash
python run_api.py
```
**Endpoints**: `/pipeline/run`, `/phase4/optimize`, `/health`

### **Phase 6: Dashboard**
```bash
python run_dashboard.py
```
**Pages**: Campaign Builder, Historical Campaigns, Model Performance, Settings

---

## 📁 Directory Structure

```
ecomopti/
├── data/
│   ├── raw/                  # telco.csv
│   ├── splits/               # {train,val,test}.csv
│   └── phase4/               # crm_export, enriched data
├── artifacts/
│   ├── phase1/               # preprocessors, manifests
│   └── phase2/               # CLV predictions
├── models/
│   ├── phase2/               # cox, rsf, clv models
│   └── phase3/               # uplift predictions
├── plots/
│   ├── phase2/               # matplotlib PNGs
│   └── phase4/               # campaign visualizations
├── reports/
│   └── phase4/               # JSON metrics, markdown
├── logs/
│   ├── dashboard.log         # Phase 6 activity
│   └── pipeline_*.log        # Phase 5 background jobs
├── src/ecomopti/
│   ├── phase1/               # config, pipeline, preprocess
│   ├── phase2/               # build, train, eval, plots
│   ├── phase3/               # causal inference
│   ├── phase4/               # optimization
│   ├── phase5/               # FastAPI service
│   └── phase6/               # Dash dashboard
├── requirements.txt          # Core dependencies
├── run_api.py               # Launch Phase 5
├── run_dashboard.py         # Launch Phase 6
└── README.md                # This file
```

---

## 🔧 Configuration

### **Environment Variables**
```bash
export ECOMOPTI_API_URL="http://localhost:8000"  # For dashboard
export PYTHONPATH="${PWD}/src"                    # For module imports
```

### **Phase 4 economic assumptions**
There are no implicit margin, treatment-cost, segment-minimum, or target-fraction defaults. Supply the synthetic margin rate, treatment costs, and budget explicitly in the input contract. The current Phase 3 policy remains NO-GO, so Phase 4 results are engineering simulations only.

---

## 🐛 Troubleshooting

### **Issue**: `UnboundLocalError: y_random referenced before assignment`
**Fix**: Update `plotly_factory.py` with the corrected cumulative gain function (see Phase 6 code review)

### **Issue**: Dashboard shows "API Offline"
**Solution**: 
```bash
# Check API health
curl http://localhost:8000/health
# Restart API if needed
python run_api.py
```

### **Issue**: Phase 4 rejects an input artifact
**Solution**: Confirm that the CSV follows `docs/phase4_input_contract.md`, declares `known_synthetic_truth`, uses the selected split and six-month estimand, and has exact unique customer-ID coverage against the Phase 1 split. Legacy `.npy` uplift arrays are intentionally rejected.

### **Issue**: Import errors on Windows
**Solution**: Use absolute imports or set PYTHONPATH:
```powershell
$env:PYTHONPATH = "D:\myproject\ecomopti\src"
```

---

## 📊 Performance Notes

- **LRU Caching**: Dashboard caches up to 32 data loads for 10x faster refreshes
- **Decimation**: Plots automatically downsample >2,000 customers for smooth interactivity
- **API Timeouts**: Default 30s timeout; increase for budgets >$10,000
- **Memory**: Dashboard uses ~500MB RAM; API uses ~1GB when processing

---

## 🛡️ Production Deployment

### **API (Phase 5)**
```bash
# Use gunicorn instead of uvicorn --reload
gunicorn -w 4 -k uvicorn.workers.UvicornWorker src.ecomopti.phase5.main:app
```

### **Dashboard (Phase 6)**
```bash
# Disable debug mode
app.run(debug=False, dev_tools_hot_reload=False)
```

### **Security**
- Add API key authentication
- Use HTTPS with reverse proxy (nginx)
- Restrict dashboard access with VPN

---

## 📄 License & Attribution

Built with:
- **Survival Analysis**: `lifelines`, `scikit-survival`
- **Causal Inference**: `econml`, `causalml`
- **API**: `FastAPI`, `uvicorn`
- **Dashboard**: `Dash`, `Plotly`, `Bootstrap`
- **Data Validation**: `pandera`

---

## 🤝 Contributing

1. Fork repository
2. Create feature branch (`git checkout -b feature/awesome`)
3. Run tests: `pytest tests/`
4. Format code: `black src/`
5. Submit PR with detailed description

---

## 📞 Support

For issues, see [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) or open a GitHub issue.

**Happy optimizing! 🎯**