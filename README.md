# Hepatitis Triage Model — FastAPI ML Inference Service

A containerized FastAPI batch-inference service that packages a serialized scikit-learn `LogisticRegression` pipeline for 18 structured hepatitis-related patient features. The service validates incoming records against configuration rules, runs probability scoring, and returns versioned JSON outputs with a class-1 outcome probability (`Die=1`), thresholded prediction, and demonstration triage label (`ICU_PRIORITY` or `STANDARD_WARD`).

> **Disclaimer (Academic Prototype Only):** This project was built as an academic machine learning deployment prototype. It is **not clinically validated**, is not a medical device, and must not be used for medical diagnosis, treatment decisions, or real ICU allocation. The API has no authentication and logs raw payloads locally—**do not send real patient health information (PHI)** to this service.

---

## Repository Structure

```text
Hepatitis_Triage_Model/
├── app.py                              # FastAPI app (/health, /model-info, POST /predict)
├── Dockerfile                          # Container build and Uvicorn startup
├── README.md
└── deployment/
    ├── hepatitis_serving.py            # HepatitisTriager: model loading, validation, scoring, CSV logging
    ├── hepatitis_helpers.py            # Custom scikit-learn transformers (IQR clipping & feature engineering)
    ├── hepatitis_pipeline.pkl          # Serialized scikit-learn pipeline (trained in Jupyter Notebook)
    ├── model_config.json               # Model metadata, feature bounds/codes, threshold, and SHA-256 hash
    ├── requirements.txt                # Pinned Python and scikit-learn dependencies
    ├── golden_set.csv                  # 15 sample records with expected outputs for regression checks
    └── reference_features.csv          # 124 feature-only reference records
```

*Note: Model exploration and training were performed separately in a Jupyter Notebook. This repository packages the inference, validation, and serving artifacts.*

---

## How It Works

### Model & Custom Preprocessing
* **Classifier:** `LogisticRegression` (`C = 0.1`, L2 penalty) serialized inside `deployment/hepatitis_pipeline.pkl` and loaded at startup via `joblib`.
* **Custom Transformers (`deployment/hepatitis_helpers.py`):**
  * **IQR Outlier Clipping:** Caps extreme numeric values using a `1.5x` interquartile range factor.
  * **Feature Engineering:** Computes two interaction features—`Bilirubin_per_Albumin` and `Age_x_SGOT`.

### Per-Record Validation & Batch Scoring
1. `POST /predict` accepts a JSON array of patient records containing an optional `patient_id` and 18 optional numeric/categorical-coded fields:
   * **Numeric (5):** `AGE`, `BILIRUBIN`, `ALK_PHOSPHATE`, `SGOT`, `ALBUMIN`
   * **Categorical-coded (13):** `SEX`, `STEROID`, `ANTIVIRALS`, `FATIGUE`, `MALAISE`, `ANOREXIA`, `LIVER_BIG`, `LIVER_FIRM`, `SPLEEN_PALPABLE`, `SPIDERS`, `ASCITES`, `VARICES`, `HISTOLOGY`
2. Each record is validated independently against `deployment/model_config.json` (requiring a valid `AGE`, numeric bounds, and allowed category codes). Invalid records are marked `REJECTED` without failing the rest of the batch; valid records are scored and marked `scored`.
3. **Threshold & Batch Capacity Logic:** Valid records are scored using `predict_proba` against the configured threshold (`0.4`). Predictions meeting the threshold are labeled `ICU_PRIORITY`; others are labeled `STANDARD_WARD`. For batches of at least 5 total records (with at least 1 valid record), if more than 40% of valid records are flagged, an informational ICU-capacity warning is appended to the `note` field without altering predictions.
4. **Logging:** When enabled (default in `app.py`), scored outputs and raw inputs are appended to `deployment/prediction_log.csv`.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `GET` | `/model-info` | Returns loaded model version and configuration metadata |
| `POST` | `/predict` | Validates and scores a JSON list of patient records |

### Example `POST /predict` Request

```json
[
  {
    "patient_id": "DEMO-001",
    "AGE": 45,
    "SEX": 1,
    "STEROID": 1,
    "ANTIVIRALS": 2,
    "FATIGUE": 1,
    "MALAISE": 2,
    "ANOREXIA": 2,
    "LIVER_BIG": 2,
    "LIVER_FIRM": 2,
    "SPLEEN_PALPABLE": 2,
    "SPIDERS": 2,
    "ASCITES": 2,
    "VARICES": 2,
    "BILIRUBIN": 1.0,
    "ALK_PHOSPHATE": 85,
    "SGOT": 40,
    "ALBUMIN": 4.0,
    "HISTOLOGY": 1
  }
]
```

### Example Response Shape

```json
[
  {
    "patient_id": "DEMO-001",
    "status": "scored",
    "die_prob": 0.12,
    "prediction": 0,
    "triage_action": "STANDARD_WARD",
    "note": "",
    "model_version": "1.0.0"
  }
]
```

*(Sample output values above are illustrative; exact responses and `model_version` reflect the loaded `model_config.json` and pipeline.)*

---

## Running Locally

### Option 1: Docker (Recommended)
```bash
docker build -t hepatitis-triage-model .
docker run -p 8000:8000 hepatitis-triage-model
```
*(Adjust the container port if your `Dockerfile` exposes a different port.)*

### Option 2: Python Virtual Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r deployment/requirements.txt fastapi uvicorn
uvicorn app:app --reload
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

---

## Known Limitations & Planned Improvements

* **Security & Privacy:** No API authentication/authorization is configured, and `prediction_log.csv` stores raw inputs locally without encryption or retention controls.
* **Model Integrity Check:** `model_config.json` includes a SHA-256 hash for `hepatitis_pipeline.pkl`, which should be verified at startup before `joblib.load()` is called.
* **Request Limits:** `POST /predict` does not yet enforce a maximum batch size.
* **Automated Testing:** Add a `pytest` suite to validate `HepatitisTriager` against `deployment/golden_set.csv` and test invalid-record rejection paths.
* **Reproducibility:** Add the training Jupyter Notebook and dataset citation in a `notebooks/` folder so evaluation metrics can be reproduced directly from the repository.
