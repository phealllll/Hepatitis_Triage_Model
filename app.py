import json
import sys
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, "deployment")
from hepatitis_serving import HepatitisTriager

triager = HepatitisTriager("deployment", log_path="deployment/prediction_log.csv")
app = FastAPI(title="Hepatitis ICU Triage API", version=triager.config["model_version"])


class PatientRecord(BaseModel):
    patient_id: Optional[str] = None
    AGE: Optional[float] = None
    SEX: Optional[float] = None
    STEROID: Optional[float] = None
    ANTIVIRALS: Optional[float] = None
    FATIGUE: Optional[float] = None
    MALAISE: Optional[float] = None
    ANOREXIA: Optional[float] = None
    LIVER_BIG: Optional[float] = None
    LIVER_FIRM: Optional[float] = None
    SPLEEN_PALPABLE: Optional[float] = None
    SPIDERS: Optional[float] = None
    ASCITES: Optional[float] = None
    VARICES: Optional[float] = None
    BILIRUBIN: Optional[float] = None
    ALK_PHOSPHATE: Optional[float] = None
    SGOT: Optional[float] = None
    ALBUMIN: Optional[float] = None
    HISTOLOGY: Optional[float] = None


@app.get("/health")
def health():
    return {"status": "ok", "model_version": triager.config["model_version"]}


@app.get("/model-info")
def model_info():
    c = triager.config
    return {
        "model_version": c["model_version"],
        "algorithm": c["algorithm"],
        "deployed_threshold": c["deployed_threshold"],
        "evaluation": c["evaluation"],
        "conditions": c["conditions"],
    }


@app.post("/predict")
def predict(patients: List[PatientRecord]):
    raw = pd.DataFrame([p.model_dump() for p in patients])
    try:
        result = triager.predict(raw)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return json.loads(result.to_json(orient="records"))
