# ══ hepatitis_serving.py · the production clinical triage path ═════════════
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import hepatitis_helpers  # noqa: F401 — required so joblib can unpickle custom transformers

NUM_COLS = ["AGE", "BILIRUBIN", "ALK_PHOSPHATE", "SGOT", "ALBUMIN"]
CAT_COLS = [
    "SEX", "STEROID", "ANTIVIRALS", "FATIGUE", "MALAISE", "ANOREXIA",
    "LIVER_BIG", "LIVER_FIRM", "SPLEEN_PALPABLE", "SPIDERS", "ASCITES",
    "VARICES", "HISTOLOGY"
]
RAW_FEATURES = NUM_COLS + CAT_COLS


class HepatitisTriager:
    """Loads one deployment folder and scores raw hepatitis patient records."""

    def __init__(self, folder, log_path=None):
        with open(os.path.join(folder, "model_config.json")) as f:
            self.config = json.load(f)
        self.model = joblib.load(os.path.join(folder, self.config["model_file"]))
        self.log_path = log_path

    def check(self, raw):
        """Returns one list of validation problems per row (empty list = valid row)."""
        missing = [c for c in RAW_FEATURES if c not in raw.columns]
        if missing:
            raise ValueError(f"Request is missing columns: {missing}")

        problems = []
        for _, row in raw.iterrows():
            row_problems = []
            # Age is mandatory; clinical lab/symptom fields allow NaN (imputed by pipeline)
            age_val = pd.to_numeric(row["AGE"], errors="coerce")
            if pd.isna(age_val):
                row_problems.append("AGE is missing or not a number")

            for col in NUM_COLS:
                raw_val = row[col]
                if pd.isna(raw_val):
                    continue
                val = pd.to_numeric(raw_val, errors="coerce")
                low, high = self.config["valid_ranges"][col]
                if pd.isna(val):
                    row_problems.append(f"{col}='{raw_val}' is not numeric")
                elif not (low <= val <= high):
                    row_problems.append(f"{col}={val} outside [{low}, {high}]")

            for col in CAT_COLS:
                raw_val = row[col]
                if pd.isna(raw_val):
                    continue
                val = pd.to_numeric(raw_val, errors="coerce")
                allowed = self.config["valid_categories"][col]
                if pd.isna(val) or int(val) not in allowed or val != int(val):
                    row_problems.append(f"{col}='{raw_val}' not in {allowed}")

            problems.append(row_problems)
        return problems

    def predict(self, raw):
        """Scores each patient row -> probability, triage decision, action, and note."""
        raw = pd.DataFrame(raw).reset_index(drop=True)
        problems = self.check(raw)
        ok = np.array([len(p) == 0 for p in problems])

        probs = np.full(len(raw), np.nan)
        preds = np.full(len(raw), -1, dtype=int)

        if ok.any():
            X_clean = raw.loc[ok, RAW_FEATURES].apply(pd.to_numeric)
            p_ok = self.model.predict_proba(X_clean)[:, 1]
            probs[ok] = p_ok
            preds[ok] = (p_ok >= self.config["deployed_threshold"]).astype(int)

        notes = ["; ".join(p) for p in problems]
        flag_rate = float((preds[ok] == 1).mean()) if ok.any() else 0.0
        if ok.any() and len(raw) >= 5 and flag_rate > self.config["capacity_limit"]:
            for i in np.where(ok & (preds == 1))[0]:
                notes[i] = f"ICU capacity alert: batch flag rate {flag_rate:.1%} > {self.config['capacity_limit']:.0%} cap"

        actions = np.where(
            ~ok, "REJECTED",
            np.where(preds == 1, "ICU_PRIORITY (Die=1)", "STANDARD_WARD (Live=0)")
        )

        result = pd.DataFrame({
            "patient_id": raw["patient_id"] if "patient_id" in raw.columns else raw.index,
            "status": np.where(ok, "scored", "rejected"),
            "die_prob": np.round(probs, 6),
            "prediction": np.where(ok, preds, np.nan),
            "triage_action": actions,
            "note": notes,
            "model_version": self.config["model_version"],
        })
        if self.log_path:
            self._log(raw, result)
        return result

    def _log(self, raw, result):
        record = pd.concat([result, raw[RAW_FEATURES]], axis=1)
        record["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record.to_csv(self.log_path, mode="a", header=not os.path.exists(self.log_path), index=False)


def icu_shortlist(result):
    """Returns patients flagged for immediate ICU intervention, highest mortality risk first."""
    picks = result[(result["status"] == "scored") & (result["prediction"] == 1)].copy()
    return picks.sort_values("die_prob", ascending=False)
