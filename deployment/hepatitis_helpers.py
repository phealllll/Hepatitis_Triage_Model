# ══ hepatitis_helpers.py · custom transformers needed to unpickle pipeline ══
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUM_COLS = ["AGE", "BILIRUBIN", "ALK_PHOSPHATE", "SGOT", "ALBUMIN"]


class IQROutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        Q1 = X_df.quantile(0.25)
        Q3 = X_df.quantile(0.75)
        IQR = Q3 - Q1
        self.lower_bound_ = Q1 - self.factor * IQR
        self.upper_bound_ = Q3 + self.factor * IQR
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X)
        X_clipped = X_df.clip(lower=self.lower_bound_, upper=self.upper_bound_, axis=1)
        return X_clipped.values


class HepatitisFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X, columns=NUM_COLS)
        X_new = pd.DataFrame(index=X_df.index)
        X_new["Bilirubin_per_Albumin"] = X_df["BILIRUBIN"] / (X_df["ALBUMIN"] + 0.1)
        X_new["Age_x_SGOT"] = X_df["AGE"] * X_df["SGOT"]
        return X_new.values
