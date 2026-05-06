"""
preprocessing.py
Handles feature encoding, scaling, and train/test splits.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
import joblib
import os
import logging

logger = logging.getLogger(__name__)

CAT_COLS = ["scale_texture", "color_pattern", "habitat_type",
            "geographic_zone", "activity_pattern"]
NUM_COLS = ["body_length_cm", "weight_kg", "habitat_temp_c",
            "tail_ratio", "humidity_pref", "image_quality_score",
            "confidence_score", "limb_presence", "venomous",
            "year_observed", "month_observed"]
TARGET = "species"


class ReptilePreprocessor:
    def __init__(self):
        self.label_enc = LabelEncoder()
        self.ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.scaler = StandardScaler()
        self.feature_names: list = []
        self.fitted = False

    def fit_transform(self, df: pd.DataFrame):
        """Fits and transforms the dataset. Returns X, y arrays."""
        df = df.copy()

        # Encode target
        y = self.label_enc.fit_transform(df[TARGET])

        # Encode categorical features
        cat_data = self.ord_enc.fit_transform(df[CAT_COLS])
        cat_df = pd.DataFrame(cat_data, columns=CAT_COLS, index=df.index)

        # Numeric features
        num_df = df[NUM_COLS].copy()

        # Combine
        X_raw = pd.concat([num_df, cat_df], axis=1)
        self.feature_names = list(X_raw.columns)

        X_scaled = self.scaler.fit_transform(X_raw)
        self.fitted = True
        logger.info(f"Preprocessed: X={X_scaled.shape}, y={y.shape}")
        return X_scaled, y

    def transform(self, df: pd.DataFrame):
        """Transforms new data using fitted encoders."""
        if not self.fitted:
            raise RuntimeError("Preprocessor not fitted yet.")
        df = df.copy()
        cat_data = self.ord_enc.transform(df[CAT_COLS])
        cat_df = pd.DataFrame(cat_data, columns=CAT_COLS, index=df.index)
        num_df = df[NUM_COLS].copy()
        X_raw = pd.concat([num_df, cat_df], axis=1)
        return self.scaler.transform(X_raw)

    def get_feature_names(self) -> list:
        return self.feature_names

    def decode_labels(self, encoded: np.ndarray) -> list:
        return list(self.label_enc.inverse_transform(encoded))

    def get_classes(self) -> list:
        return list(self.label_enc.classes_)

    def save(self, path: str = "models/preprocessor.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Preprocessor saved to {path}")

    @staticmethod
    def load(path: str = "models/preprocessor.pkl"):
        return joblib.load(path)


def split_data(X, y, test_size=0.2, val_size=0.1, seed=42):
    """
    Splits into train / validation / test sets.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, random_state=seed, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
