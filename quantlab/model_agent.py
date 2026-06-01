from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from quantlab.config import DYNAMICS_FEATURE_COLUMNS, FEATURE_COLUMNS, SECTOR_FEATURE_COLUMNS

try:
    from quantlab.dormant_awakening_features import DORMANT_FEATURE_COLUMNS
except ImportError:
    DORMANT_FEATURE_COLUMNS = []
from quantlab.utils import model_pred_to_score


@dataclass
class TrainedModel:
    name: str
    pipeline: Any
    feature_columns: List[str]
    label_column: str

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.feature_columns if c in x.columns]
        x_clean = (
            x[cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        model = self.pipeline.named_steps["model"]
        if hasattr(model, "predict_proba"):
            proba = self.pipeline.predict_proba(x_clean)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return np.asarray(proba[:, 1], dtype=float)
        return np.asarray(self.pipeline.predict(x_clean), dtype=float)

    def predict_score(self, x: pd.DataFrame) -> np.ndarray:
        return model_pred_to_score(self.predict(x))


class ModelAgent:
    MODEL_BUILDERS = {
        "ridge": lambda: Ridge(alpha=1.0),
        "logistic": lambda: LogisticRegression(max_iter=500, class_weight="balanced"),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=200, random_state=42
        ),
    }

    def build(
        self,
        model_name: str,
        label_column: str,
        feature_columns: Optional[List[str]] = None,
    ) -> TrainedModel:
        if model_name not in self.MODEL_BUILDERS:
            raise ValueError(f"未知模型：{model_name}")

        estimator = self.MODEL_BUILDERS[model_name]()
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

        cols = feature_columns or list(FEATURE_COLUMNS)
        return TrainedModel(
            name=model_name,
            pipeline=pipeline,
            feature_columns=cols,
            label_column=label_column,
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        label_column: str,
        model_name: str,
        feature_columns: Optional[List[str]] = None,
    ) -> TrainedModel:
        resolved = self.resolve_feature_columns(train_df, feature_columns)
        model = self.build(model_name, label_column, feature_columns=resolved)
        x, y = self._xy(train_df, model.feature_columns, label_column)

        if model_name == "logistic":
            y_cls = (y > 0).astype(int)
            model.pipeline.fit(x, y_cls)
        else:
            model.pipeline.fit(x, y)

        return model

    @staticmethod
    def resolve_feature_columns(
        df: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
    ) -> List[str]:
        if feature_columns:
            return [c for c in feature_columns if c in df.columns]
        cols = (
            list(FEATURE_COLUMNS)
            + list(SECTOR_FEATURE_COLUMNS)
            + list(DYNAMICS_FEATURE_COLUMNS)
            + list(DORMANT_FEATURE_COLUMNS)
        )
        return [c for c in cols if c in df.columns]

    def _xy(
        self, df: pd.DataFrame, feature_columns: List[str], label_column: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        cols = [c for c in feature_columns if c in df.columns]
        frame = df[cols + [label_column]].dropna()
        x = frame[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y = frame[label_column]
        return x, y

    def compare_models(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        label_column: str,
        model_names: List[str],
        feature_columns: Optional[List[str]] = None,
    ) -> Tuple[TrainedModel, pd.DataFrame]:
        from quantlab.utils import rank_ic

        rows = []
        best_model: Optional[TrainedModel] = None
        best_ic = -np.inf

        for name in model_names:
            model = self.fit(train_df, label_column, name, feature_columns=feature_columns)
            preds = model.predict(val_df)
            labels = val_df[label_column]
            ic = rank_ic(pd.Series(preds, index=labels.index), labels)
            rows.append({"model": name, "val_rank_ic": ic})
            if np.isfinite(ic) and ic > best_ic:
                best_ic = ic
                best_model = model

        report = pd.DataFrame(rows).sort_values("val_rank_ic", ascending=False)
        if best_model is None:
            best_model = self.fit(train_df, label_column, model_names[0], feature_columns=feature_columns)
        return best_model, report
