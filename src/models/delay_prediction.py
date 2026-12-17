"""Delivery delay prediction pipeline (Scikit-learn baseline & XGBoost + calibration).

IMPORTANT: All training, tuning, and evaluation in this module run on the
simulated SupplyChainIQ dataset as a technical proof of concept. Synthetic-data
performance validates pipeline soundness and signal capture—it does NOT prove
real-world predictive accuracy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from src.db.session import create_db_engine, create_session_factory, session_scope
from src.models.delay_features import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_POST_OUTCOME_COLUMNS,
    NUMERIC_FEATURES,
    DelayDataset,
    load_delay_dataset,
    validate_no_leakage,
)
from src.utils.config import PROJECT_ROOT, get_settings


POC_DISCLAIMER = (
    "SYNTHETIC_DATA_PROOF_OF_CONCEPT: Trained and evaluated on simulated "
    "SupplyChainIQ purchase orders. Performance metrics demonstrate leak-free "
    "ML engineering and signal recovery on synthetic data, not real-world accuracy."
)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Strictly time-ordered Train / Validation / Holdout-Test partitions."""

    X_train: pd.DataFrame
    y_train: pd.Series
    meta_train: pd.DataFrame
    X_val: pd.DataFrame
    y_val: pd.Series
    meta_val: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    meta_test: pd.DataFrame

    def split_summary(self) -> dict[str, Any]:
        def _stats(y: pd.Series, meta: pd.DataFrame) -> dict[str, Any]:
            n = len(y)
            pos = int(y.sum())
            return {
                "rows": n,
                "late_count": pos,
                "on_time_count": n - pos,
                "late_rate": round(float(y.mean()), 4) if n else 0.0,
                "min_order_date": str(pd.to_datetime(meta["order_date"]).min().date()),
                "max_order_date": str(pd.to_datetime(meta["order_date"]).max().date()),
            }

        return {
            "train": _stats(self.y_train, self.meta_train),
            "validation": _stats(self.y_val, self.meta_val),
            "holdout_test": _stats(self.y_test, self.meta_test),
        }


@dataclass(frozen=True)
class ModelEvaluation:
    """Classification and probability calibration metrics for one model on a split."""

    model_name: str
    threshold: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    expected_calibration_error: float
    confusion_matrix: list[list[int]]
    calibration_bins: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DelayTrainingResult:
    """Complete output of the Module 1 training, calibration, and evaluation run."""

    disclaimer: str
    random_seed: int
    feature_count: int
    features: list[str]
    split_summary: dict[str, Any]
    validation_metrics: dict[str, dict[str, Any]]
    test_metrics: dict[str, dict[str, Any]]
    top_features: list[dict[str, Any]]
    logistic_top_coefficients: list[dict[str, Any]]
    artifact_paths: dict[str, str]
    report_paths: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _snap_to_date_boundary(
    dates: pd.Series,
    target_idx: int,
    min_idx: int,
    max_idx: int,
) -> int:
    """Adjust split index to avoid splitting identical order_dates across partitions."""
    if target_idx <= min_idx or target_idx >= max_idx:
        return max(min_idx, min(target_idx, max_idx))
    boundary_date = dates.iloc[target_idx]
    if dates.iloc[target_idx - 1] != boundary_date:
        return target_idx

    # Move forward or backward to the nearest date change within valid bounds
    fwd = target_idx
    while fwd < max_idx and dates.iloc[fwd] == boundary_date:
        fwd += 1
    bwd = target_idx
    while bwd > min_idx and dates.iloc[bwd - 1] == boundary_date:
        bwd -= 1

    if fwd < max_idx and (bwd <= min_idx or (fwd - target_idx) <= (target_idx - bwd)):
        return fwd
    if bwd > min_idx:
        return bwd
    return target_idx


def chronological_train_val_test_split(
    dataset: DelayDataset,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
) -> ChronologicalSplit:
    """Split dataset chronologically into Train / Validation / Holdout-Test."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0.")

    validate_no_leakage(list(dataset.X.columns))

    order_idx = dataset.metadata.sort_values(["order_date", "po_number"]).index
    X_sorted = dataset.X.loc[order_idx].reset_index(drop=True)
    y_sorted = dataset.y.loc[order_idx].reset_index(drop=True)
    meta_sorted = dataset.metadata.loc[order_idx].reset_index(drop=True)

    n = len(X_sorted)
    if n < 30:
        raise ValueError(f"Need at least 30 rows for 3-way chronological split, got {n}.")

    raw_train_end = int(round(n * train_frac))
    raw_val_end = int(round(n * (train_frac + val_frac)))

    dates = pd.to_datetime(meta_sorted["order_date"])
    train_end = _snap_to_date_boundary(dates, raw_train_end, min_idx=10, max_idx=n - 10)
    val_end = _snap_to_date_boundary(
        dates, max(raw_val_end, train_end + 5), min_idx=train_end + 5, max_idx=n - 5
    )

    return ChronologicalSplit(
        X_train=X_sorted.iloc[:train_end].copy(),
        y_train=y_sorted.iloc[:train_end].copy(),
        meta_train=meta_sorted.iloc[:train_end].copy(),
        X_val=X_sorted.iloc[train_end:val_end].copy(),
        y_val=y_sorted.iloc[train_end:val_end].copy(),
        meta_val=meta_sorted.iloc[train_end:val_end].copy(),
        X_test=X_sorted.iloc[val_end:].copy(),
        y_test=y_sorted.iloc[val_end:].copy(),
        meta_test=meta_sorted.iloc[val_end:].copy(),
    )


def _build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create an unfitted preprocessing ColumnTransformer (fit on train split only)."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(NUMERIC_FEATURES)),
            ("cat", cat_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def _compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error and quantile-bin reliability summary."""
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(y_prob, quantiles)
    edges[0] = 0.0
    edges[-1] = 1.0

    bins: list[dict[str, Any]] = []
    ece = 0.0
    n = len(y_true)
    for idx, (emp, pred) in enumerate(zip(prob_true, prob_pred)):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == len(prob_true) - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        cnt = int(mask.sum())
        ece += (cnt / n) * abs(float(emp) - float(pred))
        bins.append(
            {
                "bin": idx + 1,
                "pred_range": f"{low:.3f}-{high:.3f}",
                "count": cnt,
                "mean_predicted_prob": round(float(pred), 4),
                "empirical_late_rate": round(float(emp), 4),
            }
        )
    return round(float(ece), 4), bins


def evaluate_predictions(
    model_name: str,
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> ModelEvaluation:
    """Compute full classification and calibration metrics without altering distributions."""
    y_arr = y_true.to_numpy(dtype=int)
    y_pred = (y_prob >= threshold).astype(int)

    roc = roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0.5
    pr = average_precision_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else float(y_arr.mean())
    ece, cal_bins = _compute_ece(y_arr, y_prob, n_bins=5)
    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1]).tolist()

    return ModelEvaluation(
        model_name=model_name,
        threshold=round(float(threshold), 3),
        precision=round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        roc_auc=round(float(roc), 4),
        pr_auc=round(float(pr), 4),
        brier_score=round(float(brier_score_loss(y_arr, y_prob)), 4),
        expected_calibration_error=ece,
        confusion_matrix=cm,
        calibration_bins=cal_bins,
    )


def _select_best_f1_threshold(y_val: pd.Series, val_probs: np.ndarray) -> float:
    """Tune classification probability threshold strictly on the validation set."""
    y_arr = y_val.to_numpy(dtype=int)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.25, 0.70, 46):
        score = f1_score(y_arr, (val_probs >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = float(thr)
    return round(best_thr, 3)


def _extract_logistic_coefficients(
    lr_pipeline: Pipeline, top_k: int = 12
) -> list[dict[str, Any]]:
    pre: ColumnTransformer = lr_pipeline.named_steps["preprocessor"]
    clf: LogisticRegression = lr_pipeline.named_steps["clf"]
    feature_names = pre.get_feature_names_out()
    coefs = clf.coef_[0]

    items = [
        {
            "feature": str(name).split("__", 1)[-1],
            "coefficient": round(float(coef), 4),
            "abs_coefficient": round(abs(float(coef)), 4),
            "direction": "increases_delay_risk" if coef > 0 else "decreases_delay_risk",
        }
        for name, coef in zip(feature_names, coefs)
    ]
    items.sort(key=lambda item: -item["abs_coefficient"])
    return items[:top_k]


def _extract_combined_feature_importance(
    xgb_pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Compute validation-set permutation importance + XGBoost gain importance."""
    perm = permutation_importance(
        xgb_pipeline,
        X_val,
        y_val,
        n_repeats=10,
        scoring="roc_auc",
        random_state=seed,
    )

    pre: ColumnTransformer = xgb_pipeline.named_steps["preprocessor"]
    clf: XGBClassifier = xgb_pipeline.named_steps["clf"]
    encoded_names = pre.get_feature_names_out()
    gain_importances = clf.feature_importances_

    # Aggregate one-hot encoded gain back to original pre-order feature names
    grouped_gain: dict[str, float] = {feat: 0.0 for feat in ALLOWED_FEATURES}
    for enc_name, gain in zip(encoded_names, gain_importances):
        raw = str(enc_name).split("__", 1)[-1]
        matched = next(
            (cat for cat in CATEGORICAL_FEATURES if raw.startswith(f"{cat}_")),
            raw,
        )
        if matched in grouped_gain:
            grouped_gain[matched] += float(gain)

    rows = []
    for idx, feat in enumerate(X_val.columns):
        rows.append(
            {
                "feature": feat,
                "val_permutation_roc_auc_drop": round(float(perm.importances_mean[idx]), 5),
                "val_permutation_std": round(float(perm.importances_std[idx]), 5),
                "xgb_gain_share": round(float(grouped_gain.get(feat, 0.0)), 4),
            }
        )
    rows.sort(
        key=lambda item: (
            -item["val_permutation_roc_auc_drop"],
            -item["xgb_gain_share"],
        )
    )
    return rows[:top_k]


def _render_markdown_report(result: DelayTrainingResult) -> str:
    lines = [
        "# SupplyChainIQ — Module 1: Delivery Delay Prediction Report",
        "",
        f"> **Disclosure**: {result.disclaimer}",
        "",
        "## 1. Chronological Data Splits & Class Balance",
        "",
        "| Split | Rows | Late Count | On-Time Count | Late Rate | Date Range |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for name in ("train", "validation", "holdout_test"):
        s = result.split_summary[name]
        lines.append(
            f"| {name} | {s['rows']} | {s['late_count']} | {s['on_time_count']} | "
            f"{s['late_rate']:.2%} | {s['min_order_date']} to {s['max_order_date']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Holdout Test Evaluation (Untouched Until Final Evaluation)",
            "",
            "| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier Score | ECE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m_key in ("dummy_prior", "logistic_regression", "xgboost_raw", "xgboost_calibrated"):
        m = result.test_metrics[m_key]
        lines.append(
            f"| {m['model_name']} | {m['threshold']:.3f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | "
            f"{m['pr_auc']:.4f} | {m['brier_score']:.4f} | {m['expected_calibration_error']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Strongest Delay Predictors (Validation Permutation Importance + XGBoost Gain)",
            "",
            "| Rank | Pre-Order Feature | Val ROC-AUC Drop | XGB Gain Share |",
            "| ---: | :--- | ---: | ---: |",
        ]
    )
    for idx, feat in enumerate(result.top_features, start=1):
        lines.append(
            f"| {idx} | `{feat['feature']}` | {feat['val_permutation_roc_auc_drop']:.5f} | "
            f"{feat['xgb_gain_share']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Anti-Leakage Controls Verified",
            "",
            f"- Forbidden post-outcome columns excluded: `{', '.join(sorted(FORBIDDEN_POST_OUTCOME_COLUMNS))}`",
            "- Chronological split performed prior to fitting `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, models, or calibration.",
            "- `prior_supplier_late_rate` computed strictly from delivered POs where `actual_delivery_date < current.order_date`.",
            "- Probability calibration (`sigmoid`) and classification threshold selection performed strictly on validation split.",
        ]
    )
    return "\n".join(lines) + "\n"


def train_and_evaluate_delay_models(
    dataset: DelayDataset,
    artifact_dir: Path | None = None,
    report_dir: Path | None = None,
    seed: int | None = None,
) -> DelayTrainingResult:
    """Train, tune/calibrate on validation, evaluate on holdout test, and save artifacts."""
    effective_seed = get_settings().random_seed if seed is None else seed
    out_artifacts = artifact_dir or (PROJECT_ROOT / "artifacts" / "models" / "delay")
    out_reports = report_dir or (PROJECT_ROOT / "reports")
    out_artifacts.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    split = chronological_train_val_test_split(dataset)
    split_summary = split.split_summary()

    # 1. Simple Baseline: DummyClassifier (prior probability reference)
    dummy_model = DummyClassifier(strategy="prior")
    dummy_model.fit(split.X_train, split.y_train)

    # 2. Scikit-learn Baseline: LogisticRegression (tune C on validation ROC-AUC)
    best_lr_pipe: Pipeline | None = None
    best_lr_auc = -1.0
    for alpha_val in (10.0, 2.0, 1.0, 0.5):
        candidate_lr = Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        alpha=alpha_val,
                        class_weight="balanced",
                        max_iter=1500,
                        random_state=effective_seed,
                    ),
                ),
            ]
        )
        candidate_lr.fit(split.X_train, split.y_train)
        val_prob = candidate_lr.predict_proba(split.X_val)[:, 1]
        auc = float(roc_auc_score(split.y_val, val_prob))
        if auc > best_lr_auc:
            best_lr_auc = auc
            best_lr_pipe = candidate_lr
    assert best_lr_pipe is not None

    # 3. Advanced Model: XGBClassifier (handle train class imbalance via scale_pos_weight)
    n_pos = int(split.y_train.sum())
    n_neg = int(len(split.y_train) - n_pos)
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    best_xgb_pipe: Pipeline | None = None
    best_xgb_auc = -1.0
    best_xgb_params: dict[str, Any] = {}
    xgb_candidates = [
        {"max_depth": 3, "learning_rate": 0.04, "n_estimators": 180, "min_child_weight": 5},
        {"max_depth": 4, "learning_rate": 0.04, "n_estimators": 180, "min_child_weight": 5},
        {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 240, "min_child_weight": 8},
    ]
    for params in xgb_candidates:
        candidate_xgb = Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        **params,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=effective_seed,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        candidate_xgb.fit(split.X_train, split.y_train)
        val_prob = candidate_xgb.predict_proba(split.X_val)[:, 1]
        auc = float(roc_auc_score(split.y_val, val_prob))
        if auc > best_xgb_auc:
            best_xgb_auc = auc
            best_xgb_pipe = candidate_xgb
            best_xgb_params = params
    assert best_xgb_pipe is not None

    # 4. Post-hoc Platt Sigmoid Probability Calibration fit strictly on validation set
    xgb_calibrated = CalibratedClassifierCV(
        FrozenEstimator(best_xgb_pipe),
        method="sigmoid",
    )
    xgb_calibrated.fit(split.X_val, split.y_val)

    cal_val_probs = xgb_calibrated.predict_proba(split.X_val)[:, 1]
    cal_threshold = _select_best_f1_threshold(split.y_val, cal_val_probs)

    # Validation metrics (used for model/threshold selection)
    val_metrics = {
        "dummy_prior": evaluate_predictions(
            "Dummy Prior", split.y_val, dummy_model.predict_proba(split.X_val)[:, 1], 0.5
        ).to_dict(),
        "logistic_regression": evaluate_predictions(
            "Logistic Regression", split.y_val, best_lr_pipe.predict_proba(split.X_val)[:, 1], 0.5
        ).to_dict(),
        "xgboost_raw": evaluate_predictions(
            "XGBoost (Raw)", split.y_val, best_xgb_pipe.predict_proba(split.X_val)[:, 1], 0.5
        ).to_dict(),
        "xgboost_calibrated": evaluate_predictions(
            "XGBoost (Calibrated)", split.y_val, cal_val_probs, cal_threshold
        ).to_dict(),
    }

    # Final untouched Holdout Test evaluation
    test_metrics = {
        "dummy_prior": evaluate_predictions(
            "Dummy Prior", split.y_test, dummy_model.predict_proba(split.X_test)[:, 1], 0.5
        ).to_dict(),
        "logistic_regression": evaluate_predictions(
            "Logistic Regression", split.y_test, best_lr_pipe.predict_proba(split.X_test)[:, 1], 0.5
        ).to_dict(),
        "xgboost_raw": evaluate_predictions(
            "XGBoost (Raw)", split.y_test, best_xgb_pipe.predict_proba(split.X_test)[:, 1], 0.5
        ).to_dict(),
        "xgboost_calibrated": evaluate_predictions(
            "XGBoost (Calibrated)",
            split.y_test,
            xgb_calibrated.predict_proba(split.X_test)[:, 1],
            cal_threshold,
        ).to_dict(),
    }

    top_features = _extract_combined_feature_importance(
        best_xgb_pipe, split.X_val, split.y_val, seed=effective_seed
    )
    lr_coefs = _extract_logistic_coefficients(best_lr_pipe)

    # Save reproducible artifacts
    lr_path = out_artifacts / "logistic_regression.joblib"
    xgb_raw_path = out_artifacts / "xgboost_raw.joblib"
    xgb_cal_path = out_artifacts / "xgboost_calibrated.joblib"
    meta_path = out_artifacts / "model_metadata.json"

    joblib.dump(best_lr_pipe, lr_path)
    joblib.dump(best_xgb_pipe, xgb_raw_path)
    joblib.dump(xgb_calibrated, xgb_cal_path)

    metadata_payload = {
        "disclaimer": POC_DISCLAIMER,
        "random_seed": effective_seed,
        "features": list(ALLOWED_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "forbidden_post_outcome_columns": sorted(FORBIDDEN_POST_OUTCOME_COLUMNS),
        "scale_pos_weight": round(float(scale_pos_weight), 4),
        "best_xgb_params": best_xgb_params,
        "calibrated_threshold": cal_threshold,
        "split_summary": split_summary,
    }
    meta_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    artifact_paths = {
        "logistic_regression": str(lr_path),
        "xgboost_raw": str(xgb_raw_path),
        "xgboost_calibrated": str(xgb_cal_path),
        "metadata": str(meta_path),
    }

    json_report_path = out_reports / "delay_prediction_report.json"
    md_report_path = out_reports / "delay_prediction_report.md"
    report_paths = {
        "json": str(json_report_path),
        "markdown": str(md_report_path),
    }

    result = DelayTrainingResult(
        disclaimer=POC_DISCLAIMER,
        random_seed=effective_seed,
        feature_count=len(ALLOWED_FEATURES),
        features=list(ALLOWED_FEATURES),
        split_summary=split_summary,
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        top_features=top_features,
        logistic_top_coefficients=lr_coefs,
        artifact_paths=artifact_paths,
        report_paths=report_paths,
    )

    json_report_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    md_report_path.write_text(_render_markdown_report(result), encoding="utf-8")

    return result


def run_delay_training_pipeline(
    session: Session | None = None,
    seed: int | None = None,
) -> DelayTrainingResult:
    """Convenience runner loading DelayDataset from DB and executing full training."""
    if session is not None:
        dataset = load_delay_dataset(session)
        return train_and_evaluate_delay_models(dataset, seed=seed)

    engine = create_db_engine()
    try:
        factory = create_session_factory(engine)
        with session_scope(factory) as db_session:
            dataset = load_delay_dataset(db_session)
    finally:
        engine.dispose()

    return train_and_evaluate_delay_models(dataset, seed=seed)


if __name__ == "__main__":
    res = run_delay_training_pipeline()
    print("Disclaimer:", res.disclaimer)
    print("Splits:", json.dumps(res.split_summary, indent=2))
    print("Holdout Test Metrics:", json.dumps(res.test_metrics, indent=2))
    print("Top Features:", json.dumps(res.top_features[:8], indent=2))
    print("Artifacts:", res.artifact_paths)
    print("Reports:", res.report_paths)
