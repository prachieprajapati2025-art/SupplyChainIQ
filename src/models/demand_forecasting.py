"""Monthly SKU/region demand forecasting with quantile intervals and recursive evaluation.

IMPORTANT: All models in this module are trained and evaluated on the simulated
SupplyChainIQ DemandHistory dataset as a proof of concept. Results demonstrate
leak-free recursive time-series engineering—not real-world forecast accuracy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sqlalchemy.orm import Session
from xgboost import XGBRegressor

from src.db.session import create_db_engine, create_session_factory, session_scope
from src.models.demand_features import (
    ALLOWED_DEMAND_FEATURES,
    CATEGORICAL_DEMAND_FEATURES,
    FORBIDDEN_DEMAND_COLUMNS,
    NUMERIC_DEMAND_FEATURES,
    TARGET_DEMAND_COLUMN,
    DemandPanel,
    add_calendar_and_lag_features,
    build_step_features_for_recursive_month,
    load_demand_panel,
    validate_no_demand_leakage,
)
from src.utils.config import PROJECT_ROOT, get_settings


DEMAND_POC_DISCLAIMER = (
    "SYNTHETIC_DATA_PROOF_OF_CONCEPT: Trained and evaluated on simulated "
    "SupplyChainIQ DemandHistory records. Metrics demonstrate leak-free recursive "
    "quantile forecasting on synthetic data—not real-world demand accuracy."
)


@dataclass(frozen=True)
class DemandChronologicalSplit:
    """Strictly time-ordered pre-cutoff training data and stripped holdout horizon."""

    cutoff_date: pd.Timestamp
    origin_date: pd.Timestamp
    history_panel: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    train_periods: list[str]
    holdout_exogenous: pd.DataFrame
    holdout_actuals: pd.DataFrame
    holdout_periods: list[str]


@dataclass(frozen=True)
class DemandPointMetrics:
    """Point-forecast accuracy metrics on the exact same holdout observations."""

    model_name: str
    observations: int
    mae: float
    rmse: float
    wape_pct: float
    smape_pct: float
    mape_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DemandTrainingResult:
    """Complete output of Module 2 demand training, recursive forecast, and evaluation."""

    disclaimer: str
    random_seed: int
    series_count: int
    train_rows: int
    holdout_observations: int
    cutoff_date: str
    train_periods: list[str]
    holdout_periods: list[str]
    model_comparison: dict[str, dict[str, Any]]
    baseline_comparison_summary: dict[str, Any]
    quantile_evaluation: dict[str, Any]
    horizon_breakdown: list[dict[str, Any]]
    sample_forecasts: list[dict[str, Any]]
    artifact_paths: dict[str, str]
    report_paths: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_pinball_loss(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    quantile: float,
) -> float:
    """Compute mean pinball (quantile) loss for a target quantile in (0, 1)."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be between 0 and 1, got {quantile}.")
    y_arr = np.asarray(y_true, dtype=float)
    q_arr = np.asarray(y_pred, dtype=float)
    diff = y_arr - q_arr
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return round(float(np.mean(loss)), 4)


def compute_demand_metrics(
    model_name: str,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> DemandPointMetrics:
    """Compute MAE, RMSE, WAPE, zero-safe sMAPE, and non-zero MAPE."""
    y_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_arr, pred_arr))
    rmse = float(root_mean_squared_error(y_arr, pred_arr))

    denom_wape = float(np.sum(np.abs(y_arr)))
    wape_pct = (
        float(np.sum(np.abs(y_arr - pred_arr))) / denom_wape * 100.0
        if denom_wape > 0
        else 0.0
    )

    # Zero-safe sMAPE: 0/0 contributes 0 error.
    smape_denom = np.abs(y_arr) + np.abs(pred_arr)
    smape_terms = np.where(
        smape_denom > 0,
        2.0 * np.abs(y_arr - pred_arr)
        / np.where(smape_denom > 0, smape_denom, 1.0),
        0.0,
    )
    smape_pct = float(np.mean(smape_terms) * 100.0)

    positive_mask = y_arr > 0
    if np.any(positive_mask):
        mape_pct: float | None = round(
            float(
                np.mean(
                    np.abs(y_arr[positive_mask] - pred_arr[positive_mask])
                    / y_arr[positive_mask]
                )
                * 100.0
            ),
            4,
        )
    else:
        mape_pct = None

    return DemandPointMetrics(
        model_name=model_name,
        observations=int(len(y_arr)),
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        wape_pct=round(wape_pct, 4),
        smape_pct=round(smape_pct, 4),
        mape_pct=mape_pct,
    )
def split_demand_panel(
    panel: DemandPanel,
    holdout_months: int = 6,
) -> DemandChronologicalSplit:
    """Split monthly demand panel chronologically and strip actuals from holdout."""
    if holdout_months < 1:
        raise ValueError("holdout_months must be at least 1.")

    df = panel.panel_df.copy()
    df["period_date"] = pd.to_datetime(df["period_date"])
    unique_periods = sorted(df["period_date"].unique())

    # Require more periods than the 12-month feature warm-up plus holdout.
    if len(unique_periods) <= holdout_months + 12:
        raise ValueError(
            f"Need > {holdout_months + 12} monthly periods for 12-month lag "
            f"warm-up + training + holdout, got {len(unique_periods)}."
        )

    cutoff_date = pd.Timestamp(unique_periods[-holdout_months])
    history_panel = df.loc[df["period_date"] < cutoff_date].copy()
    holdout_raw = df.loc[df["period_date"] >= cutoff_date].copy()

    # Engineer features strictly inside the pre-cutoff history panel.
    featured_history = add_calendar_and_lag_features(history_panel, panel.origin_date)
    train_supervised = featured_history.dropna(
        subset=["lag_6", "lag_12", "rolling_6m_mean", "rolling_3m_std"]
    ).copy()

    if train_supervised.empty:
        raise ValueError(
            "No supervised training rows remain after the 12-month lag warm-up. "
            "Add more historical periods or reduce the holdout horizon."
        )

    X_train = train_supervised.loc[:, list(ALLOWED_DEMAND_FEATURES)].copy()
    validate_no_demand_leakage(list(X_train.columns))
    y_train = train_supervised[TARGET_DEMAND_COLUMN].astype(float).copy()

    # Strip actual demand and benchmark values from holdout exogenous features.
    exog_cols = [
        "material_id",
        "sku",
        "period_date",
        "region",
        "unit_selling_price",
        "is_promotional_period",
        "material_category",
        "criticality_tier",
        "standard_unit_cost",
    ]
    holdout_exogenous = (
        holdout_raw.loc[:, exog_cols]
        .sort_values(["period_date", "material_id", "region"])
        .reset_index(drop=True)
    )
    holdout_exogenous["material_id"] = holdout_exogenous["material_id"].astype(str)

    holdout_actuals = (
        holdout_raw.loc[
            :, ["material_id", "sku", "period_date", "region", TARGET_DEMAND_COLUMN]
        ]
        .sort_values(["period_date", "material_id", "region"])
        .reset_index(drop=True)
    )
    holdout_actuals["material_id"] = holdout_actuals["material_id"].astype(str)

    train_periods = [
        str(pd.Timestamp(p).date())
        for p in sorted(train_supervised["period_date"].unique())
    ]
    holdout_periods = [
        str(pd.Timestamp(p).date())
        for p in sorted(holdout_exogenous["period_date"].unique())
    ]

    return DemandChronologicalSplit(
        cutoff_date=cutoff_date,
        origin_date=panel.origin_date,
        history_panel=history_panel,
        X_train=X_train,
        y_train=y_train,
        train_periods=train_periods,
        holdout_exogenous=holdout_exogenous,
        holdout_actuals=holdout_actuals,
        holdout_periods=holdout_periods,
    )


def _build_demand_preprocessor() -> ColumnTransformer:
    """Create an unfitted preprocessor; it is fitted only on X_train."""
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), list(NUMERIC_DEMAND_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_DEMAND_FEATURES),
            ),
        ],
        remainder="drop",
    )


def _initial_series_histories(
    history_panel: pd.DataFrame,
) -> dict[tuple[str, str], list[float]]:
    """Extract strictly pre-cutoff actual demand sequences by material and region."""
    hist_df = history_panel.sort_values(["material_id", "region", "period_date"])
    histories: dict[tuple[str, str], list[float]] = {}
    for (mat_id, region), grp in hist_df.groupby(
        ["material_id", "region"], sort=False
    ):
        histories[(str(mat_id), str(region))] = [
            float(v) for v in grp[TARGET_DEMAND_COLUMN].tolist()
        ]
    return histories


def generate_baseline_forecasts(split: DemandChronologicalSplit) -> pd.DataFrame:
    """Generate naive last-value and seasonal-naive (t-12m) baselines."""
    hist = split.history_panel.copy()
    hist["material_id"] = hist["material_id"].astype(str)
    hist["period_date"] = pd.to_datetime(hist["period_date"])

    last_actual_map: dict[tuple[str, str], float] = {}
    lookup_map: dict[tuple[str, str, pd.Timestamp], float] = {}

    for (mat_id, region), grp in hist.sort_values("period_date").groupby(
        ["material_id", "region"], sort=False
    ):
        last_actual_map[(str(mat_id), str(region))] = float(
            grp[TARGET_DEMAND_COLUMN].iloc[-1]
        )
        for row in grp.itertuples(index=False):
            lookup_map[
                (str(mat_id), str(region), pd.Timestamp(row.period_date))
            ] = float(getattr(row, TARGET_DEMAND_COLUMN))

    naive_preds: list[float] = []
    seasonal_preds: list[float] = []
    for row in split.holdout_exogenous.itertuples(index=False):
        key_series = (str(row.material_id), str(row.region))
        last_val = last_actual_map[key_series]
        naive_preds.append(last_val)

        prior_year_dt = pd.Timestamp(row.period_date) - pd.DateOffset(months=12)
        seasonal_val = lookup_map.get(
            (str(row.material_id), str(row.region), prior_year_dt),
            last_val,
        )
        seasonal_preds.append(seasonal_val)

    out = split.holdout_exogenous[
        ["material_id", "sku", "period_date", "region"]
    ].copy()
    out["naive_pred"] = naive_preds
    out["seasonal_naive_pred"] = seasonal_preds
    return out


def recursive_quantile_forecast(
    holdout_exogenous: pd.DataFrame,
    history_panel: pd.DataFrame,
    origin_date: pd.Timestamp,
    p10_model: Pipeline,
    p50_model: Pipeline,
    p90_model: Pipeline,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Forecast recursively using predicted P50 as the shared feedback path."""
    if TARGET_DEMAND_COLUMN in holdout_exogenous.columns:
        raise ValueError(
            "holdout_exogenous must not contain actual_demand_units during "
            "recursive forecasting."
        )

    histories = _initial_series_histories(history_panel)
    exog = holdout_exogenous.copy()
    exog["period_date"] = pd.to_datetime(exog["period_date"])
    exog = exog.sort_values(["period_date", "material_id", "region"])
    periods = sorted(exog["period_date"].unique())

    all_steps: list[pd.DataFrame] = []
    raw_crossings = 0
    total_rows = 0

    for h_step, period_dt in enumerate(periods, start=1):
        step_df = exog.loc[exog["period_date"] == period_dt].copy()
        X_step = build_step_features_for_recursive_month(
            step_df, histories, origin_date
        )

        raw_p10 = np.asarray(p10_model.predict(X_step), dtype=float)
        raw_p50 = np.asarray(p50_model.predict(X_step), dtype=float)
        raw_p90 = np.asarray(p90_model.predict(X_step), dtype=float)

        step_crossings = int(
            np.sum((raw_p10 > raw_p50) | (raw_p50 > raw_p90))
        )
        raw_crossings += step_crossings
        total_rows += len(step_df)

        # Enforce non-negativity and P10 <= P50 <= P90.
        stacked = np.maximum(
            0.0, np.column_stack([raw_p10, raw_p50, raw_p90])
        )
        ordered = np.sort(stacked, axis=1)

        step_out = step_df[
            ["material_id", "sku", "period_date", "region"]
        ].copy()
        step_out["horizon_month"] = h_step
        step_out["raw_p10"] = np.round(raw_p10, 2)
        step_out["raw_p50"] = np.round(raw_p50, 2)
        step_out["raw_p90"] = np.round(raw_p90, 2)
        step_out["p10"] = np.round(ordered[:, 0], 2)
        step_out["p50"] = np.round(ordered[:, 1], 2)
        step_out["p90"] = np.round(ordered[:, 2], 2)
        all_steps.append(step_out)

        # Append predicted P50 only; never append holdout actual demand.
        for row in step_out.itertuples(index=False):
            histories[(str(row.material_id), str(row.region))].append(
                float(row.p50)
            )

    forecast_df = pd.concat(all_steps, ignore_index=True)
    crossing_stats = {
        "raw_crossing_count": raw_crossings,
        "total_predictions": total_rows,
        "raw_crossing_rate_pct": round(
            (raw_crossings / total_rows) * 100.0, 4
        )
        if total_rows
        else 0.0,
        "post_processing": (
            "Clipped at 0.0 and sorted row-wise via numpy.sort to guarantee "
            "0 <= P10 <= P50 <= P90."
        ),
        "quantile_ordering_verified_post": bool(
            np.all(
                (forecast_df["p10"] <= forecast_df["p50"])
                & (forecast_df["p50"] <= forecast_df["p90"])
            )
        ),
    }
    return forecast_df, crossing_stats


def recursive_point_forecast(
    holdout_exogenous: pd.DataFrame,
    history_panel: pd.DataFrame,
    origin_date: pd.Timestamp,
    point_model: Pipeline,
) -> pd.DataFrame:
    """Run recursive point forecasts using model predictions as feedback."""
    if TARGET_DEMAND_COLUMN in holdout_exogenous.columns:
        raise ValueError("holdout_exogenous must not contain actual_demand_units.")

    histories = _initial_series_histories(history_panel)
    exog = holdout_exogenous.copy()
    exog["period_date"] = pd.to_datetime(exog["period_date"])
    exog = exog.sort_values(["period_date", "material_id", "region"])
    periods = sorted(exog["period_date"].unique())

    steps: list[pd.DataFrame] = []
    for period_dt in periods:
        step_df = exog.loc[exog["period_date"] == period_dt].copy()
        X_step = build_step_features_for_recursive_month(
            step_df, histories, origin_date
        )
        preds = np.maximum(
            0.0, np.asarray(point_model.predict(X_step), dtype=float)
        )

        step_out = step_df[
            ["material_id", "sku", "period_date", "region"]
        ].copy()
        step_out["pred"] = np.round(preds, 2)
        steps.append(step_out)

        for row in step_out.itertuples(index=False):
            histories[(str(row.material_id), str(row.region))].append(
                float(row.pred)
            )

    return pd.concat(steps, ignore_index=True)


def _render_demand_markdown_report(result: DemandTrainingResult) -> str:
    lines = [
        "# SupplyChainIQ — Module 2: Monthly Demand Forecasting Report",
        "",
        f"> **Disclosure**: {result.disclaimer}",
        "",
        "## 1. Chronological Split & Recursive Safeguards",
        "",
        f"- **Series Count**: `{result.series_count}` (`material_id × region`)",
        f"- **Training Window**: `{result.train_periods[0]}` to "
        f"`{result.train_periods[-1]}` (`{result.train_rows}` supervised rows "
        "after 12-month lag warm-up)",
        f"- **Holdout Horizon**: `{result.holdout_periods[0]}` to "
        f"`{result.holdout_periods[-1]}` (`{result.holdout_observations}` "
        f"observations; cutoff `{result.cutoff_date}`)",
        "- **Recursive Feedback Path**: Holdout `actual_demand_units` stripped "
        "prior to forecasting; `P10`, `P50`, and `P90` share predicted `P50` feedback.",
        "",
        "## 2. Holdout Model Comparison (Same Holdout Observations)",
        "",
        "| Model | Obs | MAE | RMSE | WAPE (%) | sMAPE (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in ("naive_last_value", "seasonal_naive", "hgbr_p50", "xgb_p50"):
        m = result.model_comparison[key]
        lines.append(
            f"| {m['model_name']} | {m['observations']} | {m['mae']:.2f} | "
            f"{m['rmse']:.2f} | {m['wape_pct']:.2f}% | "
            f"{m['smape_pct']:.2f}% |"
        )

    b = result.baseline_comparison_summary
    lines.extend(
        [
            "",
            f"- **XGBoost P50 vs Naive (`last_value`)**: WAPE delta "
            f"`{b['wape_diff_vs_naive']:+.2f} pp` "
            f"(improves: `{b['improves_over_naive_wape']}`)",
            f"- **XGBoost P50 vs Seasonal Naive (`t-12m`)**: WAPE delta "
            f"`{b['wape_diff_vs_seasonal_naive']:+.2f} pp` "
            f"(improves: `{b['improves_over_seasonal_naive_wape']}`)",
            "",
            "## 3. Quantile Interval Evaluation (`P10`, `P50`, `P90`)",
            "",
        ]
    )

    q = result.quantile_evaluation
    lines.extend(
        [
            f"- **Pinball Loss**: `P10 = {q['pinball_loss_p10']:.2f}`, "
            f"`P50 = {q['pinball_loss_p50']:.2f}`, "
            f"`P90 = {q['pinball_loss_p90']:.2f}`",
            f"- **Empirical 80% Interval Coverage (`[P10, P90]`)**: "
            f"`{q['interval_coverage_80_pct']:.2f}%` "
            f"(Mean Width: `{q['mean_interval_width']:.2f}` units)",
            f"- **Quantile Crossing Audit**: "
            f"`{q['crossing_audit']['raw_crossing_count']}` raw crossings "
            f"(`{q['crossing_audit']['raw_crossing_rate_pct']:.2f}%`); "
            f"post-processed ordering `P10 <= P50 <= P90` verified: "
            f"`{q['crossing_audit']['quantile_ordering_verified_post']}`",
            f"- **Post-Processing**: {q['crossing_audit']['post_processing']}",
            "",
            "## 4. Six-Month Recursive Horizon Breakdown",
            "",
            "| Horizon | Period | Obs | XGB P50 MAE | XGB P50 WAPE (%) | "
            "Seasonal Naive WAPE (%) | 80% Coverage (%) | Mean Width |",
            "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for h in result.horizon_breakdown:
        lines.append(
            f"| h={h['horizon_month']} | {h['period_date']} | "
            f"{h['observations']} | {h['xgb_p50_mae']:.2f} | "
            f"{h['xgb_p50_wape_pct']:.2f}% | "
            f"{h['seasonal_naive_wape_pct']:.2f}% | "
            f"{h['coverage_80_pct']:.2f}% | "
            f"{h['mean_interval_width']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Anti-Leakage Controls Verified",
            "",
            f"- Forbidden columns excluded from feature matrix: "
            f"`{', '.join(sorted(FORBIDDEN_DEMAND_COLUMNS))}`",
            "- Lag and rolling features use only strictly prior observations.",
            "- Multi-step holdout predictions use predicted P50 feedback; "
            "`actual_demand_units` is unavailable during inference.",
        ]
    )
    return "\n".join(lines) + "\n"
def train_and_evaluate_demand_models(
    panel: DemandPanel,
    holdout_months: int = 6,
    artifact_dir: Path | None = None,
    report_dir: Path | None = None,
    seed: int | None = None,
) -> DemandTrainingResult:
    """Train quantile demand models, recursively evaluate, and save outputs."""
    effective_seed = get_settings().random_seed if seed is None else seed
    out_artifacts = artifact_dir or (
        PROJECT_ROOT / "artifacts" / "models" / "demand"
    )
    out_reports = report_dir or (PROJECT_ROOT / "reports")
    out_artifacts.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    split = split_demand_panel(panel, holdout_months=holdout_months)

    def _make_xgb_quantile(alpha: float) -> Pipeline:
        return Pipeline(
            [
                ("preprocessor", _build_demand_preprocessor()),
                (
                    "reg",
                    XGBRegressor(
                        objective="reg:quantileerror",
                        quantile_alpha=alpha,
                        max_depth=5,
                        learning_rate=0.05,
                        n_estimators=220,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        random_state=effective_seed,
                        n_jobs=1,
                    ),
                ),
            ]
        )

    xgb_p10 = _make_xgb_quantile(0.10)
    xgb_p50 = _make_xgb_quantile(0.50)
    xgb_p90 = _make_xgb_quantile(0.90)

    xgb_p10.fit(split.X_train, split.y_train)
    xgb_p50.fit(split.X_train, split.y_train)
    xgb_p90.fit(split.X_train, split.y_train)

    hgbr_p50 = Pipeline(
        [
            ("preprocessor", _build_demand_preprocessor()),
            (
                "reg",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.50,
                    max_depth=6,
                    learning_rate=0.06,
                    max_iter=200,
                    min_samples_leaf=20,
                    random_state=effective_seed,
                ),
            ),
        ]
    )
    hgbr_p50.fit(split.X_train, split.y_train)

    # Generate holdout predictions without exposing holdout actuals to models.
    baselines_df = generate_baseline_forecasts(split)
    hgbr_df = recursive_point_forecast(
        split.holdout_exogenous,
        split.history_panel,
        split.origin_date,
        hgbr_p50,
    ).rename(columns={"pred": "hgbr_p50"})

    xgb_forecast_df, crossing_audit = recursive_quantile_forecast(
        split.holdout_exogenous,
        split.history_panel,
        split.origin_date,
        xgb_p10,
        xgb_p50,
        xgb_p90,
    )

    join_keys = ["material_id", "sku", "period_date", "region"]
    eval_df = (
        split.holdout_actuals.merge(
            baselines_df, on=join_keys, how="inner"
        )
        .merge(hgbr_df, on=join_keys, how="inner")
        .merge(xgb_forecast_df, on=join_keys, how="inner")
    )
    if len(eval_df) != len(split.holdout_actuals):
        raise AssertionError(
            "Evaluation merge changed the number of holdout observations."
        )

    y_true = eval_df[TARGET_DEMAND_COLUMN]
    model_comparison = {
        "naive_last_value": compute_demand_metrics(
            "Naive (Last Value)", y_true, eval_df["naive_pred"]
        ).to_dict(),
        "seasonal_naive": compute_demand_metrics(
            "Seasonal Naive (t-12m)", y_true, eval_df["seasonal_naive_pred"]
        ).to_dict(),
        "hgbr_p50": compute_demand_metrics(
            "HistGradientBoosting (P50)", y_true, eval_df["hgbr_p50"]
        ).to_dict(),
        "xgb_p50": compute_demand_metrics(
            "XGBoost Quantile (P50)", y_true, eval_df["p50"]
        ).to_dict(),
    }

    xgb_wape = model_comparison["xgb_p50"]["wape_pct"]
    naive_wape = model_comparison["naive_last_value"]["wape_pct"]
    snaive_wape = model_comparison["seasonal_naive"]["wape_pct"]
    xgb_mae = model_comparison["xgb_p50"]["mae"]
    naive_mae = model_comparison["naive_last_value"]["mae"]
    snaive_mae = model_comparison["seasonal_naive"]["mae"]

    baseline_comparison_summary = {
        "improves_over_naive_wape": bool(xgb_wape < naive_wape),
        "improves_over_naive_mae": bool(xgb_mae < naive_mae),
        "wape_diff_vs_naive": round(xgb_wape - naive_wape, 4),
        "improves_over_seasonal_naive_wape": bool(xgb_wape < snaive_wape),
        "improves_over_seasonal_naive_mae": bool(xgb_mae < snaive_mae),
        "wape_diff_vs_seasonal_naive": round(xgb_wape - snaive_wape, 4),
    }

    in_interval = (eval_df[TARGET_DEMAND_COLUMN] >= eval_df["p10"]) & (
        eval_df[TARGET_DEMAND_COLUMN] <= eval_df["p90"]
    )
    quantile_evaluation = {
        "pinball_loss_p10": compute_pinball_loss(
            y_true, eval_df["p10"], 0.10
        ),
        "pinball_loss_p50": compute_pinball_loss(
            y_true, eval_df["p50"], 0.50
        ),
        "pinball_loss_p90": compute_pinball_loss(
            y_true, eval_df["p90"], 0.90
        ),
        "interval_coverage_80_pct": round(
            float(in_interval.mean() * 100.0), 2
        ),
        "mean_interval_width": round(
            float((eval_df["p90"] - eval_df["p10"]).mean()), 2
        ),
        "crossing_audit": crossing_audit,
    }

    horizon_breakdown: list[dict[str, Any]] = []
    for h_month, h_grp in eval_df.groupby("horizon_month", sort=True):
        m_xgb = compute_demand_metrics(
            "XGB P50", h_grp[TARGET_DEMAND_COLUMN], h_grp["p50"]
        )
        m_snaive = compute_demand_metrics(
            "Seasonal Naive",
            h_grp[TARGET_DEMAND_COLUMN],
            h_grp["seasonal_naive_pred"],
        )
        h_cov = (
            (h_grp[TARGET_DEMAND_COLUMN] >= h_grp["p10"])
            & (h_grp[TARGET_DEMAND_COLUMN] <= h_grp["p90"])
        ).mean() * 100.0
        horizon_breakdown.append(
            {
                "horizon_month": int(h_month),
                "period_date": str(
                    pd.Timestamp(h_grp["period_date"].iloc[0]).date()
                ),
                "observations": int(len(h_grp)),
                "xgb_p50_mae": m_xgb.mae,
                "xgb_p50_rmse": m_xgb.rmse,
                "xgb_p50_wape_pct": m_xgb.wape_pct,
                "seasonal_naive_wape_pct": m_snaive.wape_pct,
                "coverage_80_pct": round(float(h_cov), 2),
                "mean_interval_width": round(
                    float((h_grp["p90"] - h_grp["p10"]).mean()), 2
                ),
            }
        )

    sample_forecasts = [
        {
            "sku": str(r.sku),
            "region": str(r.region),
            "period_date": str(pd.Timestamp(r.period_date).date()),
            "horizon_month": int(r.horizon_month),
            "actual_demand_units": int(r.actual_demand_units),
            "p10": float(r.p10),
            "p50": float(r.p50),
            "p90": float(r.p90),
            "seasonal_naive_pred": float(r.seasonal_naive_pred),
        }
        for r in eval_df.head(6).itertuples(index=False)
    ]

    # Save model artifacts.
    p10_path = out_artifacts / "xgb_p10.joblib"
    p50_path = out_artifacts / "xgb_p50.joblib"
    p90_path = out_artifacts / "xgb_p90.joblib"
    hgbr_path = out_artifacts / "hgbr_p50.joblib"
    meta_path = out_artifacts / "model_metadata.json"

    joblib.dump(xgb_p10, p10_path)
    joblib.dump(xgb_p50, p50_path)
    joblib.dump(xgb_p90, p90_path)
    joblib.dump(hgbr_p50, hgbr_path)

    metadata_payload = {
        "disclaimer": DEMAND_POC_DISCLAIMER,
        "random_seed": effective_seed,
        "features": list(ALLOWED_DEMAND_FEATURES),
        "forbidden_columns": sorted(FORBIDDEN_DEMAND_COLUMNS),
        "cutoff_date": str(split.cutoff_date.date()),
        "holdout_months": holdout_months,
        "lag_warmup_months": 12,
        "train_periods": split.train_periods,
        "holdout_periods": split.holdout_periods,
        "recursive_feedback_path": (
            "Predicted P50 shared across P10, P50, and P90."
        ),
        "quantile_post_processing": crossing_audit["post_processing"],
    }
    meta_path.write_text(
        json.dumps(metadata_payload, indent=2), encoding="utf-8"
    )

    artifact_paths = {
        "xgb_p10": str(p10_path),
        "xgb_p50": str(p50_path),
        "xgb_p90": str(p90_path),
        "hgbr_p50": str(hgbr_path),
        "metadata": str(meta_path),
    }

    json_report_path = out_reports / "demand_forecasting_report.json"
    md_report_path = out_reports / "demand_forecasting_report.md"
    report_paths = {
        "json": str(json_report_path),
        "markdown": str(md_report_path),
    }

    series_count = int(
        split.history_panel.groupby(["material_id", "region"]).ngroups
    )

    result = DemandTrainingResult(
        disclaimer=DEMAND_POC_DISCLAIMER,
        random_seed=effective_seed,
        series_count=series_count,
        train_rows=int(len(split.X_train)),
        holdout_observations=int(len(eval_df)),
        cutoff_date=str(split.cutoff_date.date()),
        train_periods=split.train_periods,
        holdout_periods=split.holdout_periods,
        model_comparison=model_comparison,
        baseline_comparison_summary=baseline_comparison_summary,
        quantile_evaluation=quantile_evaluation,
        horizon_breakdown=horizon_breakdown,
        sample_forecasts=sample_forecasts,
        artifact_paths=artifact_paths,
        report_paths=report_paths,
    )

    json_report_path.write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8"
    )
    md_report_path.write_text(
        _render_demand_markdown_report(result), encoding="utf-8"
    )

    return result


def run_demand_forecasting_pipeline(
    session: Session | None = None,
    holdout_months: int = 6,
    seed: int | None = None,
) -> DemandTrainingResult:
    """Load DemandHistory and execute Module 2 training and evaluation."""
    if session is not None:
        panel = load_demand_panel(session)
        return train_and_evaluate_demand_models(
            panel, holdout_months=holdout_months, seed=seed
        )

    engine = create_db_engine()
    try:
        factory = create_session_factory(engine)
        with session_scope(factory) as db_session:
            panel = load_demand_panel(db_session)
    finally:
        engine.dispose()

    return train_and_evaluate_demand_models(
        panel, holdout_months=holdout_months, seed=seed
    )


if __name__ == "__main__":
    res = run_demand_forecasting_pipeline()
    print("Disclaimer:", res.disclaimer)
    print("Holdout Observations:", res.holdout_observations)
    print("Model Comparison:", json.dumps(res.model_comparison, indent=2))
    print(
        "Baseline Summary:",
        json.dumps(res.baseline_comparison_summary, indent=2),
    )
    print(
        "Quantile Evaluation:",
        json.dumps(res.quantile_evaluation, indent=2),
    )
    print(
        "Horizon Breakdown:",
        json.dumps(res.horizon_breakdown, indent=2),
    )
    print("Artifacts:", res.artifact_paths)
    print("Reports:", res.report_paths)