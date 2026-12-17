"""Machine learning models for delivery delay prediction and demand forecasting."""

# Module 1: Delivery delay prediction
from src.models.delay_features import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_POST_OUTCOME_COLUMNS,
    METADATA_ONLY_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    DelayDataset,
    build_delay_features_from_frames,
    load_delay_dataset,
    validate_no_leakage,
)

from src.models.delay_prediction import (
    POC_DISCLAIMER,
    ChronologicalSplit,
    DelayTrainingResult,
    ModelEvaluation,
    chronological_train_val_test_split,
    evaluate_predictions,
    run_delay_training_pipeline,
    train_and_evaluate_delay_models,
)

# Module 2: Demand forecasting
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

from src.models.demand_forecasting import (
    DEMAND_POC_DISCLAIMER,
    DemandChronologicalSplit,
    DemandPointMetrics,
    DemandTrainingResult,
    compute_demand_metrics,
    compute_pinball_loss,
    generate_baseline_forecasts,
    recursive_point_forecast,
    recursive_quantile_forecast,
    run_demand_forecasting_pipeline,
    split_demand_panel,
    train_and_evaluate_demand_models,
)

__all__ = [
    # Module 1
    "ALLOWED_FEATURES",
    "CATEGORICAL_FEATURES",
    "ChronologicalSplit",
    "DelayDataset",
    "DelayTrainingResult",
    "FORBIDDEN_POST_OUTCOME_COLUMNS",
    "METADATA_ONLY_COLUMNS",
    "ModelEvaluation",
    "NUMERIC_FEATURES",
    "POC_DISCLAIMER",
    "TARGET_COLUMN",
    "build_delay_features_from_frames",
    "chronological_train_val_test_split",
    "evaluate_predictions",
    "load_delay_dataset",
    "run_delay_training_pipeline",
    "train_and_evaluate_delay_models",
    "validate_no_leakage",

    # Module 2
    "ALLOWED_DEMAND_FEATURES",
    "CATEGORICAL_DEMAND_FEATURES",
    "DEMAND_POC_DISCLAIMER",
    "DemandChronologicalSplit",
    "DemandPanel",
    "DemandPointMetrics",
    "DemandTrainingResult",
    "FORBIDDEN_DEMAND_COLUMNS",
    "NUMERIC_DEMAND_FEATURES",
    "TARGET_DEMAND_COLUMN",
    "add_calendar_and_lag_features",
    "build_step_features_for_recursive_month",
    "compute_demand_metrics",
    "compute_pinball_loss",
    "generate_baseline_forecasts",
    "load_demand_panel",
    "recursive_point_forecast",
    "recursive_quantile_forecast",
    "run_demand_forecasting_pipeline",
    "split_demand_panel",
    "train_and_evaluate_demand_models",
    "validate_no_demand_leakage",
]