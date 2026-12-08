"""
model.py - Machine Learning Model Training & Evaluation Module.

Loads the cleaned historical food consumption dataset, performs a strict
chronological 80/20 train-test split, builds leak-free Scikit-learn pipelines
(with imputation and encoding fitted strictly on training data), evaluates
Linear Regression, Decision Tree Regressor, and Random Forest Regressor using
time-series validation and held-out test metrics, saves the best model via
joblib, and exports comparison tables and performance visualizations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from preprocessing import (
    CLEANED_DATA_PATH,
    LEAKAGE_COLUMNS,
    MODEL_NUMERIC_FEATURES,
    TARGET_COLUMN,
    extract_date_features,
)

BEST_MODEL_PATH = Path("models/best_model.pkl")
COMPARISON_CSV_PATH = Path("outputs/model_comparison.csv")
PREDICTIONS_CSV_PATH = Path("outputs/actual_vs_predicted.csv")
COMPARISON_CHART_PATH = Path("outputs/model_comparison.png")

CATEGORICAL_FEATURES = ["Food_Category"]
FEATURE_COLUMNS = [*CATEGORICAL_FEATURES, *MODEL_NUMERIC_FEATURES]
RANDOM_STATE = 42


def load_cleaned_dataset(file_path: str | Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned dataset and verify chronological order and required columns."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{path}'. Run preprocessing.py first."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at '{path}' is empty.")

    required_cols = {"Date", "Food_Category", "Number_of_Customers", "Previous_Day_Consumption", TARGET_COLUMN}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in cleaned dataset: {sorted(missing)}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Cleaned dataset contains invalid Date values.")

    # Preserve strict chronological order without random shuffling
    df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)
    df = extract_date_features(df)
    return df


def chronological_train_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Split features and target chronologically (no random shuffling)."""
    if not 0.5 <= train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in [0.5, 1.0), got {train_ratio}.")
    if len(df) < 20:
        raise ValueError(f"Dataset too small ({len(df)} rows) for train/test splitting.")

    leaked = LEAKAGE_COLUMNS.intersection(FEATURE_COLUMNS)
    if leaked:
        raise RuntimeError(f"Data leakage detected in feature columns: {sorted(leaked)}")

    split_idx = int(len(df) * train_ratio)
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError("Invalid split index computed for train/test split.")

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    if train_df["Date"].max() > test_df["Date"].min():
        raise RuntimeError("Chronological split invariant violated: train dates overlap past test start.")

    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].copy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df[TARGET_COLUMN].copy()

    return X_train, X_test, y_train, y_test, test_df


def build_preprocessor() -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer fitted only on training data inside a Pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, MODEL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_models() -> dict[str, Any]:
    """Return the three regression models to train and compare."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 Score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2_Score": r2}


def evaluate_time_series_validation(
    model_factory_estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> dict[str, float]:
    """Evaluate a fresh pipeline using chronological TimeSeriesSplit CV on training data."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics: list[dict[str, float]] = []

    for fold_train_idx, fold_val_idx in tscv.split(X_train):
        X_tr = X_train.iloc[fold_train_idx]
        y_tr = y_train.iloc[fold_train_idx]
        X_va = X_train.iloc[fold_val_idx]
        y_va = y_train.iloc[fold_val_idx]

        # Fresh preprocessor and estimator per fold to prevent any leakage
        from sklearn.base import clone

        fold_pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", clone(model_factory_estimator)),
            ]
        )
        fold_pipeline.fit(X_tr, y_tr)
        preds = fold_pipeline.predict(X_va)
        fold_metrics.append(compute_regression_metrics(y_va, preds))

    return {
        "Val_MAE": float(np.mean([m["MAE"] for m in fold_metrics])),
        "Val_MSE": float(np.mean([m["MSE"] for m in fold_metrics])),
        "Val_RMSE": float(np.mean([m["RMSE"] for m in fold_metrics])),
        "Val_R2_Score": float(np.mean([m["R2_Score"] for m in fold_metrics])),
    }


def generate_comparison_chart(
    comparison_df: pd.DataFrame,
    output_path: str | Path = COMPARISON_CHART_PATH,
) -> Path:
    """Render a high-resolution PNG bar chart comparing model test performance."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1280, 580
    bg_color = (248, 250, 252)
    card_color = (255, 255, 255)
    border_color = (203, 213, 225)
    grid_color = (226, 232, 240)
    text_color = (15, 23, 42)
    muted_color = (71, 85, 105)

    model_colors = [
        (37, 99, 235),   # Blue - Linear Regression
        (234, 88, 12),   # Orange - Decision Tree
        (22, 163, 74),   # Green - Random Forest
    ]

    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    try:
        title_font = ImageFont.truetype("arial.ttf", 22)
        subtitle_font = ImageFont.truetype("arial.ttf", 14)
        label_font = ImageFont.truetype("arial.ttf", 13)
        small_font = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()
        label_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    # Title and legend
    draw.text((40, 22), "Model Performance Comparison (Chronological 20% Test Set)", fill=text_color, font=title_font)
    draw.text((40, 52), "Lower MAE / RMSE is better  |  Higher R2 Score is better", fill=muted_color, font=subtitle_font)

    models = comparison_df["Model"].tolist()
    short_names = ["Linear\nReg.", "Decision\nTree", "Random\nForest"]

    # Legend on top right
    legend_x = 690
    for idx, model_name in enumerate(models):
        color = model_colors[idx % len(model_colors)]
        bx = legend_x + idx * 190
        draw.rectangle([bx, 30, bx + 16, 46], fill=color)
        draw.text((bx + 24, 30), model_name, fill=text_color, font=small_font)

    # Three panels: MAE, RMSE, R2_Score
    panels = [
        ("MAE", "Mean Absolute Error (kg)", False),
        ("RMSE", "Root Mean Squared Error (kg)", False),
        ("R2_Score", "R2 Score", True),
    ]

    panel_w = 370
    panel_h = 420
    top_y = 95
    gap = 35
    left_margin = 40

    for p_idx, (metric_col, metric_title, is_r2) in enumerate(panels):
        px = left_margin + p_idx * (panel_w + gap)
        py = top_y
        draw.rounded_rectangle([px, py, px + panel_w, py + panel_h], radius=10, fill=card_color, outline=border_color, width=1)
        draw.text((px + 18, py + 16), metric_title, fill=text_color, font=label_font)

        plot_left = px + 52
        plot_right = px + panel_w - 22
        plot_top = py + 58
        plot_bottom = py + panel_h - 62
        plot_h = plot_bottom - plot_top
        plot_w = plot_right - plot_left

        values = comparison_df[metric_col].astype(float).tolist()
        if is_r2:
            y_min = min(0.0, min(values) - 0.05)
            y_max = 1.0
        else:
            y_min = 0.0
            y_max = max(values) * 1.22 if max(values) > 0 else 1.0

        # Gridlines and y-axis ticks
        num_ticks = 5
        for t in range(num_ticks + 1):
            frac = t / num_ticks
            ty = int(plot_bottom - frac * plot_h)
            tick_val = y_min + frac * (y_max - y_min)
            draw.line([(plot_left, ty), (plot_right, ty)], fill=grid_color, width=1)
            draw.text((px + 10, ty - 7), f"{tick_val:.2f}", fill=muted_color, font=small_font)

        # Axes
        draw.line([(plot_left, plot_top), (plot_left, plot_bottom)], fill=border_color, width=2)
        draw.line([(plot_left, plot_bottom), (plot_right, plot_bottom)], fill=border_color, width=2)

        # Bars
        n_bars = len(values)
        slot_w = plot_w / n_bars
        bar_w = int(slot_w * 0.52)

        for b_idx, val in enumerate(values):
            center_x = plot_left + slot_w * (b_idx + 0.5)
            x0 = int(center_x - bar_w / 2)
            x1 = int(center_x + bar_w / 2)

            norm = (val - y_min) / (y_max - y_min) if (y_max - y_min) > 0 else 0.0
            norm = max(0.0, min(1.0, norm))
            y1 = plot_bottom
            y0 = int(plot_bottom - norm * plot_h)

            color = model_colors[b_idx % len(model_colors)]
            draw.rectangle([x0, y0, x1, y1], fill=color)

            val_str = f"{val:.4f}" if is_r2 else f"{val:.2f}"
            draw.text((x0 + 4, max(plot_top + 2, y0 - 18)), val_str, fill=text_color, font=small_font)

            label = short_names[b_idx] if b_idx < len(short_names) else models[b_idx]
            draw.multiline_text((x0 + 4, plot_bottom + 10), label, fill=muted_color, font=small_font, align="center")

    img.save(out_path, format="PNG")
    return out_path


def train_and_evaluate_models(
    data_path: str | Path = CLEANED_DATA_PATH,
    best_model_path: str | Path = BEST_MODEL_PATH,
    comparison_csv_path: str | Path = COMPARISON_CSV_PATH,
    predictions_csv_path: str | Path = PREDICTIONS_CSV_PATH,
    chart_path: str | Path = COMPARISON_CHART_PATH,
) -> dict[str, Any]:
    """Train, validate, compare, and persist the best food demand regression model."""
    df = load_cleaned_dataset(data_path)
    X_train, X_test, y_train, y_test, test_df = chronological_train_test_split(df, train_ratio=0.80)

    candidates = get_candidate_models()
    comparison_rows: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for model_name, estimator in candidates.items():
        # 1. Time-series cross-validation strictly on the training split (for model selection)
        val_metrics = evaluate_time_series_validation(estimator, X_train, y_train, n_splits=5)

        # 2. Fit full pipeline strictly on 80% training data, then evaluate on 20% test data
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        test_metrics = compute_regression_metrics(y_test, y_pred)

        trained_pipelines[model_name] = pipeline
        test_predictions[model_name] = y_pred

        comparison_rows.append(
            {
                "Model": model_name,
                "Val_MAE": round(val_metrics["Val_MAE"], 4),
                "Val_MSE": round(val_metrics["Val_MSE"], 4),
                "Val_RMSE": round(val_metrics["Val_RMSE"], 4),
                "Val_R2_Score": round(val_metrics["Val_R2_Score"], 4),
                "MAE": round(test_metrics["MAE"], 4),
                "MSE": round(test_metrics["MSE"], 4),
                "RMSE": round(test_metrics["RMSE"], 4),
                "R2_Score": round(test_metrics["R2_Score"], 4),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    # Select best model strictly based on validation performance (lowest Val_RMSE)
    best_idx = int(comparison_df["Val_RMSE"].idxmin())
    best_model_name = str(comparison_df.loc[best_idx, "Model"])
    best_pipeline = trained_pipelines[best_model_name]

    comparison_df["Selected_Best"] = comparison_df["Model"] == best_model_name

    # Save best model pipeline using joblib
    model_out = Path(best_model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_out)

    # Save model comparison CSV
    comp_out = Path(comparison_csv_path)
    comp_out.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comp_out, index=False)

    # Save actual vs predicted values for the best model on the chronological test set
    best_preds = np.round(test_predictions[best_model_name], 2)
    actual_vs_pred_df = pd.DataFrame(
        {
            "Date": test_df["Date"].dt.strftime("%Y-%m-%d"),
            "Food_Category": test_df["Food_Category"],
            "Day_of_Week": test_df["Day_of_Week"],
            "Number_of_Customers": test_df["Number_of_Customers"],
            "Actual_Consumption_kg": np.round(y_test.to_numpy(), 2),
            "Predicted_Consumption_kg": best_preds,
            "Absolute_Error_kg": np.round(np.abs(y_test.to_numpy() - best_preds), 2),
        }
    )
    pred_out = Path(predictions_csv_path)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    actual_vs_pred_df.to_csv(pred_out, index=False)

    # Generate comparison chart
    saved_chart_path = generate_comparison_chart(comparison_df, output_path=chart_path)

    return {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_date_range": (
            df.iloc[: len(X_train)]["Date"].min().strftime("%Y-%m-%d"),
            df.iloc[: len(X_train)]["Date"].max().strftime("%Y-%m-%d"),
        ),
        "test_date_range": (
            test_df["Date"].min().strftime("%Y-%m-%d"),
            test_df["Date"].max().strftime("%Y-%m-%d"),
        ),
        "features_used": FEATURE_COLUMNS,
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "best_model_path": str(model_out),
        "comparison_csv_path": str(comp_out),
        "predictions_csv_path": str(pred_out),
        "chart_path": str(saved_chart_path),
        "actual_vs_pred_df": actual_vs_pred_df,
    }


def _print_report(results: dict[str, Any]) -> None:
    print("=== AI-Based Food Waste Predictor: Model Training & Evaluation ===")
    print(
        f"Chronological Split: {results['train_rows']} train ({results['train_date_range'][0]} to {results['train_date_range'][1]}) | "
        f"{results['test_rows']} test ({results['test_date_range'][0]} to {results['test_date_range'][1]})"
    )
    print(f"Target Variable: {TARGET_COLUMN}")
    print(f"Input Features ({len(results['features_used'])}): {results['features_used']}")

    print("\n--- Model Comparison (Time-Series Validation & 20% Chronological Test) ---")
    print(results["comparison_df"].to_string(index=False))

    print(f"\nSelected Best Model (by lowest Val_RMSE): {results['best_model_name']}")
    print(f"Saved model:           {results['best_model_path']}")
    print(f"Saved comparison CSV:  {results['comparison_csv_path']}")
    print(f"Saved predictions CSV: {results['predictions_csv_path']}")
    print(f"Saved comparison plot: {results['chart_path']}")

    print("\n--- Sample Actual vs. Predicted Consumption (First 15 Test Records) ---")
    print(results["actual_vs_pred_df"].head(15).to_string(index=False))


if __name__ == "__main__":
    try:
        training_results = train_and_evaluate_models()
        _print_report(training_results)
    except Exception as exc:
        print(f"ERROR during model training: {exc}")
        raise
