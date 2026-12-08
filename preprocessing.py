"""
preprocessing.py - Data Preprocessing & Feature Engineering Module.

Loads the historical food consumption dataset, performs data quality checks
and cleaning, engineers date-based features, encodes categorical variables,
saves the cleaned dataset, and prepares leak-free input features (X) and
target variable (y) in chronological order for downstream modeling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

RAW_DATA_PATH = Path("data/food_consumption.csv")
CLEANED_DATA_PATH = Path("data/cleaned_food_consumption.csv")

TARGET_COLUMN = "Actual_Consumption_kg"
LEAKAGE_COLUMNS = {"Actual_Consumption_kg", "Food_Waste_kg", "Prepared_Quantity_kg"}

EXPECTED_COLUMNS = [
    "Date",
    "Food_Category",
    "Day_of_Week",
    "Number_of_Customers",
    "Previous_Day_Consumption",
    "Prepared_Quantity_kg",
    "Actual_Consumption_kg",
    "Food_Waste_kg",
]

NUMERIC_COLUMNS = [
    "Number_of_Customers",
    "Previous_Day_Consumption",
    "Prepared_Quantity_kg",
    "Actual_Consumption_kg",
    "Food_Waste_kg",
]

DATE_FEATURE_COLUMNS = ["Month", "Day", "Day_of_Week_Num", "Is_Weekend"]
MODEL_NUMERIC_FEATURES = [
    "Number_of_Customers",
    "Previous_Day_Consumption",
    *DATE_FEATURE_COLUMNS,
]


def load_dataset(file_path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load a food consumption CSV dataset into a Pandas DataFrame."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    return df


def clean_and_validate_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, validate, and chronologically sort the food consumption dataset."""
    cleaned = df.copy()
    records_before = len(cleaned)

    # 1. Missing value check before cleaning
    missing_before = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns}
    total_missing_before = int(sum(missing_before.values()))

    # 2. Duplicate checks (full row and (Date, Food_Category) key)
    full_duplicates = int(cleaned.duplicated().sum())
    date_cat_duplicates = int(cleaned.duplicated(subset=["Date", "Food_Category"]).sum())
    if full_duplicates > 0:
        cleaned = cleaned.drop_duplicates(keep="first")
    if cleaned.duplicated(subset=["Date", "Food_Category"]).any():
        cleaned = cleaned.drop_duplicates(subset=["Date", "Food_Category"], keep="first")

    # 3. Convert Date to datetime and drop invalid dates
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    invalid_dates = int(cleaned["Date"].isna().sum())
    cleaned = cleaned.dropna(subset=["Date", "Food_Category", TARGET_COLUMN]).copy()
    cleaned["Food_Category"] = cleaned["Food_Category"].astype(str).str.strip()
    cleaned["Day_of_Week"] = cleaned["Date"].dt.day_name()

    # 4. Ensure numeric types and handle missing/invalid numeric values
    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Impute missing numeric predictors (if any) using category median, then drop remaining NaNs
    for col in ["Number_of_Customers", "Previous_Day_Consumption", "Prepared_Quantity_kg"]:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned.groupby("Food_Category")[col].transform(
                lambda s: s.fillna(s.median())
            )
    cleaned = cleaned.dropna(subset=["Number_of_Customers", "Previous_Day_Consumption", "Prepared_Quantity_kg"]).copy()

    # Check and remove invalid or negative numerical values
    invalid_mask = (
        (cleaned["Number_of_Customers"] <= 0)
        | (cleaned["Previous_Day_Consumption"] < 0)
        | (cleaned["Prepared_Quantity_kg"] <= 0)
        | (cleaned["Actual_Consumption_kg"] < 0)
    )
    invalid_numeric_count = int(invalid_mask.sum())
    if invalid_numeric_count > 0:
        cleaned = cleaned.loc[~invalid_mask].copy()

    cleaned["Number_of_Customers"] = cleaned["Number_of_Customers"].round().astype(int)

    # 5. Verify Actual_Consumption_kg <= Prepared_Quantity_kg
    consumption_exceeds_prep = int(
        (cleaned["Actual_Consumption_kg"] > cleaned["Prepared_Quantity_kg"]).sum()
    )
    if consumption_exceeds_prep > 0:
        cleaned["Actual_Consumption_kg"] = np.minimum(
            cleaned["Actual_Consumption_kg"], cleaned["Prepared_Quantity_kg"]
        )

    # 6. Verify Food_Waste_kg == Prepared_Quantity_kg - Actual_Consumption_kg
    expected_waste = (
        cleaned["Prepared_Quantity_kg"] - cleaned["Actual_Consumption_kg"]
    ).round(2)
    waste_mismatch_count = int(
        ((cleaned["Food_Waste_kg"] - expected_waste).abs() > 1e-6).sum()
        + cleaned["Food_Waste_kg"].isna().sum()
    )
    if waste_mismatch_count > 0:
        cleaned["Food_Waste_kg"] = expected_waste

    negative_waste_count = int((cleaned["Food_Waste_kg"] < 0).sum())
    if negative_waste_count > 0:
        cleaned = cleaned.loc[cleaned["Food_Waste_kg"] >= 0].copy()

    # 7. Preserve chronological order (stable sort by Date)
    cleaned = cleaned.sort_values("Date", kind="mergesort").reset_index(drop=True)

    missing_after = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns}

    report: dict[str, Any] = {
        "records_before": records_before,
        "records_after": len(cleaned),
        "missing_before": missing_before,
        "total_missing_before": total_missing_before,
        "missing_after": missing_after,
        "total_missing_after": int(sum(missing_after.values())),
        "full_duplicates_removed": full_duplicates,
        "date_category_duplicates_removed": date_cat_duplicates,
        "invalid_dates_removed": invalid_dates,
        "invalid_numeric_removed": invalid_numeric_count,
        "consumption_exceeded_prepared_fixed": consumption_exceeds_prep,
        "waste_mismatch_fixed": waste_mismatch_count,
        "is_chronological": bool(cleaned["Date"].is_monotonic_increasing),
        "date_min": cleaned["Date"].min().strftime("%Y-%m-%d"),
        "date_max": cleaned["Date"].max().strftime("%Y-%m-%d"),
    }
    return cleaned, report


def extract_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract chronological calendar features from the datetime Date column."""
    featured = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(featured["Date"]):
        featured["Date"] = pd.to_datetime(featured["Date"])

    featured["Month"] = featured["Date"].dt.month.astype(int)
    featured["Day"] = featured["Date"].dt.day.astype(int)
    featured["Day_of_Week_Num"] = featured["Date"].dt.day_of_week.astype(int)
    featured["Is_Weekend"] = (featured["Day_of_Week_Num"] >= 5).astype(int)
    return featured


def encode_food_category(
    df: pd.DataFrame,
    encoder: OneHotEncoder | None = None,
) -> tuple[pd.DataFrame, OneHotEncoder, list[str]]:
    """One-hot encode Food_Category into numeric indicator columns."""
    encoded_df = df.copy()
    if encoder is None:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=int)
        encoded_matrix = encoder.fit_transform(encoded_df[["Food_Category"]])
    else:
        encoded_matrix = encoder.transform(encoded_df[["Food_Category"]])

    encoded_cols = [
        f"Food_Category_{cat}" for cat in encoder.categories_[0]
    ]
    encoded_part = pd.DataFrame(
        encoded_matrix, columns=encoded_cols, index=encoded_df.index
    )
    encoded_df = pd.concat([encoded_df, encoded_part], axis=1)
    return encoded_df, encoder, encoded_cols


def prepare_features_and_target(
    df: pd.DataFrame,
    encoder: OneHotEncoder | None = None,
) -> tuple[pd.DataFrame, pd.Series, OneHotEncoder, pd.DataFrame]:
    """Build leak-free feature matrix X and target series y in chronological order."""
    featured = extract_date_features(df)
    featured, fitted_encoder, encoded_cols = encode_food_category(featured, encoder=encoder)

    feature_cols = [*MODEL_NUMERIC_FEATURES, *encoded_cols]

    # Guard against data leakage
    leaked = LEAKAGE_COLUMNS.intersection(feature_cols)
    if leaked:
        raise RuntimeError(f"Leakage columns detected in features: {leaked}")

    X = featured[feature_cols].copy()
    y = featured[TARGET_COLUMN].copy()
    return X, y, fitted_encoder, featured


def run_preprocessing(
    input_path: str | Path = RAW_DATA_PATH,
    output_path: str | Path = CLEANED_DATA_PATH,
) -> dict[str, Any]:
    """Execute the full preprocessing pipeline and save the cleaned dataset."""
    raw_df = load_dataset(input_path)
    cleaned_df, report = clean_and_validate_data(raw_df)
    X, y, encoder, full_processed_df = prepare_features_and_target(cleaned_df)

    # Save cleaned dataset with date-derived and encoded columns (Date formatted as YYYY-MM-DD)
    save_df = full_processed_df.copy()
    save_df["Date"] = save_df["Date"].dt.strftime("%Y-%m-%d")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_df.to_csv(out_path, index=False)

    return {
        "cleaned_df": save_df,
        "X": X,
        "y": y,
        "encoder": encoder,
        "report": report,
        "feature_names": list(X.columns),
        "target_name": TARGET_COLUMN,
        "output_path": str(out_path),
    }


def _print_summary(result: dict[str, Any]) -> None:
    report = result["report"]
    X: pd.DataFrame = result["X"]
    y: pd.Series = result["y"]

    print("=== AI-Based Food Waste Predictor: Preprocessing Summary ===")
    print(f"Records before cleaning: {report['records_before']}")
    print(f"Records after cleaning:  {report['records_after']}")
    print(f"Chronological order:     {report['is_chronological']} ({report['date_min']} to {report['date_max']})")

    print("\nMissing value counts (before cleaning):")
    for col, count in report["missing_before"].items():
        print(f"  {col}: {count}")
    print(f"Total missing before: {report['total_missing_before']}")
    print(f"Total missing after:  {report['total_missing_after']}")

    print("\nDuplicate & validity checks:")
    print(f"  Full-row duplicates removed:             {report['full_duplicates_removed']}")
    print(f"  (Date, Food_Category) duplicates removed:{report['date_category_duplicates_removed']}")
    print(f"  Invalid dates removed:                   {report['invalid_dates_removed']}")
    print(f"  Invalid/negative numeric rows removed:   {report['invalid_numeric_removed']}")
    print(f"  Actual > Prepared violations fixed:      {report['consumption_exceeded_prepared_fixed']}")
    print(f"  Food_Waste_kg mismatches fixed:          {report['waste_mismatch_fixed']}")

    print(f"\nTarget variable: {result['target_name']} (shape: {y.shape})")
    print(f"Final input features ({len(result['feature_names'])}, X shape: {X.shape}):")
    for name in result["feature_names"]:
        print(f"  - {name}")

    print(f"\nCleaned dataset saved to: {result['output_path']}")
    print("\nFirst 5 rows of input features (X):")
    print(X.head(5).to_string())
    print("\nFirst 5 values of target (y):")
    print(y.head(5).to_string())


if __name__ == "__main__":
    preprocessing_result = run_preprocessing()
    _print_summary(preprocessing_result)
