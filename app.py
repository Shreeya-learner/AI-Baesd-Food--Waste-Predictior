"""
app.py - Streamlit Web Application for AI-Based Food Waste Predictor.

Provides an interactive green/white/light-grey food management dashboard
using the existing raw/cleaned datasets, preprocessing utilities, trained
Scikit-learn pipeline (models/best_model.pkl), and evaluation outputs.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import (
    BEST_MODEL_PATH,
    COMPARISON_CHART_PATH,
    COMPARISON_CSV_PATH,
    FEATURE_COLUMNS,
    PREDICTIONS_CSV_PATH,
)
from preprocessing import (
    CLEANED_DATA_PATH,
    LEAKAGE_COLUMNS,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    clean_and_validate_data,
    extract_date_features,
)

# Theme palette: Green, White, Light-Grey (with high-contrast dark text)
PRIMARY_GREEN = "#15803d"
DARK_GREEN = "#14532d"
MEDIUM_GREEN = "#22c55e"
SOFT_GREEN = "#dcfce7"
ACCENT_TEAL = "#0d9488"
ACCENT_AMBER = "#d97706"
PREDICT_RED = "#dc2626"
PREDICT_RED_HOVER = "#b91c1c"
SLATE_TEXT = "#222222"
BODY_TEXT = "#333333"
MUTED_TEXT = "#475569"
PLACEHOLDER_TEXT = "#64748b"
LIGHT_BG = "#f8fafc"
CARD_BORDER = "#e2e8f0"
DARK_NOTICE_BG = "#1e293b"

CATEGORY_COLORS = [
    "#15803d",
    "#22c55e",
    "#0d9488",
    "#65a30d",
    "#4ade80",
    "#166534",
]

PAGES = [
    "Dashboard",
    "Dataset",
    "Data Preprocessing",
    "Model Performance",
    "Food Demand Prediction",
    "Analytics",
    "Download Report",
]


def apply_custom_theme() -> None:
    """Apply a clean green, white, and light-grey CSS theme with high-contrast text."""
    st.markdown(
        f"""
        <style>
            /* 1. Main light background & header */
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {{
                background-color: {LIGHT_BG} !important;
                color: {SLATE_TEXT} !important;
            }}
            header[data-testid="stHeader"] {{
                background-color: {LIGHT_BG} !important;
                color: {SLATE_TEXT} !important;
            }}
            header[data-testid="stHeader"] * {{
                color: {SLATE_TEXT} !important;
            }}

            /* 2. Dark readable headings, normal text, captions, and widget labels */
            [data-testid="stMain"] h1,
            [data-testid="stMain"] h2,
            [data-testid="stMain"] h3,
            [data-testid="stMain"] h4,
            [data-testid="stMain"] h5,
            [data-testid="stMain"] h6 {{
                color: {SLATE_TEXT} !important;
            }}
            [data-testid="stMain"] p,
            [data-testid="stMain"] li,
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] {{
                color: {BODY_TEXT} !important;
            }}
            [data-testid="stCaptionContainer"],
            [data-testid="stCaptionContainer"] p {{
                color: {BODY_TEXT} !important;
                opacity: 1 !important;
            }}
            label,
            [data-testid="stWidgetLabel"],
            [data-testid="stWidgetLabel"] p,
            [data-testid="stWidgetLabel"] span {{
                color: {SLATE_TEXT} !important;
                font-weight: 600 !important;
            }}

            /* 3. Sidebar light surface with dark readable text */
            section[data-testid="stSidebar"] {{
                background-color: #ffffff !important;
                border-right: 1px solid {CARD_BORDER};
                color: {SLATE_TEXT} !important;
            }}
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
            section[data-testid="stSidebar"] div[role="radiogroup"] label,
            section[data-testid="stSidebar"] div[role="radiogroup"] p {{
                color: {SLATE_TEXT} !important;
            }}
            section[data-testid="stSidebar"] h2 {{
                color: {DARK_GREEN} !important;
            }}

            /* 8. Keep the dark Data Notice box in sidebar with crisp white text */
            section[data-testid="stSidebar"] [data-testid="stAlert"],
            section[data-testid="stSidebar"] [data-testid="stNotification"] {{
                background-color: {DARK_NOTICE_BG} !important;
                border: 1px solid #334155 !important;
                border-radius: 10px !important;
                color: #ffffff !important;
            }}
            section[data-testid="stSidebar"] [data-testid="stAlert"] *,
            section[data-testid="stSidebar"] [data-testid="stAlert"] p,
            section[data-testid="stSidebar"] [data-testid="stAlert"] span,
            section[data-testid="stSidebar"] [data-testid="stAlert"] div,
            section[data-testid="stSidebar"] [data-testid="stNotification"] *,
            section[data-testid="stSidebar"] [data-testid="stNotification"] p,
            section[data-testid="stSidebar"] [data-testid="stNotification"] span {{
                color: #ffffff !important;
            }}

            /* 7. Keep the green hero banner with white text */
            .hero-banner {{
                background: linear-gradient(135deg, {DARK_GREEN} 0%, {PRIMARY_GREEN} 100%) !important;
                padding: 1.35rem 1.75rem;
                border-radius: 12px;
                color: #ffffff !important;
                margin-bottom: 1.25rem;
                box-shadow: 0 2px 8px rgba(20, 83, 45, 0.12);
            }}
            .hero-banner h1 {{
                margin: 0;
                font-size: 1.75rem;
                font-weight: 700;
                color: #ffffff !important;
            }}
            .hero-banner p {{
                margin: 0.35rem 0 0 0;
                font-size: 0.95rem;
                color: #ecfdf5 !important;
            }}

            /* KPI Cards & Badges */
            .kpi-card {{
                background-color: #ffffff;
                border: 1px solid {CARD_BORDER};
                border-top: 4px solid {PRIMARY_GREEN};
                border-radius: 10px;
                padding: 1rem 1.15rem;
                box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
                height: 100%;
            }}
            .kpi-label {{
                font-size: 0.82rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: {MUTED_TEXT} !important;
                margin-bottom: 0.35rem;
            }}
            .kpi-value {{
                font-size: 1.65rem;
                font-weight: 700;
                color: {DARK_GREEN} !important;
                line-height: 1.2;
            }}
            .kpi-sub {{
                font-size: 0.82rem;
                color: {BODY_TEXT} !important;
                margin-top: 0.35rem;
            }}
            .section-card {{
                background-color: #ffffff;
                border: 1px solid {CARD_BORDER};
                border-radius: 10px;
                padding: 1.1rem 1.25rem;
                margin-bottom: 1rem;
            }}
            .best-badge {{
                display: inline-block;
                background-color: {SOFT_GREEN};
                color: {DARK_GREEN} !important;
                border: 1px solid #86efac;
                border-radius: 999px;
                padding: 0.25rem 0.75rem;
                font-size: 0.85rem;
                font-weight: 600;
            }}

            /* Form, Expander, Tabs */
            div[data-testid="stForm"] {{
                background-color: #ffffff !important;
                border: 1px solid {CARD_BORDER} !important;
                border-radius: 10px !important;
                padding: 1rem 1.25rem !important;
            }}
            div[data-testid="stExpander"] {{
                background-color: #ffffff !important;
                border: 1px solid {CARD_BORDER} !important;
                border-radius: 10px !important;
            }}
            div[data-testid="stExpander"] summary,
            div[data-testid="stExpander"] summary p {{
                color: {SLATE_TEXT} !important;
                font-weight: 600 !important;
            }}
            button[data-baseweb="tab"] {{
                color: {BODY_TEXT} !important;
            }}
            button[data-baseweb="tab"][aria-selected="true"] {{
                color: {PRIMARY_GREEN} !important;
                font-weight: 700 !important;
            }}

            /* 4. Dropdowns (selectbox & multiselect) labels, selected values, and menus */
            div[data-baseweb="select"] > div {{
                background-color: #ffffff !important;
                border: 1px solid #cbd5e1 !important;
                color: {SLATE_TEXT} !important;
            }}
            div[data-baseweb="select"] span,
            div[data-baseweb="select"] div,
            div[data-baseweb="select"] input {{
                color: {SLATE_TEXT} !important;
                -webkit-text-fill-color: {SLATE_TEXT} !important;
            }}
            div[data-baseweb="select"] svg {{
                fill: {SLATE_TEXT} !important;
                color: {SLATE_TEXT} !important;
            }}
            div[data-baseweb="popover"],
            ul[data-baseweb="menu"],
            div[role="listbox"] {{
                background-color: #ffffff !important;
                color: {SLATE_TEXT} !important;
                border: 1px solid {CARD_BORDER} !important;
            }}
            li[role="option"] {{
                background-color: #ffffff !important;
                color: {SLATE_TEXT} !important;
            }}
            li[role="option"]:hover,
            li[role="option"][aria-selected="true"] {{
                background-color: {SOFT_GREEN} !important;
                color: {DARK_GREEN} !important;
            }}
            span[data-baseweb="tag"] {{
                background-color: {SOFT_GREEN} !important;
                color: {DARK_GREEN} !important;
                border: 1px solid #86efac !important;
            }}
            span[data-baseweb="tag"] span,
            span[data-baseweb="tag"] svg {{
                color: {DARK_GREEN} !important;
                fill: {DARK_GREEN} !important;
            }}

            /* 5 & 6. Number input, date input, text input & readable placeholders */
            div[data-baseweb="input"],
            div[data-baseweb="base-input"] {{
                background-color: #ffffff !important;
                border: 1px solid #cbd5e1 !important;
                color: {SLATE_TEXT} !important;
            }}
            div[data-baseweb="input"] input,
            div[data-baseweb="base-input"] input,
            input[type="number"],
            input[type="text"],
            textarea {{
                background-color: #ffffff !important;
                color: {SLATE_TEXT} !important;
                -webkit-text-fill-color: {SLATE_TEXT} !important;
                caret-color: {SLATE_TEXT} !important;
            }}
            input::placeholder,
            textarea::placeholder {{
                color: {PLACEHOLDER_TEXT} !important;
                -webkit-text-fill-color: {PLACEHOLDER_TEXT} !important;
                opacity: 1 !important;
            }}
            div[data-testid="stNumberInput"] button {{
                background-color: #f1f5f9 !important;
                color: {SLATE_TEXT} !important;
                border-left: 1px solid #cbd5e1 !important;
            }}
            div[data-testid="stNumberInput"] button svg {{
                fill: {SLATE_TEXT} !important;
                color: {SLATE_TEXT} !important;
            }}
            div[data-baseweb="calendar"],
            div[data-baseweb="datepicker"],
            div[data-baseweb="calendar"] * {{
                background-color: #ffffff !important;
                color: {SLATE_TEXT} !important;
            }}
            div[data-testid="stSlider"] [data-testid="stTickBarMin"],
            div[data-testid="stSlider"] [data-testid="stTickBarMax"],
            div[data-testid="stSlider"] [data-testid="stThumbValue"] {{
                color: {SLATE_TEXT} !important;
            }}

            /* Main-area alerts readability */
            [data-testid="stMain"] [data-testid="stAlert"] p,
            [data-testid="stMain"] [data-testid="stAlert"] span {{
                color: {SLATE_TEXT} !important;
            }}

            /* Green action & download buttons */
            div.stButton > button,
            div.stDownloadButton > button {{
                background-color: {PRIMARY_GREEN} !important;
                color: #ffffff !important;
                border: none !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
            }}
            div.stButton > button *,
            div.stDownloadButton > button * {{
                color: #ffffff !important;
            }}
            div.stButton > button:hover,
            div.stDownloadButton > button:hover {{
                background-color: {DARK_GREEN} !important;
                color: #ffffff !important;
            }}

            /* 9. Keep the red Predict Food Requirement button */
            div[data-testid="stFormSubmitButton"] button,
            button[kind="primaryFormSubmit"] {{
                background-color: {PREDICT_RED} !important;
                color: #ffffff !important;
                border: none !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
            }}
            div[data-testid="stFormSubmitButton"] button *,
            button[kind="primaryFormSubmit"] * {{
                color: #ffffff !important;
            }}
            div[data-testid="stFormSubmitButton"] button:hover,
            button[kind="primaryFormSubmit"]:hover {{
                background-color: {PREDICT_RED_HOVER} !important;
                color: #ffffff !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render a consistent green banner header for the active page."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a clean white KPI card with a green top accent."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent green/white/light-grey styling to Plotly figures."""
    fig.update_layout(
        title=title if title else fig.layout.title.text,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color=SLATE_TEXT, family="sans-serif"),
        margin=dict(l=24, r=24, t=48, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=CARD_BORDER)
    fig.update_yaxes(gridcolor="#f1f5f9", linecolor=CARD_BORDER)
    return fig


@st.cache_data(show_spinner=False)
def load_csv_cached(file_path: str, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    """Load an existing CSV file safely with caching."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    df = pd.read_csv(path)
    for col in parse_dates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


@st.cache_resource(show_spinner=False)
def load_trained_model(model_path: str = str(BEST_MODEL_PATH)) -> Any:
    """Load the saved Scikit-learn pipeline from disk using joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{path}'. Please ensure model.py has been executed."
        )
    return joblib.load(path)


def build_prediction_input(
    selected_date: dt.date,
    food_category: str,
    number_of_customers: int,
    previous_day_consumption: float,
) -> pd.DataFrame:
    """Construct an input DataFrame matching the exact pipeline schema in model.py."""
    raw_row = pd.DataFrame(
        [
            {
                "Date": pd.Timestamp(selected_date),
                "Food_Category": str(food_category),
                "Number_of_Customers": int(number_of_customers),
                "Previous_Day_Consumption": float(previous_day_consumption),
            }
        ]
    )
    featured_row = extract_date_features(raw_row)
    model_input = featured_row[FEATURE_COLUMNS].copy()

    leaked = LEAKAGE_COLUMNS.intersection(model_input.columns)
    if leaked:
        raise RuntimeError(f"Leakage columns detected in prediction input: {sorted(leaked)}")
    return model_input


def predict_consumption(
    model_pipeline: Any,
    selected_date: dt.date,
    food_category: str,
    number_of_customers: int,
    previous_day_consumption: float,
) -> tuple[float, pd.DataFrame]:
    """Run inference using the loaded pipeline and return predicted kg + input features."""
    model_input = build_prediction_input(
        selected_date=selected_date,
        food_category=food_category,
        number_of_customers=number_of_customers,
        previous_day_consumption=previous_day_consumption,
    )
    predicted_val = float(model_pipeline.predict(model_input)[0])
    predicted_val = max(0.0, round(predicted_val, 2))
    return predicted_val, model_input


def compute_daily_customer_totals(df: pd.DataFrame) -> tuple[int, float]:
    """Compute unique daily total customers and daily average without 6x category duplication."""
    daily_cust = df.groupby("Date", as_index=False)["Number_of_Customers"].first()
    return int(daily_cust["Number_of_Customers"].sum()), float(daily_cust["Number_of_Customers"].mean())


def build_summary_report_df(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate category and weekday/weekend summary metrics for reporting."""
    work = df.copy()
    work["Period_Type"] = work["Is_Weekend"].map({1: "Weekend", 0: "Weekday"})
    summary = (
        work.groupby(["Food_Category", "Period_Type"], as_index=False)
        .agg(
            Records=("Date", "count"),
            Avg_Customers=("Number_of_Customers", "mean"),
            Total_Prepared_kg=("Prepared_Quantity_kg", "sum"),
            Total_Actual_Consumption_kg=("Actual_Consumption_kg", "sum"),
            Total_Food_Waste_kg=("Food_Waste_kg", "sum"),
            Avg_Food_Waste_kg=("Food_Waste_kg", "mean"),
        )
        .round(2)
    )
    summary["Waste_Percentage"] = (
        (summary["Total_Food_Waste_kg"] / summary["Total_Prepared_kg"]) * 100
    ).round(2)
    return summary


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------

def render_dashboard_page(cleaned_df: pd.DataFrame) -> None:
    render_hero(
        "AI-Based Food Waste Predictor Dashboard",
        "Operational overview computed from the cleaned historical synthetic demonstration dataset.",
    )

    total_customers, avg_daily_customers = compute_daily_customer_totals(cleaned_df)
    total_prepared = float(cleaned_df["Prepared_Quantity_kg"].sum())
    total_consumed = float(cleaned_df["Actual_Consumption_kg"].sum())
    total_waste = float(cleaned_df["Food_Waste_kg"].sum())

    utilization_pct = (total_consumed / total_prepared * 100) if total_prepared > 0 else 0.0
    waste_pct = (total_waste / total_prepared * 100) if total_prepared > 0 else 0.0
    unique_days = int(cleaned_df["Date"].nunique())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Customer Count",
            f"{total_customers:,}",
            f"Across {unique_days} days (~{avg_daily_customers:.1f}/day avg)",
        )
    with c2:
        render_kpi_card(
            "Total Prepared Food",
            f"{total_prepared:,.2f} kg",
            f"Across {len(cleaned_df):,} meal-category records",
        )
    with c3:
        render_kpi_card(
            "Actual Consumption",
            f"{total_consumed:,.2f} kg",
            f"{utilization_pct:.1f}% of prepared quantity consumed",
        )
    with c4:
        render_kpi_card(
            "Total Food Waste",
            f"{total_waste:,.2f} kg",
            f"{waste_pct:.1f}% waste rate across period",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        cat_summary = (
            cleaned_df.groupby("Food_Category", as_index=False)
            .agg(
                Records=("Date", "count"),
                Prepared_kg=("Prepared_Quantity_kg", "sum"),
                Consumed_kg=("Actual_Consumption_kg", "sum"),
                Waste_kg=("Food_Waste_kg", "sum"),
            )
            .sort_values("Consumed_kg", ascending=False)
        )
        fig_cat = px.bar(
            cat_summary,
            x="Food_Category",
            y=["Consumed_kg", "Waste_kg"],
            barmode="stack",
            color_discrete_map={"Consumed_kg": PRIMARY_GREEN, "Waste_kg": "#86efac"},
            labels={"value": "Quantity (kg)", "variable": "Metric", "Food_Category": "Food Category"},
        )
        fig_cat = style_plotly_fig(fig_cat, "Food Category Consumption vs. Waste (kg)")
        st.plotly_chart(fig_cat, width="stretch")

    with col_right:
        fig_dist = px.pie(
            cat_summary,
            names="Food_Category",
            values="Records",
            hole=0.45,
            color_discrete_sequence=CATEGORY_COLORS,
        )
        fig_dist = style_plotly_fig(fig_dist, "Food Category Record Distribution")
        fig_dist.update_traces(textposition="inside", textinfo="label+percent")
        st.plotly_chart(fig_dist, width="stretch")

    # Weekday vs Weekend section
    st.subheader("Weekday vs. Weekend Performance")
    work = cleaned_df.copy()
    work["Day_Type"] = work["Is_Weekend"].map({0: "Weekday", 1: "Weekend"})

    daily_by_type = (
        work.groupby(["Date", "Day_Type"], as_index=False)
        .agg(
            Customers=("Number_of_Customers", "first"),
            Prepared_kg=("Prepared_Quantity_kg", "sum"),
            Consumed_kg=("Actual_Consumption_kg", "sum"),
            Waste_kg=("Food_Waste_kg", "sum"),
        )
    )
    wk_summary = (
        daily_by_type.groupby("Day_Type", as_index=False)
        .agg(
            Days=("Date", "count"),
            Avg_Daily_Customers=("Customers", "mean"),
            Avg_Daily_Prepared_kg=("Prepared_kg", "mean"),
            Avg_Daily_Consumed_kg=("Consumed_kg", "mean"),
            Avg_Daily_Waste_kg=("Waste_kg", "mean"),
        )
        .round(2)
    )

    w1, w2 = st.columns([1.1, 1.4])
    with w1:
        st.dataframe(wk_summary, width="stretch", hide_index=True)
        st.caption(
            "Note: Figures reflect synthetic historical demonstration data in data/cleaned_food_consumption.csv."
        )
    with w2:
        melted = wk_summary.melt(
            id_vars="Day_Type",
            value_vars=["Avg_Daily_Prepared_kg", "Avg_Daily_Consumed_kg", "Avg_Daily_Waste_kg"],
            var_name="Metric",
            value_name="Daily_Avg_kg",
        )
        fig_wk = px.bar(
            melted,
            x="Day_Type",
            y="Daily_Avg_kg",
            color="Metric",
            barmode="group",
            color_discrete_map={
                "Avg_Daily_Prepared_kg": "#94a3b8",
                "Avg_Daily_Consumed_kg": PRIMARY_GREEN,
                "Avg_Daily_Waste_kg": "#4ade80",
            },
            labels={"Day_Type": "Day Type", "Daily_Avg_kg": "Daily Average (kg)"},
        )
        fig_wk = style_plotly_fig(fig_wk, "Average Daily Food Quantities: Weekday vs. Weekend")
        st.plotly_chart(fig_wk, width="stretch")


def render_dataset_page(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    render_hero(
        "Dataset Explorer",
        "Inspect, filter, search, and export the original and cleaned food consumption CSV datasets.",
    )

    with st.expander("Filter & Search Controls", expanded=True):
        f1, f2, f3 = st.columns([1.2, 1.2, 1.4])
        categories = sorted(raw_df["Food_Category"].dropna().unique().tolist())
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        available_days = [d for d in days if d in raw_df["Day_of_Week"].unique()]

        with f1:
            selected_cats = st.multiselect("Food Category", categories, default=categories)
        with f2:
            selected_days = st.multiselect("Day of Week", available_days, default=available_days)
        with f3:
            search_query = st.text_input(
                "Text Search (any column)",
                placeholder="e.g. Rice, Saturday, 2026-08...",
            ).strip()

        min_date = raw_df["Date"].min().date()
        max_date = raw_df["Date"].max().date()
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
        filtered = df.copy()
        if selected_cats:
            filtered = filtered[filtered["Food_Category"].isin(selected_cats)]
        else:
            filtered = filtered.iloc[0:0]
        if selected_days:
            filtered = filtered[filtered["Day_of_Week"].isin(selected_days)]
        else:
            filtered = filtered.iloc[0:0]
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
            filtered = filtered[(filtered["Date"] >= start_d) & (filtered["Date"] <= end_d)]
        if search_query:
            mask = filtered.astype(str).apply(
                lambda col: col.str.contains(search_query, case=False, na=False)
            ).any(axis=1)
            filtered = filtered[mask]
        out = filtered.copy()
        out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
        return out

    tab_orig, tab_clean = st.tabs(["Original Dataset (food_consumption.csv)", "Cleaned Dataset (cleaned_food_consumption.csv)"])

    with tab_orig:
        filtered_raw = apply_filters(raw_df)
        st.write(f"Showing **{len(filtered_raw)}** of **{len(raw_df)}** original records.")
        st.dataframe(filtered_raw, width="stretch", height=420, hide_index=True)
        st.download_button(
            label="Download Filtered Original Dataset (CSV)",
            data=filtered_raw.to_csv(index=False).encode("utf-8"),
            file_name="filtered_food_consumption.csv",
            mime="text/csv",
        )

    with tab_clean:
        filtered_clean = apply_filters(cleaned_df)
        st.write(f"Showing **{len(filtered_clean)}** of **{len(cleaned_df)}** cleaned records.")
        st.dataframe(filtered_clean, width="stretch", height=420, hide_index=True)
        st.download_button(
            label="Download Filtered Cleaned Dataset (CSV)",
            data=filtered_clean.to_csv(index=False).encode("utf-8"),
            file_name="filtered_cleaned_food_consumption.csv",
            mime="text/csv",
        )


def render_preprocessing_page(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    render_hero(
        "Data Preprocessing & Quality Audit",
        "Validation checks, feature engineering summary, and data leakage safeguards from preprocessing.py.",
    )

    # Run validation in-memory (read-only) to audit raw_df without overwriting files
    _, audit_report = clean_and_validate_data(raw_df)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Records Before Cleaning", f"{audit_report['records_before']:,}")
    with k2:
        render_kpi_card("Records After Cleaning", f"{audit_report['records_after']:,}")
    with k3:
        render_kpi_card(
            "Missing Values (Before / After)",
            f"{audit_report['total_missing_before']} / {audit_report['total_missing_after']}",
        )
    with k4:
        total_dups = (
            audit_report["full_duplicates_removed"]
            + audit_report["date_category_duplicates_removed"]
        )
        render_kpi_card("Duplicate Records Found", f"{total_dups}")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Missing Value Counts by Column")
        missing_df = pd.DataFrame(
            {
                "Column": list(audit_report["missing_before"].keys()),
                "Missing_Before": list(audit_report["missing_before"].values()),
                "Missing_After": [
                    audit_report["missing_after"].get(col, 0)
                    for col in audit_report["missing_before"].keys()
                ],
            }
        )
        st.dataframe(missing_df, width="stretch", hide_index=True)

    with col_b:
        st.subheader("Data Integrity & Consistency Checks")
        checks_df = pd.DataFrame(
            [
                {"Check": "Full-row duplicates removed", "Count": audit_report["full_duplicates_removed"]},
                {"Check": "(Date, Food_Category) duplicates removed", "Count": audit_report["date_category_duplicates_removed"]},
                {"Check": "Invalid dates removed", "Count": audit_report["invalid_dates_removed"]},
                {"Check": "Invalid / negative numeric rows removed", "Count": audit_report["invalid_numeric_removed"]},
                {"Check": "Actual_Consumption_kg > Prepared_Quantity_kg fixed", "Count": audit_report["consumption_exceeded_prepared_fixed"]},
                {"Check": "Food_Waste_kg mismatches fixed", "Count": audit_report["waste_mismatch_fixed"]},
                {"Check": "Chronological Date Ordering", "Count": "Valid" if audit_report["is_chronological"] else "Invalid"},
            ]
        )
        st.dataframe(checks_df, width="stretch", hide_index=True)

    st.subheader("Preprocessing Operations Explained")
    st.markdown(
        f"""
        1. **Dataset Loading & Schema Validation:** Reads `data/food_consumption.csv` and verifies all 8 expected columns.
        2. **Missing & Duplicate Handling:** Drops rows missing core keys (`Date`, `Food_Category`, `Actual_Consumption_kg`), median-imputes numeric predictors within category if missing, and removes exact and `(Date, Food_Category)` duplicate rows.
        3. **Datetime Conversion & Chronological Sort:** Parses `Date` into `datetime64` and stably sorts records chronologically (`{audit_report['date_min']}` to `{audit_report['date_max']}`).
        4. **Numeric & Conservation Verification:** Filters non-positive customer counts or negative quantities, ensures `Actual_Consumption_kg <= Prepared_Quantity_kg`, and verifies `Food_Waste_kg = Prepared_Quantity_kg - Actual_Consumption_kg`.
        5. **Feature Engineering & Leakage Guard:** Extracts `Month`, `Day`, `Day_of_Week_Num`, and `Is_Weekend`, encodes `Food_Category`, sets `{TARGET_COLUMN}` as target, and strictly excludes leakage columns (`{", ".join(sorted(LEAKAGE_COLUMNS))}`) from model input features (`{", ".join(FEATURE_COLUMNS)}`).
        """
    )

    st.subheader("Cleaned Dataset Preview")
    preview = cleaned_df.copy()
    preview["Date"] = preview["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(preview.head(20), width="stretch", hide_index=True)


def render_model_performance_page(
    comparison_df: pd.DataFrame,
    preds_df: pd.DataFrame,
) -> None:
    render_hero(
        "Machine Learning Model Performance",
        "Evaluation of Linear Regression, Decision Tree Regressor, and Random Forest Regressor on the 20% chronological test split.",
    )

    best_row = comparison_df[comparison_df["Selected_Best"] == True].iloc[0]
    best_model_name = str(best_row["Model"])

    st.markdown(
        f'<span class="best-badge">Selected Best Model: {best_model_name}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Best Model MAE", f"{best_row['MAE']:.4f} kg", "Test set mean absolute error")
    with m2:
        render_kpi_card("Best Model RMSE", f"{best_row['RMSE']:.4f} kg", "Test set root mean squared error")
    with m3:
        render_kpi_card("Best Model R² Score", f"{best_row['R2_Score']:.4f}", "Test set variance explained")
    with m4:
        render_kpi_card("Validation RMSE (CV)", f"{best_row['Val_RMSE']:.4f} kg", "5-fold TimeSeriesSplit on train")

    st.subheader("Model Comparison Metrics")
    display_cols = [
        "Model",
        "MAE",
        "MSE",
        "RMSE",
        "R2_Score",
        "Val_MAE",
        "Val_RMSE",
        "Val_R2_Score",
        "Selected_Best",
    ]
    st.dataframe(comparison_df[display_cols], width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_err = px.bar(
            comparison_df,
            x="Model",
            y=["MAE", "RMSE"],
            barmode="group",
            color_discrete_map={"MAE": MEDIUM_GREEN, "RMSE": DARK_GREEN},
            labels={"value": "Error (kg)", "variable": "Metric"},
        )
        fig_err = style_plotly_fig(fig_err, "Test Error Comparison: MAE & RMSE (Lower is Better)")
        st.plotly_chart(fig_err, width="stretch")

    with c2:
        fig_r2 = px.bar(
            comparison_df,
            x="Model",
            y="R2_Score",
            color="Model",
            color_discrete_sequence=["#64748b", "#86efac", PRIMARY_GREEN],
            text_auto=".4f",
            labels={"R2_Score": "R² Score"},
        )
        fig_r2 = style_plotly_fig(fig_r2, "Test R² Score Comparison (Higher is Better)")
        fig_r2.update_layout(showlegend=False, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_r2, width="stretch")

    st.subheader("Saved Training Evaluation Plot (outputs/model_comparison.png)")
    chart_file = Path(COMPARISON_CHART_PATH)
    if chart_file.exists():
        st.image(str(chart_file), width="stretch", caption="Generated by model.py during training evaluation.")
    else:
        st.warning(f"Comparison image not found at {chart_file}.")

    st.subheader("Actual vs. Predicted Consumption (Chronological Test Set)")
    cats = ["All Categories"] + sorted(preds_df["Food_Category"].unique().tolist())
    selected_cat = st.selectbox("Filter Actual vs. Predicted by Food Category", cats)

    filtered_preds = preds_df if selected_cat == "All Categories" else preds_df[preds_df["Food_Category"] == selected_cat]

    p1, p2 = st.columns(2)
    with p1:
        if selected_cat == "All Categories":
            trend_df = (
                filtered_preds.groupby("Date", as_index=False)[
                    ["Actual_Consumption_kg", "Predicted_Consumption_kg"]
                ]
                .sum()
            )
            title_line = "Daily Total Actual vs. Predicted Consumption (kg)"
        else:
            trend_df = filtered_preds.copy()
            title_line = f"{selected_cat}: Actual vs. Predicted Consumption (kg)"

        fig_line = go.Figure()
        fig_line.add_trace(
            go.Scatter(
                x=trend_df["Date"],
                y=trend_df["Actual_Consumption_kg"],
                mode="lines+markers",
                name="Actual",
                line=dict(color=DARK_GREEN, width=2),
            )
        )
        fig_line.add_trace(
            go.Scatter(
                x=trend_df["Date"],
                y=trend_df["Predicted_Consumption_kg"],
                mode="lines+markers",
                name="Predicted",
                line=dict(color=MEDIUM_GREEN, width=2, dash="dash"),
            )
        )
        fig_line = style_plotly_fig(fig_line, title_line)
        fig_line.update_xaxes(title_text="Date")
        fig_line.update_yaxes(title_text="Consumption (kg)")
        st.plotly_chart(fig_line, width="stretch")

    with p2:
        fig_scatter = px.scatter(
            filtered_preds,
            x="Actual_Consumption_kg",
            y="Predicted_Consumption_kg",
            color="Food_Category",
            color_discrete_sequence=CATEGORY_COLORS,
            hover_data=["Date", "Number_of_Customers", "Absolute_Error_kg"],
            labels={
                "Actual_Consumption_kg": "Actual Consumption (kg)",
                "Predicted_Consumption_kg": "Predicted Consumption (kg)",
            },
        )
        min_v = float(min(filtered_preds["Actual_Consumption_kg"].min(), filtered_preds["Predicted_Consumption_kg"].min()))
        max_v = float(max(filtered_preds["Actual_Consumption_kg"].max(), filtered_preds["Predicted_Consumption_kg"].max()))
        fig_scatter.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#64748b", dash="dot"),
            )
        )
        fig_scatter = style_plotly_fig(fig_scatter, "Actual vs. Predicted Parity Plot")
        st.plotly_chart(fig_scatter, width="stretch")


def render_prediction_page(cleaned_df: pd.DataFrame) -> None:
    render_hero(
        "Food Demand Prediction",
        "Forecast expected food consumption using the saved Random Forest pipeline (models/best_model.pkl).",
    )

    categories = sorted(cleaned_df["Food_Category"].unique().tolist())
    cat_stats = (
        cleaned_df.groupby("Food_Category")["Actual_Consumption_kg"]
        .agg(
            mean="mean",
            p90=lambda s: s.quantile(0.90),
            max="max",
        )
        .to_dict(orient="index")
    )
    avg_customers_default = int(round(cleaned_df.groupby("Date")["Number_of_Customers"].first().mean()))
    default_date = cleaned_df["Date"].max().date() + dt.timedelta(days=1)

    with st.form("prediction_form"):
        st.subheader("Enter Service & Historical Parameters")
        col1, col2 = st.columns(2)
        with col1:
            food_category = st.selectbox("Food Category", categories)
            number_of_customers = st.number_input(
                "Number of Customers",
                min_value=1,
                max_value=5000,
                value=avg_customers_default,
                step=5,
            )
            safety_margin_pct = st.slider(
                "Recommended Preparation Safety Margin (%)",
                min_value=0,
                max_value=30,
                value=10,
                step=1,
                help="Configurable buffer added on top of predicted demand to estimate recommended preparation quantity.",
            )
        with col2:
            selected_date = st.date_input("Date", value=default_date)
            default_prev = round(float(cat_stats[food_category]["mean"]), 2)
            previous_day_consumption = st.number_input(
                "Previous Day Consumption (kg)",
                min_value=0.0,
                max_value=2000.0,
                value=default_prev,
                step=1.0,
                format="%.2f",
            )

        submitted = st.form_submit_button("Predict Food Requirement", type="primary")

    if submitted:
        try:
            model_pipeline = load_trained_model(str(BEST_MODEL_PATH))
            predicted_kg, model_input_df = predict_consumption(
                model_pipeline=model_pipeline,
                selected_date=selected_date,
                food_category=food_category,
                number_of_customers=int(number_of_customers),
                previous_day_consumption=float(previous_day_consumption),
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        recommended_prep_kg = round(predicted_kg * (1.0 + safety_margin_pct / 100.0), 2)
        buffer_kg = round(recommended_prep_kg - predicted_kg, 2)

        hist_mean = float(cat_stats[food_category]["mean"])
        hist_p90 = float(cat_stats[food_category]["p90"])
        hist_max = float(cat_stats[food_category]["max"])
        day_label = pd.Timestamp(selected_date).day_name()
        weekend_label = "Weekend" if pd.Timestamp(selected_date).day_of_week >= 5 else "Weekday"

        r1, r2, r3 = st.columns(3)
        with r1:
            render_kpi_card(
                "Predicted Consumption",
                f"{predicted_kg:.2f} kg",
                f"{food_category} on {day_label} ({weekend_label})",
            )
        with r2:
            render_kpi_card(
                "Recommended Preparation",
                f"{recommended_prep_kg:.2f} kg",
                f"Includes +{safety_margin_pct}% configurable safety margin (+{buffer_kg:.2f} kg)",
            )
        with r3:
            render_kpi_card(
                f"{food_category} Historical Avg",
                f"{hist_mean:.2f} kg",
                f"90th percentile: {hist_p90:.2f} kg | Max: {hist_max:.2f} kg",
            )

        if predicted_kg >= hist_p90:
            st.warning(
                f"Unusually high demand forecast: Predicted consumption ({predicted_kg:.2f} kg) "
                f"meets or exceeds the 90th percentile ({hist_p90:.2f} kg) for {food_category}. "
                "Verify customer count and inventory readiness before preparation."
            )
        else:
            st.success(
                f"Prediction completed: Estimated demand is {predicted_kg:.2f} kg; "
                f"recommended preparation with {safety_margin_pct}% safety margin is {recommended_prep_kg:.2f} kg."
            )

        fig_pred = go.Figure(
            data=[
                go.Bar(
                    x=["Historical Avg", "Historical 90th Pct", "Predicted Demand", "Recommended Prep"],
                    y=[hist_mean, hist_p90, predicted_kg, recommended_prep_kg],
                    marker_color=["#94a3b8", "#64748b", PRIMARY_GREEN, DARK_GREEN],
                    text=[f"{v:.2f} kg" for v in [hist_mean, hist_p90, predicted_kg, recommended_prep_kg]],
                    textposition="outside",
                )
            ]
        )
        fig_pred = style_plotly_fig(fig_pred, f"{food_category} Demand Forecast vs. Historical Benchmark")
        fig_pred.update_yaxes(title_text="Quantity (kg)", range=[0, max(hist_p90, recommended_prep_kg) * 1.2])
        st.plotly_chart(fig_pred, width="stretch")

        with st.expander("View Exact Pipeline Input Features Sent to models/best_model.pkl"):
            st.dataframe(model_input_df, width="stretch", hide_index=True)


def render_analytics_page(cleaned_df: pd.DataFrame) -> None:
    render_hero(
        "Food Consumption & Waste Analytics",
        "Category-level breakdowns, daily and weekly trends, and weekday vs. weekend comparisons.",
    )

    c1, c2 = st.columns(2)
    with c1:
        cat_agg = (
            cleaned_df.groupby("Food_Category", as_index=False)
            .agg(
                Avg_Consumption_kg=("Actual_Consumption_kg", "mean"),
                Total_Consumption_kg=("Actual_Consumption_kg", "sum"),
                Avg_Waste_kg=("Food_Waste_kg", "mean"),
                Total_Waste_kg=("Food_Waste_kg", "sum"),
                Total_Prepared_kg=("Prepared_Quantity_kg", "sum"),
            )
            .round(2)
        )
        cat_agg["Waste_Pct"] = (cat_agg["Total_Waste_kg"] / cat_agg["Total_Prepared_kg"] * 100).round(2)

        fig_box = px.box(
            cleaned_df,
            x="Food_Category",
            y="Actual_Consumption_kg",
            color="Food_Category",
            color_discrete_sequence=CATEGORY_COLORS,
            labels={"Food_Category": "Food Category", "Actual_Consumption_kg": "Consumption (kg)"},
        )
        fig_box = style_plotly_fig(fig_box, "Consumption Distribution by Food Category")
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, width="stretch")

    with c2:
        fig_waste = px.bar(
            cat_agg.sort_values("Total_Waste_kg", ascending=False),
            x="Food_Category",
            y="Total_Waste_kg",
            color="Waste_Pct",
            color_continuous_scale=["#bbf7d0", PRIMARY_GREEN, DARK_GREEN],
            text="Total_Waste_kg",
            labels={
                "Food_Category": "Food Category",
                "Total_Waste_kg": "Total Food Waste (kg)",
                "Waste_Pct": "Waste %",
            },
        )
        fig_waste = style_plotly_fig(fig_waste, "Total Food Waste & Waste Rate by Category")
        st.plotly_chart(fig_waste, width="stretch")

    # Daily and weekly trends
    daily_df = (
        cleaned_df.groupby("Date", as_index=False)
        .agg(
            Prepared_Quantity_kg=("Prepared_Quantity_kg", "sum"),
            Actual_Consumption_kg=("Actual_Consumption_kg", "sum"),
            Food_Waste_kg=("Food_Waste_kg", "sum"),
        )
    )
    weekly_df = (
        daily_df.set_index("Date")
        .resample("W")
        .sum()
        .reset_index()
    )

    t1, t2 = st.columns(2)
    with t1:
        fig_daily = px.line(
            daily_df,
            x="Date",
            y=["Actual_Consumption_kg", "Food_Waste_kg"],
            color_discrete_map={
                "Actual_Consumption_kg": PRIMARY_GREEN,
                "Food_Waste_kg": ACCENT_AMBER,
            },
            labels={"value": "Daily Total (kg)", "variable": "Metric"},
        )
        fig_daily = style_plotly_fig(fig_daily, "Daily Consumption & Waste Trend")
        st.plotly_chart(fig_daily, width="stretch")

    with t2:
        fig_weekly = px.bar(
            weekly_df,
            x="Date",
            y=["Actual_Consumption_kg", "Food_Waste_kg"],
            barmode="group",
            color_discrete_map={
                "Actual_Consumption_kg": PRIMARY_GREEN,
                "Food_Waste_kg": "#86efac",
            },
            labels={"value": "Weekly Total (kg)", "variable": "Metric", "Date": "Week Ending"},
        )
        fig_weekly = style_plotly_fig(fig_weekly, "Weekly Consumption & Waste Trend")
        st.plotly_chart(fig_weekly, width="stretch")

    # Weekday vs Weekend analysis by Food Category
    st.subheader("Weekday vs. Weekend Analysis by Category")
    work = cleaned_df.copy()
    work["Day_Type"] = work["Is_Weekend"].map({0: "Weekday", 1: "Weekend"})
    wk_cat = (
        work.groupby(["Food_Category", "Day_Type"], as_index=False)
        .agg(
            Avg_Consumption_kg=("Actual_Consumption_kg", "mean"),
            Avg_Waste_kg=("Food_Waste_kg", "mean"),
        )
        .round(2)
    )
    fig_wk_cat = px.bar(
        wk_cat,
        x="Food_Category",
        y="Avg_Consumption_kg",
        color="Day_Type",
        barmode="group",
        color_discrete_map={"Weekday": "#94a3b8", "Weekend": PRIMARY_GREEN},
        labels={"Food_Category": "Food Category", "Avg_Consumption_kg": "Avg. Consumption (kg)", "Day_Type": "Period"},
    )
    fig_wk_cat = style_plotly_fig(fig_wk_cat, "Average Daily Consumption per Category: Weekday vs. Weekend")
    st.plotly_chart(fig_wk_cat, width="stretch")


def render_download_page(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    preds_df: pd.DataFrame,
) -> None:
    render_hero(
        "Download Reports",
        "Export raw and cleaned datasets, model evaluation metrics, test predictions, and summary analytics as CSV files.",
    )

    raw_export = raw_df.copy()
    raw_export["Date"] = raw_export["Date"].dt.strftime("%Y-%m-%d")

    clean_export = cleaned_df.copy()
    clean_export["Date"] = clean_export["Date"].dt.strftime("%Y-%m-%d")

    summary_export = build_summary_report_df(cleaned_df)

    reports = [
        (
            "1. Original Historical Dataset",
            "data/food_consumption.csv",
            f"{len(raw_export):,} records | 8 columns",
            raw_export,
            "food_consumption.csv",
        ),
        (
            "2. Cleaned & Engineered Dataset",
            "data/cleaned_food_consumption.csv",
            f"{len(clean_export):,} records | {len(clean_export.columns)} columns",
            clean_export,
            "cleaned_food_consumption.csv",
        ),
        (
            "3. Model Comparison Report",
            "outputs/model_comparison.csv",
            f"{len(comparison_df)} evaluated regression models",
            comparison_df,
            "model_comparison.csv",
        ),
        (
            "4. Actual vs. Predicted Test Set Report",
            "outputs/actual_vs_predicted.csv",
            f"{len(preds_df):,} chronological test predictions",
            preds_df,
            "actual_vs_predicted.csv",
        ),
        (
            "5. Category & Weekday/Weekend Summary Report",
            "Generated dynamically from cleaned dataset",
            f"{len(summary_export)} aggregated summary rows",
            summary_export,
            "food_waste_summary_report.csv",
        ),
    ]

    for title, source, details, df_report, filename in reports:
        col_info, col_btn = st.columns([3, 1.2])
        with col_info:
            st.markdown(f"**{title}**")
            st.caption(f"Source: `{source}` — {details}")
        with col_btn:
            st.download_button(
                label=f"Download {filename}",
                data=df_report.to_csv(index=False).encode("utf-8"),
                file_name=filename,
                mime="text/csv",
                key=f"dl_{filename}",
                width="stretch",
            )
        st.divider()


def main() -> None:
    st.set_page_config(
        page_title="AI-Based Food Waste Predictor",
        page_icon="🥗",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_theme()

    with st.sidebar:
        st.markdown(
            f"<h2 style='color:{DARK_GREEN}; margin-bottom:0.25rem;'>Food Waste Predictor</h2>",
            unsafe_allow_html=True,
        )
        st.caption("Smart Kitchen Demand & Waste Analytics")
        st.divider()
        selected_page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        st.info(
            "Data notice: All figures are derived from existing synthetic demonstration CSVs and the saved Random Forest pipeline."
        )

    try:
        raw_df = load_csv_cached(str(RAW_DATA_PATH), parse_dates=("Date",))
        cleaned_df = load_csv_cached(str(CLEANED_DATA_PATH), parse_dates=("Date",))
        comparison_df = load_csv_cached(str(COMPARISON_CSV_PATH))
        preds_df = load_csv_cached(str(PREDICTIONS_CSV_PATH), parse_dates=("Date",))
    except Exception as exc:
        st.error(f"Failed to load required project artifacts: {exc}")
        st.stop()

    if selected_page == "Dashboard":
        render_dashboard_page(cleaned_df)
    elif selected_page == "Dataset":
        render_dataset_page(raw_df, cleaned_df)
    elif selected_page == "Data Preprocessing":
        render_preprocessing_page(raw_df, cleaned_df)
    elif selected_page == "Model Performance":
        render_model_performance_page(comparison_df, preds_df)
    elif selected_page == "Food Demand Prediction":
        render_prediction_page(cleaned_df)
    elif selected_page == "Analytics":
        render_analytics_page(cleaned_df)
    elif selected_page == "Download Report":
        render_download_page(raw_df, cleaned_df, comparison_df, preds_df)


if __name__ == "__main__":
    main()
