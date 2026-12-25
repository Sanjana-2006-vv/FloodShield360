
"""
FloodShield 360° - Page 6
Geographic Flood-Risk Map and Graph Analysis.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium


# ==================================================
# PROJECT PATH
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ==================================================
# IMPORTS
# ==================================================

from src.data_loader import (
    DEFAULT_DATASET_PATH,
    load_dataset,
)

from src.data_preprocessing import clean_dataset

from src.risk_map import (
    build_risk_folium_map,
    summarize_station_risk,
)

from src.ui_theme import (
    apply_theme,
    render_sidebar_brand,
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Geographic Flood Risk Map",
    page_icon="🗺️",
    layout="wide",
)

apply_theme("Geographic Risk Map", "🗺️")


# ==================================================
# CONSTANTS
# ==================================================

ALL_RISK_CATEGORIES = [
    "Low",
    "Moderate",
    "High",
    "Very High",
    "Unknown",
]

RISK_COLORS = {
    "Low": "#22C55E",
    "Moderate": "#F59E0B",
    "High": "#EF4444",
    "Very High": "#A855F7",
    "Unknown": "#94A3B8",
}

LOCATION_KEY = "geographic_location_selector_v6"
RISK_KEY = "geographic_risk_selector_v6"


# ==================================================
# RESET FILTERS
# ==================================================

def reset_filters():

    st.session_state[LOCATION_KEY] = []
    st.session_state[RISK_KEY] = ALL_RISK_CATEGORIES.copy()


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data(show_spinner=False)
def get_dataset(path):

    raw_data = load_dataset(Path(path))

    cleaned_data, _ = clean_dataset(raw_data)

    return cleaned_data


@st.cache_data(show_spinner=False)
def get_station_data(cleaned_data):

    return summarize_station_risk(cleaned_data)


# ==================================================
# INITIALIZE DATA
# ==================================================

try:

    if not DEFAULT_DATASET_PATH.exists():

        st.error(
            f"Dataset not found: {DEFAULT_DATASET_PATH}"
        )

        st.stop()

    with st.spinner("Loading geographical flood data..."):

        cleaned_df = get_dataset(
            str(DEFAULT_DATASET_PATH)
        )

        station_summary = get_station_data(cleaned_df)

except Exception as error:

    st.error(
        f"Unable to load geographical data: {error}"
    )

    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

render_sidebar_brand()


# ==================================================
# PAGE HEADER
# ==================================================

st.title("🗺️ Geographic Flood-Risk Map")

st.caption(
    "Explore monitoring locations worldwide, "
    "flood-risk categories, rainfall and river-level analysis."
)


# ==================================================
# VALIDATE SUMMARY
# ==================================================

if station_summary is None or station_summary.empty:

    st.warning(
        "No valid geographical records are available."
    )

    st.write("Dataset records:", len(cleaned_df))
    st.write("Available columns:", cleaned_df.columns.tolist())

    st.stop()


station_summary = station_summary.copy()


required_columns = [
    "Location",
    "Latitude",
    "Longitude",
    "Records",
    "Rainfall_mm",
    "River_Level",
    "River_Discharge",
    "Flood_Probability",
    "Risk_Category",
    "Flood_Probability_Percent",
]

missing_columns = [
    column
    for column in required_columns
    if column not in station_summary.columns
]

if missing_columns:

    st.error(
        f"Missing columns in station summary: {missing_columns}"
    )

    st.stop()


# ==================================================
# NORMALIZE SUMMARY
# ==================================================

station_summary["Location"] = (
    station_summary["Location"]
    .fillna("Unknown")
    .astype(str)
)

station_summary["Risk_Category"] = (
    station_summary["Risk_Category"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
)

numeric_columns = [
    "Latitude",
    "Longitude",
    "Records",
    "Rainfall_mm",
    "River_Level",
    "River_Discharge",
    "Flood_Probability",
    "Flood_Probability_Percent",
]

for column in numeric_columns:

    station_summary[column] = pd.to_numeric(
        station_summary[column],
        errors="coerce",
    )


# ==================================================
# VALIDATE GEOGRAPHICAL COORDINATES
# ==================================================

station_summary = station_summary.dropna(
    subset=[
        "Latitude",
        "Longitude",
    ]
)

station_summary = station_summary[
    station_summary["Latitude"].between(-90, 90)
    & station_summary["Longitude"].between(-180, 180)
].copy()


if station_summary.empty:

    st.warning(
        "No valid geographical coordinates were found."
    )

    st.stop()


# ==================================================
# ACTUAL RISK CATEGORY DISTRIBUTION
# ==================================================

st.divider()

st.subheader("📊 Actual Risk Category Distribution")

# Count the actual locations in each category.
risk_counts = (
    station_summary["Risk_Category"]
    .value_counts()
    .reindex(
        ALL_RISK_CATEGORIES,
        fill_value=0,
    )
)

risk_distribution = (
    risk_counts
    .rename("Number of Locations")
    .rename_axis("Risk Category")
    .reset_index()
)


# ==================================================
# RISK DISTRIBUTION GRAPH
# ==================================================

risk_chart = px.bar(
    risk_distribution,
    x="Risk Category",
    y="Number of Locations",
    color="Risk Category",
    category_orders={
        "Risk Category": ALL_RISK_CATEGORIES
    },
    color_discrete_map=RISK_COLORS,
    text="Number of Locations",
    title="Flood Risk Distribution Across All Monitoring Locations",
    template="plotly_dark",
)

risk_chart.update_traces(
    textposition="outside",
)

risk_chart.update_layout(
    xaxis_title="Risk Category",
    yaxis_title="Number of Locations",
    showlegend=False,
    xaxis={
        "categoryorder": "array",
        "categoryarray": ALL_RISK_CATEGORIES,
    },
)

st.plotly_chart(
    risk_chart,
    use_container_width=True,
)


# ==================================================
# RISK CATEGORY DETAILS
# ==================================================

with st.expander("View Risk Category Details"):

    st.subheader("Risk Category Counts")

    st.dataframe(
        risk_distribution,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Location-wise Risk Details")

    st.dataframe(
        station_summary[
            [
                "Location",
                "Records",
                "Flood_Probability",
                "Flood_Probability_Percent",
                "Risk_Category",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Flood Occurrence Statistics")

    st.write(
        station_summary[
            "Flood_Probability_Percent"
        ].describe()
    )


# ==================================================
# GEOGRAPHIC FILTERS
# ==================================================

st.divider()

st.subheader("🔎 Geographic Filters")

all_locations = sorted(
    station_summary["Location"]
    .dropna()
    .unique()
    .tolist()
)

col1, col2 = st.columns(2)

with col1:

    st.multiselect(
        "Select Monitoring Locations",
        options=all_locations,
        default=all_locations,
        key=LOCATION_KEY,
        placeholder="Search locations...",
    )

with col2:

    st.multiselect(
        "Select Flood Risk Categories",
        options=ALL_RISK_CATEGORIES,
        default=ALL_RISK_CATEGORIES,
        key=RISK_KEY,
        placeholder="Select risk categories...",
    )


st.button(
    "↻ Reset Geographic Filters",
    on_click=reset_filters,
)

selected_locations = st.session_state.get(
    LOCATION_KEY,
    all_locations,
)

selected_risks = st.session_state.get(
    RISK_KEY,
    ALL_RISK_CATEGORIES,
)


# ==================================================
# APPLY FILTERS
# ==================================================

filtered_data = station_summary.copy()

filtered_data = filtered_data[
    filtered_data["Location"].isin(
        selected_locations
    )
]

filtered_data = filtered_data[
    filtered_data["Risk_Category"].isin(
        selected_risks
    )
]


if filtered_data.empty:

    st.warning(
        "No locations match the selected filters. "
        "Please select another location or risk category."
    )

    st.stop()


st.success(
    f"Displaying {len(filtered_data)} monitoring locations."
)


# ==================================================
# KPI METRICS
# ==================================================

st.divider()

st.subheader("📊 Filtered Geographic Risk Overview")

total_locations = len(filtered_data)

high_risk_locations = filtered_data[
    filtered_data["Risk_Category"].isin(
        ["High", "Very High"]
    )
].shape[0]

average_probability = filtered_data[
    "Flood_Probability_Percent"
].mean()

average_rainfall = filtered_data[
    "Rainfall_mm"
].mean()

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Total Locations",
    f"{total_locations:,}",
)

k2.metric(
    "High-Risk Locations",
    f"{high_risk_locations:,}",
)

k3.metric(
    "Average Flood Occurrence",
    (
        f"{average_probability:.2f}%"
        if pd.notna(average_probability)
        else "N/A"
    ),
)

k4.metric(
    "Average Rainfall",
    (
        f"{average_rainfall:.2f} mm"
        if pd.notna(average_rainfall)
        else "N/A"
    ),
)


# ==================================================
# INTERACTIVE GLOBAL MAP
# ==================================================

st.divider()

st.subheader("🌍 Interactive Geographic Flood-Risk Map")

try:

    risk_map = build_risk_folium_map(
        filtered_data,
        selected_locations=None,
    )

    st_folium(
        risk_map,
        width=None,
        height=550,
        returned_objects=[],
        key="geographic_flood_risk_map_v6",
    )

except Exception as error:

    st.error(
        f"Map display error: {error}"
    )


# ==================================================
# GRAPH 1: RAINFALL ANALYSIS
# ==================================================

st.divider()

st.header("📈 Filtered Flood-Risk Graph Analysis")

st.subheader("1. Average Rainfall by Location")

rainfall_data = filtered_data[
    [
        "Location",
        "Rainfall_mm",
    ]
].dropna()

if not rainfall_data.empty:

    fig2 = px.bar(
        rainfall_data,
        x="Location",
        y="Rainfall_mm",
        title="Average Rainfall by Location",
        labels={
            "Rainfall_mm": "Average Rainfall (mm)"
        },
        template="plotly_dark",
    )

    st.plotly_chart(
        fig2,
        use_container_width=True,
    )

else:

    st.info("Rainfall data is unavailable.")


# ==================================================
# GRAPH 2: FLOOD OCCURRENCE
# ==================================================

st.subheader("2. Observed Flood Occurrence by Location")

probability_data = filtered_data[
    [
        "Location",
        "Flood_Probability_Percent",
    ]
].dropna()

if not probability_data.empty:

    fig3 = px.bar(
        probability_data,
        x="Location",
        y="Flood_Probability_Percent",
        title="Observed Flood Occurrence by Location",
        labels={
            "Flood_Probability_Percent": "Observed Flood Occurrence (%)"
        },
        template="plotly_dark",
    )

    fig3.update_yaxes(
        range=[0, 100]
    )

    st.plotly_chart(
        fig3,
        use_container_width=True,
    )

else:

    st.info(
        "Flood occurrence data is unavailable."
    )


# ==================================================
# GRAPH 3: RAINFALL VS FLOOD OCCURRENCE
# ==================================================

st.subheader("3. Rainfall vs Observed Flood Occurrence")

correlation_data = filtered_data[
    [
        "Location",
        "Rainfall_mm",
        "Flood_Probability_Percent",
        "Risk_Category",
    ]
].dropna(
    subset=[
        "Rainfall_mm",
        "Flood_Probability_Percent",
    ]
)

if not correlation_data.empty:

    fig4 = px.scatter(
        correlation_data,
        x="Rainfall_mm",
        y="Flood_Probability_Percent",
        color="Risk_Category",
        color_discrete_map=RISK_COLORS,
        hover_name="Location",
        title="Rainfall vs Observed Flood Occurrence",
        labels={
            "Rainfall_mm": "Average Rainfall (mm)",
            "Flood_Probability_Percent": "Observed Flood Occurrence (%)",
        },
        template="plotly_dark",
    )

    st.plotly_chart(
        fig4,
        use_container_width=True,
    )

else:

    st.info(
        "Insufficient data for rainfall analysis."
    )


# ==================================================
# GRAPH 4: RIVER LEVEL
# ==================================================

st.subheader("4. Average River Level by Location")

river_data = filtered_data[
    [
        "Location",
        "River_Level",
    ]
].dropna()

if not river_data.empty:

    fig5 = px.bar(
        river_data,
        x="Location",
        y="River_Level",
        title="Average River Level by Location",
        labels={
            "River_Level": "Average River Level (m)"
        },
        template="plotly_dark",
    )

    st.plotly_chart(
        fig5,
        use_container_width=True,
    )

else:

    st.info(
        "River-level information is unavailable."
    )


# ==================================================
# STATION SUMMARY TABLE
# ==================================================

st.divider()

st.subheader("📍 Station Risk Summary Table")

display_cols = [
    "Location",
    "Latitude",
    "Longitude",
    "Records",
    "Rainfall_mm",
    "River_Level",
    "River_Discharge",
    "Flood_Probability_Percent",
    "Risk_Category",
]

display_data = filtered_data[
    display_cols
].copy()

display_data = display_data.rename(
    columns={
        "Records": "Observations",
        "Rainfall_mm": "Average Rainfall (mm)",
        "River_Level": "Average River Level (m)",
        "River_Discharge": "Average River Discharge (m³/s)",
        "Flood_Probability_Percent": "Observed Flood Occurrence (%)",
        "Risk_Category": "Risk Category",
    }
)

st.dataframe(
    display_data,
    use_container_width=True,
    hide_index=True,
)


# ==================================================
# DOWNLOAD FILTERED DATA
# ==================================================

csv_data = display_data.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Filtered Geographic Analysis",
    data=csv_data,
    file_name="floodshield_geographic_analysis.csv",
    mime="text/csv",
)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "FloodShield 360° | Geographic Flood-Risk Analysis"
)
