
"""
FloodShield 360° - Global Geographic Flood Risk Map.

Uses supplied dataset coordinates and observed flood occurrence.
Supports valid geographical coordinates worldwide.
Does not generate artificial monitoring locations or risk values.
"""

from __future__ import annotations

from html import escape

import folium
import pandas as pd


# ==================================================
# MAP SETTINGS
# ==================================================

DEFAULT_CENTER = [20, 0]
DEFAULT_ZOOM = 2

SUMMARY_COLUMNS = [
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

RISK_COLORS = {
    "Low": "green",
    "Moderate": "orange",
    "High": "red",
    "Very High": "darkred",
    "Unknown": "gray",
}

RISK_CATEGORIES = [
    "Low",
    "Moderate",
    "High",
    "Very High",
    "Unknown",
]


# ==================================================
# RISK CATEGORY
# ==================================================

def probability_to_risk_category(probability):

    if pd.isna(probability):
        return "Unknown"

    probability = float(probability)

    if not 0 <= probability <= 1:
        return "Unknown"

    if probability < 0.20:
        return "Low"

    if probability < 0.40:
        return "Moderate"

    if probability < 0.60:
        return "High"

    return "Very High"


# ==================================================
# EMPTY SUMMARY
# ==================================================

def _empty_summary():

    return pd.DataFrame(columns=SUMMARY_COLUMNS)


# ==================================================
# FLOOD OCCURRENCE PROBABILITY
# ==================================================

def _calculate_probability(group):

    if "flood_occurred" not in group.columns:
        return float("nan")

    values = group["flood_occurred"]

    numeric = pd.to_numeric(
        values,
        errors="coerce",
    )

    valid = numeric.dropna()

    if not valid.empty:

        # Binary flood labels: 0 = no flood, 1 = flood.
        if set(valid.unique()).issubset({0, 1}):

            return float(valid.mean())

        # Probabilities already represented between 0 and 1.
        if valid.between(0, 1).all():

            return float(valid.mean())

        # Percentage values represented between 0 and 100.
        if valid.between(0, 100).all():

            return float(valid.mean() / 100)

    # Support text-based flood labels.
    text = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    positive = {
        "yes",
        "true",
        "flood",
        "flooded",
        "1",
        "1.0",
    }

    negative = {
        "no",
        "false",
        "normal",
        "no flood",
        "0",
        "0.0",
    }

    mapped = text.map(
        lambda value: (
            1 if value in positive
            else 0 if value in negative
            else None
        )
    ).dropna()

    if mapped.empty:
        return float("nan")

    return float(mapped.mean())


# ==================================================
# STATION RISK SUMMARY
# ==================================================

def summarize_station_risk(
    df: pd.DataFrame,
    clf_bundle=None,
):

    if df is None or df.empty:
        return _empty_summary()

    data = df.copy()

    # Normalize dataset column names.
    data.columns = [
        str(column).strip().lower()
        for column in data.columns
    ]

    # Validate geographical columns.
    for column in ["latitude", "longitude"]:

        if column not in data.columns:

            raise ValueError(
                f"Required geographical column missing: {column}"
            )

    # Convert coordinates.
    data["_latitude"] = pd.to_numeric(
        data["latitude"],
        errors="coerce",
    )

    data["_longitude"] = pd.to_numeric(
        data["longitude"],
        errors="coerce",
    )

    # Accept valid coordinates worldwide.
    data = data.dropna(
        subset=["_latitude", "_longitude"]
    )

    data = data[
        data["_latitude"].between(-90, 90)
        &
        data["_longitude"].between(-180, 180)
    ].copy()

    if data.empty:
        return _empty_summary()

    # Identify monitoring locations.
    if "station_name" in data.columns:

        names = (
            data["station_name"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        if "station_id" in data.columns:

            ids = (
                data["station_id"]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            data["_location"] = names.where(
                names.ne(""),
                ids,
            )

        else:
            data["_location"] = names

    elif "station_id" in data.columns:

        data["_location"] = (
            data["station_id"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    else:

        data["_location"] = (
            data["_latitude"].round(4).astype(str)
            + ", "
            + data["_longitude"].round(4).astype(str)
        )

    # Replace missing station names with coordinates.
    missing_location = data["_location"].eq("")

    data.loc[missing_location, "_location"] = (
        data.loc[missing_location, "_latitude"].round(4).astype(str)
        + ", "
        + data.loc[missing_location, "_longitude"].round(4).astype(str)
    )

    # Convert measurement columns.
    measurement_columns = {
        "rainfall_mm": "_rainfall",
        "river_level_m": "_river_level",
        "river_discharge_m3s": "_river_discharge",
    }

    for source, destination in measurement_columns.items():

        if source in data.columns:

            data[destination] = pd.to_numeric(
                data[source],
                errors="coerce",
            )

        else:

            data[destination] = float("nan")

    # Summarize each monitoring location.
    records = []

    for location, group in data.groupby(
        "_location",
        sort=True,
    ):

        probability = _calculate_probability(group)

        category = probability_to_risk_category(
            probability
        )

        records.append({
            "Location": str(location),
            "Latitude": float(group["_latitude"].mean()),
            "Longitude": float(group["_longitude"].mean()),
            "Records": int(len(group)),
            "Rainfall_mm": group["_rainfall"].mean(),
            "River_Level": group["_river_level"].mean(),
            "River_Discharge": group["_river_discharge"].mean(),
            "Flood_Probability": probability,
            "Risk_Category": category,
            "Flood_Probability_Percent": (
                probability * 100
                if pd.notna(probability)
                else float("nan")
            ),
        })

    if not records:
        return _empty_summary()

    return pd.DataFrame(
        records,
        columns=SUMMARY_COLUMNS,
    )


# ==================================================
# MAP LEGEND
# ==================================================

def _add_legend(map_object):

    legend_html = """
    <div style="
        position: fixed;
        bottom: 25px;
        left: 25px;
        z-index: 9999;
        background: white;
        padding: 12px 16px;
        border-radius: 8px;
        border: 1px solid #ccc;
        font-size: 13px;
        color: #222;
    ">
        <b>Flood Risk Level</b><br>
        <span style="color:green;">●</span> Low<br>
        <span style="color:orange;">●</span> Moderate<br>
        <span style="color:red;">●</span> High<br>
        <span style="color:darkred;">●</span> Very High<br>
        <span style="color:gray;">●</span> Unknown
    </div>
    """

    map_object.get_root().html.add_child(
        folium.Element(legend_html)
    )


# ==================================================
# BUILD GLOBAL FLOOD RISK MAP
# ==================================================

def build_risk_folium_map(
    station_summary: pd.DataFrame,
    selected_locations=None,
):

    map_object = folium.Map(
        location=DEFAULT_CENTER,
        zoom_start=DEFAULT_ZOOM,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    if station_summary is None or station_summary.empty:

        folium.Marker(
            location=DEFAULT_CENTER,
            popup="No geographical records available.",
        ).add_to(map_object)

        _add_legend(map_object)
        return map_object

    data = station_summary.copy()

    if selected_locations is not None:

        data = data[
            data["Location"].astype(str).isin(
                selected_locations
            )
        ]

    data["Latitude"] = pd.to_numeric(
        data["Latitude"],
        errors="coerce",
    )

    data["Longitude"] = pd.to_numeric(
        data["Longitude"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["Latitude", "Longitude"]
    )

    data = data[
        data["Latitude"].between(-90, 90)
        &
        data["Longitude"].between(-180, 180)
    ]

    if data.empty:

        folium.Marker(
            location=DEFAULT_CENTER,
            popup="No matching locations found.",
        ).add_to(map_object)

        _add_legend(map_object)
        return map_object

    bounds = []

    for row in data.itertuples(index=False):

        latitude = float(row.Latitude)
        longitude = float(row.Longitude)

        location = escape(str(row.Location))
        risk = str(row.Risk_Category)

        color = RISK_COLORS.get(risk, "gray")

        probability = row.Flood_Probability_Percent
        rainfall = row.Rainfall_mm
        river_level = row.River_Level

        probability_text = (
            f"{probability:.2f}%"
            if pd.notna(probability)
            else "Unavailable"
        )

        rainfall_text = (
            f"{rainfall:.2f} mm"
            if pd.notna(rainfall)
            else "Unavailable"
        )

        river_text = (
            f"{river_level:.2f} m"
            if pd.notna(river_level)
            else "Unavailable"
        )

        popup_html = f"""
        <div style="width:230px;">
            <h4>{location}</h4>
            <b>Risk Category:</b> {escape(risk)}<br>
            <b>Observed Flood Occurrence:</b> {probability_text}<br>
            <b>Average Rainfall:</b> {rainfall_text}<br>
            <b>River Level:</b> {river_text}<br>
            <b>Observations:</b> {int(row.Records)}<br>
            <b>Latitude:</b> {latitude:.4f}<br>
            <b>Longitude:</b> {longitude:.4f}
        </div>
        """

        folium.CircleMarker(
            location=[latitude, longitude],
            radius=9,
            color=color,
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            popup=folium.Popup(
                popup_html,
                max_width=300,
            ),
            tooltip=f"{location} - {escape(risk)}",
        ).add_to(map_object)

        bounds.append([latitude, longitude])

    if bounds:

        map_object.fit_bounds(
            bounds,
            padding=(30, 30),
        )

    _add_legend(map_object)

    return map_object
