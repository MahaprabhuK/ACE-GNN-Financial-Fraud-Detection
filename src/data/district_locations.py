from pathlib import Path
import json
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "geodata"
    / "LGD_Districts.geojsonl"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "district_locations.csv"
)


# ============================================================
# GEOMETRY CENTROID
# ============================================================

def geometry_centroid(geometry):
    """
    Calculate a simple representative point from polygon
    coordinates.

    Coordinates are stored as:
        [longitude, latitude]
    """

    geometry_type = geometry["type"]
    coordinates = geometry["coordinates"]

    points = []

    if geometry_type == "Polygon":
        for ring in coordinates:
            points.extend(ring)

    elif geometry_type == "MultiPolygon":
        for polygon in coordinates:
            for ring in polygon:
                points.extend(ring)

    else:
        return None, None

    if not points:
        return None, None

    longitude = sum(point[0] for point in points) / len(points)
    latitude = sum(point[1] for point in points) / len(points)

    return latitude, longitude


# ============================================================
# PROCESS
# ============================================================

def main():

    print("=" * 60)
    print("DISTRICT LOCATION DATA PREPROCESSING")
    print("=" * 60)

    records = []

    print("Loading LGD district geometries...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            feature = json.loads(line)

            properties = feature["properties"]
            geometry = feature["geometry"]

            latitude, longitude = geometry_centroid(
                geometry
            )

            if latitude is None:
                continue

            records.append({
                "district": properties.get("dtname"),
                "state": properties.get("stname"),
                "lgd_district_code": properties.get("dist_lgd"),
                "lgd_state_code": properties.get("state_lgd"),
                "latitude": latitude,
                "longitude": longitude,
            })

    df = pd.DataFrame(records)

    # Remove duplicate district codes
    df = df.drop_duplicates(
        subset=["lgd_district_code"]
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print()
    print("-" * 60)
    print("RESULT")
    print("-" * 60)

    print(
        f"Districts processed : {len(df):,}"
    )

    print(
        f"Missing latitude    : "
        f"{df['latitude'].isna().sum()}"
    )

    print(
        f"Missing longitude   : "
        f"{df['longitude'].isna().sum()}"
    )

    print()
    print("Sample:")
    print(
        df.head(10).to_string(
            index=False
        )
    )

    print()
    print("Saved to:")
    print(OUTPUT_FILE)

    print()
    print("=" * 60)
    print("DISTRICT LOCATION PREPROCESSING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()