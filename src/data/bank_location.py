from pathlib import Path
import pandas as pd
import json


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IFSC_PATH = PROJECT_ROOT / "data" / "raw" / "IFSC.csv"

STATES_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "geodata"
    / "LGD_States.geojsonl"
)

DISTRICTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "geodata"
    / "LGD_Districts.geojsonl"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "bank_locations.csv"


# ============================================================
# LOAD IFSC DATA
# ============================================================

def load_ifsc():

    print("Loading IFSC dataset...")

    df = pd.read_csv(
        IFSC_PATH,
        low_memory=False
    )

    print(
        f"Branches loaded : {len(df):,}"
    )

    return df


# ============================================================
# CLEAN IFSC DATA
# ============================================================

def clean_ifsc(df):

    columns = [
        "BANK",
        "IFSC",
        "BRANCH",
        "CENTRE",
        "DISTRICT",
        "STATE",
        "ADDRESS",
        "CITY",
    ]

    df = df[columns].copy()

    for column in columns:

        df[column] = (
            df[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.upper()
        )

    # Remove records without IFSC
    df = df[
        df["IFSC"] != ""
    ]

    # IFSC should uniquely identify a branch
    df = df.drop_duplicates(
        subset=["IFSC"]
    )

    return df


# ============================================================
# LOAD STATES
# ============================================================

def load_states():

    print("Loading LGD states...")

    records = []

    with open(
        STATES_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            feature = json.loads(line)

            properties = feature[
                "properties"
            ]

            records.append({
                "lgd_state_code": properties.get(
                    "State_LGD"
                ),
                "state_name": properties.get(
                    "STNAME"
                ),
            })

    states = pd.DataFrame(records)

    states["state_name"] = (
        states["state_name"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    states = states.drop_duplicates(
        subset=["state_name"]
    )

    print(
        f"States loaded : {len(states):,}"
    )

    return states


# ============================================================
# LOAD DISTRICTS
# ============================================================

def load_districts():

    print("Loading LGD districts...")

    records = []

    with open(
        DISTRICTS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            feature = json.loads(line)

            properties = feature[
                "properties"
            ]

            records.append({
                "district_name": properties.get(
                    "dtname"
                ),
                "state_name": properties.get(
                    "stname"
                ),
                "lgd_district_code": properties.get(
                    "dist_lgd"
                ),
                "lgd_state_code": properties.get(
                    "state_lgd"
                ),
            })

    districts = pd.DataFrame(
        records
    )

    for column in [
        "district_name",
        "state_name",
    ]:

        districts[column] = (
            districts[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.upper()
        )

    districts = districts.drop_duplicates(
        subset=[
            "district_name",
            "state_name",
        ]
    )

    print(
        f"Districts loaded : "
        f"{len(districts):,}"
    )

    return districts


# ============================================================
# BUILD LOCATION TABLE
# ============================================================

def build_location_table():

    df = load_ifsc()

    df = clean_ifsc(
        df
    )

    states = load_states()

    districts = load_districts()

    # --------------------------------------------------------
    # Match state
    # --------------------------------------------------------

    df = df.merge(
        states,
        left_on="STATE",
        right_on="state_name",
        how="left"
    )

    # --------------------------------------------------------
    # Match district + state
    # --------------------------------------------------------

    df = df.merge(
        districts[
            [
                "district_name",
                "state_name",
                "lgd_district_code",
                "lgd_state_code",
            ]
        ],
        left_on=[
            "DISTRICT",
            "STATE",
        ],
        right_on=[
            "district_name",
            "state_name",
        ],
        how="left",
        suffixes=(
            "",
            "_district"
        )
    )

    # --------------------------------------------------------
    # Mapping status
    # --------------------------------------------------------

    df["state_matched"] = (
        df["lgd_state_code"]
        .notna()
    )

    df["district_matched"] = (
        df["lgd_district_code"]
        .notna()
    )

    return df


# ============================================================
# SAVE
# ============================================================

def save_location_table(df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nSaved to:\n{OUTPUT_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("BANK LOCATION DATA PREPROCESSING")
    print("=" * 60)

    df = build_location_table()

    print("\n" + "-" * 60)
    print("LOCATION MATCHING RESULTS")
    print("-" * 60)

    total = len(df)

    state_matches = int(
        df["state_matched"].sum()
    )

    district_matches = int(
        df["district_matched"].sum()
    )

    print(
        f"Total branches       : {total:,}"
    )

    print(
        f"State matched        : "
        f"{state_matches:,} "
        f"({state_matches / total * 100:.2f}%)"
    )

    print(
        f"District matched     : "
        f"{district_matches:,} "
        f"({district_matches / total * 100:.2f}%)"
    )

    print(
        f"State unmatched      : "
        f"{total - state_matches:,}"
    )

    print(
        f"District unmatched   : "
        f"{total - district_matches:,}"
    )

    print("\nSample mapped records:")
    print(
        df[
            [
                "BANK",
                "IFSC",
                "BRANCH",
                "CITY",
                "DISTRICT",
                "STATE",
                "lgd_district_code",
                "lgd_state_code",
                "district_matched",
            ]
        ].head(10).to_string(
            index=False
        )
    )

    save_location_table(
        df
    )

    print("\n" + "=" * 60)
    print("BANK LOCATION PREPROCESSING COMPLETED")
    print("=" * 60)