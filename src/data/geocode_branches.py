from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BANK_LOCATIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bank_locations.csv"
)

DISTRICT_LOCATIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "district_locations.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bank_locations_geocoded.csv"
)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(value):

    if pd.isna(value):
        return ""

    value = str(value).upper().strip()

    replacements = {
        "&": "AND",
        ".": "",
        ",": " ",
        "-": " ",
        "/": " ",
        "'": "",
    }

    for old, new in replacements.items():
        value = value.replace(old, new)

    return " ".join(value.split())


# ============================================================
# STATE ALIASES
# ============================================================

STATE_ALIASES = {

    "ANDAMAN AND NICOBAR ISLANDS":
        "ANDAMAN AND NICOBAR",

    "DADAR AND NAGARHAVELI":
        "DADRA NAGAR HAVELI DAMAN DIU",

    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU":
        "DADRA NAGAR HAVELI DAMAN DIU",

    "JAMMUAND KASHMIR":
        "JAMMU KASHMIR",

    "MADHY PRADESH":
        "MADHYA PRADESH",

    "ODHISA":
        "ODISHA",

    "UTTARKHAND":
        "UTTARAKHAND",

    # This is a district, not a state.
    # We deliberately do NOT map it to Punjab.
    "LUDHIANA":
        "LUDHIANA",
}


def normalize_state(value):

    value = normalize(value)

    # Handle LGD-style state names
    value = value.replace(
        "ANDAMAN AND NICOBAR",
        "ANDAMAN AND NICOBAR"
    )

    value = value.replace(
        "JAMMU AND KASHMIR",
        "JAMMU KASHMIR"
    )

    value = value.replace(
        "DADRA NAGAR HAVELI DAMAN AND DIU",
        "DADRA NAGAR HAVELI DAMAN DIU"
    )

    value = value.replace(
        "DADRA NAGAR HAVELI DAMAN DIU",
        "DADRA NAGAR HAVELI DAMAN DIU"
    )

    return STATE_ALIASES.get(
        value,
        value
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading bank locations...")

    banks = pd.read_csv(
        BANK_LOCATIONS_PATH,
        low_memory=False
    )

    print(
        f"Branches loaded : {len(banks):,}"
    )

    print("Loading district locations...")

    districts = pd.read_csv(
        DISTRICT_LOCATIONS_PATH,
        low_memory=False
    )

    print(
        f"Districts loaded : {len(districts):,}"
    )

    return banks, districts


# ============================================================
# PREPARE DISTRICT LOOKUPS
# ============================================================

def create_lookups(districts):

    districts = districts.copy()

    districts["district_key"] = (
        districts["district"]
        .apply(normalize)
    )

    districts["state_key"] = (
        districts["state"]
        .apply(normalize_state)
    )

    # --------------------------------------------------------
    # District + state
    # --------------------------------------------------------

    district_state_lookup = {}

    for _, row in districts.iterrows():

        key = (
            row["district_key"],
            row["state_key"]
        )

        district_state_lookup[key] = (
            row["latitude"],
            row["longitude"]
        )

    # --------------------------------------------------------
    # District-only
    #
    # Only keep unique district names.
    # If the same district name exists in multiple states,
    # it is considered ambiguous.
    # --------------------------------------------------------

    district_groups = (
        districts
        .groupby("district_key")
        .size()
    )

    unique_districts = set(
        district_groups[
            district_groups == 1
        ].index
    )

    district_lookup = {}

    for _, row in districts.iterrows():

        key = row["district_key"]

        if key in unique_districts:

            district_lookup[key] = (
                row["latitude"],
                row["longitude"]
            )

    # --------------------------------------------------------
    # City / district lookup
    #
    # LGD contains district coordinates, so these are
    # district-level coordinates rather than exact branch
    # coordinates.
    # --------------------------------------------------------

    city_lookup = {}

    for _, row in districts.iterrows():

        key = row["district_key"]

        if key in unique_districts:

            city_lookup[key] = (
                row["latitude"],
                row["longitude"],
                row["state_key"]
            )

    return (
        district_state_lookup,
        district_lookup,
        city_lookup
    )


# ============================================================
# GEOCODE
# ============================================================

def geocode_banks(
    banks,
    district_state_lookup,
    district_lookup,
    city_lookup
):

    banks = banks.copy()

    # --------------------------------------------------------
    # Normalize branch fields
    # --------------------------------------------------------

    banks["district_key"] = (
        banks["DISTRICT"]
        .apply(normalize)
    )

    banks["city_key"] = (
        banks["CITY"]
        .apply(normalize)
    )

    banks["centre_key"] = (
        banks["CENTRE"]
        .apply(normalize)
    )

    banks["state_key"] = (
        banks["STATE"]
        .apply(normalize_state)
    )

    # --------------------------------------------------------
    # Output fields
    # --------------------------------------------------------

    banks["latitude"] = pd.NA
    banks["longitude"] = pd.NA
    banks["location_source"] = "unresolved"

    district_matches = 0
    city_matches = 0
    centre_matches = 0
    unresolved = 0

    # --------------------------------------------------------
    # Process branches
    # --------------------------------------------------------

    for index, row in banks.iterrows():

        state_key = row["state_key"]
        district_key = row["district_key"]
        city_key = row["city_key"]
        centre_key = row["centre_key"]

        # ----------------------------------------------------
        # 1. DISTRICT + STATE
        # ----------------------------------------------------

        key = (
            district_key,
            state_key
        )

        if key in district_state_lookup:

            latitude, longitude = (
                district_state_lookup[key]
            )

            banks.at[
                index,
                "latitude"
            ] = latitude

            banks.at[
                index,
                "longitude"
            ] = longitude

            banks.at[
                index,
                "location_source"
            ] = "district"

            district_matches += 1

            continue

        # ----------------------------------------------------
        # 2. CITY + STATE
        #
        # City is compared against LGD district names.
        # ----------------------------------------------------

        if city_key in city_lookup:

            latitude, longitude, matched_state = (
                city_lookup[city_key]
            )

            if (
                state_key == matched_state
            ):

                banks.at[
                    index,
                    "latitude"
                ] = latitude

                banks.at[
                    index,
                    "longitude"
                ] = longitude

                banks.at[
                    index,
                    "location_source"
                ] = "city"

                city_matches += 1

                continue

        # ----------------------------------------------------
        # 3. CENTRE + STATE
        # ----------------------------------------------------

        if centre_key in city_lookup:

            latitude, longitude, matched_state = (
                city_lookup[centre_key]
            )

            if (
                state_key == matched_state
            ):

                banks.at[
                    index,
                    "latitude"
                ] = latitude

                banks.at[
                    index,
                    "longitude"
                ] = longitude

                banks.at[
                    index,
                    "location_source"
                ] = "centre"

                centre_matches += 1

                continue

        # ----------------------------------------------------
        # 4. DISTRICT ONLY
        #
        # Only unique district names are allowed.
        # ----------------------------------------------------

        if district_key in district_lookup:

            latitude, longitude = (
                district_lookup[district_key]
            )

            banks.at[
                index,
                "latitude"
            ] = latitude

            banks.at[
                index,
                "longitude"
            ] = longitude

            banks.at[
                index,
                "location_source"
            ] = "district_only"

            district_matches += 1

            continue

        # ----------------------------------------------------
        # 5. CITY ONLY
        #
        # Only if city name is an unambiguous LGD district.
        # ----------------------------------------------------

        if city_key in district_lookup:

            latitude, longitude = (
                district_lookup[city_key]
            )

            banks.at[
                index,
                "latitude"
            ] = latitude

            banks.at[
                index,
                "longitude"
            ] = longitude

            banks.at[
                index,
                "location_source"
            ] = "city_only"

            city_matches += 1

            continue

        # ----------------------------------------------------
        # 6. UNRESOLVED
        # ----------------------------------------------------

        unresolved += 1

    return (
        banks,
        district_matches,
        city_matches,
        centre_matches,
        unresolved
    )


# ============================================================
# SAVE
# ============================================================

def save_output(banks):

    output_columns = [
        "BANK",
        "IFSC",
        "BRANCH",
        "CENTRE",
        "DISTRICT",
        "STATE",
        "ADDRESS",
        "CITY",
        "latitude",
        "longitude",
        "location_source",
    ]

    available_columns = [
        column
        for column in output_columns
        if column in banks.columns
    ]

    banks[
        available_columns
    ].to_csv(
        OUTPUT_PATH,
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("BANK BRANCH GEOCODING")
    print("=" * 60)

    banks, districts = load_data()

    print()

    (
        district_state_lookup,
        district_lookup,
        city_lookup
    ) = create_lookups(
        districts
    )

    (
        banks,
        district_matches,
        city_matches,
        centre_matches,
        unresolved
    ) = geocode_banks(
        banks,
        district_state_lookup,
        district_lookup,
        city_lookup
    )

    total = len(banks)

    located = (
        total - unresolved
    )

    coverage = (
        located / total * 100
        if total
        else 0
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("-" * 60)
    print("GEOCODING RESULTS")
    print("-" * 60)

    print(
        f"District matches    : "
        f"{district_matches:,}"
    )

    print(
        f"City matches        : "
        f"{city_matches:,}"
    )

    print(
        f"Centre matches      : "
        f"{centre_matches:,}"
    )

    print(
        f"Unresolved          : "
        f"{unresolved:,}"
    )

    print()

    print(
        f"Total located     : "
        f"{located:,} / {total:,}"
    )

    print(
        f"Coverage          : "
        f"{coverage:.2f}%"
    )

    # --------------------------------------------------------
    # SOURCE DISTRIBUTION
    # --------------------------------------------------------

    print()
    print("Location sources:")
    print(
        banks[
            "location_source"
        ].value_counts()
    )

    # --------------------------------------------------------
    # SAMPLE
    # --------------------------------------------------------

    print()
    print("Sample:")
    print()

    sample_columns = [
        "BANK",
        "IFSC",
        "BRANCH",
        "CITY",
        "DISTRICT",
        "STATE",
        "latitude",
        "longitude",
        "location_source",
    ]

    print(
        banks[
            sample_columns
        ]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_output(banks)

    print()
    print("Saved to:")
    print(OUTPUT_PATH)

    print()
    print("=" * 60)
    print("BANK BRANCH GEOCODING COMPLETED")
    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()