from pathlib import Path
import hashlib
from datetime import datetime, timedelta

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BRANCHES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bank_locations_geocoded.csv"
)


# ============================================================
# SYNTHETIC IDENTITY POOLS
#
# The Elliptic dataset contains anonymous Bitcoin
# transactions. To simulate an Indian banking scenario we
# deterministically project every transaction onto a real
# IFSC branch and a synthetic account identity.
# ============================================================

FIRST_NAMES = [
    "Aarav", "Aditi", "Amit", "Ananya", "Arjun",
    "Deepak", "Divya", "Karthik", "Kavya", "Lakshmi",
    "Manoj", "Meera", "Nikhil", "Pooja", "Rahul",
    "Riya", "Rohan", "Sanjay", "Sneha", "Vikram",
]

LAST_NAMES = [
    "Agarwal", "Bhat", "Desai", "Gupta", "Iyer",
    "Joshi", "Menon", "Nair", "Patel", "Rao",
    "Reddy", "Sharma", "Shetty", "Sinha", "Verma",
]


# ============================================================
# BRANCH TABLE
# ============================================================

_branches_cache = None


def load_branches():

    global _branches_cache

    if _branches_cache is None:

        df = pd.read_csv(
            BRANCHES_PATH,
            low_memory=False,
        )

        df = df.dropna(
            subset=["latitude", "longitude"]
        )

        df = df.reset_index(drop=True)

        _branches_cache = df

    return _branches_cache


# ============================================================
# STABLE HASH
# ============================================================

def _stable_hash(text):

    digest = hashlib.sha256(
        str(text).encode("utf-8")
    ).hexdigest()

    return int(digest[:16], 16)


def _synthetic_name(tx_id, role):

    seed = _stable_hash(f"name:{role}:{tx_id}")

    first = FIRST_NAMES[
        (seed // len(LAST_NAMES)) % len(FIRST_NAMES)
    ]

    last = LAST_NAMES[
        seed % len(LAST_NAMES)
    ]

    return f"{first} {last}"


def _synthetic_amount(tx_id):

    seed = _stable_hash(f"amount:{tx_id}")

    fraction = (seed % 100000) / 100000.0

    amount = 500 * (10000 ** fraction)

    return round(amount, 2)


def _synthetic_account_number(tx_id):

    seed = _stable_hash(f"account:{tx_id}")

    return str(seed % 10**11).zfill(11)


# ============================================================
# TIME MAPPING
#
# Elliptic time steps are two-week periods numbered 1-49.
# We project them onto calendar dates so the simulated
# stream has realistic timestamps.
# ============================================================

STEP_ORIGIN = datetime(2025, 1, 6)

STEP_DAYS = 14


def step_to_datetime(time_step):

    return STEP_ORIGIN + timedelta(
        days=STEP_DAYS * (int(time_step) - 1)
    )


# ============================================================
# ACCOUNT RESOLUTION
#
# Deterministic: the same transaction id always maps to
# the same branch, account and holder.
# ============================================================

def resolve_account(tx_id, time_step=None, role="node"):

    branches = load_branches()

    branch_seed = _stable_hash(
        f"branch:{role}:{tx_id}"
    )

    row = branches.iloc[
        branch_seed % len(branches)
    ]

    if time_step is None:

        time_step = 1

    timestamp = step_to_datetime(
        time_step
    )

    account = {
        "tx_id": int(tx_id),
        "account_id": _synthetic_account_number(
            f"{role}:{tx_id}"
        ),
        "holder": _synthetic_name(
            tx_id,
            role,
        ),
        "amount_inr": _synthetic_amount(
            f"{role}:{tx_id}"
        ),
        "timestamp": timestamp.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "time_step": int(time_step),
        "bank": row["BANK"],
        "ifsc": row["IFSC"],
        "branch": row["BRANCH"],
        "city": row["CITY"],
        "district": row["DISTRICT"],
        "state": row["STATE"],
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
    }

    return account


def resolve_accounts(tx_ids, graph=None):

    accounts = []

    for tx_id in tx_ids:

        time_step = None

        if graph is not None:

            time_step = graph.nodes[tx_id].get(
                "time_step",
                1,
            )

        accounts.append(
            resolve_account(
                tx_id,
                time_step=time_step,
            )
        )

    return accounts


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ACCOUNT / IFSC MAPPING TEST")
    print("=" * 60)

    branches = load_branches()

    print(
        f"Geocoded branches : {len(branches):,}"
    )

    for tx_id in [230425980, 230425981]:

        account = resolve_account(
            tx_id,
            time_step=1,
        )

        print("\n" + "-" * 60)

        for key, value in account.items():

            print(f"{key:<12}: {value}")

    repeat = resolve_account(230425980)

    assert (
        repeat["ifsc"]
        == resolve_account(230425980)["ifsc"]
    )

    print("\nDeterministic mapping verified.")
    print("=" * 60)
