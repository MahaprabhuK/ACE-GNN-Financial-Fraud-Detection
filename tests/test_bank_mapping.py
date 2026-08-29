import pytest

from src.stream.bank_mapping import (
    resolve_account,
    step_to_datetime,
)


def test_resolve_account_deterministic():

    first = resolve_account(230425980, time_step=12)

    second = resolve_account(230425980, time_step=12)

    assert first["account_id"] == second["account_id"]

    assert first["holder"] == second["holder"]

    assert first["ifsc"] == second["ifsc"]


def test_resolve_account_fields():

    record = resolve_account(
        42,
        time_step=7,
        role="flagged",
    )

    for key in (
        "account_id",
        "holder",
        "amount_inr",
        "bank",
        "ifsc",
        "branch",
        "city",
        "state",
        "latitude",
        "longitude",
    ):

        assert key in record

    assert len(record["ifsc"]) == 11

    assert record["amount_inr"] > 0


def test_step_to_datetime_progresses():

    early = step_to_datetime(1)

    later = step_to_datetime(10)

    assert later > early
