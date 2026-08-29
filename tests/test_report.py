from pathlib import Path

from src.investigation.report import (
    classify_risk,
    export_html,
    list_investigations,
    render_report,
    save_investigation,
    set_verification_status,
)


def _chain():

    def record(name, city, probability, flagged=False):

        return {
            "account_id": f"ACC{name}",
            "holder": name,
            "amount_inr": 10_000.0,
            "bank": "HDFC BANK",
            "ifsc": "HDFC0000001",
            "branch": "main",
            "city": city,
            "district": city,
            "state": "MAHARASHTRA",
            "latitude": 19.0,
            "longitude": 72.0,
            "fraud_probability": probability,
            "is_flagged": flagged,
        }

    return {
        "flagged_tx": 12345,
        "risk_threshold": 0.5,
        "root": record("origin", "mumbai", 0.10),
        "flagged": record("target", "pune", 0.87, True),
        "legs": [
            {
                "leg_number": 1,
                "hops": 1,
                "nodes": [record("hop", "nagpur", 0.40)],
            }
        ],
        "summary": {
            "transactions_examined": 3,
            "suspicious_count": 1,
            "max_fraud_probability": 0.87,
            "avg_fraud_probability": 0.45,
            "total_amount_inr": 30_000.0,
        },
    }


def test_classify_risk_levels():

    assert classify_risk(0.90) == "HIGH"

    assert classify_risk(0.40) == "MEDIUM"

    assert classify_risk(0.10) == "LOW"


def test_render_report_sections():

    text = render_report(_chain())

    for marker in (
        "# Suspicious Transaction Chain",
        "## Flagged Transaction",
        "## Money Flow Legs",
        "## Summary Statistics",
        "## Recommended Action",
    ):

        assert marker in text


def test_export_html_contains_case():

    html = export_html(_chain())

    assert "<!DOCTYPE html>" in html

    assert "12345" in html

    assert "HIGH RISK" in html


def test_save_list_update_roundtrip(tmp_path, monkeypatch):

    from src.investigation import report as report_module

    monkeypatch.setattr(
        report_module,
        "INVESTIGATIONS_DIR",
        tmp_path,
    )

    saved = save_investigation(_chain())

    case_dir = saved["case_dir"]

    case_path = Path(case_dir)

    assert (case_path / "report.md").exists()

    assert (case_path / "report.html").exists()

    assert (case_path / "chain.json").exists()

    cases = list_investigations()

    assert len(cases) == 1

    assert cases[0]["status"] == "PENDING"

    set_verification_status(
        case_dir,
        "REJECTED",
        officer_note="test note",
    )

    cases = list_investigations()

    assert cases[0]["status"] == "REJECTED"
