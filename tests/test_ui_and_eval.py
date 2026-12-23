import csv
from pathlib import Path

from expense_pipeline.evaluate import format_errors
from expense_pipeline.ui import document_path, load_rows

ROOT = Path(__file__).parent.parent


def test_only_pdf_files_inside_the_documents_folder_are_served(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "receipt.pdf").write_bytes(b"%PDF")
    (tmp_path / "secret.pdf").write_bytes(b"%PDF")
    (documents / "notes.txt").write_text("x")

    assert document_path(documents, "receipt.pdf") == documents / "receipt.pdf"
    assert document_path(documents, "../secret.pdf") is None
    assert document_path(documents, "notes.txt") is None
    assert document_path(documents, "missing.pdf") is None


def test_dashboard_joins_claims_with_results():
    rows = load_rows(ROOT / "data/claims.csv", ROOT / "results.csv")
    assert len(rows) == 40
    claim_13 = next(row for row in rows if row["id"] == 13)
    assert (claim_13["claimed"], claim_13["amount"], claim_13["decision"]) == (30.0, 10.0, "MANUAL_REVIEW")


def test_eval_flags_rows_that_break_the_output_format():
    good = {"category": "meal", "amount_eur": "12.50", "decision": "APPROVED", "reasoning": "Fine."}
    assert format_errors(good) == []
    bad = {"category": "food", "amount_eur": "12.5", "decision": "OK", "reasoning": " "}
    assert len(format_errors(bad)) == 4


def test_committed_results_have_the_required_columns():
    with (ROOT / "results.csv").open(encoding="utf-8") as file:
        assert csv.DictReader(file).fieldnames == ["id", "category", "amount_eur", "decision", "reasoning"]


def test_dashboard_run_goes_through_every_step_and_writes_its_own_file(tmp_path, monkeypatch):
    import time

    from expense_pipeline import ui
    from test_rules import extraction, item

    class FakeExtractor:
        def __init__(self, **kwargs):
            self.last_from_cache = False

        def extract(self, claim, pdf):
            return extraction([item(amount=float(claim.amount_eur))], total_amount=float(claim.amount_eur))

    monkeypatch.setattr(ui, "GeminiExtractor", FakeExtractor)
    config = ui.Config(
        claims=ROOT / "data/claims.csv", documents=ROOT / "data/documents", policy=ROOT / "policy.toml",
        results=ROOT / "results.csv", run_output=tmp_path / "results.ui.csv",
        model="fake", rpm=60, max_attempts=1, api_key="test",
    )
    manager = ui.RunManager(config)
    assert manager.start(use_cache=False)
    for _ in range(200):
        if manager.snapshot()["status"] != "running":
            break
        time.sleep(0.05)

    state = manager.snapshot()
    assert state["status"] == "done", state["error"]
    assert all(step["state"] == "done" for step in state["steps"].values())
    assert state["extracted"] == 40 and all(c["stage"] == "decided" for c in state["claims"].values())
    assert manager.results_path == tmp_path / "results.ui.csv" and manager.results_path.is_file()
    assert any("Run finished" in line["message"] for line in state["log"])
