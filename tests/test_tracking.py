import json

import pytest

mlflow = pytest.importorskip("mlflow")

from finrag.tracking import leaderboard, log_reports, reports_from_dir  # noqa: E402


def _report(split="dev"):
    row = {"id": "q1", "number_match": 1}
    summary = {"n_answerable": 1, "number_match": 0.5, "false_abstention": 0.1, "abstention_accuracy": None, "cost_usd": 0.01}
    return {"date": "2026-12-16 10:00", "model": "fake-model", "backend": "fake", "agent_impl": "native", "split": split,
            "questions": 1, "settings": {"top_k": 10, "hybrid": True}, "embedder": "hashing",
            "results": {"rag": {"summary": summary, "rows": [row]}, "agent": {"summary": {**summary, "number_match": 0.7}, "rows": [row]}},
            "cost_usd": 0.02}


def test_reports_are_logged_once(tmp_path):
    req = tmp_path / "reports" / "2026-12-16-req"
    req.mkdir(parents=True)
    (req / "dev20.json").write_text(json.dumps(_report()))
    (req / "dev20-config.yaml").write_text("llm_model: fake-model\ntemperature: 0.0\nunrelated: 1\n")
    (req / "status.json").write_text(json.dumps({"id": "2026-12-16-req", "runs": {"dev20": 0}}))  # not a report

    reports = reports_from_dir(tmp_path / "reports")
    assert [r.source for r in reports] == ["2026-12-16-req/dev20.json"]
    assert reports[0].config["temperature"] == 0.0

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert log_reports(reports, uri) == {"logged": 2, "skipped": 0}
    assert log_reports(reports, uri) == {"logged": 0, "skipped": 2}

    df = leaderboard(uri, split="dev")
    assert list(df["params.mode"]) == ["agent", "rag"]          # sorted by number_match
    assert list(df["metrics.number_match"]) == [0.7, 0.5]
    run = mlflow.search_runs(experiment_names=["finrag-eval"], filter_string="params.mode = 'rag'").iloc[0]
    assert run["params.settings.top_k"] == "10"
    assert run["params.config.temperature"] == "0.0"
    assert "params.config.unrelated" not in run
    assert run["tags.request"] == "2026-12-16-req"
    assert "metrics.abstention_accuracy" not in run or run["metrics.abstention_accuracy"] != run["metrics.abstention_accuracy"]
