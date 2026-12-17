"""Log the evaluation reports into MLflow: one run per report and mode.

The reports are the JSON files written by `dev-eval` (locally or by .github/workflows/eval-aws.yml on the
eval-results branch). They are read from a folder or straight from a git ref, then logged with:
  params   model, backend, agent_impl, agent_tools, split, questions, embedder, mode, retrieval settings,
           and the run config when the request saved one (<run>-config.yaml)
  metrics  every number in the mode's summary (number_match, page_hit, false_abstention, cost_usd, ...)
  tags     request id, report file, date
  artifact the per-question rows (rows.json)
Already-logged (report, mode) pairs are skipped, so the command can be run again after new requests.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

EXPERIMENT = "finrag-eval"
DEFAULT_URI = "sqlite:///mlflow.db"
_CONFIG_PARAMS = ("llm_model", "temperature", "bedrock_top_k", "max_new_tokens", "agent_max_steps",
                  "agent_seed_k", "agent_impl", "top_k", "hybrid", "query_rewrite", "auto_filter")


@dataclass
class Report:
    source: str              # "<request id>/<file>.json"
    data: dict
    config: dict | None      # the run's config, when the request saved it next to the report


def _is_report(d: object) -> bool:
    return isinstance(d, dict) and isinstance(d.get("results"), dict) and "model" in d


def _pair(name: str, text_of) -> Report | None:
    try:
        data = json.loads(text_of(name))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not _is_report(data):
        return None
    cfg_name = name[: -len(".json")] + "-config.yaml"
    try:
        config = yaml.safe_load(text_of(cfg_name))
    except (FileNotFoundError, KeyError, subprocess.CalledProcessError):
        config = None
    return Report(source=name, data=data, config=config if isinstance(config, dict) else None)


def reports_from_dir(root: str | Path) -> list[Report]:
    root = Path(root)

    def text_of(name: str) -> str:
        return (root / name).read_text(encoding="utf-8")

    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.json"))
    return [r for n in names if (r := _pair(n, text_of))]


def reports_from_git(ref: str, repo: str | Path = ".") -> list[Report]:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout

    files = set(git("ls-tree", "-r", "--name-only", ref).split())

    def text_of(name: str) -> str:
        if name not in files:
            raise FileNotFoundError(name)
        return git("show", f"{ref}:{name}")

    return [r for n in sorted(files) if n.endswith(".json") and (r := _pair(n, text_of))]


def _flat(prefix: str, d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(f"{prefix}{k}.", v))
        else:
            out[f"{prefix}{k}"] = v
    return out


def run_fields(report: Report, mode: str) -> tuple[dict, dict, dict]:
    """(params, metrics, tags) of one mode of one report."""
    d = report.data
    params = {k: d.get(k) for k in ("model", "backend", "agent_impl", "split", "questions", "embedder")}
    params["agent_tools"] = d.get("agent_tools", "local")
    params["mode"] = mode
    params.update(_flat("settings.", d.get("settings") or {}))
    if report.config:
        params.update({f"config.{k}": report.config[k] for k in _CONFIG_PARAMS if k in report.config})
    params = {k: v for k, v in params.items() if v is not None}

    summary = d["results"][mode].get("summary", {})
    metrics = {k: float(v) for k, v in summary.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    request = report.source.split("/")[0] if "/" in report.source else ""
    tags = {"source": f"{report.source}#{mode}", "request": request, "report_date": str(d.get("date", ""))}
    return params, metrics, tags


def log_reports(reports: list[Report], tracking_uri: str = DEFAULT_URI, experiment: str = EXPERIMENT) -> dict:
    """Log each (report, mode) as an MLflow run; returns {"logged": n, "skipped": n}."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.set_experiment(experiment)
    client = mlflow.MlflowClient()
    done = set()
    for run in client.search_runs([exp.experiment_id], max_results=50000):
        if "source" in run.data.tags:
            done.add(run.data.tags["source"])

    logged = skipped = 0
    for report in reports:
        for mode, res in report.data["results"].items():
            if not isinstance(res, dict):
                continue
            params, metrics, tags = run_fields(report, mode)
            if tags["source"] in done:
                skipped += 1
                continue
            name = f"{tags['request'] or 'local'}:{mode}"
            with mlflow.start_run(run_name=name, tags=tags):
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "rows.json")
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(res.get("rows", []), f, indent=1)
                    mlflow.log_artifact(path)
            done.add(tags["source"])
            logged += 1
    return {"logged": logged, "skipped": skipped}


def leaderboard(tracking_uri: str = DEFAULT_URI, experiment: str = EXPERIMENT, split: str = "test",
                metric: str = "number_match"):
    """Runs of one split sorted by a metric, as a pandas DataFrame."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    df = mlflow.search_runs(experiment_names=[experiment], filter_string=f"params.split = '{split}'",
                            order_by=[f"metrics.{metric} DESC"])
    cols = ["tags.request", "params.mode", "params.model", "params.agent_tools", "params.questions",
            f"metrics.{metric}", "metrics.page_hit", "metrics.false_abstention", "metrics.cost_usd"]
    return df[[c for c in cols if c in df.columns]]
