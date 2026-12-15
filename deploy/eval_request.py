"""Runs the evaluations listed in eval/request.json against Bedrock with the GitHub Actions role (no API key) and
writes everything under results/<id>/, which the workflow pushes to the eval-results branch.

request.json: {"id": "...", "cost_cap": 12.0, "runs": [{"name": "...", "split": "dev", "n": 20,
               "modes": ["agent", "rag"], "model": null, "impl": null}]}
A Bedrock ping always runs first; with no runs, the request only checks that the role can call Bedrock.
The total spend lives in results/cost.json, shared by every request, so the cap holds across runs.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

CONFIG = "configs/bedrock-actions.yaml"
ACCOUNT = re.compile(r"\b\d{12}\b")          # no AWS account id in the public results


def sh(args: list[str], log: Path) -> int:
    p = subprocess.run([sys.executable, "-m", "finrag", "--config", CONFIG, *args], capture_output=True, text=True, check=False)
    log.write_text(ACCOUNT.sub("<account>", p.stdout + p.stderr[-4000:]), encoding="utf-8")
    print(log.read_text(encoding="utf-8")[-1500:])
    return p.returncode


def main(request: str = "eval/request.json", results: str = "results") -> int:
    req = json.loads(Path(request).read_text(encoding="utf-8"))
    rid = re.sub(r"[^\w.-]", "_", str(req["id"]))
    out = Path(results) / rid
    if out.exists():
        print(f"request {rid} already ran: change the id to run it again")
        return 0
    out.mkdir(parents=True)
    cost = ["--cost-file", f"{results}/cost.json"]
    ping = sh(["bedrock-ping", *cost], out / "ping.txt")
    kind = re.search(r"^(OK|BLOCKED_BY_POLICY|NO_KEY|NO_MODEL_ACCESS|ERROR)\b", (out / "ping.txt").read_text(encoding="utf-8"), re.MULTILINE)
    status = {"id": rid, "ping": kind.group(1) if kind else "ERROR", "runs": {}}
    if ping == 0:
        for run in req.get("runs", []):
            name = re.sub(r"[^\w.-]", "_", run["name"])
            args = ["dev-eval", "--n", str(run.get("n", 20)), "--split", run.get("split", "dev"),
                    "--out", str(out / f"{name}.json"), *cost, "--cost-cap", str(req["cost_cap"])]
            for m in run.get("modes", ["agent"]):
                args += ["--mode", m]
            if run.get("model"):
                args += ["--model", run["model"]]
            if run.get("impl"):
                args += ["--impl", run["impl"]]
            status["runs"][name] = sh(args, out / f"{name}.log")
    for f in out.glob("*.json"):                 # the reports quote error messages: mask account ids there too
        f.write_text(ACCOUNT.sub("<account>", f.read_text(encoding="utf-8")), encoding="utf-8")
    (out / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(json.dumps(status))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
