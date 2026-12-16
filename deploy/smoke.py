"""Signed (SigV4) requests to the Lambda function URL, which only accepts IAM-authenticated callers.
Usage: python deploy/smoke.py <function url>. Prints GitHub Actions annotations, so the result shows on the commit."""
import json
import sys

import boto3
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

QUESTION = {"question": "What is the FY2018 capital expenditure amount (in USD millions) for 3M?", "mode": "rag",
            "doc_ids": ["3M_2018_10K"]}


def call(url: str, method: str, body: dict | None = None) -> requests.Response:
    session = boto3.Session()
    data = json.dumps(body) if body is not None else None
    req = AWSRequest(method=method, url=url, data=data, headers={"Content-Type": "application/json"} if data else {})
    SigV4Auth(session.get_credentials(), "lambda", session.region_name).add_auth(req)
    return requests.request(method, url, data=data, headers=dict(req.headers), timeout=120)


def main(base: str) -> int:
    base = base.rstrip("/")
    for attempt in range(3):                       # the first call can hit a cold start
        r = call(base + "/health", "GET")
        if r.ok:
            break
    if not r.ok:
        print(f"::error::health {r.status_code}: {r.text[:200]}")
        return 1
    print(f"::notice::health {r.json()}")
    r = call(base + "/ask", "POST", QUESTION)
    if not r.ok:
        print(f"::error::ask {r.status_code}: {r.text[:300]}")
        return 1
    ans = r.json()
    text = ans.get("text") or ans.get("answer") or ""   # RAG answers carry "text", agent answers "answer"
    if not text:
        print(f"::error::ask returned no answer: {json.dumps(ans)[:300]}")
        return 1
    print(f"::notice::ask (3M FY2018 capex, gold 1577): {text[:250]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
