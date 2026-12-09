"""Start-up step of the Lambda image: copy the index from S3 (FINRAG_INDEX_S3=s3://bucket/prefix) into data_dir.
Without FINRAG_INDEX_S3 it does nothing, so the same image runs locally with data/ mounted."""
from __future__ import annotations

import os
from pathlib import Path

from .config import Config


def main() -> None:
    url = os.environ.get("FINRAG_INDEX_S3", "")
    if not url:
        return
    import boto3

    bucket, _, prefix = url.removeprefix("s3://").partition("/")
    dest = Path(Config.load(os.environ.get("FINRAG_CONFIG")).data_dir)
    s3 = boto3.client("s3")
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):].lstrip("/")
            if not rel:
                continue
            path = dest / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(path))
            n += 1
    print(f"lambda_boot: {n} files from {url} -> {dest}", flush=True)


if __name__ == "__main__":
    main()
