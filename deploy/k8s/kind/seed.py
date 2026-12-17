"""Init step for the kind test: write a one-page demo report and index it into /data."""
import subprocess
import sys
from pathlib import Path

import pymupdf as fitz

pdf = Path("/data/pdf/ACME_2022_10K.pdf")
pdf.parent.mkdir(parents=True, exist_ok=True)
doc = fitz.open()
doc.new_page().insert_text((72, 72), "ACME Corp annual report 2022. Total revenue was 4,120 million dollars.")
doc.save(pdf)
subprocess.run([sys.executable, "-m", "finrag", "--config", "/config/finrag.yaml", "ingest"], check=True)
