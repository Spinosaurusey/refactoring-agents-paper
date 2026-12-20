"""
Step 0 (light version): inspect the AIDev dataset WITHOUT downloading the big files.
- For every parquet table: reads only the schema + row count (a few KB over HTTP).
- Only tables smaller than MAX_MB are downloaded, to show value counts and one example row.

Install once:
    pip install huggingface_hub pandas pyarrow

Run:
    python step0_inspect_aidev.py
Then send the contents of step0_report.txt to Claude.
"""
import io

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

REPO = "hao-li/AIDev"
MAX_MB = 60            # download a table only if it is smaller than this
REPORT = "step0_report.txt"

out = io.StringIO()


def log(*args):
    print(*args)
    print(*args, file=out)


fs = HfFileSystem()
base = f"datasets/{REPO}"

log("== Parquet files in the repo (size, rows) ==")
entries = []
for path in fs.find(base, detail=False):
    if not path.endswith(".parquet"):
        continue
    rel = path[len(base) + 1:]
    if rel.startswith("."):
        continue
    size_mb = fs.info(path)["size"] / 1e6
    try:
        with fs.open(path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            rows = pf.metadata.num_rows
            schema = pf.schema_arrow
    except Exception as e:
        log(f"{rel}: {size_mb:.1f} MB, could not read metadata: {e}")
        continue
    log(f"{rel}: {size_mb:.1f} MB, {rows} rows")
    entries.append((rel, size_mb, rows, schema))

for rel, size_mb, rows, schema in entries:
    log("\n" + "=" * 70)
    log(f"TABLE: {rel}  ({size_mb:.1f} MB, {rows} rows)")
    log("columns:")
    for field in schema:
        log(f"  {field.name}: {field.type}")

    if size_mb > MAX_MB:
        log("(too big, skipped value counts and example row)")
        continue
    try:
        local = hf_hub_download(REPO, rel, repo_type="dataset")
        df = pd.read_parquet(local)
    except Exception as e:
        log("could not download:", e)
        continue
    for col in ["agent", "state", "type", "language"]:
        if col in df.columns:
            log(f"\nvalue counts for '{col}':")
            log(df[col].value_counts(dropna=False).head(15).to_string())
    log("\nfirst row (truncated):")
    for k, v in df.iloc[0].to_dict().items():
        log(f"  {k}: {str(v)[:120]}")

with open(REPORT, "w", encoding="utf-8") as fh:
    fh.write(out.getvalue())
print(f"\nDone. Report saved to {REPORT}")
