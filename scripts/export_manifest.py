"""Convert the audited replica table to Parquet using an existing pyarrow environment."""
import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/manifests/smoke.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/data_manifest.parquet"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    table = pa.Table.from_pylist(rows)
    field = table.schema.get_field_index("quality_flags")
    table = table.set_column(field, "quality_flags", pa.array([r["quality_flags"] for r in rows], pa.list_(pa.string())))
    pq.write_table(table, args.output)
    if pq.read_table(args.output).to_pylist() != rows:
        raise ValueError("Parquet roundtrip did not preserve the audited manifest")
    print(f"Verified Parquet roundtrip of {table.num_rows} replica records")


if __name__ == "__main__":
    main()
