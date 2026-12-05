"""Usage: python train.py /private/path/to/wrds_export.csv --output models.json"""
import argparse
import json
from pathlib import Path

import pandas as pd

from retail_cash_flow_data import prepare_training_data
from retail_cash_flow_model import fit_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrds_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models.json"))
    args = parser.parse_args()
    raw = pd.read_csv(args.wrds_csv, low_memory=False, dtype={"gvkey": "string"})
    sample, audit = prepare_training_data(raw)
    bundle = fit_models(sample, audit)
    args.output.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit, indent=2))
    print(f"Wrote four fitted models to {args.output}")


if __name__ == "__main__":
    main()
