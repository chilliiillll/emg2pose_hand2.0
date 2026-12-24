"""Compare sample-weighted evaluation summaries from completed runs."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    arguments = parser.parse_args()
    print("run\tsplit\tsubset\tsamples\tMAE (deg)\tRMSE (deg)\tmean R2")
    for path in arguments.results:
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        values = result["overall"]
        score = values["mean_r2"]
        r_squared = "undefined" if score is None else f"{score:.4f}"
        print(f"{path}\t{result['split']}\t{result.get('subset', False)}\t{values['samples']}\t{values['mae_deg']:.4f}\t{values['rmse_deg']:.4f}\t{r_squared}")


if __name__ == "__main__":
    main()
