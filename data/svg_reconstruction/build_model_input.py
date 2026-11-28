"""Write production_model_input_svg.csv: the model input with display columns taken from the production SVGs.

Rows, responses and condition labels are unchanged. Object A is the framed target; B to F follow the
left-to-right order of the remaining stickers. Sizes that the renderer caps (sizes 9 and 10 of
triangles, squares and circles look identical) are written as 10.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from reconstruct import ROOT, display  # noqa: E402

SRC = os.path.join(ROOT, "data", "production_model_input.csv")
OUT = os.path.join(ROOT, "data", "production_model_input_svg.csv")
COLUMNS = {"size": "size", "colour": "color", "form": "form"}


def main():
    cache = {}
    with open(SRC) as f_in, open(OUT, "w", newline="") as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        n = changed = 0
        for row in reader:
            key = (row["list"], row["item"], row["conditions"])
            if key not in cache:
                cache[key] = display("taishan", key)
            new = dict(row)
            for i, obj in enumerate(cache[key]):
                x = "ABCDEF"[i]
                for prop, col in COLUMNS.items():
                    new[f"{col}_{x}"] = str(obj[prop])
            changed += any(new[k] != row[k] for k in row)
            n += 1
            writer.writerow(new)
    print(f"{n} rows written to {OUT}; {changed} rows with changed display columns; {len(cache)} displays")


if __name__ == "__main__":
    main()
