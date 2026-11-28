"""Write slider CSVs whose display columns come from each study's rendered SVGs.

Exp. 2a uses the huashan pictures, Exp. 2b the songshan pictures. All other columns are unchanged.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from reconstruct import ROOT, display  # noqa: E402

JOBS = {"01-slider-data-preprocessed.csv": "huashan", "01-slider-data-replication-preprocessed.csv": "songshan"}
COLUMNS = {"size": "size", "colour": "color", "form": "form"}


def rebuild(name, repo):
    df = pd.read_csv(os.path.join(ROOT, "data", name), low_memory=False)
    crit = df["conditions"].astype(str).str.len() == 4
    cache = {}
    for i in df.index[crit]:
        key = (str(int(float(df.at[i, "list"]))), str(df.at[i, "item"]), str(df.at[i, "conditions"]))
        if key not in cache:
            cache[key] = display(repo, key)
        for j, obj in enumerate(cache[key]):
            for prop, col in COLUMNS.items():
                df.at[i, f"{col}_{'ABCDEF'[j]}"] = obj[prop]
    out = os.path.join(ROOT, "data", name.replace(".csv", "_svg.csv"))
    df.to_csv(out, index=False)
    print(f"{name}: {crit.sum()} critical rows from {len(cache)} displays -> {out}")


if __name__ == "__main__":
    for name, repo in JOBS.items():
        rebuild(name, repo)
