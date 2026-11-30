"""Predicted and observed context gradients of the slider ratings, per adjective pair.

The gradient of a pair is the logit preference for its conventional order where the first
property alone identifies the target minus where the second property alone does.
Usage: python analysis/slider_gradients.py --slider DIR --output paper/data/slider_gradients.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reframing_contrasts import rating_summaries, PAIRS

VARIANTS = [("K-HKO", "primary", "Intermediate"), ("K-HKO", "no_order", "Without stable order term"),
            ("K-HKO", "no_info", "Without informativeness"), ("K-HKO", "no_sal", "Without salience"),
            ("G-HO", "primary", "Global speaker"), ("I-HO", "primary", "Fully incremental speaker")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for model, label, name in VARIANTS:
        cells = pd.read_csv(args.slider / label / f"{model}_cells.csv")
        draws = rating_summaries(cells, np.load(args.slider / label / f"{model}_cell_draws.npy"))
        observed = rating_summaries(cells, cells.observed.to_numpy()[None, :])
        for i, pair in enumerate(PAIRS):
            g = draws["Ratings: context gradient"][:, i]
            rows.append(dict(variant=name, pair=pair, estimate=g.mean(),
                             lower=np.quantile(g, .025), upper=np.quantile(g, .975),
                             observed=observed["Ratings: context gradient"][0, i]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
