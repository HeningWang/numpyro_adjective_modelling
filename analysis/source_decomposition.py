"""Two-step and Shapley decompositions of the source contributions (intermediate speaker).

Step 1 compares the model with the stable order term alone against the model without
any source. Step 2 estimates what each context-specific source (informativeness,
salience) adds beyond the stable order term, averaged over whether the other one is
included, which is the Shapley value of the two-player game played on top of the
convention. The full three-player Shapley decomposition is reported alongside.

Inputs follow reframing_contrasts.py: factors/K-HKO__{label}_pointwise_factors.csv and
slider/{label}/K-HKO_cells.csv for the eight subsets of the three components.
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

import reframing_contrasts as rc

MODEL = "K-HKO"
PLAYERS = ("convention", "informativeness", "salience")
LABELS = {
    frozenset(): "no_all",
    frozenset({"convention"}): "no_info_sal",
    frozenset({"informativeness"}): "no_order_sal",
    frozenset({"salience"}): "no_order_info",
    frozenset({"convention", "informativeness"}): "no_sal",
    frozenset({"convention", "salience"}): "no_info",
    frozenset({"informativeness", "salience"}): "no_order",
    frozenset(PLAYERS): "primary",
}
PRODUCTION = {
    "Production: which adjectives": lambda f: f.length + f.set_given_length,
    "Production: order": lambda f: f.order_given_set,
    "Production: total": lambda f: f.response,
}


def values(factors: Path, slider: Path) -> dict[str, dict[frozenset, np.ndarray]]:
    """Participant totals (production) and R2 draws (ratings) for every subset."""
    out = {measure: {} for measure in [*PRODUCTION, "Ratings: R2"]}
    for subset, label in LABELS.items():
        frame = rc.load_factors(factors, MODEL, label)
        for measure, part in PRODUCTION.items():
            out[measure][subset] = part(frame).groupby(frame.id).sum().to_numpy()
        out["Ratings: R2"][subset] = rc.test_r_squared(slider, MODEL, label)
    return out


def shapley(v: dict[frozenset, np.ndarray], players: tuple[str, ...],
            given: frozenset = frozenset()) -> dict[str, np.ndarray]:
    """Shapley value of each player, with the players in `given` always present."""
    n = len(players)
    out = {}
    for player in players:
        others = [p for p in players if p != player]
        total = 0
        for size in range(n):
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for subset in itertools.combinations(others, size):
                base = given | frozenset(subset)
                total = total + weight * (v[base | {player}] - v[base])
        out[player] = total
    return out


def summarise(measure: str, samples: np.ndarray) -> dict[str, float]:
    if measure == "Ratings: R2":
        return rc.summary(samples.mean(), samples)
    return rc.summary(samples.sum(), rc.participant_bootstrap(samples))


def decomposition(factors: Path, slider: Path) -> pd.DataFrame:
    rows = []
    for measure, v in values(factors, slider).items():
        convention = frozenset({"convention"})
        parts = [("Two-step", "convention", v[convention] - v[frozenset()])]
        context = shapley(v, ("informativeness", "salience"), given=convention)
        parts += [("Two-step", player, value) for player, value in context.items()]
        parts += [("Shapley", player, value) for player, value in shapley(v, PLAYERS).items()]
        for analysis, component, samples in parts:
            rows.append(dict(analysis=analysis, component=component, measure=measure,
                             **summarise(measure, samples)))
    table = pd.DataFrame(rows)
    table["credible"] = np.select([table.lower > 0, table.upper < 0],
                                  ["A better", "B better"], "no credible difference")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--factors", type=Path, required=True)
    parser.add_argument("--slider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    decomposition(args.factors, args.slider).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
