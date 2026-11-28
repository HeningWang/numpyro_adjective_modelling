"""Explore the size difference x distinguishing property interaction in the two slider studies.

Run from the repository root: python analysis/explore_slider_interaction.py

Part 1 uses the raw ratings with a participant-level Bayesian bootstrap within each
size-difference group (a between-participant factor). Part 2 checks how the colour--form
displays were generated in each group. Part 3 recomputes, from the posterior cell draws of
the behavioural models, the numbers reported in Section 2.3 (pooled cells per display and
the colour--form asymmetry).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILES = {"2a": ROOT / "data/01-slider-data-preprocessed_svg.csv",
         "2b": ROOT / "data/01-slider-data-replication-preprocessed_svg.csv"}
POSTERIORS = {"2a": ROOT / "analysis/summaries/behavioural_pairs/run/study2a_slider/posterior_samples.npz",
              "2b": ROOT / "analysis/summaries/behavioural_pairs/run/study2b_slider/posterior_samples.npz"}
CONTEXTS = ["first", "both", "second"]
SIZES = [f"size_{k}" for k in "ABCDEF"]
DRAWS = 20000
rng = np.random.default_rng(20261128)


def load(study):
    data = pd.read_csv(FILES[study])
    data["y"] = (data.prefer_first_1st - 50) / 100
    data["diff"] = data.sharpness.map({"blurred": "small", "sharp": "large"})
    return data


def group_draws(data, cells):
    """Bayesian-bootstrap draws of each group's cell means, with the observed means."""
    out = {}
    for group in ("small", "large"):
        means = (data[data["diff"] == group]
                 .pivot_table(index="id", columns="cell", values="y", aggfunc="mean")
                 .reindex(columns=cells).to_numpy())
        weights = rng.dirichlet(np.ones(len(means)), DRAWS)
        observed = ~np.isnan(means)
        out[group] = ((weights @ np.nan_to_num(means)) / (weights @ observed), np.nanmean(means, axis=0))
    return out


def summary(draws, point):
    return f"{point:+.3f} [{np.quantile(draws, .025):+.3f},{np.quantile(draws, .975):+.3f}]"


def size_difference_effects(data):
    """Small minus large size difference in each display, and size-sufficient minus the others."""
    for study, frame in data.items():
        for pair in ("dimension_color", "dimension_form", "color_form"):
            subset = frame[frame.combination == pair].assign(cell=lambda z: z.relevant_property)
            draws = group_draws(subset, CONTEXTS)
            effect = {c: (draws["small"][0][:, i] - draws["large"][0][:, i],
                          draws["small"][1][i] - draws["large"][1][i]) for i, c in enumerate(CONTEXTS)}
            interaction = (effect["first"][0] - (effect["both"][0] + effect["second"][0]) / 2,
                           effect["first"][1] - (effect["both"][1] + effect["second"][1]) / 2)
            print(study, f"{pair:16s}", " | ".join(f"{c}: {summary(*effect[c])}" for c in CONTEXTS),
                  "| first minus others:", summary(*interaction))


def colour_form_displays(data):
    """Sizes in colour--form displays: same values in both groups, identical displays only in 2b."""
    for study, frame in data.items():
        subset = frame[frame.combination == "color_form"].drop_duplicates(
            ["item", "sharpness", "relevant_property"] + SIZES)
        for group, rows in subset.groupby("sharpness"):
            values = rows[SIZES].to_numpy().ravel()
            print(study, group, "sizes:", np.unique(values), "mean", values.mean().round(2))
        vectors = subset.groupby(["item", "relevant_property", "sharpness"])[SIZES].apply(
            lambda m: tuple(sorted(map(tuple, m.to_numpy())))).unstack("sharpness")
        print(study, "items with identical size vectors in both groups:",
              round((vectors["sharp"] == vectors["blurred"]).mean(), 3), "of", len(vectors))


def posterior_numbers():
    """Pooled cells and the colour--form asymmetry reported in Section 2.3."""
    pairs = [("size", "colour"), ("size", "form"), ("colour", "form")]
    conditions = [f"{a}_{b}:{c}" for a, b in pairs for c in (a, "both", b)]
    index = {cell: i for i, cell in enumerate((c, d) for c in conditions for d in ("small", "large"))}
    for study, path in POSTERIORS.items():
        cells = np.load(path)["cell"].reshape(-1, len(index))
        pooled = {c: (cells[:, index[(c, "small")]] + cells[:, index[(c, "large")]]) / 2 for c in conditions}
        print(study, " | ".join(f"{c}: {summary(v, np.median(v))}" for c, v in pooled.items()))
        asymmetry = pooled["colour_form:colour"] + pooled["colour_form:form"]
        print(study, "colour-form asymmetry (colour-sufficient plus form-sufficient):",
              summary(asymmetry, np.median(asymmetry)))


if __name__ == "__main__":
    ratings = {study: load(study) for study in FILES}
    size_difference_effects(ratings)
    colour_form_displays(ratings)
    posterior_numbers()
