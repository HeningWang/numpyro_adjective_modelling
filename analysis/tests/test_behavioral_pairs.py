from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.behavioral_pairs import (
    CELLS,
    cell_draws,
    contrasts,
    needed_properties,
    prepare,
    production_measures,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_needed_properties_follow_the_distinguishing_property() -> None:
    assert needed_properties("size_colour", "size") == {"D"}
    assert needed_properties("colour_form", "form") == {"F"}
    assert needed_properties("size_form", "both") == {"D", "F"}


def test_production_measures_separate_selection_and_order() -> None:
    frame = pd.DataFrame(
        {
            "pair": ["size_colour"] * 4,
            "context": ["size", "size", "both", "both"],
            "annotation": ["D", "CDF", "CF", "DC"],
        }
    )
    coded = production_measures(frame)
    assert coded["redundant"].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert coded["omission"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert coded["conventional"].tolist() == [1.0, 0.0, 1.0, 1.0]


def test_datasets_match_reported_samples() -> None:
    redundant = prepare(REPO_ROOT, "production_redundant")
    assert len(redundant.outcome) == 9100
    assert redundant.n_participants == 113
    assert len(prepare(REPO_ROOT, "study2a_slider").outcome) == 10606
    assert len(prepare(REPO_ROOT, "study2b_slider").outcome) == 8379
    assert set(np.unique(redundant.cell_index)) == set(range(len(CELLS)))


def test_gaussian_cell_draws_and_contrast_signs() -> None:
    cell = np.zeros((1, 10, len(CELLS)))
    cell[..., 4:6] = -0.2  # size_colour:colour
    draws = cell_draws({"cell": cell}, "gaussian")
    table = contrasts("study2a_slider", draws).set_index(["pair", "contrast"])
    assert np.isclose(
        table.loc[("size_colour", "colour sufficient minus size sufficient"), "median"], -0.2
    )
    assert np.isclose(
        table.loc[("size_colour", "both necessary minus colour sufficient"), "median"], 0.2
    )


def test_size_first_codes_responses_that_combine_size_with_another_adjective() -> None:
    frame = pd.DataFrame(
        {
            "pair": ["size_colour"] * 5,
            "context": ["colour"] * 5,
            "annotation": ["D", "C", "DC", "CD", "CDF"],
        }
    )
    coded = production_measures(frame)
    assert coded["combines_size"].tolist() == [False, False, True, True, True]
    assert coded["size_first"].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]


def test_size_first_fit_uses_size_pairs_and_combined_responses() -> None:
    frame = prepare(REPO_ROOT, "production_size_first").frame
    assert set(frame["pair"]) == {"size_colour", "size_form"}
    assert frame["annotation"].str.contains("D").all()
    assert frame["annotation"].str.len().gt(1).all()
