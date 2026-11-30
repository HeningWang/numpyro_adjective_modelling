"""Baseline-only salience: constant across displays, primary salience unchanged."""
import os

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import modelSpecification as ms  # noqa: E402

STATES = np.array([[[10, 1, 1], [1, 0, 1], [2, 0, 0], [2, 0, 1], [2, 1, 0], [1, 0, 0]],
                   [[9, 1, 0], [10, 0, 0], [9, 0, 1], [10, 0, 0], [9, 0, 1], [2, 0, 0]]], float)


def features(mode, monkeypatch):
    monkeypatch.setenv("ADJ_SALIENCE_MODE", mode)
    return ms.precompute_principled_discovery_features(STATES, np.array([1., 0.]), recursive=False)


def test_baseline_is_constant_centred_preference(monkeypatch):
    f = features("baseline", monkeypatch)
    expected = np.array([0., 1., .25]) - np.mean([0., 1., .25])
    np.testing.assert_allclose(np.asarray(f["salience"]), np.tile(expected, (2, 1)), atol=1e-7)


def test_primary_unchanged_and_varies_with_display(monkeypatch):
    f = features("primary", monkeypatch)
    direct = np.stack([np.asarray(ms._visual_salience_scores(s, k)) for s, k in zip(STATES, [1., 0.])])
    np.testing.assert_allclose(np.asarray(f["salience"]), direct, atol=1e-7)
    assert not np.allclose(direct[0], direct[1])


def test_unknown_mode_rejected(monkeypatch):
    monkeypatch.setenv("ADJ_SALIENCE_MODE", "contrast")
    try:
        ms.salience_mode()
    except ValueError:
        return
    raise AssertionError("unknown mode accepted")


def test_scene_variation_ignores_which_object_is_target():
    import pandas as pd
    row = {**{f"size_{c}": s for c, s in zip("ABCDEF", [9, 9, 2, 2, 2, 2])},
           **{f"color_{c}": v for c, v in zip("ABCDEF", ["blue"] + ["red"] * 5)},
           **{f"form_{c}": "circle" for c in "ABCDEF"}}
    swapped = {**row, "color_A": "red", "color_B": "blue"}
    v = ms.scene_variation(pd.DataFrame([row, swapped]))
    np.testing.assert_allclose(v[0], v[1])
    assert v[0, 2] == 0 and 0 < v[0, 1] < v[0, 0] < 1


def test_free_mode_needs_scene_variation(monkeypatch):
    monkeypatch.setenv("ADJ_SALIENCE_MODE", "free")
    try:
        ms.precompute_principled_discovery_features(STATES, np.array([1., 0.]), recursive=False)
    except ValueError:
        return
    raise AssertionError("free mode ran without scene variation")
