"""Bayesian behavioural analyses over all three adjective pairs.

Each display belongs to one adjective pair (size--colour, size--form or
colour--form) and names the property that distinguishes the target: either
property of the pair alone, or both.  Production is summarised by two
selection measures (redundant adjective use, omission of a needed property)
and one ordering measure (conventional size < colour < form order among
responses with more than one adjective); slider ratings are centred so that
positive values favour the conventional order of the pair.

Every model uses cell means for the 18 cells (nine displays by two size
differences), participant effects for each display, and, in production,
item effects.  Posterior draws are converted into population-marginal cell
means and contrasts on the outcome scale.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from analysis.behavioral_bayes import _sampler_diagnostics, _sha256, _source_commit


PAIRS = {
    "dimension_color": ("size", "colour"),
    "dimension_form": ("size", "form"),
    "color_form": ("colour", "form"),
}
PROPERTY_CODE = {"size": "D", "colour": "C", "form": "F"}
SIZE_PAIRS = ("size_colour", "size_form")
CONVENTIONAL_RANK = {"D": 0, "C": 1, "F": 2}
SIZE_DIFFERENCE = {"blurred": "small", "sharp": "large"}
# Within each pair: conventionally earlier property sufficient, both
# necessary, conventionally later property sufficient.
CONDITIONS = tuple(
    f"{'_'.join(pair)}:{context}"
    for pair in PAIRS.values()
    for context in (pair[0], "both", pair[1])
)
CELLS = tuple(
    (condition, difference)
    for condition in CONDITIONS
    for difference in ("small", "large")
)
FIT_SEEDS = {
    "production_redundant": 3401,
    "production_omission": 3402,
    "production_conventional": 3403,
    "study2a_slider": 3404,
    "study2b_slider": 3405,
    "production_size_first": 3406,
}
FIT_IDS = tuple(FIT_SEEDS)


@dataclass(frozen=True)
class PreparedData:
    fit_id: str
    likelihood: str
    outcome: np.ndarray
    cell_index: np.ndarray
    condition_index: np.ndarray
    participant_index: np.ndarray
    n_participants: int
    item_index: np.ndarray | None
    n_items: int
    frame: pd.DataFrame


def _codes(frame: pd.DataFrame) -> pd.DataFrame:
    """Add pair, distinguishing property, condition and size difference."""
    unknown = set(frame["combination"]).difference(PAIRS)
    if unknown:
        raise ValueError(f"unknown adjective pairs: {sorted(unknown)}")
    pair = frame["combination"].map(PAIRS)
    position = frame["relevant_property"].map({"first": 0, "second": 1, "both": None})
    context = [
        "both" if pd.isna(index) else members[int(index)]
        for members, index in zip(pair, position)
    ]
    return frame.assign(
        pair=pair.map("_".join),
        context=context,
        condition=[f"{'_'.join(p)}:{c}" for p, c in zip(pair, context)],
        size_difference=frame["sharpness"].map(SIZE_DIFFERENCE),
    )


def needed_properties(pair: str, context: str) -> frozenset[str]:
    members = pair.split("_")
    chosen = members if context == "both" else [context]
    return frozenset(PROPERTY_CODE[name] for name in chosen)


def production_measures(frame: pd.DataFrame) -> pd.DataFrame:
    """Code selection and ordering measures from the annotated strings."""
    mentioned = frame["annotation"].map(frozenset)
    needed = [needed_properties(p, c) for p, c in zip(frame["pair"], frame["context"])]
    complete = [n <= m for n, m in zip(needed, mentioned)]
    return frame.assign(
        omission=[float(not ok) for ok in complete],
        redundant=[
            float(ok and len(m) > len(n))
            for ok, n, m in zip(complete, needed, mentioned)
        ],
        n_adjectives=frame["annotation"].str.len(),
        conventional=frame["annotation"].map(
            lambda s: float(list(s) == sorted(s, key=CONVENTIONAL_RANK.get))
        ),
        combines_size=frame["annotation"].map(lambda s: "D" in s and len(s) > 1),
        size_first=frame["annotation"].map(lambda s: float(s.startswith("D"))),
    )


def load_production(repo_root: Path) -> pd.DataFrame:
    frame = pd.read_csv(repo_root / "data/01-production-data-preprocessed.csv")
    frame = frame.loc[frame["annotation"].notna() & frame["annotation"].ne("")]
    keys = ["id", "item", "conditions"]
    if frame.groupby(keys)["annotation"].nunique().gt(1).any():
        raise ValueError("production trials contain conflicting annotations")
    frame = frame.drop_duplicates(keys).copy()
    return production_measures(_codes(frame))


def load_slider(repo_root: Path, study: str) -> pd.DataFrame:
    if study == "study2a_slider":
        frame = pd.read_csv(repo_root / "data/01-slider-data-preprocessed.csv")
        rating = frame["prefer_first_1st"] / 100.0 - 0.5
    else:
        frame = pd.read_csv(repo_root / "data/01-slider-data-replication-preprocessed.csv")
        rating = frame["rating_centered"]
    if rating.isna().any():
        raise ValueError(f"{study}: missing ratings")
    return _codes(frame.assign(rating=rating.astype(float)))


def _index(values: pd.Series, labels: Sequence[Any] | None = None) -> tuple[np.ndarray, int]:
    labels = sorted(values.unique()) if labels is None else list(labels)
    lookup = {label: i for i, label in enumerate(labels)}
    if not set(values.unique()) <= set(lookup):
        raise ValueError("values outside the expected levels")
    return values.map(lookup).to_numpy(dtype=np.int32), len(labels)


def prepare(repo_root: Path, fit_id: str) -> PreparedData:
    if fit_id.startswith("production"):
        frame = load_production(repo_root)
        measure = fit_id.removeprefix("production_")
        if measure == "conventional":
            frame = frame.loc[frame["n_adjectives"].gt(1)]
        if measure == "size_first":
            # Responses that combine size with another adjective, in the two size pairs.
            frame = frame.loc[frame["combines_size"] & frame["pair"].isin(SIZE_PAIRS)]
        outcome, likelihood = frame[measure].to_numpy(dtype=float), "bernoulli"
        item_index, n_items = _index(frame["conditions"] + ":" + frame["item"].astype(str))
    else:
        frame = load_slider(repo_root, fit_id)
        outcome, likelihood = frame["rating"].to_numpy(dtype=float), "gaussian"
        item_index, n_items = None, 0
    cell_index, _ = _index(
        pd.Series(list(zip(frame["condition"], frame["size_difference"])), index=frame.index),
        CELLS,
    )
    condition_index, _ = _index(frame["condition"], CONDITIONS)
    participant_index, n_participants = _index(frame["id"].astype(str))
    return PreparedData(
        fit_id, likelihood, outcome, cell_index, condition_index,
        participant_index, n_participants, item_index, n_items, frame,
    )


def _model(prepared: PreparedData):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    gaussian = prepared.likelihood == "gaussian"
    cell_scale = 0.30 if gaussian else 1.5
    participant_prior = 0.20 if gaussian else 1.0

    def model(cell_index, condition_index, participant_index, outcome=None, item_index=None):
        cell = numpyro.sample("cell", dist.Normal(0, cell_scale).expand([len(CELLS)]).to_event(1))
        participant_scale = numpyro.sample(
            "participant_scale", dist.HalfNormal(participant_prior).expand([len(CONDITIONS)]).to_event(1)
        )
        with numpyro.plate("participant", prepared.n_participants):
            participant_z = numpyro.sample(
                "participant_z", dist.Normal(0, 1).expand([len(CONDITIONS)]).to_event(1)
            )
        effect = (participant_z * participant_scale)[participant_index, condition_index]
        linear = cell[cell_index] + effect
        if item_index is not None:
            item_scale = numpyro.sample("item_scale", dist.HalfNormal(1.0))
            with numpyro.plate("item", prepared.n_items):
                item_z = numpyro.sample("item_z", dist.Normal(0, 1))
            linear = linear + item_scale * item_z[item_index]
        if gaussian:
            sigma = numpyro.sample("residual_scale", dist.HalfNormal(0.25))
            numpyro.sample("obs", dist.Normal(linear, sigma), obs=outcome)
        else:
            numpyro.sample("obs", dist.Bernoulli(logits=linear), obs=outcome)

    return model


def fit(prepared: PreparedData, output_dir: Path, *, warmup: int, samples: int,
        chains: int, target_accept: float, max_tree_depth: int) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from numpyro.infer import MCMC, NUTS

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"FIT_START fit={prepared.fit_id} n={len(prepared.outcome)}", flush=True)
    mcmc = MCMC(
        NUTS(_model(prepared), target_accept_prob=target_accept, max_tree_depth=max_tree_depth),
        num_warmup=warmup, num_samples=samples, num_chains=chains,
        chain_method="vectorized", progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(FIT_SEEDS[prepared.fit_id]),
        cell_index=jnp.asarray(prepared.cell_index),
        condition_index=jnp.asarray(prepared.condition_index),
        participant_index=jnp.asarray(prepared.participant_index),
        outcome=jnp.asarray(prepared.outcome),
        item_index=None if prepared.item_index is None else jnp.asarray(prepared.item_index),
        extra_fields=("diverging", "num_steps", "energy"),
    )
    posterior = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    extras = {k: np.asarray(v) for k, v in mcmc.get_extra_fields(group_by_chain=True).items()}
    keep = {k: v for k, v in posterior.items() if not k.endswith("_z")}
    diagnostics = _sampler_diagnostics(keep, extras, max_tree_depth)
    np.savez_compressed(output_dir / "posterior_samples.npz", **keep)
    metadata = {
        "fit_id": prepared.fit_id, "likelihood": prepared.likelihood,
        "n_observations": int(len(prepared.outcome)),
        "n_participants": prepared.n_participants, "n_items": prepared.n_items,
        "seed": FIT_SEEDS[prepared.fit_id], "warmup": warmup, "samples": samples,
        "chains": chains, "target_accept": target_accept,
    }
    record = {**metadata, **diagnostics}
    (output_dir / "fit.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"FIT_COMPLETE {json.dumps(diagnostics, sort_keys=True)}", flush=True)
    return record


def cell_draws(samples: Mapping[str, np.ndarray], likelihood: str) -> np.ndarray:
    """Population-marginal cell means, shape (draw, cell)."""
    linear = np.asarray(samples["cell"], dtype=float).reshape(-1, len(CELLS))
    if likelihood == "gaussian":
        return linear
    scale = np.asarray(samples["participant_scale"], dtype=float).reshape(-1, len(CONDITIONS))
    variance = np.repeat(scale**2, 2, axis=1)
    if "item_scale" in samples:
        variance = variance + np.asarray(samples["item_scale"], dtype=float).reshape(-1, 1) ** 2
    nodes, weights = np.polynomial.hermite.hermgauss(30)
    logits = linear[..., None] + np.sqrt(2.0 * variance[..., None]) * nodes
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
    return np.sum(probability * weights, axis=-1) / math.sqrt(math.pi)


def _interval(values: np.ndarray) -> dict[str, float]:
    lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975])
    return {"median": float(median), "lower": float(lower), "upper": float(upper),
            "p_positive": float(np.mean(values > 0))}


def summarise_cells(prepared: PreparedData, draws: np.ndarray) -> pd.DataFrame:
    frame = prepared.frame.assign(_y=prepared.outcome)
    observed = frame.groupby(["condition", "size_difference"])["_y"].agg(["mean", "size"])
    rows = []
    for j, (condition, difference) in enumerate(CELLS):
        pair, context = condition.split(":")
        if (condition, difference) not in observed.index:
            continue  # cells outside the fit's subset (size-first uses the size pairs)
        mean, n = observed.loc[(condition, difference)]
        rows.append({"fit": prepared.fit_id, "pair": pair, "context": context,
                     "size_difference": difference, "observed": float(mean),
                     "n": int(n), **_interval(draws[:, j])})
    return pd.DataFrame(rows)


def contrasts(fit_id: str, draws: np.ndarray) -> pd.DataFrame:
    """Context gradient within each pair and size-difference effects."""
    cell = {c: draws[:, j] for j, c in enumerate(CELLS)}
    mean = lambda condition: (cell[(condition, "small")] + cell[(condition, "large")]) / 2
    rows = []
    for earlier, later in PAIRS.values():
        pair = f"{earlier}_{later}"
        first, both, last = (mean(f"{pair}:{c}") for c in (earlier, "both", later))
        for name, values in (
            (f"{earlier} sufficient minus both necessary", first - both),
            (f"both necessary minus {later} sufficient", both - last),
            (f"{later} sufficient minus {earlier} sufficient", last - first),
            (f"{later} sufficient", last),
        ):
            rows.append({"fit": fit_id, "pair": pair, "contrast": name, **_interval(values)})
    for condition in CONDITIONS:
        pair, context = condition.split(":")
        rows.append({
            "fit": fit_id, "pair": pair,
            "contrast": f"{context}: small minus large size difference",
            **_interval(cell[(condition, "small")] - cell[(condition, "large")]),
        })
    rows.extend(_pooled_size_contrasts(fit_id, cell))
    return pd.DataFrame(rows)


def _pooled_size_contrasts(fit_id: str, cell: Mapping[tuple[str, str], np.ndarray]) -> list[dict[str, Any]]:
    """Size-difference effects with size--colour and size--form pooled, as in
    Schlotterbeck and Wang (2023), and the corresponding colour--form effect.

    The interaction is the advantage of the display in which the focal property
    alone is sufficient over the mean of the other two displays of its pair.
    """
    def advantage(pair: str, focal: str, difference: str) -> np.ndarray:
        others = [c for c in CONDITIONS if c.startswith(f"{pair}:") and c != f"{pair}:{focal}"]
        return cell[(f"{pair}:{focal}", difference)] - np.mean([cell[(c, difference)] for c in others], axis=0)

    size_pairs = ("size_colour", "size_form")
    pooled = lambda values: np.mean(values, axis=0)
    rows = [
        ("size_pairs", "size sufficient: small minus large size difference",
         pooled([cell[(f"{p}:size", "small")] - cell[(f"{p}:size", "large")] for p in size_pairs])),
        ("size_pairs", "all displays: small minus large size difference",
         pooled([cell[(c, "small")] - cell[(c, "large")] for c in CONDITIONS if c.split(":")[0] in size_pairs])),
        ("size_pairs", "size-sufficient advantage: small minus large size difference",
         pooled([advantage(p, "size", "small") - advantage(p, "size", "large") for p in size_pairs])),
        ("colour_form", "form-sufficient advantage: small minus large size difference",
         advantage("colour_form", "form", "small") - advantage("colour_form", "form", "large")),
    ]
    return [{"fit": fit_id, "pair": pair, "contrast": name, **_interval(values)} for pair, name, values in rows]


def summarise(repo_root: Path, run_dir: Path, paper_data_dir: Path | None) -> None:
    cells, tests, diagnostics = [], [], []
    for fit_id in FIT_IDS:
        record = json.loads((run_dir / fit_id / "fit.json").read_text())
        with np.load(run_dir / fit_id / "posterior_samples.npz") as archive:
            posterior = {k: archive[k] for k in archive.files}
        prepared = prepare(repo_root, fit_id)
        draws = cell_draws(posterior, record["likelihood"])
        cells.append(summarise_cells(prepared, draws))
        observed_pairs = set(prepared.frame["pair"])
        fit_tests = contrasts(fit_id, draws)
        tests.append(fit_tests.loc[fit_tests["pair"].isin(observed_pairs | {"size_pairs"})])
        diagnostics.append(record)
    outputs = {
        "behavioural_pairs_cells.csv": pd.concat(cells, ignore_index=True),
        "behavioural_pairs_contrasts.csv": pd.concat(tests, ignore_index=True),
        "behavioural_pairs_diagnostics.csv": pd.DataFrame(diagnostics),
    }
    for directory in filter(None, (run_dir / "summary", paper_data_dir)):
        directory.mkdir(parents=True, exist_ok=True)
        for name, frame in outputs.items():
            frame.to_csv(directory / name, index=False)
    print(json.dumps({"status": "summary_complete", "run_dir": str(run_dir)}), flush=True)


def _participant_means(frame: pd.DataFrame, columns: Sequence[str], keys: Sequence[str]) -> pd.DataFrame:
    """Mean participant-level proportions with normal 95% intervals."""
    per_participant = frame.groupby([*keys, "id"])[list(columns)].mean().reset_index()
    long = per_participant.melt(id_vars=[*keys, "id"], value_vars=list(columns), var_name="measure")
    summary = long.groupby([*keys, "measure"])["value"].agg(["mean", "std", "count"]).reset_index()
    half_width = 1.96 * summary["std"] / np.sqrt(summary["count"])
    return summary.assign(lower=summary["mean"] - half_width, upper=summary["mean"] + half_width)


def _identifies(objects: Sequence[tuple[int, str, str]], properties: frozenset[str]) -> bool:
    """Whether the target (first object) is the only object with the given values."""
    def value(obj: tuple[int, str, str], code: str) -> Any:
        return {"D": obj[0] >= 9, "C": obj[1], "F": obj[2]}[code]
    target = objects[0]
    return all(
        any(value(obj, code) != value(target, code) for code in properties)
        for obj in objects[1:]
    )


def display_examples(repo_root: Path) -> pd.DataFrame:
    """One verified display per condition and size difference for the schematic."""
    frame = _codes(pd.read_csv(repo_root / "data/01-production-data-preprocessed.csv"))
    rows = []
    for (condition, difference), group in frame.groupby(["condition", "size_difference"]):
        pair, context = condition.split(":")
        needed = needed_properties(pair, context)
        others = [frozenset({PROPERTY_CODE[p]}) for p in pair.split("_")]
        for _, trial in group.sort_values(["item", "id"]).iterrows():
            objects = [(int(trial[f"size_{k}"]), trial[f"color_{k}"], trial[f"form_{k}"]) for k in "ABCDEF"]
            sufficient = _identifies(objects, needed)
            minimal = all(not _identifies(objects, single) for single in others if single < needed)
            insufficient = all(not _identifies(objects, single) for single in others if single != needed)
            if sufficient and (minimal if context == "both" else insufficient):
                break
        else:
            raise ValueError(f"no display with the intended structure for {condition}, {difference}")
        rows.extend(
            {"pair": pair, "context": context, "size_difference": difference, "position": i,
             "target": i == 0, "size": s, "colour": c, "form": f}
            for i, (s, c, f) in enumerate(objects)
        )
    return pd.DataFrame(rows)


def describe(repo_root: Path, paper_data_dir: Path) -> None:
    frame = load_production(repo_root)
    keys = ["pair", "context", "size_difference"]
    selection = _participant_means(
        frame.assign(minimal=1.0 - frame["redundant"] - frame["omission"]),
        ["minimal", "redundant", "omission"], keys,
    )
    strings = pd.get_dummies(frame["annotation"], dtype=float)
    distribution = _participant_means(pd.concat([frame, strings], axis=1), list(strings.columns), keys)
    paper_data_dir.mkdir(parents=True, exist_ok=True)
    selection.to_csv(paper_data_dir / "production_pairs_selection.csv", index=False)
    distribution.to_csv(paper_data_dir / "production_pairs_strings.csv", index=False)
    display_examples(repo_root).to_csv(paper_data_dir / "display_examples.csv", index=False)
    print(json.dumps({"status": "describe_complete"}), flush=True)


def fit_all(repo_root: Path, run_dir: Path, **settings: Any) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_commit": _source_commit(repo_root),
        "settings": settings,
        "data_hashes": {
            name: _sha256(repo_root / "data" / name)
            for name in ("01-production-data-preprocessed.csv",
                         "01-slider-data-preprocessed.csv",
                         "01-slider-data-replication-preprocessed.csv")
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for fit_id in FIT_IDS:
        fit(prepare(repo_root, fit_id), run_dir / fit_id, **settings)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit-all", "summarize", "describe"))
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--run-dir")
    parser.add_argument("--paper-data-dir")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.90)
    parser.add_argument("--max-tree-depth", type=int, default=9)
    args = parser.parse_args(argv)
    root = Path(args.repo_root).resolve()
    if args.command == "describe":
        describe(root, Path(args.paper_data_dir or "paper/data").resolve())
        return 0
    if args.run_dir is None:
        parser.error("--run-dir is required for fitting and summarising")
    run_dir = Path(args.run_dir).resolve()
    if args.command == "fit-all":
        fit_all(root, run_dir, warmup=args.warmup, samples=args.samples, chains=args.chains,
                target_accept=args.target_accept, max_tree_depth=args.max_tree_depth)
    else:
        summarise(root, run_dir, None if args.paper_data_dir is None else Path(args.paper_data_dir).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
