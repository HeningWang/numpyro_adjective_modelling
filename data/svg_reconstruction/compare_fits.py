"""Compare a production fit on the SVG displays with the primary fit on the original model input."""
import sys
import arviz as az
import numpy as np
import pandas as pd

old_path, new_path, csv_path, out = sys.argv[1:5]
UTT = np.array([[0, -1, -1], [0, 1, -1], [0, 1, 2], [0, 2, -1], [0, 2, 1], [1, -1, -1], [1, 0, -1], [1, 0, 2],
                [1, 2, -1], [1, 2, 0], [2, -1, -1], [2, 0, -1], [2, 0, 1], [2, 1, -1], [2, 1, 0]])
THIRD = {"dc": 2, "df": 1, "cf": 0}
NAMES = {"dc": "size-colour", "df": "size-form", "cf": "colour-form"}
rows = pd.read_csv(csv_path, usecols=["conditions", "sharpness"])
pair = rows.conditions.str[2:].to_numpy()
fits = {"original input": az.from_netcdf(old_path), "SVG displays": az.from_netcdf(new_path)}
lines = []

loo = {k: az.loo(v, pointwise=True) for k, v in fits.items()}
pw = {k: v.loo_i.values for k, v in loo.items()}
diff = pw["SVG displays"] - pw["original input"]
lines += ["## PSIS-LOO", "", "| Fit | ELPD | SE | Pareto k > .7 |", "|---|---|---|---|"]
for k, v in loo.items():
    lines.append(f"| {k} | {v.elpd_loo:.1f} | {v.se:.1f} | {(v.pareto_k.values > .7).sum()} |")
lines += ["", f"Paired difference, SVG minus original: {diff.sum():.1f} (SE {np.sqrt(len(diff)) * diff.std():.1f})", ""]
lines += ["| Pair | ELPD difference |", "|---|---|"]
for p in THIRD:
    lines.append(f"| {NAMES[p]} | {diff[pair == p].sum():.1f} |")

lines += ["", "## Posterior means (95% interval)", "", "| Parameter | Original input | SVG displays |", "|---|---|---|"]
post = {k: v.posterior for k, v in fits.items()}
for name in post["original input"].data_vars:
    a = post["original input"][name]
    if a.ndim != 2:
        continue
    cells = []
    for k in fits:
        x = post[k][name].values.ravel()
        cells.append(f"{x.mean():.3f} [{np.quantile(x, .025):.3f}, {np.quantile(x, .975):.3f}]")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")

obs = fits["original input"].observed_data["obs"].values.astype(int)
mentions = np.zeros((15, 3), bool)
for u, seq in enumerate(UTT):
    for s in seq[seq >= 0]:
        mentions[u, s] = True
lines += ["", "## Mention of the property outside the pair", "",
          "| Pair | Observed | Original input | SVG displays |", "|---|---|---|---|"]
for p, prop in THIRD.items():
    m = pair == p
    cells = [f"{mentions[obs[m], prop].mean():.3f}"]
    for k, v in fits.items():
        pp = v.posterior_predictive["obs"].values.reshape(-1, len(obs)).astype(int)[:, m]
        cells.append(f"{mentions[pp, prop].mean():.3f}")
    lines.append(f"| {NAMES[p]} | " + " | ".join(cells) + " |")

lines += ["", "## Utterance distribution by condition", "", "Mean absolute difference between predicted and observed proportions over 9 conditions x 2 size differences x 15 utterances.", ""]
key = rows.conditions.to_numpy() + "_" + rows.sharpness.to_numpy()
for k, v in fits.items():
    pp = v.posterior_predictive["obs"].values.reshape(-1, len(obs)).astype(int)
    errs = []
    for c in np.unique(key):
        m = key == c
        o = np.bincount(obs[m], minlength=15) / m.sum()
        q = np.stack([np.bincount(r, minlength=15) for r in pp[::50, m]]).mean(0) / m.sum()
        errs.append(np.abs(o - q).mean())
    lines.append(f"- {k}: {np.mean(errs):.4f}")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
