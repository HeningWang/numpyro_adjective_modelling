"""Rebuild the displays participants saw from the rendered SVGs and compare them with the model input.

Usage: python -m data.svg_reconstruction.reconstruct  (from the repository root)
"""
import csv
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from decode_svg import decode  # noqa: E402

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GITHUB = os.path.dirname(ROOT)
STUDIES = {"production": "taishan", "slider": "huashan", "slider_replication": "songshan"}
CAPPED_SIZE = 10  # triangles, squares and circles render sizes 9 and 10 identically
THIRD = {"dc": "form", "df": "colour", "cf": "size"}
PROPS = ("size", "colour", "form")


def critical_keys():
    path = os.path.join(ROOT, "data", "00-stimuli-table-raw.csv")
    rows = csv.DictReader(open(path, encoding="latin1"))
    return sorted({(r["list"], r["item"], r["conditions"]) for r in rows if len(r["conditions"]) == 4},
                  key=lambda k: (int(k[0]), int(k[1]), k[2]))


def display(repo, key):
    stickers = decode(os.path.join(GITHUB, repo, "pictures", f"l{key[0]}pic{key[1]}{key[2]}.svg"))
    targets = [s for s in stickers if s.get("target")]
    if len(stickers) != 6 or len(targets) != 1:
        raise ValueError(f"{repo} {key}: {len(stickers)} stickers, {len(targets)} targets")
    others = [s for s in stickers if not s.get("target")]
    return [{"size": CAPPED_SIZE if s["capped"] else int(round(s["size"])), "colour": s["colour"],
             "form": s["form"], "capped": s["capped"]} for s in targets + others]


def write_displays(name, repo, keys):
    out = os.path.join(HERE, f"displays_{name}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["list", "item", "conditions"] + [f"{p}_{x}" for p in ("size", "color", "form") for x in "ABCDEF"]
                   + [f"capped_{x}" for x in "ABCDEF"])
        table = {}
        for k in keys:
            objs = display(repo, k)
            table[k] = objs
            w.writerow(list(k) + [o[p] for p in PROPS for o in objs] + [o["capped"] for o in objs])
    return table


def big(v):
    return "big" if float(v) >= 7 else int(float(v))


def model_input_displays():
    path = os.path.join(ROOT, "data", "production_model_input.csv")
    out = {}
    for r in csv.DictReader(open(path)):
        k = (r["list"], r["item"], r["conditions"])
        out.setdefault(k, [{"size": r[f"size_{x}"], "colour": r[f"color_{x}"], "form": r[f"form_{x}"]} for x in "ABCDEF"])
    counts = collections.Counter((r["list"], r["item"], r["conditions"]) for r in csv.DictReader(open(path)))
    return out, counts


def same(a, b, prop):
    f = big if prop == "size" else (lambda v: v)
    return f(a[0][prop]) == f(b[0][prop]) and collections.Counter(f(o[prop]) for o in a) == collections.Counter(f(o[prop]) for o in b)


def alone_identifies(objs, prop):
    if prop == "size":
        return all(float(objs[0]["size"]) > float(o["size"]) for o in objs[1:])
    return all(o[prop] != objs[0][prop] for o in objs[1:])


def main():
    keys = critical_keys()
    tables = {name: write_displays(name, repo, keys) for name, repo in STUDIES.items()}
    model, counts = model_input_displays()
    lines = ["# Displays rebuilt from the rendered SVGs", "",
             "Sizes compared as small values 1 to 6 or big (7 and above), since the renderer caps several forms.", ""]
    lines += ["## Production model input against the production pictures", "",
              "| Pair | Property | Role | Displays that match | Responses on matching displays |", "|---|---|---|---|---|"]
    for kind in ("dc", "df", "cf"):
        ks = [k for k in keys if k[2].endswith(kind) and k in model]
        for prop in PROPS:
            role = "outside the pair" if THIRD[kind] == prop else "in the pair"
            ok = [k for k in ks if same(model[k], tables["production"][k], prop)]
            resp = sum(counts[k] for k in ok), sum(counts[k] for k in ks)
            lines.append(f"| {kind} | {prop} | {role} | {len(ok)}/{len(ks)} | {resp[0]}/{resp[1]} |")
    lines += ["", "## Property outside the pair alone identifies the target", "",
              "| Pair | Model input | Production | Slider study | Replication |", "|---|---|---|---|---|"]
    for kind in ("dc", "df", "cf"):
        ks = [k for k in keys if k[2].endswith(kind)]
        prop = THIRD[kind]
        cells = [sum(alone_identifies(model[k], prop) for k in ks if k in model)]
        cells += [sum(alone_identifies(tables[n][k], prop) for k in ks) for n in STUDIES]
        lines.append(f"| {kind} | " + " | ".join(f"{c}/{len(ks)}" for c in cells) + " |")
    lines += ["", "## Slider study against the replication", "", "| Pair | Property | Displays that match |", "|---|---|---|"]
    for kind in ("dc", "df", "cf"):
        ks = [k for k in keys if k[2].endswith(kind)]
        for prop in PROPS:
            ok = sum(same(tables["slider"][k], tables["slider_replication"][k], prop) for k in ks)
            lines.append(f"| {kind} | {prop} | {ok}/{len(ks)} |")
    open(os.path.join(HERE, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
