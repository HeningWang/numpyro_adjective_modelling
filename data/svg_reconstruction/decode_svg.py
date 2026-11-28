"""Decode the six stickers of a rendered display SVG (taishan/huashan/songshan picture script)."""
import re, sys, math
RGB = {"90%,65%,0%": "orange", "35%,70%,90%": "blue", "55%,51%,53%": "grey",
       "53%,27%,7%": "brown", "0%,0%,0%": "black", "67%,100%,18%": "green"}
# width per unit of size degree, and the cap on width imposed by adjust_size
UNIT = {"triangle": (22.5, 150), "quadrat": (18, 120), "diamond": (16, 160),
        "circle": (21, 140), "heart": (15, None), "star": (5 * (1 + 2 / math.cos(math.pi / 5)), None)}
PATH = re.compile(r'<path\b([^>]*)/?>')

def _coords(d):
    nums = list(map(float, re.findall(r'-?\d+\.?\d*', d)))
    return nums[0::2], nums[1::2]

def _shape(d, xs, ys):
    if "C" in d:
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        return "circle" if abs(w - h) < 0.05 * w else "heart"
    n_lines = d.count("L")
    if n_lines >= 9:
        return "star"
    if "Z" not in d:
        return "triangle"
    return "quadrat" if len({round(x, 3) for x in xs}) <= 2 else "diamond"

def decode(path):
    text = open(path).read()
    stickers, frame_x = [], None
    for attrs in PATH.findall(text):
        d = re.search(r'\bd="([^"]*)"', attrs)
        style = re.search(r'style="([^"]*)"', attrs)
        if not d or not style:
            continue
        d, style = d.group(1), style.group(1)
        fill = re.search(r'fill:rgb\(([^)]*)\)', style)
        xs, ys = _coords(d)
        if not fill or "fill:none" in style:
            if "stroke" in style and max(xs) - min(xs) > 150:
                frame_x = min(xs)
            continue
        if fill.group(1) == "90%,90%,90%":
            continue
        shape = _shape(d, xs, ys)
        width = max(xs) - min(xs)
        unit, cap = UNIT[shape]
        capped = cap is not None and width >= cap - 0.5
        stickers.append({"x": min(xs), "colour": RGB.get(fill.group(1), fill.group(1)),
                         "form": shape, "size": None if capped else round(width / unit, 2),
                         "capped": capped})
    stickers.sort(key=lambda s: s["x"])
    if frame_x is not None:
        target = min(range(len(stickers)), key=lambda i: abs((50 + 190 * i) - frame_x))
        for i, s in enumerate(stickers):
            s["target"] = i == target
    return stickers

if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        for s in decode(p):
            print("  ", s)
