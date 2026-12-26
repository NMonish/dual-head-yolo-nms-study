"""Figure 3: how each head turns its raw output into final boxes (YOLO26n, 640 px).
Reads data/fig3_boxes.npz (from make_fig3_data.py), data/results_final/timing.csv and the drone photo.
Writes figures/Fig3_output_paths.png"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
STEM = "0000289_05601_d_0000839"
VIEW = (268, 252, 268 + 344, 252 + 215)                  # crop of the photo: x1, y1, x2, y2
CONF = 0.25
BLUE, ORANGE, RED, INK = "#0072B2", "#A84B00", "#B00020", "#333333"
BTINT, OTINT, GREY = "#E4EFF7", "#FBE9DD", "#F3F3F3"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "text.color": INK})

z = np.load(ROOT / "data/fig3_boxes.npz")
photo = plt.imread(ROOT / "figdata/images" / f"{STEM}.jpg")
T = [r for r in csv.DictReader(open(ROOT / "data/results_final/timing.csv")) if r["model"] == "y26n_vd10" and r["imgsz"] == "640"]
POST = {h: float(np.mean([float(r["post_ms"]) for r in T if r["label"] == lab])) for h, lab in (("nms", "nms"), ("free", "nmsfree"))}   # 5 repeats

W, H = 7.2, 4.3
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
PW, PH = 2.304, 1.44                                      # photo size, inches
X1, X2, XM = 0.12, 4.776, 2.74                            # left photo, right photo, middle blocks
MW = 1.72


def block(x, y, w, h, s, fc, ec, bold=False, size=8):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.9))
    bg.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=size, fontweight="bold" if bold else None, linespacing=1.15)


def arrow(x0, y0, x1, y1, c=INK):
    bg.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=8))


def inview(b):
    c = (b[:, :2] + b[:, 2:4]) / 2
    return b[(c[:, 0] > VIEW[0]) & (c[:, 0] < VIEW[2]) & (c[:, 1] > VIEW[1]) & (c[:, 1] < VIEW[3])]


def copies(b):
    """boxes that repeat a higher-scoring box of the same class (IoU >= 0.5)"""
    b = b[np.argsort(-b[:, 4])]; out = []
    for i in range(1, len(b)):
        a, k = b[:i], b[i]
        w = (np.minimum(a[:, 2:4], k[2:4]) - np.maximum(a[:, :2], k[:2])).clip(0).prod(1)
        u = (a[:, 2:4] - a[:, :2]).prod(1) + (k[2:4] - k[:2]).prod() - w
        if ((w / u >= .5) & (a[:, 5] == k[5])).any(): out.append(k)
    return np.array(out).reshape(-1, 6)


def pic(x, y, head, when, col):
    ax = fig.add_axes([x / W, y / H, PW / W, PH / H])
    ax.imshow(photo, interpolation="lanczos"); ax.set_xlim(VIEW[0], VIEW[2]); ax.set_ylim(VIEW[3], VIEW[1])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color(INK)
    b = z[f"{STEM}|{head}|{when}"]; b = inview(b[b[:, 4] >= CONF]); d = copies(b)
    light = "#4DB8FF" if head == "nms" else "#FF9A4D"    # lighter shade of the head colour, readable on the dark road
    for q in b: ax.add_patch(Rectangle(q[:2], *(q[2:4] - q[:2]), fill=False, ec=light, lw=0.9 if when == "after" else 0.7))
    if when == "after":
        for q in d: ax.add_patch(Rectangle(q[:2], *(q[2:4] - q[:2]), fill=False, ec="#FF3B4E", lw=1.2))
    print(head, when, "boxes in view", len(b), "of which copies", len(d), [x.round(2).tolist() for x in d] if when == "after" else "")
    return ax, len(b), d


for head, y0, col, tint, name in (("nms", 2.27, BLUE, BTINT, "NMS head"), ("free", 0.1, ORANGE, OTINT, "NMS-free head")):
    bg.add_patch(FancyBboxPatch((0.03, y0 - 0.05), W - 0.06, 1.99, boxstyle="round,pad=0,rounding_size=0.06", fc="#FAFAFA", ec="#D0D0D0", lw=0.7))
    bg.text(X1, y0 + 1.79, name, color=col, fontsize=9, fontweight="bold", va="center")
    bg.text(X1 + PW, y0 + 1.79, "8,400 positions, 10 classes", ha="right", va="center", fontsize=7)
    y = y0 + 0.21
    _, n0, _ = pic(X1, y, head, "before", col); ax, n1, d = pic(X2, y, head, "after", col)
    bg.text(X1 + PW / 2, y0 + 0.09, f"Before: {n0} boxes in this view", ha="center", va="center", fontsize=7)
    bg.text(X2 + PW / 2, y0 + 0.09, f"After: {n1} boxes" + (f", {len(d)} duplicate{'' if len(d) == 1 else 's'} (red)" if len(d) else ""),
            ha="center", va="center", fontsize=7)
    mid = y + PH / 2
    if head == "nms":
        block(XM, mid + 0.36, MW, 0.25, "1. Confidence threshold", tint, col)
        block(XM, mid + 0.02, MW, 0.25, "2. Rank by confidence", tint, col)
        block(XM, mid - 0.47, MW, 0.40, "3. Compare box overlaps\nand suppress duplicates", tint, col)
        for a, b_ in ((mid + 0.36, mid + 0.27), (mid + 0.02, mid - 0.07)): arrow(XM + MW / 2, a, XM + MW / 2, b_, col)
        where = "Runs after the network engine"
    else:
        block(XM, mid - 0.16, MW, 0.40, "Keep the 300\nhighest scores", tint, col)
        bg.text(XM + MW / 2, mid - 0.31, "No duplicate suppression", ha="center", va="center", fontsize=7)
        where = "Runs inside the network engine"
    bg.text(XM + MW / 2, y0 + 1.79, where, ha="center", va="center", fontsize=7)
    arrow(X1 + PW + 0.04, mid, XM - 0.04, mid, INK); arrow(XM + MW + 0.04, mid, X2 - 0.04, mid, INK)
    bg.text(XM + MW / 2, y0 + 0.09, f"After the engine: {POST[head]:.2f} ms", ha="center", va="center", fontsize=8, fontweight="bold", color=col)
OUT = ROOT / "figures/Fig3_output_paths.png"
fig.savefig(OUT, dpi=400)
print("saved", OUT.name)
