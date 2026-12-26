"""Figure 4: from the trained model to the measurements on the Jetson (method only, no results).
Reads jetson_figs/board_topdown.png (cropped only), figdata/images/..., data/fig3_boxes.npz; writes figures/Fig4_jetson_pipeline.png
Settings are those of scripts/jetson_final_run.py"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
STEM = "0000289_05601_d_0000839"; VIEW = (268, 252, 612, 467)
BLUE, ORANGE, RED, INK = "#0072B2", "#A84B00", "#B00020", "#333333"
BT, OT, RT, GREEN, YEL, PUR, GREY = "#E4EFF7", "#FBE9DD", "#FBE6E9", "#D5EBCB", "#FFF4CC", "#E4DAF0", "#EDEDED"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK})
W, H = 7.2, 4.45
fig = plt.figure(figsize=(W, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")


def zone(x, y, w, h, letter, title):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc="#FAFAFA", ec="#D0D0D0", lw=0.7))
    bg.text(x + 0.09, y + h - 0.16, letter, fontsize=10, fontweight="bold", va="center"); bg.text(x + 0.27, y + h - 0.16, title, fontsize=9, va="center")


def block(x, y, w, h, s, fc, ec=INK, size=8, color=INK, lw=0.8):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw))
    bg.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=size, linespacing=1.2, color=color)


def arrow(x0, y0, x1, y1, c=INK, style="-|>"):
    bg.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=style, color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=8))


def photo(x, y, w, h, img, view):
    ax = fig.add_axes([x / W, y / H, w / W, h / H]); ax.imshow(img, interpolation="lanczos")
    ax.set_xlim(view[0], view[2]); ax.set_ylim(view[3], view[1]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color(INK)
    return ax


# ---------- (a) build
zone(0.03, 2.27, 5.02, 2.13, "a", "Building the engines on the board")
block(0.15, 3.08, 0.78, 0.46, "Trained\nmodel", GREEN); block(1.13, 3.08, 0.66, 0.46, "ONNX\nfile", GREY); block(1.99, 3.08, 0.84, 0.46, "TensorRT\nbuilder", PUR)
arrow(0.95, 3.31, 1.11, 3.31); arrow(1.81, 3.31, 1.97, 3.31)
block(1.50, 2.39, 1.38, 0.38, "300 training images\nset the INT8 ranges", YEL, size=7); arrow(2.41, 2.79, 2.41, 3.06)
X = 3.26
for y, prec in ((3.36, "FP16"), (2.44, "INT8")):
    bg.text(X + 0.17, y + 0.33, prec, fontsize=8, fontweight="bold", ha="center", va="center", rotation=90)
    bg.add_patch(FancyBboxPatch((X, y - 0.03), 1.70, 0.72, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec="#9A9A9A", lw=0.7, zorder=0.5))
block(X + 0.34, 3.71, 1.28, 0.28, "NMS head", BT, BLUE); block(X + 0.34, 3.37, 1.28, 0.28, "NMS-free head", OT, ORANGE)
block(X + 0.34, 2.79, 1.28, 0.28, "NMS head", BT, BLUE)
block(X + 0.34, 2.45, 1.28, 0.28, "NMS-free: not built", RT, RED, size=7, color=RED)
bg.plot([2.85, 3.05, 3.05], [3.31, 3.31, 3.69], color=INK, lw=1.1, solid_capstyle="butt"); bg.plot([3.05, 3.05], [3.31, 2.77], color=INK, lw=1.1)
arrow(3.044, 3.69, X - 0.02, 3.69); arrow(3.044, 2.77, X - 0.02, 2.77)

# ---------- (b) board photo
zone(5.13, 2.27, 2.04, 2.13, "b", "Test board")
photo(5.33, 2.66, 1.64, 1.42, plt.imread(ROOT / "jetson_figs/board_topdown.png"), (520, 650, 1310, 1334))
bg.text(6.15, 2.50, "Jetson Orin Nano Super, 15 W mode", ha="center", va="center", fontsize=7)

# ---------- (c) run and measure
zone(0.03, 0.05, 7.14, 2.14, "c", "Running and measuring, one image at a time")
img = plt.imread(ROOT / "figdata/images" / f"{STEM}.jpg"); PW, PH, PY = 1.248, 0.78, 0.86
photo(0.15, PY, PW, PH, img, VIEW); ax = photo(5.80, PY, PW, PH, img, VIEW)
b = np.load(ROOT / "data/fig3_boxes.npz")[f"{STEM}|nms|after"]
for q in b[b[:, 4] >= .25]: ax.add_patch(Rectangle(q[:2], *(q[2:4] - q[:2]), fill=False, ec="#4DB8FF", lw=0.9))
mid = PY + PH / 2; BY = mid - 0.27
block(1.68, BY, 1.02, 0.54, "Pre-processing\nresize and pad", GREY, size=7); block(2.98, BY, 1.02, 0.54, "Network\nengine", PUR); block(4.28, BY, 1.24, 0.54, "Post-processing\nof the chosen head", YEL, size=7)
for x0, x1 in ((0.15 + PW, 1.68), (2.70, 2.98), (4.00, 4.28), (5.52, 5.80)): arrow(x0 + 0.03, mid, x1 - 0.03, mid)
bg.text(0.15 + PW / 2, PY - 0.11, "Drone image", ha="center", va="center", fontsize=7); bg.text(5.80 + PW / 2, PY - 0.11, "Detected objects", ha="center", va="center", fontsize=7)
ty = mid + 0.42; bg.plot([1.68, 1.68, 5.52, 5.52], [ty - 0.07, ty, ty, ty - 0.07], color=INK, lw=0.9)
bg.text(3.60, ty + 0.10, "Timed: 200 images, 5 repeats in random order, fixed clock speeds", ha="center", va="center", fontsize=8)
py = 0.52; bg.plot([1.68, 5.52], [py, py], color="#2E7D32", lw=1.2)
tx = np.linspace(1.68, 5.52, 25); bg.plot(tx, np.full(25, py), ls="", marker="|", ms=6, mew=1.0, color="#2E7D32")
bg.text(3.60, py - 0.19, "Board power read every 100 ms; energy per image = mean power × time per image", ha="center", va="center", fontsize=7)
fig.savefig(ROOT / "figures/Fig4_jetson_pipeline.png", dpi=400)
print("saved")
