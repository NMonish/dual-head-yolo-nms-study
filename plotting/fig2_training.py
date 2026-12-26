"""Figure 2: how each head is trained (YOLO26n, VisDrone-10 val, 640 px input).
Reads  data/headmatch/y26.npz (from head_match_and_reverse.py) and the drone photo; writes figures/Fig2_training.png
(a, b) positions matched to the largest car in the photo; (c) loss weights from Ultralytics 8.4.226 E2ELoss, 100 epochs;
(d) mean positions per object with 95% intervals from resampling the validation video sequences."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
PHOTO = "0000289_05601_d_0000839.jpg"
BLUE, ORANGE, INK = "#0072B2", "#A84B00", "#333333"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.7, "axes.edgecolor": INK, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

z = np.load(ROOT / "data/headmatch/y26.npz")
files, box, cls, gimg, pos = z["files"], z["gt_box"], z["gt_cls"], z["gt_img"], z["pos"]
size = np.sqrt((box[:, 2:] - box[:, :2]).prod(1))


def centre(p):
    """grid position number -> (x, y, stride) in the 640 px input"""
    out = []
    for i in p:
        for s in (8, 16, 32):
            g = 640 // s
            if i < g * g:
                out.append(((i % g + 0.5) * s, (i // g + 0.5) * s, s)); break
            i -= g * g
    return np.array(out)


# --- example object: the largest car in the photo
im = int(np.nonzero(files == PHOTO)[0][0])
cand = np.nonzero((gimg == im) & (cls == 3))[0]
obj = cand[size[cand].argmax()]
r, left, top = z["letterbox"][im][:3]
photo = plt.imread(ROOT / "figdata/images" / PHOTO)
toimg = lambda xy: (np.asarray(xy, float) - [left, top]) / r
P = {k: centre(pos[(pos[:, 1] == obj) & (pos[:, 0] == k), 2]) for k in (0, 1, 2)}
b0, b1 = toimg(box[obj, :2]), toimg(box[obj, 2:])
c = (b0 + b1) / 2
hw, hh = 157, 90                                       # half size of the crop, photo pixels
c = np.clip(c, [hw, hh], [photo.shape[1] - hw, photo.shape[0] - hh])

fig = plt.figure(figsize=(7.3, 4.85))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1], left=0.075, right=0.99, top=0.945, bottom=0.095, hspace=0.52, wspace=0.2)
axs = [fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1)]


def crop(ax, letter, title, colour, used, faint=None):
    ax.imshow(photo, interpolation="lanczos")
    ax.set_xlim(c[0] - hw, c[0] + hw); ax.set_ylim(c[1] + hh, c[1] - hh)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
    ax.add_patch(Rectangle(b0, *(b1 - b0), fill=False, ec="white", lw=2.6))
    ax.add_patch(Rectangle(b0, *(b1 - b0), fill=False, ec=INK, lw=1.0))
    for pts, fill in ((faint, False), (used, True)):
        if pts is None: continue
        for s, m, ms in ((8, "o", 34), (16, "s", 40), (32, "D", 40)):
            q = pts[pts[:, 2] == s]
            if len(q):
                xy = toimg(q[:, :2])
                ax.scatter(*xy.T, marker=m, s=ms, facecolor=colour if fill else "white", edgecolor="white" if fill else colour,
                           linewidth=0.9 if fill else 1.3, zorder=5 if fill else 4)
    ax.set_title(title, loc="left", color=colour, pad=4)
    ax.text(-0.012, 1.03, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold")


others = np.array([q for q in P[1] if not (q == P[2]).all(1).any()])
crop(axs[0], "a", f"NMS head: {len(P[0])} positions used for this car", BLUE, P[0])
crop(axs[1], "b", f"NMS-free head: {len(P[1])} candidates, {len(P[2])} used", ORANGE, P[2], others)
key = lambda m, f, e, l: Line2D([], [], ls="", marker=m, mfc=f, mec=e, mew=1.1, ms=5.5, label=l)
axs[0].legend(handles=[key("o", BLUE, BLUE, "fine grid (8 px)"), key("s", BLUE, BLUE, "medium grid (16 px)")],
              loc="upper left", bbox_to_anchor=(-0.02, -0.01), ncols=2, handletextpad=0.2, columnspacing=1.4)
axs[1].legend(handles=[key("s", ORANGE, ORANGE, "used for training"), key("o", "white", ORANGE, "candidate, not used")],
              loc="upper left", bbox_to_anchor=(-0.02, -0.01), ncols=2, handletextpad=0.2, columnspacing=1.4)

# --- (c) loss weights
ax = axs[2]
ep = np.arange(1, 101)
o2m = np.maximum(1 - (ep - 1) / 99, 0) * (0.8 - 0.1) + 0.1
ax.plot(ep, o2m, color=BLUE, lw=1.8); ax.plot(ep, 1 - o2m, color=ORANGE, lw=1.8, ls=(0, (5, 1.6)))
ax.set(xlabel="Training epoch", ylabel="Weight in the total loss", ylim=(0, 1), xlim=(0, 102))
ax.set_xticks([1, 25, 50, 75, 100]); ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.text(13, 0.79, "NMS head", color=BLUE, fontsize=8); ax.text(13, 0.13, "NMS-free head", color=ORANGE, fontsize=8)
for x, y, t, col, va in ((3, 0.83, "0.8", BLUE, "bottom"), (3, 0.17, "0.2", ORANGE, "top"),
                         (99, 0.07, "0.1", BLUE, "top"), (99, 0.93, "0.9", ORANGE, "bottom")):
    ax.text(x, y, t, color=col, fontsize=7, ha="center", va=va)
ax.set_title("Weight of each head during training", loc="left", pad=4)

# --- (d) positions per object, by size
ax = axs[3]
edges = [(0, 8), (8, 16), (16, 32), (32, 1e9)]
seq = np.unique(np.array([f.split("_")[0] for f in files]), return_inverse=True)[1]
rng = np.random.default_rng(0)
W = np.array([np.bincount(rng.integers(0, seq.max() + 1, seq.max() + 1), minlength=seq.max() + 1) for _ in range(2000)])
for k, (n, col, dx, hat) in enumerate((("n_o2m", BLUE, -0.2, ""), ("n_o2o", ORANGE, 0.2, "////"))):
    for i, (lo, hi) in enumerate(edges):
        q = (size >= lo) & (size < hi)
        s = seq[gimg[q]]
        tot, cnt = np.bincount(s, z[n][q], seq.max() + 1), np.bincount(s, minlength=seq.max() + 1)
        m = z[n][q].mean(); ci = np.percentile((W @ tot) / (W @ cnt), [2.5, 97.5])
        ax.bar(i + dx, m, 0.38, color=col, hatch=hat, edgecolor="white", linewidth=0)
        ax.errorbar(i + dx, m, yerr=[[m - ci[0]], [ci[1] - m]], color=INK, lw=0.8, capsize=2)
        ax.text(i + dx, ci[1] + 0.25, f"{m:.1f}", ha="center", va="bottom", fontsize=7, color=col)
        print(n, (lo, hi), int(q.sum()), round(float(m), 3), ci.round(3))
ax.set_xticks(range(4)); ax.set_xticklabels(["under 8", "8–16", "16–32", "32 and over"])
ax.set(xlabel="Object size in the 640 px input (px)", ylabel="Mean positions per object", ylim=(0, 11.6))
ax.set_yticks(range(0, 11, 2))
ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE), Rectangle((0, 0), 1, 1, fc=ORANGE, hatch="////", ec="white", lw=0)],
          labels=["NMS head", "NMS-free head"], loc="upper left", handlelength=1.3)
ax.set_title("Positions used for training, by object size", loc="left", pad=4)
for a, l in ((axs[2], "c"), (axs[3], "d")):
    a.text(-0.1, 1.03, l, transform=a.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold")

OUT = ROOT / "figures/Fig2_training.png"
fig.savefig(OUT, dpi=400, bbox_inches="tight", pad_inches=0.03)
print("saved", OUT.name)
