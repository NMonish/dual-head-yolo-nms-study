"""Figure 11: objects that both heads of YOLO26n fail to detect (score threshold 0.25, 640 px, VisDrone-10 validation).
Reads data/headmatch/y26.npz and the photos; writes figures/Fig11_failures.png and data/missed_by_both.csv"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK = "#0072B2", "#A84B00", "#333333"; LB, LO, LR = "#4DB8FF", "#FFB347", "#FF3B4E"; TH = 0.25
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "axes.linewidth": 0.7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
# photo, crop (x, y, width in photo pixels), title: chosen by eye from the eight photos in figdata
SHOW = [("0000295_02400_d_0000033", (415, 200, 190), "1  Very small and far away"), ("0000291_01201_d_0000874", (1085, 560, 275), "2  Crowded"),
        ("0000360_07253_d_0000750", (1090, 0, 270), "3  Partly hidden"), ("0000295_02000_d_0000031", (0, 462, 215), "4  Wrong class")]
z = dict(np.load(ROOT / "data/headmatch/y26.npz")); G = z["gt_box"]; n = len(G); size = np.sqrt((G[:, 2:] - G[:, :2]).prod(1))


def iou(B, C):
    lt = np.maximum(B[:, None, :2], C[None, :, :2]); rb = np.minimum(B[:, None, 2:], C[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (C[:, 2:] - C[:, :2]).prod(-1)[None] - I + 1e-9)


miss = (z["o2m_got"] < TH) & (z["o2o_got"] < TH); wrong = np.zeros(n, bool)
for i in range(len(z["files"])):
    g = np.nonzero(z["gt_img"] == i)[0]
    for h in ("o2m", "o2o"):
        d = np.nonzero((z[h + "_img"] == i) & (z[h + "_s"] >= TH))[0]
        if len(g) and len(d): wrong[g] |= ((iou(z[h + "_box"][d], G[g]) >= .5) & (z[h + "_cls"][d][:, None] != z["gt_cls"][g][None])).any(0)
wrong &= miss; low = miss & ~wrong & ((z["o2m_got"] > 0) | (z["o2o_got"] > 0)); none = miss & ~wrong & ~low

PW, PH, X0, TOP = 2.10, 1.32, 0.08, 0.30; CAP = 0.20; W, H = 7.2, TOP + 2 * (PH + CAP) + 0.30
fig = plt.figure(figsize=(W, H)); put = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H]); halo = [pe.withStroke(linewidth=2, foreground="black")]
t = lambda x, y, s, **k: fig.text(x / W, y / H, s, **{"fontsize": 8, "va": "center", **k})
t(X0, H - 0.12, "a", fontsize=10, fontweight="bold"); t(X0 + 0.17, H - 0.12, "Examples", fontsize=9)
for k, (stem, (vx, vy, vw), title) in enumerate(SHOW):
    i = list(z["files"]).index(stem + ".jpg"); r, l, tp = z["letterbox"][i][:3]; vh = vw * PH / PW; toimg = lambda b: (b - [l, tp, l, tp]) / r
    x, y = X0 + (k % 2) * (PW + 0.08), H - TOP - (k // 2 + 1) * (PH + CAP); ax = put(x, y, PW, PH)
    ax.imshow(plt.imread(ROOT / "figdata/images" / f"{stem}.jpg"), interpolation="lanczos"); ax.set_xlim(vx, vx + vw); ax.set_ylim(vy + vh, vy); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
    ins = lambda b: (vx < (b[:, 0] + b[:, 2]) / 2) & ((b[:, 0] + b[:, 2]) / 2 < vx + vw) & (vy < (b[:, 1] + b[:, 3]) / 2) & ((b[:, 1] + b[:, 3]) / 2 < vy + vh)
    for h, c, lw in (("o2m", LB, 2.0), ("o2o", LO, 0.9)):
        d = np.nonzero((z[h + "_img"] == i) & (z[h + "_s"] >= TH))[0]; b = toimg(z[h + "_box"][d])
        for q in b: ax.add_patch(Rectangle(q[:2], *(q[2:] - q[:2]), fill=False, ec=c, lw=lw))
    g = np.nonzero(z["gt_img"] == i)[0]; gb = toimg(G[g]); v = ins(gb)
    for q, j in zip(gb[v], g[v]):
        if miss[j]: ax.add_patch(Rectangle(q[:2], *(q[2:] - q[:2]), fill=False, ec=LR, lw=1.1, ls=(0, (2.5, 1.5))))
        if k == 3 and wrong[j]:
            d = np.nonzero((z["o2m_img"] == i) & (z["o2m_s"] >= TH))[0]; I = iou(z["o2m_box"][d], G[j][None])[:, 0]; c = z["o2m_cls"][d[I.argmax()]] if I.max() >= .5 else None
            print("   wrong class:", NAMES[z["gt_cls"][j]], "->", None if c is None else NAMES[c], q.round())
            if c is not None: ax.text(np.clip((q[0] + q[2]) / 2, vx + vw * 0.25, vx + vw * 0.75), min(q[3] + 1.5, vy + vh * 0.88), f"{NAMES[z['gt_cls'][j]]}, called {NAMES[c]}", color="white", fontsize=7, ha="center", va="top", path_effects=halo)
    t(x, y + PH + 0.09, title); t(x + PW, y + PH + 0.09, f"{(miss[g] & v).sum()} of {v.sum()} missed", ha="right", fontsize=7)
    print(title, "true", v.sum(), "missed by both", (miss[g] & v).sum(), "wrong class", (wrong[g] & v).sum())
hd = [Line2D([], [], color=LR, lw=1.3, ls=(0, (2.5, 1.5))), Line2D([], [], color=LB, lw=2.2), Line2D([], [], color=LO, lw=1.2)]
fig.legend(hd, ["missed by both heads", "box from NMS head", "box from NMS-free head"], loc="center left", bbox_to_anchor=((X0 - 0.05) / W, 0.13 / H), ncols=3, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.6)

BX = 4.98; t(BX - 0.40, H - 0.12, "b", fontsize=10, fontweight="bold"); t(BX - 0.23, H - 0.12, "All 38,759 objects, 548 images", fontsize=9)
ax = put(BX, 0.72, W - BX - 0.08, H - TOP - 0.72 - 0.02); rows = []; bot = np.zeros(4)
E = [(0, 8), (8, 16), (16, 32), (32, 1e9)]; L = ["under 8", "8–16", "16–32", "32 and\nover"]
for m, nm, c, hat in ((none, "no matching box", "#4D4D4D", ""), (low, "score below 0.25", "#9A9A9A", "////"), (wrong, "wrong class", "#D9D9D9", "")):
    v = np.array([100 * (m & (size >= a) & (size < b)).sum() / ((size >= a) & (size < b)).sum() for a, b in E]); ax.bar(range(4), v, 0.66, bottom=bot, color=c, hatch=hat, edgecolor="white" if hat else INK, linewidth=0 if hat else 0.4, label=nm); bot += v
for i, (a, b) in enumerate(E):
    q = (size >= a) & (size < b); ax.text(i, bot[i] + 1.5, f"{bot[i]:.0f}%", ha="center", va="bottom", fontsize=8)
    rows.append(dict(size_px=L[i].replace("\n", " ").replace("–", "-"), objects=int(q.sum()), missed_by_both=int((miss & q).sum()), no_matching_box=int((none & q).sum()), score_below_025=int((low & q).sum()), wrong_class=int((wrong & q).sum())))
ax.set_xticks(range(4)); ax.set_xticklabels(L); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Objects missed by both heads (%)"); ax.set_xlabel("Object size in the 640 px input (px)")
ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.4, reverse=True, title="Reason", title_fontsize=7, alignment="left")
with open(ROOT / "data/missed_by_both.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
print(rows, "all", miss.sum(), round(100 * miss.mean(), 1)); fig.savefig(ROOT / "figures/Fig11_failures.png", dpi=400)
