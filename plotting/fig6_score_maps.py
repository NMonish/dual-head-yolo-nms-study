"""Figure 6: scores of the two heads. (a) score maps of YOLO26n on two photos, with zooms; (b) scores given to the same objects, 548 images.
Reads data/fig6_maps.npz (make_fig6_data.py), data/headmatch/*.npz and the photos; writes figures/Fig6_score_maps.png"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK = "#0072B2", "#A84B00", "#333333"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "axes.linewidth": 0.7,
                     "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
# photo, then two objects: ground-truth box near these corners, and the side of the square zoom (photo pixels)
SHOW = [("0000289_05601_d_0000839", ((861, 474, 991, 581), 200), ((467, 71, 510, 89), 110)),
        ("0000295_02000_d_0000031", ((600, 434, 653, 550), 190), ((200, 386, 275, 411), 130))]
D = {k: dict(np.load(ROOT / f"data/headmatch/{k}.npz")) for k in ("y26", "y10")}; M = np.load(ROOT / "data/fig6_maps.npz")
CM = plt.get_cmap("cividis"); halo = [pe.withStroke(linewidth=1.8, foreground="black")]

PW, G, X0 = 1.66, 0.05, 0.10; PH = PW * 765 / 1360; ZS = (PW - 0.05) / 2; RH = PH + 0.05 + ZS
TOP, GAP, BOT = 0.46, 0.17, 0.52
W, H = 7.2, TOP + 2 * RH + GAP + BOT
fig = plt.figure(figsize=(W, H)); put = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
t = lambda x, y, s, **k: fig.text(x / W, y / H, s, **{"fontsize": 8, "va": "center", **k})
t(0.10, H - 0.12, "a", fontsize=10, fontweight="bold"); t(0.27, H - 0.12, "Score maps of YOLO26n on two drone photos", fontsize=9)


def show(ax, what, stem, view):
    ph = plt.imread(ROOT / "figdata/images" / f"{stem}.jpg"); r, l, tp = M[f"{stem}|lb"][:3]
    if what == "photo": ax.imshow(ph, interpolation="lanczos")
    else:
        im = ax.imshow(M[f"{stem}|{what}"], cmap=CM, vmin=0, vmax=1, interpolation="nearest",
                       extent=(-l / r, (640 - l) / r, (640 - tp) / r, -tp / r)); show.im = im
    ax.set_xlim(view[0], view[2]); ax.set_ylim(view[3], view[1]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.6)


for ri, (stem, *objs) in enumerate(SHOW):
    z = D["y26"]; im = list(z["files"]).index(stem + ".jpg"); r, l, tp, iw, ih = z["letterbox"][im]
    gi = np.nonzero(z["gt_img"] == im)[0]; gb = (z["gt_box"][gi] - [l, tp, l, tp]) / r
    y = H - TOP - (ri + 1) * RH - ri * GAP
    pick = [int(np.abs(gb - np.array(o[0])).sum(1).argmin()) for o in objs]
    for ci, (what, name, col) in enumerate((("photo", "Photo", INK), ("nms", "NMS head", BLUE), ("free", "NMS-free head", ORANGE))):
        x = X0 + ci * (PW + G + 0.02); ax = put(x, y + ZS + 0.05, PW, PH); show(ax, what, stem, (0, 0, iw, ih))
        if ri == 0: t(x + PW / 2, H - 0.35, name, ha="center", color=col)
        for zi, (j, (_, side)) in enumerate(zip(pick, objs)):
            cx, cy = (gb[j, 0] + gb[j, 2]) / 2, (gb[j, 1] + gb[j, 3]) / 2
            cx, cy = np.clip(cx, side / 2, iw - side / 2), np.clip(cy, side / 2, ih - side / 2); v = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
            ax.add_patch(Rectangle(v[:2], side, side, fill=False, ec="white", lw=1.0, path_effects=[pe.withStroke(linewidth=2.2, foreground="black"), pe.Normal()]))
            ax.text(v[2] + 14, cy, str(zi + 1), color="white", fontsize=7, va="center", path_effects=halo)
            az = put(x + zi * (ZS + 0.05), y, ZS, ZS); show(az, what, stem, v)
            az.add_patch(Rectangle(gb[j, :2], *(gb[j, 2:] - gb[j, :2]), fill=False, ec="white", lw=0.9, ls=(0, (4, 2)), path_effects=[pe.withStroke(linewidth=1.8, foreground="black"), pe.Normal()]))
            az.text(0.05, 0.95, str(zi + 1), transform=az.transAxes, color="white", fontsize=7, ha="left", va="top", path_effects=halo)
            if what != "photo":
                sc = z["o2m_got" if what == "nms" else "o2o_got"][gi[j]]
                az.text(0.95, 0.05, f"{sc:.2f}", transform=az.transAxes, color="white", fontsize=8, ha="right", va="bottom", path_effects=halo)
                if ci == 1: print(stem, zi + 1, "class", z["gt_cls"][gi[j]], "box", gb[j].round(), "scores", z["o2m_got"][gi[j]].round(3), z["o2o_got"][gi[j]].round(3))
cx0 = X0 + PW + G + 0.02
cb = fig.colorbar(show.im, cax=put(cx0 + 0.85, 0.36, 1.72, 0.08), orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1]); cb.outline.set_linewidth(0.5); cb.ax.tick_params(length=2, pad=1.5)
t(cx0 + 0.78, 0.40, "Score", fontsize=7, ha="right")

# ---------- (b)
BX, BS = 5.71, 1.40; t(5.40, H - 0.12, "b", fontsize=10, fontweight="bold"); t(5.57, H - 0.12, "Same objects, 548 images", fontsize=9)
for ri, (k, name) in enumerate((("y26", "YOLO26n"), ("y10", "YOLOv10n"))):
    a, b = D[k]["o2m_got"], D[k]["o2o_got"]; q = (a > 0) & (b > 0); y = H - TOP - 0.08 - BS - ri * (RH + GAP)
    ax = put(BX, y, BS, BS); h = ax.hist2d(a[q], b[q], bins=40, range=[[0, 1], [0, 1]], norm=LogNorm(1, 300), cmap="Greys")
    ax.plot([0, 1], [0, 1], color="#6B6B6B", lw=0.7); ax.axhline(.25, color=INK, lw=0.7, ls=(0, (3, 2))); ax.axvline(.25, color=INK, lw=0.7, ls=(0, (3, 2)))
    e = np.linspace(0, 1, 11); mid = (e[1:] + e[:-1]) / 2; md = [np.median(b[q & (a >= u) & (a < v)]) for u, v in zip(e[:-1], e[1:])]
    ax.plot(mid, md, color=ORANGE, marker="o", ms=3.2, lw=1.4, mec="white", mew=0.5)
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"]); ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.tick_params(length=2.5, pad=2); ax.set_xlabel("Score from NMS head", labelpad=2); ax.set_ylabel("Score from NMS-free head", labelpad=2)
    ax.text(0.04, 0.96, name, transform=ax.transAxes, fontsize=8, va="top")
    print(name, "objects", int(q.sum()), "medians", np.round(md, 2), "max count", int(h[0].max()))
t(5.40, 0.40, "Darker = more objects;  orange = median", fontsize=7)
fig.savefig(ROOT / "figures/Fig6_score_maps.png", dpi=400); print("saved")
