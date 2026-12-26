"""Figure 8: effect of the confidence threshold on the two heads, and of duplicate suppression in the NMS-free output (seed 0, 640 px, 548 images).
Reads data/headmatch/y26.npz and y10.npz; writes figures/Fig8_threshold.png and data/threshold_curves.csv
NMS head: NMS at IoU 0.5 (library default for prediction), applied to the saved boxes. Differences in best F1: paired 95% intervals, 2000 resamples of the 76 video sequences."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK = "#0072B2", "#A84B00", "#333333"; LIGHT = "#D98A3D"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "axes.linewidth": 0.7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
TH = np.round(np.arange(0.05, 0.705, 0.01), 2)
OPT = [("NMS head", "o2m", True, BLUE, "-"), ("NMS-free head", "o2o", False, ORANGE, (0, (4, 1.6))), ("NMS-free head, duplicate suppression", "o2o", True, LIGHT, (0, (1.2, 1.2)))]


def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)


def count(z, h, clean, seq):
    """correct and total boxes for each video sequence and threshold"""
    C, N = np.zeros((seq.max() + 1, len(TH))), np.zeros((seq.max() + 1, len(TH)))
    for i in range(len(seq)):
        d = np.nonzero((z[h + "_img"] == i) & (z[h + "_s"] >= TH[0]))[0]; d = d[np.argsort(-z[h + "_s"][d], kind="stable")]
        if not len(d): continue
        b, c = z[h + "_box"][d], z[h + "_cls"][d]
        if clean:
            I = (iou(b, b) > .5) & (c[:, None] == c[None]); keep = np.ones(len(d), bool)
            for a in range(len(d)):
                if keep[a]: keep[a + 1:] &= ~I[a, a + 1:]
            d, b, c = d[keep], b[keep], c[keep]
        g = np.nonzero(z["gt_img"] == i)[0]; tp = np.zeros(len(d), bool)
        if len(g):
            I = iou(b, z["gt_box"][g]) * (c[:, None] == z["gt_cls"][g][None]); free = np.ones(len(g), bool)
            for a in np.nonzero((I >= .5).any(1))[0]:
                v = np.where(free, I[a], 0); j = v.argmax()
                if v[j] >= .5: free[j] = False; tp[a] = True
        m = z[h + "_s"][d][:, None] >= TH[None] - 1e-9; C[seq[i]] += (m & tp[:, None]).sum(0); N[seq[i]] += m.sum(0)
    return C, N


fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9)); fig.subplots_adjust(left=0.075, right=0.985, top=0.945, bottom=0.085, hspace=0.42, wspace=0.2); rows = []
for col, (key, model) in enumerate((("y26", "YOLO26n"), ("y10", "YOLOv10n"))):
    z = dict(np.load(ROOT / f"data/headmatch/{key}.npz")); seq = np.unique(np.array([f.split("_")[0] for f in z["files"]]), return_inverse=True)[1]; ns = seq.max() + 1
    gt = np.bincount(seq[z["gt_img"]], minlength=ns).astype(float); im = np.bincount(seq).astype(float); rng = np.random.default_rng(0)
    W = np.array([np.bincount(rng.integers(0, ns, ns), minlength=ns) for _ in range(2000)]).astype(float); f1 = lambda C, N, w: 2 * (w @ C) / ((w @ N) + (w @ gt)[..., None]); F, B = {}, {}
    one = np.ones((1, ns))
    for name, h, clean, colr, ls in OPT:
        C, N = count(z, h, clean, seq); F[name], B[name] = f1(C, N, one)[0], f1(C, N, W)
        rec, fp = 100 * C.sum(0) / gt.sum(), (N - C).sum(0) / im.sum(); k = F[name].argmax()
        a = axs[0, col]; a.plot(TH, F[name], color=colr, ls=ls, lw=1.7, label=name); a.plot(TH[k], F[name][k], "o", color=colr, ms=4.5, mec="white", mew=0.7, zorder=5)
        a = axs[1, col]; a.plot(fp, rec, color=colr, ls=ls, lw=1.7); q = np.isin(TH, [0.25]); a.plot(fp[q], rec[q], "s", color=colr, ms=4.5, mec="white", mew=0.7, zorder=5)
        rows += [dict(model=model, option=name, threshold=t, F1=round(v, 4), objects_found_pct=round(r, 2), wrong_boxes_per_image=round(w, 2)) for t, v, r, w in zip(TH, F[name], rec, fp)]
        at = {t: round(F[name][np.isclose(TH, t)][0], 3) for t in (.15, .2, .25)}; print(model, name, "best F1", F[name][k].round(4), "at", TH[k], at)
    n0, n1, n2 = (o[0] for o in OPT); best = {n: B[n].max(1) for n in B}; d1, d2 = best[n1] - best[n0], best[n2] - best[n0]; share = 1 - d2 / d1
    print("   best-F1 difference to NMS head: NMS-free", (F[n1].max() - F[n0].max()).round(4), np.percentile(d1, [2.5, 97.5]).round(4), "| duplicate suppression", (F[n2].max() - F[n0].max()).round(4), np.percentile(d2, [2.5, 97.5]).round(4),
          "| share of the loss recovered", round(1 - (F[n2].max() - F[n0].max()) / (F[n1].max() - F[n0].max()), 2), np.percentile(share, [2.5, 97.5]).round(2))
    a = axs[0, col]; m = lambda v: f"{v:+.3f}".replace("-", "\u2212")
    a.text(.253, .463, "Best F1 minus NMS head", fontsize=7, ha="center"); a.plot([], [])
    for y, n, dd, c in ((.449, n1, d1, ORANGE), (.435, n2, d2, "#A8641E")):
        a.text(.253, y, ("NMS-free: " if n == n1 else "with suppression: ") + f"{m(F[n].max() - F[n0].max())} [{m(np.percentile(dd, 2.5))}, {m(np.percentile(dd, 97.5))}]", fontsize=7, ha="center", color=c)
    a.plot([.25, .25], [.475, .56], color=INK, lw=0.7, ls=(0, (3, 2)), zorder=0); a.text(.256, .5535, "threshold 0.25", fontsize=7, va="center"); a.set(xlim=(.05, .6), ylim=(.40, .56), xlabel="Confidence threshold", ylabel="F1 score"); a.set_yticks(np.arange(.4, .56, .05))
    a.set_title(model, fontsize=9, loc="left", pad=5); b = axs[1, col]; b.set(xlim=(0, 40), ylim=(20, 60), xlabel="False positives per image", ylabel="Recall (%)"); b.set_xticks(range(0, 41, 10)); b.grid(color="#E8E8E8", lw=0.5); b.set_axisbelow(True)
axs[1, 0].legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.07), handlelength=2.6)
axs[1, 0].text(39.4, 21, "Squares: threshold 0.25", fontsize=7, ha="right", va="bottom")
for a, l in zip(axs.flat, "abcd"): a.text(-0.115, 1.045, l, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom")
with open(ROOT / "data/threshold_curves.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
fig.savefig(ROOT / "figures/Fig8_threshold.png", dpi=400); print("saved")
