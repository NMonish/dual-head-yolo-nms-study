"""Figure 5: AP of the NMS-free head minus AP of the NMS head of the same trained model.
Reads data/heads_visdrone.jsonl and data/heads_uavdt.jsonl (heads_eval_gpu.py); writes figures/Fig5_accuracy_gap.png
Mean and 95% t-interval over training runs. Both heads: several classes per position, 300 boxes, NMS IoU 0.7.
VisDrone: best checkpoint, chosen on the validation images. UAVDT: final checkpoint, and below it the best checkpoint,
which had to be chosen on the test images."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK = "#0072B2", "#A84B00", "#333333"
T95 = {3: 4.303, 4: 3.182}                               # Student t, 97.5%, n - 1 degrees of freedom
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8,
                     "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "axes.linewidth": 0.7,
                     "xtick.labelsize": 7, "axes.labelsize": 8})
G = {}
for f in ("visdrone", "uavdt"):
    for q in (json.loads(l) for l in open(ROOT / f"data/heads_{f}.jsonl")):
        sp, S, run, w = q["key"]; o = q["outputs"]
        if "free_multi_300" in o:
            G.setdefault((f, sp, run.split("_")[0], "960" if "i960" in run else "640", S, w), []).append(o["free_multi_300"]["AP"] - o["nms_multi_iou0.7_300"]["AP"])
NM = {"yolo26n": "YOLO26n", "yolo26s": "YOLO26s", "yolov10n": "YOLOv10n"}
gaps = lambda sp, m, tr, s: G.get(("visdrone", sp, m, tr, s, "best"), [])


def rows_vd(sp, name):
    out = []
    for m in NM:
        for tr, s in (("640", "640"), ("640", "960"), ("960", "960"), ("960", "1280")):
            g = gaps(sp, m, tr, s)
            if g and not (tr == "640" and s == "1280"): out.append((name, NM[m], tr, s, g))
    return out


A = rows_vd("Valid", "Validation") + rows_vd("TestDev", "Test-dev")
B = [(n, NM[m], "640", s, G[("uavdt", "Valid", m, "640", s, w)]) for n, w in (("Final epoch", "last"), ("Best epoch*", "best")) for m in ("yolo26n", "yolov10n") for s in ("640", "960")]
assert len(A) == 12 and sum(len(r[4]) for r in A) == 42 and max(max(r[4]) for r in A) < 0

RH = 0.172; top, bot, mid, head = 0.44, 0.42, 0.42, 0.20      # inches
W, H = 7.2, top + bot + mid + head + RH * (len(A) + len(B))
fig = plt.figure(figsize=(W, H)); XL, XR = -2.75, 1.85
COL = {"set": 0.08, "model": 0.88, "size": 1.62}; PX, PW = 2.62, 3.08


def panel(rows, y0, letter, title, last, col1="Images"):
    h = RH * len(rows); ax = fig.add_axes([PX / W, y0 / H, PW / W, h / H]); ax.set_xlim(XL, XR); ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.axvline(0, color=INK, lw=0.9, zorder=1); ax.set_yticks([]); ax.set_xticks(np.arange(-2.5, 1.6, 0.5))
    ax.grid(axis="x", color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    if last: ax.set_xlabel("AP of the NMS-free head minus AP of the NMS head (AP points)")
    else: ax.tick_params(labelbottom=False)
    t = lambda x, y, s, **k: fig.text(x / W, y / H, s, va="center", **{"fontsize": 7, **k})
    t(COL["set"], y0 + h + 0.33, letter, fontsize=10, fontweight="bold"); t(COL["set"] + 0.17, y0 + h + 0.33, title, fontsize=9)
    for x, s in ((COL["set"], col1), (COL["model"], "Model"), (COL["size"], "Trained / tested")): t(x, y0 + h + 0.11, s, color="#6B6B6B")
    t(PX + PW + 0.10, y0 + h + 0.11, "Mean [95% interval]", color="#6B6B6B")
    prev = None
    for i, (d, m, tr, s, g) in enumerate(rows):
        y = y0 + h - RH * (i + 0.5); n, mu = len(g), np.mean(g)
        if d != prev: t(COL["set"], y, d)
        if d != prev and i: fig.add_artist(plt.Line2D([COL["set"] / W, (W - 0.08) / W], [(y + RH / 2) / H] * 2, color="#BDBDBD", lw=0.6))
        prev = d; t(COL["model"], y, m); t(COL["size"], y, f"{tr} / {s} px")
        if n > 1:
            weak = d.endswith("*"); C = "#D9A47A" if weak else ORANGE
            c = T95[n] * np.std(g, ddof=1) / n ** .5
            ax.plot([mu - c, mu + c], [i, i], color=C, lw=1.3, solid_capstyle="butt", zorder=2)
            ax.scatter(g, i + np.linspace(-0.2, 0.2, n), s=8, facecolor="white", edgecolor="#555555", lw=0.7, zorder=3)
            ax.scatter([mu], [i], marker="D", s=20, facecolor="white" if weak else ORANGE, edgecolor=C, lw=1.1, zorder=4); lab = f"{mu:+.2f} [{mu - c:+.2f}, {mu + c:+.2f}]"
            print(d, m, tr, s, "n", n, lab)
        t(PX + PW + 0.10, y, lab.replace("-", "\u2212"))
    return ax, h


axb, hb = panel(B, bot, "b", "UAVDT, 3 training runs per setting", True, "Checkpoint")
axa, ha = panel(A, bot + hb + mid + head, "a", "VisDrone, 3 or 4 training runs per setting", False)
axa.text(-0.06, -0.62, "NMS-free head worse", ha="right", va="bottom", fontsize=7); axa.text(0.06, -0.62, "NMS-free head better", ha="left", va="bottom", fontsize=7)
for y, n, k in ((1, "one run", dict(s=8, facecolor="white", edgecolor="#555555", lw=0.7)), (2, "mean of runs", dict(s=20, marker="D", color=ORANGE))):
    axa.scatter([0.60], [y], **k); axa.text(0.74, y, n, fontsize=7, va="center")
axa.plot([0.52, 0.68], [3, 3], color=ORANGE, lw=1.3); axa.text(0.74, 3, "95% interval", fontsize=7, va="center")
fig.savefig(ROOT / "figures/Fig5_accuracy_gap.png", dpi=400)
print("saved")
