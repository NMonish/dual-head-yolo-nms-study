"""Figure 9: latency, energy and accuracy on the Jetson Orin Nano Super (15 W mode, clocks locked, 5 repeats of 200 images).
Reads data/results_final/timing.csv and data/engine_accuracy.csv; writes figures/Fig9_jetson.png and data/jetson_summary.csv"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, LIGHT, GREEN, INK = "#0072B2", "#A84B00", "#D98A3D", "#3B7D3B", "#333333"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "axes.linewidth": 0.7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
T = list(csv.DictReader(open(ROOT / "data/results_final/timing.csv"))); A = {(r["model"], r["imgsz"], r["label"]): r for r in csv.DictReader(open(ROOT / "data/engine_accuracy.csv"))}
v = lambda m, s, l, c: np.array([float(r[c]) for r in T if (r["model"], r["imgsz"], r["label"]) == (m, s, l)])
OPT = {"nms": ("NMS head, FP16", BLUE, "o"), "nmsfree": ("NMS-free head, FP16", ORANGE, "D"), "nmsfree_clean": ("NMS-free, duplicate suppression, FP16", LIGHT, "^"), "int8_nms": ("NMS head, INT8", GREEN, "s")}
MOD = {"y26n_vd10": ("YOLO26n", list(OPT)), "y10n_vd10": ("YOLOv10n", list(OPT)), "y11n_vd10": ("YOLO11n", ["nms", "int8_nms"])}
rows, y = [], 0.0
for m, (nm, os_) in MOD.items():
    for k, o in enumerate(os_): rows.append((m, nm if k == 0 else "", o, y)); y += 1
    y += 0.45
W, H = 7.2, 5.45; fig = plt.figure(figsize=(W, H)); put = lambda x, yy, w, h: fig.add_axes([x / W, yy / H, w / W, h / H]); t = lambda x, yy, s, **k: fig.text(x / W, yy / H, s, **{"fontsize": 8, "va": "center", **k})
Y0, PH = 3.18, 1.74; STAGE = (("pre_ms", "Pre-processing", "#D9D9D9", ""), ("inf_ms", "Network engine", "#8C8C8C", ""), ("post_ms", "Post-processing", "#FFFFFF", "////")); out = []
for x0, w, s, kind, lim, ticks in ((2.36, 1.02, "640", "t", 18.5, (0, 5, 10, 15)), (3.52, 1.36, "960", "t", 29.5, (0, 10, 20)), (5.12, 0.82, "640", "e", 150, (0, 50, 100)), (6.08, 1.02, "960", "e", 270, (0, 100, 200))):
    ax = put(x0, Y0, w, PH); ax.set_ylim(y - 0.45 - 0.45, -0.6); ax.set_yticks([]); ax.set_xlim(0, lim); ax.set_xticks(ticks); ax.set_title(f"{s} px input", fontsize=8, pad=3)
    for m, _, o, yy in rows:
        if kind == "t":
            left = 0
            for c, _, col, hat in STAGE: q = v(m, s, o, c).mean(); ax.barh(yy, q, 0.72, left=left, color=col, hatch=hat, edgecolor=INK, linewidth=0.5); left += q
            z = v(m, s, o, "total_ms")
        else: z = v(m, s, o, "energy_mj_per_image"); left = z.mean(); ax.barh(yy, left, 0.72, color=OPT[o][1], edgecolor="none")
        assert len(z) == 5; ax.text(left + lim * 0.015, yy, f"{z.mean():.1f}" if kind == "t" else f"{z.mean():.0f}", va="center", fontsize=7)
        if kind == "t": a = A[m, s, o]; e = v(m, s, o, "energy_mj_per_image"); out.append(dict(model=MOD[m][0], input_px=s, option=OPT[o][0], **{c: round(v(m, s, o, c).mean(), 2) for c in ("pre_ms", "inf_ms", "post_ms", "total_ms")}, total_sd=round(z.std(ddof=1), 3), energy_mJ=round(e.mean(), 1), energy_sd=round(e.std(ddof=1), 2), AP=a["AP"], F1_best=a["F1_best"], best_threshold=a["best_threshold"], F1_at_025=a["F1_at_025"]))
for m, nm, o, yy in rows:
    py = Y0 + PH * (1 - (yy + 0.6) / (y - 0.45 - 0.45 + 0.6)); t(0.08, py, nm, fontweight="bold" if nm else None, fontsize=7.5 if False else 8); t(2.31, py, OPT[o][0], fontsize=7, ha="right", color=OPT[o][1])
t(0.08, H - 0.12, "a", fontsize=10, fontweight="bold"); t(0.25, H - 0.12, "Latency per image", fontsize=9); t(3.62, Y0 - 0.30, "Latency per image (ms)", ha="center"); t(6.11, Y0 - 0.30, "Energy per image (mJ)", ha="center")
t(5.12, H - 0.12, "b", fontsize=10, fontweight="bold"); t(5.29, H - 0.12, "Energy per image", fontsize=9)
fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c, hatch=h, ec=INK, lw=0.5) for _, _, c, h in STAGE], [n for _, n, _, _ in STAGE], loc="center left", bbox_to_anchor=(1.70 / W, (H - 0.12) / H), ncols=3, frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.0, handletextpad=0.4)
C0, CH = 0.72, 1.32
for l, x, ti in (("c", 0.08, "AP against energy"), ("d", 3.72, "Best F1 against energy")): t(x, C0 + CH + 0.33, l, fontsize=10, fontweight="bold"); t(x + 0.17, C0 + CH + 0.33, ti, fontsize=9)
for x0, s, col, lab in ((0.50, "640", "AP", "AP (%)"), (2.17, "960", "AP", ""), (4.17, "640", "F1_best", "Best F1"), (5.84, "960", "F1_best", "")):
    ax = put(x0, C0, 1.28, CH); ax.grid(color="#EAEAEA", lw=0.5); ax.set_axisbelow(True); ax.set_ylabel(lab, labelpad=2); ax.set_title(f"{s} px input", fontsize=8, pad=3); P = []
    for m, _, o, _ in rows:
        e, ap = v(m, s, o, "energy_mj_per_image").mean(), float(A[m, s, o][col]); P.append((e, ap)); fc = OPT[o][1] if m == "y26n_vd10" else ("white" if m == "y10n_vd10" else "#BDBDBD")
        ax.scatter(e, ap, marker=OPT[o][2], s=30, facecolor=fc, edgecolor=OPT[o][1], lw=1.2, zorder=3)
    P = np.array(P); px, py = np.ptp(P[:, 0]) * .14, np.ptp(P[:, 1]) * .14; ax.set_xlim(P[:, 0].min() - px, P[:, 0].max() + px); ax.set_ylim(P[:, 1].min() - py, P[:, 1].max() + py)
    ax.set_xticks([90, 95, 100, 105] if s == "640" else [160, 180, 200])
t(1.98, C0 - 0.30, "Energy per image (mJ)", ha="center"); t(5.65, C0 - 0.30, "Energy per image (mJ)", ha="center")
hd = [Line2D([], [], ls="", marker=mk, mfc="white", mec=c, mew=1.2, ms=5.5) for _, c, mk in OPT.values()] + [Line2D([], [], ls="", marker="o", mfc=f, mec=INK, mew=1.0, ms=5.5) for f in (INK, "white", "#BDBDBD")]
fig.legend(hd, ["NMS, FP16", "NMS-free, FP16", "NMS-free, duplicate suppression", "NMS, INT8", "YOLO26n", "YOLOv10n", "YOLO11n"], loc="center", bbox_to_anchor=(0.5, 0.13 / H), ncols=7, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.0)
with open(ROOT / "data/jetson_summary.csv", "w", newline="") as f: w = csv.DictWriter(f, out[0].keys()); w.writeheader(); w.writerows(out)
print("largest SD: time", max(r["total_sd"] for r in out), "ms, energy", max(r["energy_sd"] for r in out), "mJ"); fig.savefig(ROOT / "figures/Fig9_jetson.png", dpi=400); print("saved")
