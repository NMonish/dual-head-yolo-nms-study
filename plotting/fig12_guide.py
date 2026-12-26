"""Figure 12: which output to use on the board. Reads data/jetson_summary.csv; writes figures/Fig12_guide.png
Thresholds: best F1 on the validation photos, range over both models and input sizes. Dots: change against the NMS head (FP16) of the same model and input size."""
import csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, LIGHT, GREEN, INK = "#0072B2", "#A84B00", "#D98A3D", "#3B7D3B", "#333333"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "axes.edgecolor": INK, "axes.linewidth": 0.7, "xtick.labelsize": 7, "axes.labelsize": 7})
D = {(r["model"], int(r["input_px"]), r["option"]): {k: float(v) for k, v in r.items() if k not in ("model", "option") and v} for r in csv.DictReader(open(ROOT / "data/jetson_summary.csv"))}
REF = "NMS head, FP16"
ROWS = [("Highest accuracy", REF, "NMS head, FP16", BLUE), ("A balance", "NMS-free, duplicate suppression, FP16", "NMS-free, duplicate\nsuppression", LIGHT),
        ("Lowest latency (640 px)", "NMS-free head, FP16", "NMS-free head, FP16", ORANGE), ("Lowest energy; also\nlowest latency at 960 px", "NMS head, INT8", "NMS head, INT8", GREEN)]
COLS = [("total_ms", "Latency (%)", 1, (-15, 3), (-10, 0)), ("energy_mJ", "Energy (%)", 1, (-24, 4), (-20, -10, 0)), ("AP", "AP (points)", 0, (-3.1, .5), (-2, -1, 0)), ("F1_best", "Best F1", 0, (-.033, .006), (-.02, 0))]
W, H = 7.2, 3.75; fig = plt.figure(figsize=(W, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, W), ylim=(0, H)); bg.axis("off")
def box(x, y, w, h, s, ec=INK, fc="white", tc=INK, **k):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", ec=ec, fc=fc, lw=0.9)); bg.text(x + w / 2, y + h / 2, s, ha="center", va="center", color=tc, linespacing=1.15, **k)
arrow = lambda a, b: bg.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK, shrinkA=0, shrinkB=0, mutation_scale=7))
Y0, RH = 0.62, 0.56; yc = lambda i: Y0 + RH * (3 - i) + RH / 2; top = Y0 + 4 * RH
box(.08, H - .47, 1.95, .36, "Is fast (compiled) NMS available?", fontsize=7); arrow((2.03, H - .29), (2.5, H - .29)); bg.text(2.26, H - .22, "No", ha="center")
box(2.5, H - .47, 1.35, .36, "NMS-free head", ec=ORANGE, fc=ORANGE, tc="white"); bg.text(3.95, H - .29, "NMS in Python takes about 59 ms per image at 640 px", va="center")
xs = .2; bg.plot([xs, xs], [H - .47, yc(3)], color=INK, lw=0.9); bg.text(xs + .08, H - .60, "Yes: what matters most?", va="center")
for i, (need, key, name, c) in enumerate(ROWS):
    arrow((xs, yc(i)), (.4, yc(i))); bg.text(.45, yc(i), need, va="center", linespacing=1.15); arrow((1.57, yc(i)), (1.73, yc(i))); th = [D[m, p, key]["best_threshold"] for m in ("YOLO26n", "YOLOv10n") for p in (640, 960)]; box(1.73, yc(i) - .21, 1.4, .42, f"{name}\nthreshold {min(th):.2f}\u2013{max(th):.2f}", ec=c, fc=c, tc=INK if c == LIGHT else "white")
CW, X0, G = .92, 3.25, .07
for j, (k, lab, pct, lim, tk) in enumerate(COLS):
    ax = fig.add_axes([(X0 + j * (CW + G)) / W, Y0 / H, CW / W, 4 * RH / H]); ax.set(xlim=lim, ylim=(0, 4), yticks=[]); ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}".replace("-", "\u2212") for t in tk])
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    for i in range(4): ax.axhspan(3 - i + .04, 4 - i - .04, color="#F4F4F4", zorder=0)
    ax.axvline(0, color=INK, lw=0.8, zorder=1); ax.set_title(lab, fontsize=7, pad=3)
    for i, (_, key, _, c) in enumerate(ROWS):
        if key == REF:
            if j == 0: ax.text(.5 * sum(lim), 3 - i + .5, "reference", ha="center", va="center", fontsize=7, color=BLUE)
            ax.plot(0, 3 - i + .5, "|", color=BLUE, ms=12, mew=2.2); continue
        for q, (m, px) in enumerate((m, p) for p in (640, 960) for m in ("YOLO26n", "YOLOv10n")):
            v, r = D[m, px, key][k], D[m, px, REF][k]; d = 100 * (v / r - 1) if pct else v - r; print(key, m, px, k, round(d, 4))
            ax.plot(d, 3 - i + .8 - .2 * q, "o" if px == 640 else "s", ms=4.6, mec=c, mfc=c if m == "YOLO26n" else "white", mew=1.1, zorder=3)
bg.text(X0 + 2 * CW + 1.5 * G, Y0 - .29, "Change against the NMS head, FP16", ha="center", va="center")
bg.text(X0 + CW + .5 * G, top + .27, "\u2190 less is better", ha="center", va="center", color="#6B6B6B"); bg.text(X0 + 3 * CW + 2.5 * G, top + .27, "more is better \u2192", ha="center", va="center", color="#6B6B6B")
lx = 1.5
for lab, mk, f in (("YOLO26n, 640 px", "o", INK), ("YOLOv10n, 640 px", "o", "white"), ("YOLO26n, 960 px", "s", INK), ("YOLOv10n, 960 px", "s", "white")): bg.plot(lx, .12, mk, ms=4.6, mec=INK, mfc=f, mew=1.1); bg.text(lx + .1, .12, lab, va="center"); lx += 1.2
fig.savefig(ROOT / "figures/Fig12_guide.png", dpi=400); print("saved")
