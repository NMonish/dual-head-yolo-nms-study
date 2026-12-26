"""Figure 7: detections of YOLO11n and of the two heads of YOLO26n on two VisDrone validation photos (640 px).
Reads figdata/dets.json (from make_fig_data.py) and the photos; writes figures/Fig7_detections.png
Red "Missed": an object found in at least one of the four columns but not in this one.
Red "Wrong class": the same, but this column has a box there with another class. Red "Duplicate": a second box on an object already found."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK = "#0072B2", "#A84B00", "#333333"; LB, LO, LR = "#4DB8FF", "#FF9A4D", "#FF3B4E"     # light shades for dark photos
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK})
SHOW = [("0000295_02900_d_0000034", "Busy street", (62, 446, 470)), ("0000360_07253_d_0000750", "Ordinary road", (1098, 338, 190))]
COLS = [("y11", .25, .5, "YOLO11n, NMS head", "threshold 0.25", BLUE, LB), ("y26_o2m", .25, .5, "YOLO26n, NMS head", "threshold 0.25", BLUE, LB),
        ("y26_o2o", .25, None, "YOLO26n, NMS-free head", "threshold 0.25", ORANGE, LO), ("y26_o2o", .20, .5, "NMS-free, duplicate suppression", "threshold 0.20", ORANGE, LO)]
D = json.load(open(ROOT / "figdata/dets.json"))


def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)


def result(e, key, thr, nms):
    d = e[key]; b, c, s = np.array(d["boxes"], float).reshape(-1, 4), np.array(d["cls"]), np.array(d["score"]); o = np.argsort(-s); o = o[s[o] >= thr]; b, c, s = b[o], c[o], s[o]
    if nms:
        I = iou(b, b) * (c[:, None] == c[None]); k = []
        for i in range(len(b)):
            if not k or I[i, k].max() <= nms: k.append(i)
        b, c, s = b[k], c[k], s[k]
    G, gc = np.array(e["gt"]["boxes"], float), np.array(e["gt"]["cls"]); I = iou(b, G) * (c[:, None] == gc[None]); free = np.ones(len(G), bool); copy = np.zeros(len(b), bool)
    for i in range(len(b)):
        v = np.where(free, I[i], 0)
        if v.max() >= .5: free[v.argmax()] = False
        elif I[i].max() >= .5: copy[i] = True
    return b, copy, ~free, G


PW, G_, X0 = 1.735, 0.05, 0.055; PH = PW * 765 / 1360; ZH = 0.96; TOP, GAP, CNT = 0.38, 0.12, 0.17
RH = CNT + PH + 0.04 + ZH; W, H = 7.2, TOP + 2 * RH + GAP + 0.04
fig = plt.figure(figsize=(W, H)); put = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H]); halo = [pe.withStroke(linewidth=1.8, foreground="black")]
t = lambda x, y, s, **k: fig.text(x / W, y / H, s, **{"fontsize": 7, "va": "center", "ha": "center", **k})

for ri, (stem, title, zoomat) in enumerate(SHOW):
    e = D[stem]; photo = plt.imread(ROOT / "figdata/images" / e["file"]); R = [result(e, *c[:3]) for c in COLS]; G = R[0][3]
    anyf = np.any([r[2] for r in R], 0); zx, zy, zw = zoomat; zh = zw * ZH / PW   # places where the two heads differ, chosen for illustration
    y0 = H - TOP - (ri + 1) * RH - ri * GAP
    print(title, "objects", len(G), "zoom", zx, zy, zw, round(zh))
    for ci, ((key, thr, nms, n1, n2, col, light), (b, copy, found, _)) in enumerate(zip(COLS, R)):
        x = X0 + ci * (PW + G_)
        if ri == 0: t(x + PW / 2, H - 0.11, n1, color=col, fontsize=8); t(x + PW / 2, H - 0.27, n2)
        t(x + PW / 2, y0 + RH - CNT / 2 + 0.01, f"{found.sum()} of {len(G)} found, {copy.sum()} duplicate{'' if copy.sum() == 1 else 's'}")
        print("  ", n1, thr, "found", found.sum(), "copies", copy.sum())
        for zoom in (False, True):
            ax = put(x, y0, PW, ZH) if zoom else put(x, y0 + ZH + 0.04, PW, PH); ax.imshow(photo, interpolation="lanczos")
            ax.set_xlim(*((zx, zx + zw) if zoom else (0, 1360))); ax.set_ylim(*((zy + zh, zy) if zoom else (765, 0))); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_linewidth(0.6)
            lw = 1.1 if zoom else 0.55
            for q in b[~copy]: ax.add_patch(Rectangle(q[:2], *(q[2:] - q[:2]), fill=False, ec=light, lw=lw))
            if not zoom:
                ax.add_patch(Rectangle((zx, zy), zw, zh, fill=False, ec="white", lw=1.1, path_effects=[pe.withStroke(linewidth=2.2, foreground="black"), pe.Normal()])); continue
            ins = lambda q: zx < (q[0] + q[2]) / 2 < zx + zw and zy < (q[1] + q[3]) / 2 < zy + zh
            for q, lab, ls in [(q, "Duplicate", "-") for q in b[copy]] + [(q, "Wrong class" if iou(b, q[None]).max() >= .5 else "Missed", (0, (2.5, 1.5))) for q in G[anyf & ~found]]:
                if not ins(q): continue
                ax.add_patch(Rectangle(q[:2], *(q[2:] - q[:2]), fill=False, ec=LR, lw=1.4, ls=ls))
                up = q[1] - zy > 0.17 * zh; tx = np.clip((q[0] + q[2]) / 2, zx + 0.18 * zw, zx + 0.82 * zw)
                ax.text(tx, q[1] - 0.015 * zh if up else q[3] + 0.015 * zh, lab, color="white", fontsize=7, ha="center", va="bottom" if up else "top", path_effects=[pe.withStroke(linewidth=2.2, foreground="#B00020")])
fig.savefig(ROOT / "figures/Fig7_detections.png", dpi=400); print("saved")
