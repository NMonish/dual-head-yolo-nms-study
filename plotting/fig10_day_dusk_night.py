"""Figure 10: YOLO26n on the Jetson Orin Nano Super in daylight, at dusk and at night (VisDrone validation photos, 640 px, FP16, score 0.25).
Reads the photos and labels (VisDrone val.zip, first argument) and data/results_final/ (boxes and times saved on the board).
Writes figures/Fig10_day_dusk_night.png. Boxes: NMS-free head. Each zoom is the window with the most boxes.
(d) two crops of one photo, jetson_figs/board_photo.png; the rest of the photo is blanked."""
import sys, json, zipfile
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
ROOT = Path(__file__).resolve().parent.parent; RES = ROOT / "data/results_final"; Z = zipfile.ZipFile(sys.argv[1])
BLUE, ORANGE, INK, LO = "#0072B2", "#A84B00", "#333333", "#FF9A4D"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK})
SHOW = [("Daylight", "0000213_0347"), ("Dusk", "0000359_00785"), ("Night", "0000117_01731")]
names = json.load(open(RES / "setup.json"))["timing_images"]
def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)
def load(kind, f, G, gc):
    d = np.load(RES / f"dets_y26n_vd10_fp16_{kind}_640.npz"); q = d["det"][d["img"] == list(d["files"]).index(f)].astype(float); q = q[q[:, 4] >= .25]; q = q[np.argsort(-q[:, 4])]
    b, c = q[:, :4], q[:, 5].astype(int)
    if kind == "nms":                                              # accuracy files use NMS IoU 0.7: tighten to 0.5 as in the timed runs
        S = iou(b, b) * (c[:, None] == c[None]); k = []
        for i in range(len(b)):
            if not k or S[i, k].max() <= .5: k.append(i)
        b, c = b[k], c[k]
    I = iou(b, G) * (c[:, None] == gc[None]); free = np.ones(len(G), bool); copy = np.zeros(len(b), bool)
    for i in range(len(b)):
        v = np.where(free, I[i], 0)
        if v.max() >= .5: free[v.argmax()] = False
        elif I[i].max() >= .5: copy[i] = True
    return b, copy, ~free
W, X0, PW, GP = 7.2, 0.05, 2.33, 0.055; PH = PW * 9 / 16; TOP, TXT = 0.24, 0.42; CROP = [(0, 92, 1512, 978), (640, 1545, 1330, 1900)]   # (d): screen, board (left, top, right, bottom)
ASP = [(c[2] - c[0]) / (c[3] - c[1]) for c in CROP]; DH = (W - 2 * X0 - GP) / sum(ASP); TXT += DH + 0.32; BASE = TXT - 0.42; H = TOP + 2 * PH + 0.05 + TXT
fig = plt.figure(figsize=(W, H)); t = lambda x, y, s, **k: fig.text(x / W, y / H, s, **{"fontsize": 7, "va": "center", "ha": "center", **k})
for ci, (title, stem) in enumerate(SHOW):
    f = next(n for n in names if n.startswith(stem)); k = names.index(f)
    im = cv2.imdecode(np.frombuffer(Z.read("VisDrone2019-DET-val/images/" + f), np.uint8), 1)[:, :, ::-1]; h, w = im.shape[:2]
    A = np.array([[int(v) for v in l.strip(",").split(",")[:6]] for l in Z.read("VisDrone2019-DET-val/annotations/" + f[:-4] + ".txt").decode().split()]); A = A[(A[:, 5] >= 1) & (A[:, 5] <= 10) & (A[:, 4] == 1)]
    G = np.c_[A[:, :2], A[:, :2] + A[:, 2:4]].astype(float); gc = A[:, 5] - 1
    b, copy, fo = load("e2e", f, G, gc); _, cn, fn = load("nms", f, G, gc)
    ms = {m: np.mean([np.load(RES / f"times_{m}_y26n_vd10_640_r{r}.npz")["ms"][k].sum() for r in range(5)]) for m in ("nms", "nmsfree")}
    print(title, f, (w, h), "mean grey %.0f" % cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).mean(), "objects", len(G), "| NMS", fn.sum(), cn.sum(), "%.1f ms" % ms["nms"], "| NMS-free", fo.sum(), copy.sum(), "%.1f ms" % ms["nmsfree"])
    zw, zh = w * .27, w * .27 * 9 / 16; best = None                  # zoom: the window with the most boxes
    for x in np.arange(0, w - zw, 20):
        for y in np.arange(0, h - zh, 20):
            cnt = lambda B: int(((B[:, 0] >= x) & (B[:, 2] <= x + zw) & (B[:, 1] >= y + 20) & (B[:, 3] <= y + zh)).sum()) if len(B) else 0
            s = cnt(b)
            if best is None or s > best[0]: best = (s, x, y)
    _, zx, zy = best; x = X0 + ci * (PW + GP); t(x + PW / 2, H - TOP / 2, title, fontsize=8); t(x + .06, H - TOP / 2, 'abc'[ci], fontsize=10, fontweight='bold')
    for zoom in (False, True):
        ax = fig.add_axes([x / W, (TXT if zoom else TXT + PH + .05) / H, PW / W, PH / H]); ax.imshow(im, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(*((zx, zx + zw) if zoom else (0, w))); ax.set_ylim(*((zy + zh, zy) if zoom else (h, 0)))
        for s in ax.spines.values(): s.set_linewidth(.6)
        for q in b: ax.add_patch(Rectangle(q[:2], *(q[2:] - q[:2]), fill=False, ec=LO, lw=1.2 if zoom else .6))
        if not zoom: ax.add_patch(Rectangle((zx, zy), zw, zh, fill=False, ec="white", lw=1.1, path_effects=[pe.withStroke(linewidth=2.2, foreground="black"), pe.Normal()])); continue
    for j, (lab, col, a, c, m) in enumerate([("NMS-free", ORANGE, fo, copy, "nmsfree"), ("NMS", BLUE, fn, cn, "nms")]):
        t(x + PW / 2, TXT - .13 - j * .2, f"{lab}: {a.sum()} of {len(G)} found, {c.sum()} duplicate{'' if c.sum() == 1 else 's'}, {ms[m]:.1f} ms", color=col)
photo = plt.imread(ROOT / "jetson_figs/board_photo.png"); x = X0; t(X0 + .06, DH + .05 + .12, "d", fontsize=10, fontweight="bold")
for (l, u, r, d), a, name in zip(CROP, ASP, ("Detections on the screen", "Jetson Orin Nano Super")):
    ax = fig.add_axes([x / W, .05 / H, DH * a / W, DH / H]); ax.imshow(photo[u:d, l:r], interpolation="lanczos", aspect="auto"); ax.set_xticks([]); ax.set_yticks([]); t(x + DH * a / 2, DH + .05 + .12, name, fontsize=8); x += DH * a + GP
    for q in ax.spines.values(): q.set_linewidth(.6)
fig.savefig(ROOT / "figures/Fig10_day_dusk_night.png", dpi=400); print("saved")
