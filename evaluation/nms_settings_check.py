"""Does the gap between the two heads depend on how the NMS head is evaluated? (seed 0, VisDrone val, 640 px, .pt models on CPU)
NMS head: several classes per position ("multi", the accuracy-test rule) or only the best class ("single", the prediction rule); NMS IoU 0.45-0.8; at most 300 or 500 boxes.
NMS-free head: top 300 or 500 (position, class) pairs; also with the best class only. Optional rule of the VisDrone toolkit: boxes lying mostly in ignored regions are not counted.
usage: python evaluation/nms_settings_check.py VisDrone2019-DET-val.zip [640]   -> data/nms_settings_check_640.csv (about half an hour on a CPU)"""
import sys, zipfile, csv, time, importlib.util
from pathlib import Path
import numpy as np, cv2, torch
from torchvision.ops import batched_nms
ROOT = Path(__file__).resolve().parent.parent; Z = zipfile.ZipFile(sys.argv[1]); SZ = int(sys.argv[2]) if len(sys.argv) > 2 else 640; W = ROOT / "runs/visdrone"
sys.argv = ["x", "--imgsz", str(SZ)]
sp = importlib.util.spec_from_file_location("hm", str(Path(__file__).resolve().parent / "head_match_and_reverse.py")); H = importlib.util.module_from_spec(sp); sp.loader.exec_module(H)
T, R = np.arange(.5, .96, .05).round(2), np.linspace(0, 1, 101)
def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I, I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)
V = {}
for lab in ("multi", "single"):
    for t in (.45, .5, .6, .7, .8): V[f"NMS head, {lab}, IoU {t}, 300"] = ("m", lab, t, 300)
V["NMS head, multi, IoU 0.7, 500"] = ("m", "multi", .7, 500); V["NMS head, single, IoU 0.7, 500"] = ("m", "single", .7, 500)
V["NMS-free, multi, 300"] = ("o", "multi", None, 300); V["NMS-free, multi, 500"] = ("o", "multi", None, 500); V["NMS-free, single, 300"] = ("o", "single", None, 300)
def select(b, s, lab, t, K):
    if lab == "single": sc, c = s.max(1); i = (sc >= .001).nonzero()[:, 0]; c, sc = c[i], sc[i]
    else: i, c = (s >= .001).nonzero(as_tuple=True); sc = s[i, c]
    if t is None: k = sc.topk(min(K, len(sc))).indices
    else:
        if len(sc) > 30000: q = sc.topk(30000).indices; i, c, sc = i[q], c[q], sc[q]
        k = batched_nms(b[i], sc, c, t)[:K]
    return b[i][k].numpy(), c[k].numpy(), sc[k].numpy()
M = {"YOLO26n": H.load(W / "yolo26n_vd10_s0/weights/best.pt"), "YOLOv10n": H.load(W / "yolov10n_vd10_s0/weights/best.pt")}
A = {(m, v): [[], [], [], []] for m in M for v in V}; GC = []; t0 = time.time()
F = sorted(f for f in Z.namelist() if "/images/" in f and f.endswith(".jpg"))
for n, f in enumerate(F):
    im = cv2.imdecode(np.frombuffer(Z.read(f), np.uint8), 1); x, r, L, U = H.letterbox(im); off = np.array([L, U, L, U])
    an = np.array([[int(v) for v in l.strip().strip(",").split(",")[:6]] for l in Z.read(f.replace("/images/", "/annotations/")[:-4] + ".txt").decode().splitlines() if l.strip()])
    bx = np.c_[an[:, :2], an[:, :2] + an[:, 2:4]].astype(float) * r + off; g = (an[:, 4] == 1) & (an[:, 5] >= 1) & (an[:, 5] <= 10); G, gc, IG = bx[g], an[g, 5] - 1, bx[an[:, 5] == 0]; GC.append(gc)
    for m, mod in M.items():
        d = H.forward(mod, x)
        for v, (h, lab, t, K) in V.items():
            b, c, s = select(*d["one2many" if h == "m" else "one2one"], lab, t, K); o = np.argsort(-s, kind="stable"); b, c, s = b[o], c[o], s[o]; tp = np.zeros((len(b), 10), bool)
            if len(G) and len(b):
                I = iou(b, G)[1] * (c[:, None] == gc[None]); free = np.ones((10, len(G)), bool); k = np.arange(10)
                for a in np.nonzero((I >= .5).any(1))[0]:
                    w = np.where(free, I[a][None], 0); j = w.argmax(1); ok = w[k, j] >= T - 1e-9; free[k[ok], j[ok]] = False; tp[a] = ok
            ign = np.zeros(len(b), bool)
            if len(IG) and len(b): ign = (iou(b, IG)[0].max(1) / ((b[:, 2:] - b[:, :2]).prod(1) + 1e-9)) >= .5
            for q, z in zip(A[m, v], (s, c, tp, ign)): q.append(z)
    if (n + 1) % 100 == 0: print(n + 1, round(time.time() - t0), "s", flush=True)
GC = np.concatenate(GC); print("objects", len(GC)); N = np.bincount(GC, minlength=10)
def ap(s, c, p):
    out = []
    for k in range(10):
        q = c == k; o = np.argsort(-s[q], kind="stable"); t = p[q][o].cumsum(0); pr = np.maximum.accumulate((t / np.arange(1, len(t) + 1)[:, None])[::-1])[::-1]; rc = t / N[k]
        for j in range(10): ix = np.searchsorted(rc[:, j], R - 1e-12); out.append(np.where(ix < len(pr), pr[np.minimum(ix, len(pr) - 1), j], 0).mean())
    return 100 * np.mean(out)
rows = []
for (m, v), q in A.items():
    s, c, p, i = map(np.concatenate, q); drop = i & ~p.any(1); rows.append(dict(model=m, imgsz=SZ, setting=v, AP=round(ap(s, c, p), 2), AP_ignored_regions_not_counted=round(ap(s[~drop], c[~drop], p[~drop]), 2)))
for m in M:
    ref = {r["setting"]: r for r in rows if r["model"] == m}; print(m)
    for v, r in ref.items(): print(f"  {v:34s} AP {r['AP']:.2f} ({ref['NMS-free, multi, 300']['AP'] - r['AP']:+.2f})   toolkit rule {r['AP_ignored_regions_not_counted']:.2f} ({ref['NMS-free, multi, 300']['AP_ignored_regions_not_counted'] - r['AP_ignored_regions_not_counted']:+.2f})")
out = ROOT / f"data/nms_settings_check_{SZ}.csv"
with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
print("saved")
