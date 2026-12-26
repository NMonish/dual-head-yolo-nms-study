"""Section 5.3: best F1 of the NMS-free head for different IoU thresholds of the duplicate suppression step (seed 0, 548 validation images, 640 px).
Reads data/headmatch/y26.npz, y10.npz; writes data/suppression_iou.csv"""
import csv
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent.parent / "data"; TH = np.arange(5, 70) / 100
def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)
def curve(z, h, t):
    C, N = np.zeros(len(TH)), np.zeros(len(TH))
    for i in range(len(z["files"])):
        d = np.nonzero((z[h + "_img"] == i) & (z[h + "_s"] >= .05))[0]; d = d[np.argsort(-z[h + "_s"][d], kind="stable")]
        if not len(d): continue
        b, c, s = z[h + "_box"][d], z[h + "_cls"][d], z[h + "_s"][d]
        if t:
            I = (iou(b, b) > t) & (c[:, None] == c[None]); k = np.ones(len(d), bool)
            for a in range(len(d)):
                if k[a]: k[a + 1:] &= ~I[a, a + 1:]
            b, c, s = b[k], c[k], s[k]
        g = np.nonzero(z["gt_img"] == i)[0]; tp = np.zeros(len(b), bool)
        if len(g):
            I = iou(b, z["gt_box"][g]) * (c[:, None] == z["gt_cls"][g][None]); fr = np.ones(len(g), bool)
            for a in np.nonzero((I >= .5).any(1))[0]:
                v = np.where(fr, I[a], 0); j = v.argmax()
                if v[j] >= .5: fr[j] = False; tp[a] = True
        m = s[:, None] >= TH[None] - 1e-9; C += (m & tp[:, None]).sum(0); N += m.sum(0)
    return 2 * C / (N + len(z["gt_img"]))
rows = []
for key, name in (("y26", "YOLO26n"), ("y10", "YOLOv10n")):
    z = dict(np.load(D / f"headmatch/{key}.npz"))
    for h, t in [("o2m", .5), ("o2o", None)] + [("o2o", x / 10) for x in range(3, 10)]: f = curve(z, h, t); rows.append(dict(model=name, head=h, suppression_iou=t or "none", best_F1=round(f.max(), 4), threshold=TH[f.argmax()])); print(rows[-1])
w = csv.DictWriter(open(D / "suppression_iou.csv", "w", newline=""), rows[0].keys()); w.writeheader(); w.writerows(rows)
