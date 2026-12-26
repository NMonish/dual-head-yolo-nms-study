"""AP and F1 of every Jetson engine, from the detections saved on the board (results_final/dets_*.npz), 548 VisDrone-10 validation images.
F1: deployment settings (NMS at IoU 0.5), at score 0.25 and at the best threshold.
AP: Ultralytics accuracy test on the board (several classes per position allowed, IoU 0.7), from jetson_bench_vd10.csv (FP16) and int8_accuracy.csv (INT8).
The saved detections come from prediction mode, which keeps one class per position for the NMS head; their AP (AP_from_boxes) would be unfair to it and
is used only for "copies removed", where the NMS-free boxes are not affected (17.53 from boxes, 17.53 in the accuracy test).
"copies removed" applies the same-class overlap rule (IoU 0.5) to the NMS-free boxes. Writes data/engine_accuracy.csv"""
import csv
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"; T = np.arange(.5, .96, .05).round(2); R = np.linspace(0, 1, 101)
g = np.load(DATA / "headmatch/y26.npz"); lb = g["letterbox"][g["gt_img"]]; r = lb[:, :1]; off = lb[:, [1, 2, 1, 2]]
GT, GC, GI, FILES = (g["gt_box"] - off) / r, g["gt_cls"], g["gt_img"], list(g["files"])


def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)


def evaluate(f, clean):
    z = np.load(f); assert list(z["files"]) == FILES; det, img = z["det"], z["img"]; S, C, P, S5, P5 = [], [], [], [], []
    for i in range(len(FILES)):
        d = det[img == i]; d = d[np.argsort(-d[:, 4], kind="stable")]; q = np.nonzero(GI == i)[0]
        if not len(d): continue
        over = (iou(d[:, :4], d[:, :4]) > .5) & (d[:, 5:6] == d[None, :, 5]); k = np.ones(len(d), bool)
        for a in range(len(d)):
            if k[a]: k[a + 1:] &= ~over[a, a + 1:]
        for keep, s, p, lv in ((k if clean else np.ones(len(d), bool), S, P, T), (k if clean or "e2e" not in f.name else np.ones(len(d), bool), S5, P5, T[:1])):
            e = d[keep]; tp = np.zeros((len(e), len(lv)), bool)
            if len(q):
                I = iou(e[:, :4], GT[q]) * (e[:, 5:6] == GC[q][None]); free = np.ones((len(lv), len(q)), bool); n = np.arange(len(lv))
                for a in np.nonzero((I >= .5).any(1))[0]:
                    v = np.where(free, I[a][None], 0); j = v.argmax(1); ok = v[n, j] >= lv - 1e-9; free[n[ok], j[ok]] = False; tp[a] = ok
            s.append(e[:, 4]); p.append(tp)
            if s is S: C.append(e[:, 5])
    S, C, P, S5, P5 = map(np.concatenate, (S, C, P, S5, P5)); ap = []
    for c in range(10):
        m = C == c; o = np.argsort(-S[m], kind="stable"); t = P[m][o].cumsum(0); n = np.arange(1, len(t) + 1)[:, None]; pr = np.maximum.accumulate((t / n)[::-1])[::-1]; rc = t / (GC == c).sum()
        for q in range(10): ix = np.searchsorted(rc[:, q], R - 1e-12); ap.append(np.where(ix < len(pr), pr[np.minimum(ix, len(pr) - 1), q], 0).mean())
    ap = np.array(ap).reshape(10, 10); m = S5 >= .25; tp = P5[m].sum()
    o = np.argsort(-S5, kind="stable"); c = P5[o, 0].cumsum(); f1 = 2 * c / (np.arange(1, len(c) + 1) + len(GC)); b = int(f1.argmax())
    return round(100 * ap.mean(), 2), round(100 * ap[:, 0].mean(), 2), round(2 * tp / (m.sum() + len(GC)), 4), round(100 * tp / len(GC), 2), round(float(f1[b]), 4), round(float(S5[o][b]), 3)


OLD = {(q["model"], q["imgsz"], q["variant"]): float(q["map50_95"]) for q in csv.DictReader(open(DATA / "jetson_bench_vd10.csv", encoding="utf-8-sig"))}
INT8 = {(q[0], q[2]): float(q[3]) for q in csv.reader(open(DATA / "results_final/int8_accuracy.csv"))}
rows = []
for S in (640, 960):
    for m in ("y26n", "y10n", "y11n"):
        for lab, v, clean in (("nms", "fp16_nms", False), ("nmsfree", "fp16_e2e", False), ("nmsfree_clean", "fp16_e2e", True), ("int8_nms", "int8train", False)):
            f = DATA / f"results_final/dets_{m}_vd10_{v}_{S}.npz"
            if f.exists(): a = evaluate(f, clean); k = m + "_vd10"; AP = a[0] if clean else INT8[k, str(S)] if v == "int8train" else OLD[k, str(S), v]; rows.append(dict(model=k, imgsz=S, label=lab, AP=AP, AP_from_boxes=a[0], F1_at_025=a[2], found_pct_at_025=a[3], F1_best=a[4], best_threshold=a[5])); print(rows[-1], flush=True)
with open(DATA / "engine_accuracy.csv", "w", newline="") as fh: w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
