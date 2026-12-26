"""Table 10 and Section 6.4: separate and combined effect of threshold adjustment and duplicate suppression (test-dev, 640 px), with the
latency and energy of the second Jetson session. Reads data/heads_visdrone.jsonl and data/timing_tuned.csv; writes data/ablation_640.csv, data/tuned_vs_fixed.csv
P, R, F1: IoU 0.5, all classes together, mean over the training runs; tuned = best-F1 threshold of each run on the validation images."""
import csv, json
from pathlib import Path
import numpy as np
D0 = Path(__file__).resolve().parent.parent / "data"; D = {tuple(q["key"]): q for q in map(json.loads, open(D0 / "heads_visdrone.jsonl"))}
O = {"nms": ("nms_multi_iou0.5_300", "nms_multi_iou0.7_300"), "nmsfree": ("free_multi_300",) * 2, "nmsfree_clean": ("free_copies_removed_300",) * 2}
def pr(q, o, i): a = q["outputs"][O[o][0]]; c, n = a["correct_at_threshold"][i], a["detections_at_threshold"][i]; return c / max(n, 1), c / q["objects"], 2 * c / (n + q["objects"])
T = list(csv.DictReader(open(D0 / "timing_tuned.csv"))); v = lambda th, l, m, s, f: np.array([float(r[f]) for r in sorted((q for q in T if (q["threshold"], q["label"], q["model"], q["imgsz"]) == (th, l, m, s)), key=lambda q: int(q["rep"]))])
rows = []
for m, name, jm in (("yolo26n_vd10_s", "YOLO26n", "y26n_vd10"), ("yolov10n_vd10_s", "YOLOv10n", "y10n_vd10")):
    runs = sorted(k[2] for k in D if k[0] == "Valid" and k[1] == "640" and k[3] == "best" and k[2][:-1] == m)
    for o, tuned in (("nms", 0), ("nms", 1), ("nmsfree", 0), ("nmsfree", 1), ("nmsfree_clean", 0), ("nmsfree_clean", 1)):
        X = []
        for r in runs:
            i = int(np.argmax([pr(D["Valid", "640", r, "best"], o, j)[2] for j in range(99)])) if tuned else 24; q = D["TestDev", "640", r, "best"]; X.append([q["outputs"][O[o][1]]["AP"], *pr(q, o, i)])
        X = np.array(X).mean(0); th = "tuned" if tuned else "fixed"; t, e = v(th, o, jm, "640", "total_ms"), v(th, o, jm, "640", "energy_mj_per_image")
        rows.append(dict(model=name, option=o, threshold=th, runs=len(runs), AP=round(X[0], 2), P=round(X[1], 4), R=round(X[2], 4), F1=round(X[3], 4), ms=round(t.mean(), 2), ms_sd=round(t.std(ddof=1), 2), mJ=round(e.mean(), 1), mJ_sd=round(e.std(ddof=1), 1)))
w = csv.DictWriter(open(D0 / "ablation_640.csv", "w", newline=""), rows[0].keys()); w.writeheader(); w.writerows(rows); [print(r) for r in rows]
out = []
for m, l, s in sorted({(r["model"], r["label"], r["imgsz"]) for r in T}):
    a, b, e, g = v("fixed", l, m, s, "total_ms"), v("tuned", l, m, s, "total_ms"), v("fixed", l, m, s, "energy_mj_per_image"), v("tuned", l, m, s, "energy_mj_per_image")
    h = lambda d: 2.776 * d.std(ddof=1) / 5 ** .5
    out.append(dict(model=m, option=l, px=s, ms_fixed=round(a.mean(), 2), ms_tuned=round(b.mean(), 2), change_ms=round((b - a).mean(), 3), ci_ms=round(h(b - a), 3), mJ_fixed=round(e.mean(), 1), mJ_tuned=round(g.mean(), 1), change_pct=round(100 * (g.mean() / e.mean() - 1), 2), ci_mJ=round(h(g - e), 2)))
w = csv.DictWriter(open(D0 / "tuned_vs_fixed.csv", "w", newline=""), out[0].keys()); w.writeheader(); w.writerows(out)
print("max |ms|", max(abs(r["change_ms"]) for r in out), "max |%|", max(abs(r["change_pct"]) for r in out), "intervals without zero", [r for r in out if abs(r["change_ms"]) > r["ci_ms"] or abs(r["mJ_tuned"] - r["mJ_fixed"]) > r["ci_mJ"]])
