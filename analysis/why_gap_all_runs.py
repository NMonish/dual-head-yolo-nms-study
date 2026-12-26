"""Section 5: threshold, copies and class effects for all training runs (from heads_eval_gpu.py results).
F1 pools the ten classes at IoU 0.5. The threshold of each run and option is the best one on the validation images and is applied unchanged to test-dev.
Writes data/why_gap_all_runs.json"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent.parent / "data"; T95 = {3: 4.303, 4: 3.182}; TH = np.arange(1, 100) / 100
R = {tuple(q["key"]): q for q in map(json.loads, open(D / "heads_visdrone.jsonl"))}
OPT = {"nms": "nms_multi_iou0.5_300", "free": "free_multi_300", "clean": "free_copies_removed_300"}
def f1(q, o): c, n = (np.array(q["outputs"][OPT[o]][k], float) for k in ("correct_at_threshold", "detections_at_threshold")); return 2 * c / (n + q["objects"]), c, n
def ci(x): x = np.array(x); c = T95[len(x)] * x.std(ddof=1) / len(x) ** .5; return [round(float(v), 4) for v in (x.mean(), x.mean() - c, x.mean() + c)]
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]; out = {}
for w in ("best", "last"):
    for m, S in (("yolo26n_vd10_s", 640), ("yolo26s_vd10_s", 640), ("yolov10n_vd10_s", 640), ("yolo26n_vd10_i960_s", 960)):
        runs = sorted({k[2] for k in R if k[2].startswith(m)}); r = defaultdict(list)
        for run in runs:
            v, t = R[("Valid", str(S), run, w)], R[("TestDev", str(S), run, w)]; th = {}
            for o in OPT:
                f, c, n = f1(v, o); k = th[o] = int(f.argmax()); g, ct, nt = f1(t, o)
                r[f"{o}_thr"].append(TH[k]); r[f"{o}_valF1"].append(f[k]); r[f"{o}_testF1"].append(g[k]); r[f"{o}_test_lost"].append(g.max() - g[k])
                r[f"{o}_c25"].append(c[24]); r[f"{o}_n25"].append(n[24]); r[f"{o}_tc25"].append(ct[24])
            for sp, q in (("val", v), ("test", t)):
                _, cn, nn = f1(q, "nms"); same = lambda o: np.interp(nn[24], f1(q, o)[2][::-1], f1(q, o)[1][::-1])
                r[f"{sp}_equalcount_free"].append(100 * (same("free") / cn[24] - 1)); r[f"{sp}_equalcount_clean"].append(100 * (same("clean") / cn[24] - 1)); r[f"{sp}_same25"].append(100 * (f1(q, "free")[1][24] / cn[24] - 1))
                nf, nc = f1(q, "free")[2], f1(q, "clean")[2]; r[f"{sp}_copies_pct25"].append(100 * (1 - nc[24] / nf[24]))
                a = np.array(q["outputs"]["free_multi_300"]["AP_per_class"]) - np.array(q["outputs"]["nms_multi_iou0.7_300"]["AP_per_class"]); r[f"{sp}_cls"].append(a.tolist())
        z = {k: ci(x) for k, x in r.items() if not k.endswith("cls")}
        for sp in ("val", "test"):
            for o in ("free", "clean"): z[f"{sp}F1_{o}_minus_nms"] = ci(np.array(r[f"{o}_{sp}F1"]) - np.array(r[f"nms_{sp}F1"]))
            z[f"{sp}_recovered_pct"] = round(100 * (1 - z[f"{sp}F1_clean_minus_nms"][0] / z[f"{sp}F1_free_minus_nms"][0]), 1)
            c = np.array(r[f"{sp}_cls"]); z[f"{sp}_class_gap"] = dict(zip(NAMES, c.mean(0).round(2).tolist())); z[f"{sp}_class_neg"] = dict(zip(NAMES, (c < 0).sum(0).tolist())); z[f"{sp}_bus_share_pct"] = round(100 * c.mean(0)[8] / c.mean(0).sum(), 1)
        out[f"{m}{S}_{w}"] = dict(runs=len(runs), **z)
for w in ("best",):
    for m in ("yolo26n_vd10_s", "yolo26s_vd10_s", "yolov10n_vd10_s"):
        for S in (640, 960, 1280):
            q = [R[k] for k in R if k[0] == "Valid" and k[1] == str(S) and k[2].startswith(m) and k[3] == w]
            out[f"copies_{m}{S}"] = [round(float(np.mean([100 * (1 - f1(x, "clean")[2][24] / f1(x, "free")[2][24]) for x in q])), 2), round(float(np.mean([f1(x, "clean")[0].max() - f1(x, "nms")[0].max() for x in q])), 4), round(float(np.mean([f1(x, "free")[0].max() - f1(x, "nms")[0].max() for x in q])), 4)]
json.dump(out, open(D / "why_gap_all_runs.json", "w"), indent=1)
for k, v in out.items(): print("==", k, v if isinstance(v, list) else ""); [print("  ", a, b) for a, b in v.items()] if isinstance(v, dict) and k.endswith("best") else None
for k, v in out.items():
    if k.endswith("last"): print(k, v["valF1_free_minus_nms"], v["valF1_clean_minus_nms"], v["testF1_free_minus_nms"], v["testF1_clean_minus_nms"], v["val_bus_share_pct"])
