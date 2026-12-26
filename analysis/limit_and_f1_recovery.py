"""Section 5: (1) gap with 300 or 500 detections kept per image; (2) F1 of Table 7 with four decimals, paired gain and recovery per run.
Reads data/heads_visdrone.jsonl; writes data/limit_and_f1_recovery.json. AP: NMS IoU 0.7, several classes per position. F1: NMS IoU 0.5."""
import json
from pathlib import Path
import numpy as np
D0 = Path(__file__).resolve().parent.parent / "data"; T = {3: 4.303, 4: 3.182}; out = {"limit": [], "f1": []}
D = {tuple(q["key"]): q for q in map(json.loads, open(D0 / "heads_visdrone.jsonl"))}; A = lambda q, k: q["outputs"][k]["AP"]
for k, q in D.items():
    if "free_multi_500" in q["outputs"]:
        n3, n5, f3, f5 = (A(q, x) for x in ("nms_multi_iou0.7_300", "nms_multi_iou0.7_500", "free_multi_300", "free_multi_500"))
        out["limit"].append(dict(split=k[0], px=int(k[1]), run=k[2], weights=k[3], gap300=round(f3 - n3, 4), gap500=round(f5 - n5, 4), nms_gain=round(n5 - n3, 4), free_gain=round(f5 - f3, 4)))
O = {"nms": "nms_multi_iou0.5_300", "free": "free_multi_300", "clean": "free_copies_removed_300"}
def f1(q, o): c, n = (np.array(q["outputs"][O[o]][k], float) for k in ("correct_at_threshold", "detections_at_threshold")); return 2 * c / (n + q["objects"])
for sp in ("Valid", "TestDev"):
    for m, S in (("yolo26n_vd10_s", 640), ("yolo26s_vd10_s", 640), ("yolov10n_vd10_s", 640), ("yolo26n_vd10_i960_s", 960)):
        rr = sorted(k[2] for k in D if k[2].startswith(m) and k[0] == "Valid" and k[1] == str(S) and k[3] == "best")
        X = np.array([[f1(D[sp, str(S), r, "best"], o)[f1(D["Valid", str(S), r, "best"], o).argmax()] for o in O] for r in rr])
        g = X[:, 2] - X[:, 1]; rec = 100 * g / (X[:, 0] - X[:, 1]); h = T[len(g)] * g.std(ddof=1) / len(g) ** .5
        out["f1"].append(dict(split=sp, model=m, px=S, runs=len(rr), mean=X.mean(0).round(4).tolist(), sd=X.std(0, ddof=1).round(4).tolist(), gain=round(g.mean(), 4), lo=round(g.mean() - h, 4), hi=round(g.mean() + h, 4), recovery=round(100 * g.mean() / (X[:, 0] - X[:, 1]).mean(), 2), rec_min=round(rec.min(), 1), rec_max=round(rec.max(), 1)))
json.dump(out, open(D0 / "limit_and_f1_recovery.json", "w"), indent=1)
for r in out["f1"]: print(r)
