"""Tables 4 to 10 of the paper from the shared result files; also prints the counts quoted in the text. Writes results/tables/Table_*.csv
Reads data/heads_visdrone.jsonl, heads_uavdt.jsonl, why_gap_all_runs.json, limit_and_f1_recovery.json, jetson_summary.csv, engine_accuracy.csv,
ablation_640.csv, results_final/"""
import csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent; D = ROOT / "data"; OUT = ROOT / "results/tables"; OUT.mkdir(parents=True, exist_ok=True)
T95 = {3: 4.303, 4: 3.182}                                 # Student t, 97.5%, n - 1 degrees of freedom
NAME = {"yolo11n": "YOLO11n", "yolo11s": "YOLO11s", "yolo26n": "YOLO26n", "yolo26s": "YOLO26s", "yolov10n": "YOLOv10n"}
R = {}
for s in ("visdrone", "uavdt"):
    for q in map(json.loads, open(D / f"heads_{s}.jsonl")):
        split, size, run, w = q["key"]; R.setdefault((s, split, run.split("_")[0], "960" if "i960" in run else "640", size, w), []).append(q["outputs"])
NMS, FREE, NMS1, FREE1 = "nms_multi_iou0.7_300", "free_multi_300", "nms_single_iou0.7_300", "free_single_300"
ap = lambda k, o: np.array([q[o]["AP"] for q in R[k]])
minus = lambda s: s.replace("-", "\u2212")


def ci(x, digits=2, sign="+"):
    m, h = x.mean(), T95[len(x)] * x.std(ddof=1) / len(x) ** .5
    return minus("{:{f}} [{:{f}}, {:{f}}]".format(m, m - h, m + h, f=f"{sign}.{digits}f"))


def save(n, head, rows):
    with open(OUT / f"Table_{n}.csv", "w", newline="", encoding="utf-8-sig") as f: csv.writer(f).writerows([head] + rows)
    print(f"Table {n}: {len(rows)} rows")


# Table 4: AP of all models
COL = [("visdrone", "Valid", "640", "640", "best"), ("visdrone", "Valid", "640", "960", "best"), ("visdrone", "Valid", "960", "960", "best"), ("visdrone", "Valid", "960", "1280", "best"),
       ("visdrone", "TestDev", "640", "640", "best"), ("visdrone", "TestDev", "960", "960", "best"), ("uavdt", "Valid", "640", "640", "last"), ("uavdt", "Valid", "640", "960", "last")]
rows = []
for m, h in (("yolo11n", NMS), ("yolo26n", NMS), ("yolo26n", FREE), ("yolov10n", NMS), ("yolov10n", FREE), ("yolo11s", NMS), ("yolo26s", NMS), ("yolo26s", FREE)):
    row = [NAME[m], "NMS" if h == NMS else "NMS-free"]
    for s, sp, tr, sz, w in COL:
        k = (s, sp, m, tr, sz, w); row.append(f"{ap(k, h).mean():.2f} \u00b1{ap(k, h).std(ddof=1):.2f}" if k in R else "\u2013")
    rows.append(row)
save(4, ["Model", "Head"] + [f"{'VisDrone' if c[0] == 'visdrone' else 'UAVDT'} {'test-dev' if c[1] == 'TestDev' else 'val' if c[0] == 'visdrone' else 'test'} {c[2]} / {c[3]}" for c in COL], rows)

# Table 5: class-selection rules
rows = []
for sp, sz in (("Valid", "640"), ("Valid", "1280"), ("TestDev", "640")):
    for m in ("yolo26n", "yolo26s", "yolov10n"):
        k = ("visdrone", sp, m, "640", sz, "best")
        rows.append(["Validation" if sp == "Valid" else "Test-dev", sz, NAME[m], ci(ap(k, FREE) - ap(k, NMS)), ci(ap(k, FREE1) - ap(k, NMS1)), ci(ap(k, FREE) - ap(k, NMS1))])
save(5, ["Images", "Test size", "Model", "Several classes, both heads", "Highest-scoring class only, both heads", "Several for NMS-free, highest-scoring only for NMS"], rows)

# Table 6: true positives at the same threshold and at the same number of detections (analysis/why_gap_all_runs.py)
Y = json.load(open(D / "why_gap_all_runs.json")); f3 = lambda v, d=1: minus("{:+.{d}f} [{:+.{d}f}, {:+.{d}f}]".format(*v, d=d)); rows = []
SET = (("yolo26n_vd10_s640_best", "YOLO26n, 640"), ("yolo26s_vd10_s640_best", "YOLO26s, 640"), ("yolov10n_vd10_s640_best", "YOLOv10n, 640"), ("yolo26n_vd10_i960_s960_best", "YOLO26n, 960"))
for sp, nm in (("val", "Validation"), ("test", "Test-dev")):
    for k, lab in SET: rows.append([nm, lab, f3(Y[k][f"{sp}_same25"]), f3(Y[k][f"{sp}_equalcount_free"]), f3(Y[k][f"{sp}_equalcount_clean"], 2)])
save(6, ["Images", "Model, input size", "Same threshold (0.25)", "Same number of detections", "Same number, duplicate suppression"], rows)

# Table 7: F1 with validation-chosen thresholds (analysis/limit_and_f1_recovery.py)
rows = []
for q in json.load(open(D / "limit_and_f1_recovery.json"))["f1"]:
    rows.append(["Validation" if q["split"] == "Valid" else "Test-dev", f"{NAME[q['model'].split('_')[0]]}, {q['px']}"] + [f"{m:.4f} \u00b1 {s:.4f}" for m, s in zip(q["mean"], q["sd"])]
                + [f"{q['gain']:.4f} [{q['lo']:.4f}, {q['hi']:.4f}]", f"{q['recovery']:.0f} [{q['rec_min']:.0f}\u2013{q['rec_max']:.0f}]"])
save(7, ["Images", "Model, input size", "NMS head", "NMS-free head", "NMS-free, duplicate suppression", "F1 gain [95% CI]", "Recovery (%) [min-max]"], rows)

# Tables 8 and 9: Jetson (plotting/fig9_jetson.py, analysis/engine_accuracy.py); Table 10: analysis/ablation_and_tuned.py
J = list(csv.DictReader(open(D / "jetson_summary.csv"))); IDLE = float(json.load(open(D / "results_final/setup.json"))["idle"][0])   # mW (4.58 W)
SHORT = {"YOLO26n": "y26n_vd10", "YOLOv10n": "y10n_vd10", "YOLO11n": "y11n_vd10"}; TIMING = list(csv.DictReader(open(D / "results_final/timing.csv")))
LABEL = {"NMS head, FP16": "nms", "NMS-free head, FP16": "nmsfree", "NMS-free, duplicate suppression, FP16": "nmsfree_clean", "NMS head, INT8": "int8_nms"}
rows = []
for q in J:                                                # energy above idle = energy per image - idle power x duration of one call
    e = np.array([float(t["energy_mj_per_image"]) - IDLE * float(t["wall_ms"]) / 1000 for t in TIMING if (t["model"], t["imgsz"], t["label"]) == (SHORT[q["model"]], q["input_px"], LABEL[q["option"]])])
    rows.append(list(q.values())[:10] + [f"{e.mean():.1f}", f"{e.std(ddof=1):.1f}"])
save(8, list(J[0])[:10] + ["above_idle_mJ", "above_idle_sd"], rows)
E = list(csv.DictReader(open(D / "engine_accuracy.csv"))); save(9, list(E[0]), [list(q.values()) for q in E])
A = list(csv.DictReader(open(D / "ablation_640.csv"))); save(10, list(A[0]), [list(q.values()) for q in A])

# counts quoted in the text
g = [(k, a - b) for k, v in R.items() if k[0] == "visdrone" and FREE in v[0] for a, b in zip(ap(k, FREE), ap(k, NMS))]
print(f"VisDrone: NMS head ahead in {sum(d < 0 for _, d in g)} of {len(g)} paired comparisons (both checkpoints)")
for sz in ("640", "960", "1280"):
    x = [a - b for k, v in R.items() if k[0] == "visdrone" and FREE in v[0] and k[4] == sz for a, b in zip(ap(k, FREE), ap(k, NMS1))]
    print(f"Asymmetric class rule at {sz} px: NMS-free head ahead in {sum(d > 0 for d in x)} of {len(x)}")
