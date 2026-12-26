"""Are the score thresholds chosen on the validation photos also good on unseen photos? (seed 0, 640 px)
Thresholds: best F1 on VisDrone val (data/headmatch). Applied unchanged to VisDrone test-dev (data/headmatch_testdev). Matching as in Figure 8.
Differences: paired 95% intervals, 2000 resamples of the test-dev video sequences. Writes data/threshold_test_check.csv"""
import csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "plotting/fig8_threshold.py").read_text(); ns_ = {}; exec("import numpy as np\n" + src[src.index("TH = "):src.index("OPT = ")] + src[src.index("def iou"):src.index("fig, axs")], ns_)   # same matching code as Figure 8
TH, count = ns_["TH"], ns_["count"]; OPT = [("NMS head", "o2m", True), ("NMS-free head", "o2o", False), ("NMS-free, copies removed", "o2o", True)]; out = []
for key, model in (("y26", "YOLO26n"), ("y10", "YOLOv10n")):
    R = {}
    for split in ("headmatch", "headmatch_testdev"):
        z = dict(np.load(ROOT / f"data/{split}/{key}.npz")); seq = np.unique([f.split("_")[0] for f in z["files"]], return_inverse=True)[1]; n = seq.max() + 1
        R[split] = ({o[0]: count(z, o[1], o[2], seq) for o in OPT}, np.bincount(seq[z["gt_img"]], minlength=n).astype(float), n)
        print(model, split, "photos", len(seq), "sequences", n, "objects", len(z["gt_img"]))
    f1 = lambda C, N, g, w: 2 * (w @ C) / ((w @ N) + (w @ g)[..., None]); (V, gv, nv), (T, gt, nt) = R["headmatch"], R["headmatch_testdev"]
    rng = np.random.default_rng(0); W = np.array([np.bincount(rng.integers(0, nt, nt), minlength=nt) for _ in range(2000)]).astype(float); at, bt = {}, {}
    for o, *_ in OPT:
        fv = f1(*V[o], gv, np.ones((1, nv)))[0]; k = fv.argmax(); ft = f1(*T[o], gt, np.ones((1, nt)))[0]; at[o] = ft[k]; bt[o] = f1(*T[o], gt, W)[:, k]; q = np.isclose(TH, .25)
        out.append(dict(model=model, option=o, threshold_from_val=TH[k], val_F1=round(fv[k], 4), test_F1=round(ft[k], 4), test_best_F1=round(ft.max(), 4), test_best_threshold=TH[ft.argmax()], lost_by_val_threshold=round(ft.max() - ft[k], 4), test_F1_at_025=round(ft[q][0], 4))); print("  ", out[-1])
    a, b, c = (o[0] for o in OPT); d1, d2 = bt[b] - bt[a], bt[c] - bt[a]; P = lambda d: np.percentile(d, [2.5, 97.5]).round(4)
    print("   test-dev, F1 minus NMS head: NMS-free", round(at[b] - at[a], 4), P(d1), "| copies removed", round(at[c] - at[a], 4), P(d2), "| copies removed minus NMS-free", round(at[c] - at[b], 4), P(bt[c] - bt[b]), "| recovered", round(1 - (at[c] - at[a]) / (at[b] - at[a]), 2))
with open(ROOT / "data/threshold_test_check.csv", "w", newline="") as f: w = csv.DictWriter(f, out[0].keys()); w.writeheader(); w.writerows(out)
