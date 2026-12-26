"""Where the AP gap between the NMS head and the NMS-free head comes from (YOLO26n and YOLOv10n, seed 0, 640, VisDrone-10 val).
Reads data/headmatch/y26.npz and y10.npz (from head_match_and_reverse.py). CPU only, about 3 minutes, numpy only.
Writes data/head_gap_summary.csv, data/head_gap_per_class.csv, data/head_gap_errors.csv
Intervals: 95%, 500 resamples of whole video sequences (seed 0)."""
import csv
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
T = np.arange(.5, .96, .05).round(2); R = np.linspace(0, 1, 101)
CONF, HEADS, NBOOT = 0.25, ("o2m", "o2o"), 500          # o2m = NMS head, o2o = NMS-free head


def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:])
    I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)


def match(z, h, n_img):
    """COCO-style one-to-one matching at the ten IoU levels"""
    tp = np.zeros((len(z[h + "_s"]), 10), bool)
    for i in range(n_img):
        d, g = np.nonzero(z[h + "_img"] == i)[0], np.nonzero(z["gt_img"] == i)[0]
        if not len(g) or not len(d): continue
        I = iou(z[h + "_box"][d], z["gt_box"][g]) * (z[h + "_cls"][d][:, None] == z["gt_cls"][g][None])
        free = np.ones((10, len(g)), bool)
        for a in np.nonzero((I >= .5).any(1))[0]:
            v = np.where(free, I[a][None], 0); j = v.argmax(1); ok = v[np.arange(10), j] >= T - 1e-9
            free[np.arange(10)[ok], j[ok]] = False; tp[d[a]] = ok
    return tp


def prec(s, tp, npos, w):
    """precision at 101 recall points, for each IoU level"""
    o = np.argsort(-s, kind="stable"); t = tp[o] * w[o][:, None]; f = (~tp[o]) * w[o][:, None]
    t, f = t.cumsum(0), f.cumsum(0); out = np.zeros((101, 10))
    for q in range(10):
        p = t[:, q] / np.maximum(t[:, q] + f[:, q], 1e-9); p = np.maximum.accumulate(p[::-1])[::-1]
        ix = np.searchsorted(t[:, q] / npos, R - 1e-12); ok = ix < len(p); out[ok, q] = p[ix[ok]]
    return out


def ap(z, h, w):
    """AP (percent) per class and IoU level"""
    wd, wg = w[z[h + "_img"]], w[z["gt_img"]]
    return np.array([prec(z[h + "_s"][q], z[h + "_tp10"][q], max(wg[z["gt_cls"] == c].sum(), 1e-9), wd[q]).mean(0) * 100
                     for c in range(10) for q in [z[h + "_cls"] == c]])


def stats(z, w):
    a, b = ap(z, "o2m", w), ap(z, "o2o", w); d = b - a
    wd = {h: w[z[h + "_img"]] for h in HEADS}; npos = w[z["gt_img"]].sum()
    pool = [prec(z[h + "_s"], z[h + "_tp10"], npos, wd[h]).mean(0) * 100 for h in HEADS]
    m = z["o2m_s"] >= CONF; ref = (wd["o2m"][m] * z["o2m_tp10"][m, 0]).sum()
    f = z["o2o_s"] >= CONF; o = np.argsort(-z["o2o_s"], kind="stable"); k = o[np.cumsum(wd["o2o"][o]) <= wd["o2m"][m].sum()]
    return {"AP gap": d.mean(), "AP50 gap": d[:, 0].mean(), "AP75 gap": d[:, 5].mean(), "AP85-95 gap": d[:, 7:].mean(),
            "AP gap without bus": np.delete(d, 8, 0).mean(), "AP gap, every object equal": (pool[1] - pool[0]).mean(),
            "AP50 gap, every object equal": (pool[1] - pool[0])[0],
            "Correct at same threshold (%)": 100 * ((wd["o2o"][f] * z["o2o_tp10"][f, 0]).sum() / ref - 1),
            "Correct at same number of detections (%)": 100 * ((wd["o2o"][k] * z["o2o_tp10"][k, 0]).sum() / ref - 1)}


def errors(z, h, thr, n_img):
    e = dict(correct=0, duplicate=0, wrong_class=0, loose_box=0, background=0)
    for i in range(n_img):
        d, g = np.nonzero((z[h + "_img"] == i) & (z[h + "_s"] >= thr))[0], np.nonzero(z["gt_img"] == i)[0]
        tp = z[h + "_tp10"][d, 0]; e["correct"] += int(tp.sum()); d = d[~tp]
        if not len(d): continue
        if not len(g): e["background"] += len(d); continue
        I = iou(z[h + "_box"][d], z["gt_box"][g]); same = z[h + "_cls"][d][:, None] == z["gt_cls"][g][None]
        dup = ((I >= .5) & same).any(1); wc = ~dup & ((I >= .5) & ~same).any(1); lo = ~dup & ~wc & ((I >= .1) & same).any(1)
        for n, v in (("duplicate", dup), ("wrong_class", wc), ("loose_box", lo), ("background", ~dup & ~wc & ~lo)): e[n] += int(v.sum())
    return e


def save(name, rows):
    with open(DATA / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


S, C, E = [], [], []
for key, model in (("y26", "YOLO26n"), ("y10", "YOLOv10n")):
    z = dict(np.load(DATA / "headmatch" / f"{key}.npz")); n = len(z["files"])
    for h in HEADS: z[h + "_tp10"] = match(z, h, n)
    seq = np.unique(np.array([f.split("_")[0] for f in z["files"]]), return_inverse=True)[1]; ns = seq.max() + 1
    rng = np.random.default_rng(0); one = np.ones(n); p = stats(z, one)
    boot = [stats(z, np.bincount(rng.integers(0, ns, ns), minlength=ns)[seq].astype(float)) for _ in range(NBOOT)]
    for k, v in p.items():
        lo, hi = np.percentile([b[k] for b in boot], [2.5, 97.5])
        S.append(dict(model=model, measure=k, nms_free_minus_nms=round(v, 2), ci95_low=round(lo, 2), ci95_high=round(hi, 2)))
        print(model, k, f"{v:.2f} [{lo:.2f}, {hi:.2f}]")
    a, b = ap(z, "o2m", one).mean(1), ap(z, "o2o", one).mean(1)
    for c, nm in enumerate(NAMES):
        C.append(dict(model=model, cls=nm, objects=int((z["gt_cls"] == c).sum()), AP_nms=round(a[c], 2), AP_nms_free=round(b[c], 2), gap=round(b[c] - a[c], 2)))
    nd = int((z["o2m_s"] >= CONF).sum()); thr = float(np.sort(z["o2o_s"])[::-1][nd - 1])
    for hn, h, t in (("NMS", "o2m", CONF), ("NMS-free", "o2o", thr)):
        E.append(dict(model=model, head=hn, threshold=round(t, 3), detections=nd, **errors(z, h, t, n)))
save("head_gap_summary.csv", S); save("head_gap_per_class.csv", C); save("head_gap_errors.csv", E)
