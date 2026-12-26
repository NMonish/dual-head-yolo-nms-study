"""AP by object size for both heads of the seed-0 models, 548 VisDrone validation images, 640 px (from saved detections).
COCO protocol: small < 32^2, medium 32^2-96^2, large > 96^2 pixels of the original image; objects outside the size range and
unmatched detections outside it are ignored. 95% intervals: 500 resamples of the video sequences, both heads on the same samples.
Reads data/headmatch/y26.npz and y10.npz; writes data/size_gap_seed0.json"""
import json
from pathlib import Path
import numpy as np
DATA = Path(__file__).resolve().parent.parent / "data"; T = np.arange(.5, .96, .05).round(2); R = np.linspace(0, 1, 101)
RG = {"all": (0, 1e10), "small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, 1e10)}
def iou(B, G):
    lt = np.maximum(B[:, None, :2], G[None, :, :2]); rb = np.minimum(B[:, None, 2:], G[None, :, 2:]); I = (rb - lt).clip(0).prod(-1)
    return I / ((B[:, 2:] - B[:, :2]).prod(-1)[:, None] + (G[:, 2:] - G[:, :2]).prod(-1)[None] - I + 1e-9)
def prepare(z, h):
    lb = z["letterbox"]; fix = lambda b, i: (b - lb[i][:, [1, 2, 1, 2]]) / lb[i][:, :1]
    B, G = fix(z[h + "_box"], z[h + "_img"]), fix(z["gt_box"], z["gt_img"]); out = {r: [] for r in RG}
    ga = (G[:, 2:] - G[:, :2]).prod(1); ba = (B[:, 2:] - B[:, :2]).prod(1)
    for i in range(len(z["files"])):
        d = np.nonzero(z[h + "_img"] == i)[0]; d = d[np.argsort(-z[h + "_s"][d], kind="stable")][:300]; g = np.nonzero(z["gt_img"] == i)[0]
        c, gc = z[h + "_cls"][d], z["gt_cls"][g]; I = iou(B[d], G[g]) * (c[:, None] == gc[None]) if len(g) else np.zeros((len(d), 0)); hot = np.nonzero(I.max(1) >= .5)[0] if len(g) else []
        for r, (lo, hi) in RG.items():
            ig = (ga[g] < lo) | (ga[g] >= hi); tp = np.zeros((len(d), 10), bool); sk = np.repeat(((ba[d] < lo) | (ba[d] >= hi))[:, None], 10, 1); free = np.ones((10, len(g)), bool)
            for a in hot:
                for t in range(10):
                    v = np.where(free[t] & ~ig, I[a], 0); j = v.argmax()
                    if v[j] >= T[t] - 1e-9: free[t, j] = False; tp[a, t] = True; sk[a, t] = False; continue
                    v = np.where(free[t] & ig, I[a], 0); j = v.argmax()
                    if v[j] >= T[t] - 1e-9: free[t, j] = False; sk[a, t] = True
            out[r].append((z[h + "_s"][d], c, tp, sk, np.bincount(gc[~ig], minlength=10)))
    return out
def ap(L, w):
    """w: how often each image is drawn"""
    k = np.nonzero(w)[0]; rep = lambda j: np.concatenate([np.repeat(L[i][j], w[i], 0) for i in k]); S, C, P, K = (rep(j) for j in range(4)); N = sum(L[i][4] * w[i] for i in k); A = []
    for c in range(10):
        if not N[c]: continue
        m = np.nonzero(C == c)[0]; m = m[np.argsort(-S[m], kind="stable")]
        for t in range(10):
            q = m[~K[m, t]]; tp = P[q, t].cumsum(); n = np.arange(1, len(q) + 1)
            if not len(q): A.append(0); continue
            pr = np.maximum.accumulate((tp / n)[::-1])[::-1]; ix = np.searchsorted(tp / N[c], R - 1e-12); A.append(np.where(ix < len(pr), pr[np.minimum(ix, len(pr) - 1)], 0).mean())
    return 100 * np.mean(A)
if __name__ == "__main__":
    res = {}
    for key, name in (("y26", "YOLO26n"), ("y10", "YOLOv10n")):
        z = dict(np.load(DATA / f"headmatch/{key}.npz")); L = {h: prepare(z, h) for h in ("o2m", "o2o")}; n = len(z["files"])
        seq = np.unique([f.split("_")[0] for f in z["files"]], return_inverse=True)[1]; ns = seq.max() + 1; rng = np.random.default_rng(0); W = [np.bincount(rng.integers(0, ns, ns), minlength=ns)[seq] for _ in range(500)]
        for r in RG:
            a, b = (ap(L[h][r], np.ones(n, int)) for h in ("o2m", "o2o")); d = [ap(L["o2o"][r], w) - ap(L["o2m"][r], w) for w in W]; lo, hi = np.percentile(d, [2.5, 97.5])
            res[f"{name} {r}"] = dict(objects=int(sum(x[4].sum() for x in L["o2m"][r])), nms=round(a, 2), nmsfree=round(b, 2), gap=round(b - a, 2), lo=round(lo, 2), hi=round(hi, 2)); print(name, r, res[f"{name} {r}"], flush=True)
    json.dump(res, open(DATA / "size_gap_seed0.json", "w"), indent=1)
