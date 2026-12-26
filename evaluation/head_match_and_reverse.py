"""One GPU run (done on the Jetson), two jobs (YOLO26n and YOLOv10n, VisDrone-10 val, FP16, .pt models).

Job A, for Figure 2: which grid positions each head's training rule gives to every object.
  Same rule as Ultralytics 8.4.226 (TaskAlignedAssigner, alpha 0.5, beta 6, small sides enlarged to 16 px):
  NMS head = top 10 per object; NMS-free head = top 7 per object, then the best 1.
  It is applied to the finished model on plain (not augmented) validation images.
Job B, reverse score test: objects found by one head and missed by the other, in BOTH directions, at
  (1) the same score threshold, and (2) thresholds that give both heads the same number of detections.

Every detection box is saved too (v2), so accuracy at stricter IoU can be computed later.

Usage:  python evaluation/head_match_and_reverse.py
        python evaluation/head_match_and_reverse.py --data datasets/VisDrone10/TestDev --out data/headmatch_testdev
Output: summary.json, y26.npz and y10.npz in the output folder
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import cv2
import torch
import ultralytics
from torchvision.ops import box_iou, batched_nms
from ultralytics import YOLO
from ultralytics.utils.metrics import bbox_iou

ap = argparse.ArgumentParser()
ap.add_argument("--w26", default="runs/visdrone/yolo26n_vd10_s0/weights/best.pt")
ap.add_argument("--w10", default="runs/visdrone/yolov10n_vd10_s0/weights/best.pt")
ap.add_argument("--data", default="datasets/VisDrone10/Valid")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--out", default="data/headmatch")
ap.add_argument("--max-images", type=int, default=0, help="debug only")
args = ap.parse_args()

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HALF = DEV.type == "cuda"
S = args.imgsz
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
BINS = [(0, 8), (8, 16), (16, 32), (32, 1e9)]


def load(w):
    m = YOLO(w).model.to(DEV).eval()
    m = m.half() if HALF else m.float()
    h = m.model[-1]
    assert getattr(h, "one2one_cv2", None) is not None and getattr(h, "cv2", None) is not None, f"{w}: not dual-head"
    xywh = (not getattr(h, "end2end", False)) and (not getattr(h, "xyxy", False))
    return {"m": m, "h": h, "xywh": xywh, "strides": [int(s) for s in h.stride.tolist()], "w": w}


def letterbox(img):
    h, w = img.shape[:2]
    r = min(S / h, S / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (S - nh) // 2, (S - nw) // 2
    can = np.full((S, S, 3), 114, np.uint8)
    can[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(can[:, :, ::-1].copy()).permute(2, 0, 1).to(DEV)
    return ((x.half() if HALF else x.float()) / 255.0)[None], r, left, top


def forward(mod, x):
    with torch.no_grad():
        raw = mod["m"](x)[1]
        res = {}
        for k in ("one2one", "one2many"):
            d = mod["h"]._inference(raw[k]).float()[0]
            b, s = d[:4].T, d[4:].T
            if mod["xywh"]:
                xc, yc, w, h = b.unbind(-1)
                b = torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], -1)
            res[k] = (b, s)
    return res


def grid(strides):
    pts, st = [], []
    for s in strides:
        g = S // s
        v = (torch.arange(g, device=DEV) + 0.5) * s
        yy, xx = torch.meshgrid(v, v, indexing="ij")
        pts.append(torch.stack([xx, yy], -1).view(-1, 2)); st.append(torch.full((g * g,), s, device=DEV))
    return torch.cat(pts), torch.cat(st)


def assign(b, s, gb, gc, pts, strides, topk, topk2):
    """Returns (candidates, final), boolean (n_objects, n_positions): before and after conflict solving / topk2."""
    c, wh = (gb[:, :2] + gb[:, 2:]) / 2, (gb[:, 2:] - gb[:, :2])
    wh = torch.where(wh < strides[1], torch.full_like(wh, float(strides[1])), wh)
    lt, rb = c - wh / 2, c + wh / 2
    p = pts[None]
    inside = ((p - lt[:, None] > 1e-9) & (rb[:, None] - p > 1e-9)).all(-1)
    gi, ai = inside.nonzero(as_tuple=True)
    iou = bbox_iou(gb[gi], b[ai], xywh=False, CIoU=True).squeeze(-1).clamp(min=0)
    ov = torch.zeros(inside.shape, device=DEV); ov[gi, ai] = iou
    met = torch.zeros(inside.shape, device=DEV); met[gi, ai] = s[ai, gc[gi]].pow(0.5) * iou.pow(6.0)
    idx = met.topk(topk, -1).indices
    cand = torch.zeros_like(inside).scatter_(1, idx, True) & inside
    pos = cand.clone()
    multi = pos.sum(0) > 1                       # a position wanted by several objects goes to the best overlap
    best = torch.zeros_like(pos).scatter_(0, ov.argmax(0, keepdim=True), True)
    pos = torch.where(multi[None], best, pos)
    if topk2 != topk:
        keep = torch.zeros_like(pos).scatter_(1, (met * pos).topk(topk2, -1).indices, True)
        pos = pos & keep
    return cand, pos


def o2o_select(b, s, K=300):
    nc = s.shape[1]; k = min(K, s.shape[0])
    ori = s.max(1).values.topk(k).indices
    sc, flat = s[ori].flatten().topk(k)
    anc, cls = ori[flat // nc], flat % nc
    keep = sc >= 0.001
    return b[anc[keep]], cls[keep], sc[keep]


def nms_select(b, s, K=300):
    ii, cc = (s >= 0.001).nonzero(as_tuple=True)
    sc = s[ii, cc]
    if len(sc) > 30000:
        t = sc.topk(30000).indices; ii, cc, sc = ii[t], cc[t], sc[t]
    kn = batched_nms(b[ii], sc, cc, 0.7)[:K]
    return b[ii][kn], cc[kn], sc[kn]


def match(b, c, s, gb, gc):
    """COCO-style one-to-one matching at IoU 0.5: score of the detection matched to each object (0 = none), TP flags."""
    o = s.argsort(descending=True); b, c, s = b[o], c[o], s[o]
    I = (box_iou(b, gb) * (c[:, None] == gc[None])).cpu().numpy()
    sn = s.cpu().numpy()
    got, tp = np.zeros(len(gc), np.float32), np.zeros(len(sn), bool)
    for d in np.nonzero((I >= 0.5).any(1))[0]:
        row = np.where(got > 0, 0, I[d]); g = row.argmax()
        if row[g] >= 0.5:
            got[g], tp[d] = sn[d], True
    return got, sn, tp, b.cpu().numpy(), c.cpu().numpy()


def gts(stem, W, H, r, left, top):
    f = Path(args.data) / "labels" / f"{stem}.txt"
    rows = [list(map(float, l.split()[:5])) for l in f.read_text().splitlines() if len(l.split()) >= 5] if f.exists() else []
    t = torch.tensor(rows, device=DEV, dtype=torch.float32).view(-1, 5)
    xc, yc, w, h = t[:, 1] * W * r + left, t[:, 2] * H * r + top, t[:, 3] * W * r, t[:, 4] * H * r
    return torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1), t[:, 0].long()


def main():
    print(f"ultralytics {ultralytics.__version__}, torch {torch.__version__}, device {DEV}, FP16 {HALF}")
    M = {"y26": load(args.w26), "y10": load(args.w10)}
    files = sorted(p for p in (Path(args.data) / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    files = files[:args.max_images] if args.max_images else files
    print(f"{len(files)} images, imgsz {S}")
    A = {k: {n: [] for n in ("gt_box", "gt_cls", "gt_img", "pos", "o2m_got", "o2o_got", "n_o2m", "n_cand", "n_o2o",
                             "o2m_s", "o2m_tp", "o2o_s", "o2o_tp",
                             "o2m_box", "o2m_cls", "o2m_img", "o2o_box", "o2o_cls", "o2o_img")} for k in M}
    lb, t0 = [], time.time()
    base = 0
    for n, f in enumerate(files):
        img = cv2.imread(str(f)); H, W = img.shape[:2]
        x, r, left, top = letterbox(img); lb.append([r, left, top, W, H])
        gb, gc = gts(f.stem, W, H, r, left, top)
        for k, mod in M.items():
            a, d = A[k], forward(mod, x)
            pts, _ = grid(mod["strides"])
            (bo, so), (bm, sm) = d["one2one"], d["one2many"]
            if len(gc):
                _, m10 = assign(bm, sm, gb, gc, pts, mod["strides"], 10, 10)
                c7, m1 = assign(bo, so, gb, gc, pts, mod["strides"], 7, 1)
                for code, mk, sc in ((0, m10, sm), (1, c7, so), (2, m1, so)):   # 0 NMS head, 1 candidate, 2 chosen one
                    g, p = mk.nonzero(as_tuple=True)
                    a["pos"].append(np.stack([np.full(len(g), code), g.cpu().numpy() + base, p.cpu().numpy()], 1).astype(np.int32))
                for nm, mk in (("n_o2m", m10), ("n_cand", c7), ("n_o2o", m1)):
                    a[nm].append(mk.sum(1).cpu().numpy())
            for nm, sel in (("o2o", o2o_select(bo, so)), ("o2m", nms_select(bm, sm))):
                got, s_, tp, bx, cl = match(*sel, gb, gc)
                a[f"{nm}_got"].append(got); a[f"{nm}_s"].append(s_); a[f"{nm}_tp"].append(tp)
                a[f"{nm}_box"].append(bx); a[f"{nm}_cls"].append(cl); a[f"{nm}_img"].append(np.full(len(s_), n))
            a["gt_box"].append(gb.cpu().numpy()); a["gt_cls"].append(gc.cpu().numpy()); a["gt_img"].append(np.full(len(gc), n))
        base += len(gc)
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(files)}  ({time.time() - t0:.0f} s)", flush=True)

    res = {"ultralytics": ultralytics.__version__, "imgsz": S, "conf": args.conf, "n_images": len(files), "n_objects": base}
    for k, a in A.items():
        a = {n: np.concatenate(v) for n, v in a.items()}
        wh = a["gt_box"][:, 2:] - a["gt_box"][:, :2]
        size = np.sqrt(wh.prod(1))
        rows = []
        for lo, hi in [(0, 1e9)] + BINS:
            q = (size >= lo) & (size < hi)
            if q.any():
                rows.append({"size_px": [lo, hi], "n": int(q.sum()), "nms_head_mean": float(a["n_o2m"][q].mean()),
                             "nms_free_mean": float(a["n_o2o"][q].mean()), "nms_head_none": float((a["n_o2m"][q] == 0).mean()),
                             "nms_free_none": float((a["n_o2o"][q] == 0).mean())})

        def both(tm, to):
            fm, fo = a["o2m_got"] >= tm, a["o2o_got"] >= to
            out = {"thr_nms_head": float(tm), "thr_nms_free": float(to), "found_both": int((fm & fo).sum())}
            for nm, s_, tp, t in (("nms_head", a["o2m_s"], a["o2m_tp"], tm), ("nms_free", a["o2o_s"], a["o2o_tp"], to)):
                out[nm] = {"detections": int((s_ >= t).sum()), "correct": int(tp[s_ >= t].sum())}
            for nm, q, other in (("only_nms_head", fm & ~fo, a["o2o_got"]), ("only_nms_free", fo & ~fm, a["o2m_got"])):
                out[nm] = {"n": int(q.sum()), "other_head_has_it_lower": int((other[q] > 0).sum()), "by_size":
                           [int((q & (size >= lo) & (size < hi)).sum()) for lo, hi in BINS]}
            return out
        nd = int((a["o2m_s"] >= args.conf).sum())
        so = np.sort(a["o2o_s"])[::-1]
        res[k] = {"weights": M[k]["w"], "strides": M[k]["strides"], "positions_per_object": rows,
                  "same_threshold": both(args.conf, args.conf),
                  "same_number_of_detections": both(args.conf, so[min(max(nd, 1), len(so)) - 1])}
        np.savez_compressed(OUT / f"{k}.npz", files=np.array([f.name for f in files]), letterbox=np.array(lb), **a)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    for k in M:
        print(f"\n{k}: positions per object (size range, objects, NMS head, NMS-free head)")
        for w in res[k]["positions_per_object"]:
            print("  ", w["size_px"], w["n"], round(w["nms_head_mean"], 2), round(w["nms_free_mean"], 2))
        for t in ("same_threshold", "same_number_of_detections"):
            v = res[k][t]
            print(f"  {t}: only NMS head {v['only_nms_head']['n']}, only NMS-free {v['only_nms_free']['n']}, "
                  f"both {v['found_both']}, correct {v['nms_head']['correct']} vs {v['nms_free']['correct']}")
    print(f"\ndone in {time.time() - t0:.0f} s -> {OUT}/")


if __name__ == "__main__":
    main()
