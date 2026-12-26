"""Data for Figure 7: boxes of YOLO11n, YOLO26n and YOLOv10n on eight VisDrone validation photos (640 px).
Photos are chosen by a fixed rule: the six with the most objects that the NMS head of YOLO26n finds (score >= 0.25) and its NMS-free head
gives a lower score, plus two drawn at random (seed 0). The eight photos are copied to figdata/images.
usage: python evaluation/make_fig7_data.py      writes figdata/dets.json, figdata/images/ (and previews, not used in the paper)"""
import argparse, json, random, shutil, time
from pathlib import Path
import numpy as np
import cv2
import torch
from torchvision.ops import box_iou, batched_nms
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--w26", default="runs/visdrone/yolo26n_vd10_s0/weights/best.pt")
ap.add_argument("--w10", default="runs/visdrone/yolov10n_vd10_s0/weights/best.pt")
ap.add_argument("--w11", default="runs/visdrone/yolo11n_vd10_s0/weights/best.pt")
ap.add_argument("--data", default="datasets/VisDrone10/Valid")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--n-top", type=int, default=6)
ap.add_argument("--n-random", type=int, default=2)
ap.add_argument("--out", default="figdata")
ap.add_argument("--max-images", type=int, default=0, help="debug only")
args = ap.parse_args()

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HALF = DEV.type == "cuda"
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
S = args.imgsz
OUT = Path(args.out); (OUT / "images").mkdir(parents=True, exist_ok=True)


def load(w):
    m = YOLO(w).model.to(DEV).eval()
    m = m.half() if HALF else m.float()
    h = m.model[-1]
    dual = getattr(h, "one2one_cv2", None) is not None and getattr(h, "cv2", None) is not None
    xywh = (not getattr(h, "end2end", False)) and (not getattr(h, "xyxy", False))
    strides = [int(s) for s in h.stride.tolist()]
    return {"m": m, "h": h, "dual": dual, "xywh": xywh, "nc": h.nc, "strides": strides, "w": w}


M = {"y26": load(args.w26), "y10": load(args.w10), "y11": load(args.w11)}
for k, v in M.items():
    print(f"{k}: {v['w']} dual={v['dual']} strides={v['strides']} device={DEV}")
assert M["y26"]["dual"] and M["y10"]["dual"] and not M["y11"]["dual"], "unexpected head types"


def letterbox(img):
    h, w = img.shape[:2]
    r = min(S / h, S / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (S - nh) // 2, (S - nw) // 2
    can = np.full((S, S, 3), 114, np.uint8)
    can[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(can[:, :, ::-1].copy()).permute(2, 0, 1).to(DEV)
    x = (x.half() if HALF else x.float()) / 255.0
    return x[None], r, left, top, nh, nw


def forward(mod, x):
    with torch.no_grad():
        out = mod["m"](x)
        raw = out[1] if isinstance(out, (tuple, list)) else None
        if mod["dual"]:
            return {k: mod["h"]._inference(raw[k]).float()[0] for k in ("one2one", "one2many")}
        y = mod["h"]._inference(raw) if isinstance(raw, dict) else out[0]
        return {"single": y.float()[0]}


def split(mod, d):
    b, s = d[:4].T, d[4:].T
    if mod["xywh"]:
        xc, yc, w, h = b.unbind(-1)
        b = torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], -1)
    return b, s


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
    bb = b[ii]
    kn = batched_nms(bb, sc, cc, 0.7)[:K]
    return bb[kn], cc[kn], sc[kn]


def score_map(mod, s):
    """per-anchor max-class confidence -> one map at stride-8 resolution (max over pyramid levels)."""
    a = s.max(1).values
    g0 = S // mod["strides"][0]
    full = torch.zeros(g0, g0, device=a.device)
    i = 0
    for st in mod["strides"]:
        g = S // st
        lvl = a[i:i + g * g].reshape(1, 1, g, g); i += g * g
        full = torch.maximum(full, torch.nn.functional.interpolate(lvl, size=(g0, g0), mode="nearest")[0, 0])
    return full


def unletter(b, r, left, top, W, H):
    b = b.clone()
    b[:, [0, 2]] = ((b[:, [0, 2]] - left) / r).clamp(0, W)
    b[:, [1, 3]] = ((b[:, [1, 3]] - top) / r).clamp(0, H)
    return b


def gt_for(stem, W, H):
    f = Path(args.data) / "labels" / f"{stem}.txt"
    rows = [list(map(float, l.split()[:5])) for l in f.read_text().splitlines() if len(l.split()) >= 5] if f.exists() else []
    if not rows:
        return torch.zeros(0, 4, device=DEV), torch.zeros(0, dtype=torch.long, device=DEV)
    t = torch.tensor(rows, device=DEV)
    xc, yc, w, h = t[:, 1] * W, t[:, 2] * H, t[:, 3] * W, t[:, 4] * H
    return torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1), t[:, 0].long()


def best_score(b, c, s, gb, gc):
    """per GT: highest score of a same-class detection with IoU >= 0.5 (0 if none)."""
    if len(gc) == 0:
        return torch.zeros(0, device=DEV)
    if len(s) == 0:
        return torch.zeros(len(gc), device=DEV)
    I = box_iou(b, gb) * (c[:, None] == gc[None, :])
    return ((I >= 0.5).float() * s[:, None]).max(0).values


files = sorted(p for p in (Path(args.data) / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
if args.max_images:
    files = files[:args.max_images]
print(f"{len(files)} images, imgsz {S}")

per_img, hist = [], {"y26": [], "y10": []}
t0 = time.time()
for n, f in enumerate(files):
    img = cv2.imread(str(f)); H, W = img.shape[:2]
    x, r, left, top, nh, nw = letterbox(img)
    gb, gc = gt_for(f.stem, W, H)
    rec = {"stem": f.stem, "n_gt": int(len(gc))}
    for k in ("y26", "y10"):
        d = forward(M[k], x)
        bo, so = split(M[k], d["one2one"]); bm, sm = split(M[k], d["one2many"])
        ob, oc, os_ = o2o_select(bo, so); mb, mc, ms = nms_select(bm, sm)
        best_o = best_score(unletter(ob, r, left, top, W, H), oc, os_, gb, gc)
        best_m = best_score(unletter(mb, r, left, top, W, H), mc, ms, gb, gc)
        found_m = best_m >= args.conf
        under = found_m & (best_o < args.conf) & (best_o >= 0.001)
        hist[k].append(best_o[found_m].cpu().numpy())
        rec[f"{k}_under"] = int(under.sum()); rec[f"{k}_found_m"] = int(found_m.sum())
    per_img.append(rec)
    if (n + 1) % 100 == 0:
        print(f"  {n + 1}/{len(files)}  ({time.time() - t0:.0f} s)", flush=True)

for k in hist:
    np.save(OUT / f"hist_{k}.npy", np.concatenate(hist[k]) if hist[k] else np.zeros(0))
order = sorted(per_img, key=lambda d: -d["y26_under"])
chosen = [d["stem"] for d in order[:args.n_top]]
rest = [d["stem"] for d in per_img if d["stem"] not in chosen]
random.Random(0).shuffle(rest)
chosen += rest[:args.n_random]
print("chosen:", chosen)

dets, maps = {}, {}
for stem in chosen:
    f = next(p for p in files if p.stem == stem)
    shutil.copy2(f, OUT / "images" / f.name)
    img = cv2.imread(str(f)); H, W = img.shape[:2]
    x, r, left, top, nh, nw = letterbox(img)
    gb, gc = gt_for(stem, W, H)
    e = {"file": f.name, "W": W, "H": H, "lb": [r, left, top, nh, nw],
         "gt": {"boxes": gb.cpu().round().tolist(), "cls": gc.cpu().tolist()}}
    for k in ("y26", "y10"):
        d = forward(M[k], x)
        bo, so = split(M[k], d["one2one"]); bm, sm = split(M[k], d["one2many"])
        ob, oc, os_ = o2o_select(bo, so); mb, mc, ms = nms_select(bm, sm)
        ob, mb = unletter(ob, r, left, top, W, H), unletter(mb, r, left, top, W, H)
        best_o = best_score(ob, oc, os_, gb, gc); best_m = best_score(mb, mc, ms, gb, gc)
        under = ((best_m >= args.conf) & (best_o < args.conf) & (best_o >= 0.001)).nonzero().flatten()
        keep_o, keep_m = os_ >= 0.05, ms >= 0.05
        e[f"{k}_o2o"] = {"boxes": ob[keep_o].cpu().round().tolist(), "cls": oc[keep_o].cpu().tolist(), "score": os_[keep_o].cpu().tolist()}
        e[f"{k}_o2m"] = {"boxes": mb[keep_m].cpu().round().tolist(), "cls": mc[keep_m].cpu().tolist(), "score": ms[keep_m].cpu().tolist()}
        e[f"{k}_under_gt"] = under.cpu().tolist()
        maps[f"{stem}__{k}_o2o"] = score_map(M[k], so).cpu().numpy().astype(np.float16)
        maps[f"{stem}__{k}_o2m"] = score_map(M[k], sm).cpu().numpy().astype(np.float16)
    d = forward(M["y11"], x)
    b1, s1 = split(M["y11"], d["single"]); yb, yc, ys = nms_select(b1, s1)
    yb = unletter(yb, r, left, top, W, H); keep = ys >= 0.05
    e["y11"] = {"boxes": yb[keep].cpu().round().tolist(), "cls": yc[keep].cpu().tolist(), "score": ys[keep].cpu().tolist()}
    dets[stem] = e

    # quick preview (final figure is drawn later)
    def panel(title, boxes, scores=None, mark=None):
        p = img.copy()
        for j, bx in enumerate(boxes):
            if scores is not None and scores[j] < args.conf:
                continue
            x1, y1, x2, y2 = map(int, bx)
            cv2.rectangle(p, (x1, y1), (x2, y2), (0, 220, 0) if scores is None else (255, 160, 0), 2)
        for gi in (mark or []):
            x1, y1, x2, y2 = map(int, e["gt"]["boxes"][gi])
            cv2.rectangle(p, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 140, 255), 3)
        cv2.rectangle(p, (0, 0), (p.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(p, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return cv2.resize(p, (640, int(640 * H / W)))
    row = [panel("Ground truth", e["gt"]["boxes"]),
           panel("YOLO11n (NMS)", e["y11"]["boxes"], e["y11"]["score"]),
           panel("YOLO26n NMS head", e["y26_o2m"]["boxes"], e["y26_o2m"]["score"]),
           panel("YOLO26n NMS-free", e["y26_o2o"]["boxes"], e["y26_o2o"]["score"], e["y26_under_gt"]),
           panel("YOLOv10n NMS-free", e["y10_o2o"]["boxes"], e["y10_o2o"]["score"], e["y10_under_gt"])]
    cv2.imwrite(str(OUT / f"preview_{stem}.jpg"), np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 85])

json.dump(dets, open(OUT / "dets.json", "w"))
np.savez_compressed(OUT / "maps.npz", **maps)
summary = {"imgsz": S, "conf": args.conf, "n_images": len(files), "chosen": chosen,
           "selection_rule": f"top {args.n_top} by YOLO26n under-scored objects + {args.n_random} random (seed 0)",
           "per_image": per_img,
           "totals": {k: {"found_by_nms_head": int(sum(d[f'{k}_found_m'] for d in per_img)),
                          "under_scored": int(sum(d[f'{k}_under'] for d in per_img))} for k in ("y26", "y10")}}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print("totals:", summary["totals"])
print(f"done in {time.time() - t0:.0f} s -> {OUT}/")
