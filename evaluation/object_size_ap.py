"""Diagnostic (inference only): where does a nano YOLO lose accuracy, and at what compute cost?

For one checkpoint on one dataset, at several input sizes, for every head the model has:
  YOLO26 : O2O (NMS-free, what an end-to-end deployment runs) and O2M (+ class-wise NMS)
  YOLO11 : its single head (+ NMS)
it reports AP50, AP50-95, AP by object size (COCO rule on original-image area: small < 32^2,
medium < 96^2, large >= 96^2), recall at conf 0.25 by size, and the GPU forward time (FP16, batch 1)
of each input size (relative cost only; absolute edge latency is measured later on the Jetson).

One forward pass gives both YOLO26 heads (the model is NOT fused). AP is a GPU re-implementation of the
COCO protocol (square letterbox, no crowd handling): close to, not identical with, pycocotools; every
condition uses the same code, so differences between conditions are what matters.
ALL numerical work runs on the GPU (JPEG decoding too); the script stops if no GPU is visible.

AP by object size in Section 5.4 of the paper comes from this script (data/per_seed_perclass.csv).

Usage:
  CUDA_VISIBLE_DEVICES=0 python evaluation/object_size_ap.py --tag yolo26n_vd10_s0 --weights runs/visdrone/yolo26n_vd10_s0/weights/best.pt \
      --images datasets/VisDrone10/Valid/images --labels datasets/VisDrone10/Valid/labels --imgsz 640
Output: logs/diag_<tag>.json and a printed table.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.ops import box_iou, batched_nms

os.environ["YOLO_AUTOINSTALL"] = "False"
BASE = Path(os.environ.get("OUT_DIR", "."))
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 960, 1280])
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--conf", type=float, default=0.25, help="operating point for recall")
ap.add_argument("--max-images", type=int, default=0, help="debug only")
ap.add_argument("--maxdet", type=int, default=300, help="D1: detection cap per image for both heads (Ultralytics: 300)")
args = ap.parse_args()

if not torch.cuda.is_available() and os.environ.get("ALLOW_CPU") != "1":
    sys.exit("No GPU visible. Run on the GPU node with CUDA_VISIBLE_DEVICES set.")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HALF = DEV.type == "cuda"

from ultralytics import YOLO
net = YOLO(args.weights).model.to(DEV).eval()
net = net.half() if HALF else net.float()
head = net.model[-1]
NC = head.nc
DUAL = getattr(head, "one2one_cv2", None) is not None and getattr(head, "cv2", None) is not None
XYWH_OUT = (not head.end2end) and (not getattr(head, "xyxy", False))
print(f"model {args.weights}: nc={NC}, heads={'O2O+O2M' if DUAL else 'single'}, device={DEV}, half={HALF}", flush=True)

files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in EXTS)
if args.max_images:
    files = files[:args.max_images]
AREA = [32 ** 2, 96 ** 2]


def read_image(p):
    data = torchvision.io.read_file(str(p))
    if p.suffix.lower() in (".jpg", ".jpeg") and DEV.type == "cuda":
        try:
            return torchvision.io.decode_jpeg(data, mode=torchvision.io.ImageReadMode.RGB, device=DEV)
        except Exception:
            pass
    from PIL import Image
    return torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1).to(DEV)


def gt_for(stem, W, H):
    f = Path(args.labels) / (stem + ".txt")
    rows = [list(map(float, l.split()[:5])) for l in f.read_text().splitlines() if len(l.split()) >= 5] if f.exists() else []
    if not rows:
        return torch.zeros(0, 4, device=DEV), torch.zeros(0, dtype=torch.long, device=DEV)
    t = torch.tensor(rows, device=DEV)
    xc, yc, w, h = t[:, 1] * W, t[:, 2] * H, t[:, 3] * W, t[:, 4] * H
    return torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1), t[:, 0].long()


def letterbox(img, S):
    _, H, W = img.shape
    r = min(S / H, S / W)
    nh, nw = round(H * r), round(W * r)
    x = F.interpolate(img[None].float(), size=(nh, nw), mode="bilinear", align_corners=False)[0]
    top, left = (S - nh) // 2, (S - nw) // 2
    out = torch.full((3, S, S), 114.0, device=DEV)
    out[:, top:top + nh, left:left + nw] = x
    return out / 255.0, r, left, top


def to_xyxy(b):
    if not XYWH_OUT:
        return b
    xc, yc, w, h = b.unbind(-1)
    return torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], -1)


def o2o_select(bo, so, K=None):
    K = K or args.maxdet
    A = so.shape[0]; k = min(K, A)
    ori = so.max(1).values.topk(k).indices
    sc, flat = so[ori].flatten().topk(k)
    anc, cls = ori[flat // NC], flat % NC
    keep = sc >= 0.001
    return bo[anc[keep]], cls[keep], sc[keep]


def nms_select(bm, sm, K=None):
    K = K or args.maxdet
    ii, cc = (sm >= 0.001).nonzero(as_tuple=True)
    s = sm[ii, cc]
    if len(s) > 30000:
        top = s.topk(30000).indices; ii, cc, s = ii[top], cc[top], s[top]
    b = bm[ii]
    kn = batched_nms(b, s, cc, 0.7)[:K]
    return b[kn], cc[kn], s[kn]


# ---------------------------------------------------------------- load GT once (original pixels)
print(f"{len(files)} images", flush=True)
THR = torch.arange(0.5, 0.96, 0.05, device=DEV)


def match(box, cls, s, gb, gc):
    """-> tp [n,10] and matched GT index at IoU 0.5 (-1 if none). Vectorised best-GT claim; per GT the top claimant wins."""
    tp = torch.zeros(len(s), len(THR), dtype=torch.bool, device=DEV)
    g50 = torch.full((len(s),), -1, dtype=torch.long, device=DEV)
    if len(s) == 0 or len(gc) == 0:
        return tp, g50
    I = box_iou(box, gb) * (cls[:, None] == gc[None, :])
    best_iou, best_g = I.max(1)
    for t, th in enumerate(THR):
        ok = best_iou >= th
        top = torch.full((len(gc),), -1.0, device=DEV).scatter_reduce(0, best_g[ok], s[ok], reduce="amax")
        tp[:, t] = ok & (s >= top[best_g])
    g50 = torch.where(tp[:, 0], best_g, g50)
    return tp, g50


def size_bin(area):
    return (area >= AREA[0]).long() + (area >= AREA[1]).long()   # 0 small, 1 medium, 2 large


def ap_from(S, C, TP, GC, keep_det=None, keep_gt=None):
    rec_pts = torch.linspace(0, 1, 101, device=DEV)
    aps = torch.full((NC, len(THR)), float("nan"), device=DEV)
    if keep_det is not None:
        S, C, TP = S[keep_det], C[keep_det], TP[keep_det]
    if keep_gt is not None:
        GC = GC[keep_gt]
    for c in range(NC):
        ng = int((GC == c).sum())
        if ng == 0:
            continue
        m = C == c
        if m.sum() == 0:
            aps[c] = 0; continue
        o = S[m].argsort(descending=True)
        tpc = TP[m][o].float()
        ctp, cfp = tpc.cumsum(0), (1 - tpc).cumsum(0)
        rec, prec = ctp / ng, ctp / (ctp + cfp)
        prec = prec.flip(0).cummax(0).values.flip(0)
        for t in range(len(THR)):
            idx = torch.searchsorted(rec[:, t].contiguous(), rec_pts)
            valid = idx < len(rec)
            pv = torch.zeros_like(rec_pts); pv[valid] = prec[idx[valid], t]
            aps[c, t] = pv.mean()
    return float(torch.nanmean(aps[:, 0]) * 100), float(torch.nanmean(aps) * 100)


def evaluate(dets, gts):
    """dets: list of (box, cls, s) per image; gts: list of (gb, gc). Returns metric dict incl. size breakdown."""
    S, C, TP, DB, GC, GB, GOFF = [], [], [], [], [], [], []
    off = 0
    for (b, c, s), (gb, gc) in zip(dets, gts):
        tp, g50 = match(b, c, s, gb, gc)
        S.append(s); C.append(c); TP.append(tp)
        darea = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        garea = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
        # size of a detection = size of the GT it matched, else its own size (COCO rule)
        dsz = size_bin(darea)
        if len(gc):
            dsz = torch.where(g50 >= 0, size_bin(garea)[g50.clamp(min=0)], dsz)
        DB.append(dsz); GC.append(gc); GB.append(size_bin(garea))
    S, C, TP, DB, GC, GB = map(torch.cat, (S, C, TP, DB, GC, GB))
    out = {"n_gt": int(len(GC))}
    out["AP50"], out["AP"] = ap_from(S, C, TP, GC)
    for k, name in enumerate(("small", "medium", "large")):
        out[f"n_gt_{name}"] = int((GB == k).sum())
        out[f"AP_{name}"] = ap_from(S, C, TP, GC, DB == k, GB == k)[1] if (GB == k).any() else float("nan")
    # recall at the operating point, by size
    found = []
    for (b, c, s), (gb, gc) in zip(dets, gts):
        f = torch.zeros(len(gc), dtype=torch.bool, device=DEV)
        m = s >= args.conf
        if m.any() and len(gc):
            I = box_iou(b[m], gb) * (c[m][:, None] == gc[None, :])
            f = (I >= 0.5).any(0)
        found.append(f)
    found = torch.cat(found)
    out["recall"] = float(found.float().mean()) if len(found) else float("nan")
    for k, name in enumerate(("small", "medium", "large")):
        m = GB == k
        out[f"recall_{name}"] = float(found[m].float().mean()) if m.any() else float("nan")
    return out


def fwd_time(S, reps=50):
    x = torch.zeros(1, 3, S, S, device=DEV, dtype=torch.float16 if HALF else torch.float32)
    with torch.no_grad():
        for _ in range(10):
            net(x)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            net(x)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


results = []
for S in args.imgsz:
    t0 = time.time()
    per_head = {"o2o": [], "o2m": []} if DUAL else {"single": []}
    gts = []
    for s0 in range(0, len(files), args.batch):
        chunk = files[s0:s0 + args.batch]
        ims, metas = [], []
        for p in chunk:
            im = read_image(p)
            x, r, lx, ty = letterbox(im, S)
            ims.append(x); metas.append((p.stem, im.shape[2], im.shape[1], r, lx, ty))
        xb = torch.stack(ims).to(torch.float16 if HALF else torch.float32)
        with torch.no_grad():
            out = net(xb)
            raw = out[1] if isinstance(out, (tuple, list)) else None
            if DUAL:
                dec = {k: head._inference(raw[k]).float() for k in ("one2one", "one2many")}
            else:
                dec = {"single": (head._inference(raw) if isinstance(raw, dict) else out[0]).float()}
        for b, (stem, W, H, r, lx, ty) in enumerate(metas):
            def unletter(bx):
                bx = bx.clone()
                bx[:, [0, 2]] = ((bx[:, [0, 2]] - lx) / r).clamp(0, W)
                bx[:, [1, 3]] = ((bx[:, [1, 3]] - ty) / r).clamp(0, H)
                return bx
            if DUAL:
                bo, so = to_xyxy(dec["one2one"][b, :4].T), dec["one2one"][b, 4:].T
                ob, oc, os_ = o2o_select(bo, so)
                per_head["o2o"].append((unletter(ob), oc, os_))
                bm, sm = to_xyxy(dec["one2many"][b, :4].T), dec["one2many"][b, 4:].T
                mb, mc, ms = nms_select(bm, sm)
                per_head["o2m"].append((unletter(mb), mc, ms))
            else:
                bm, sm = to_xyxy(dec["single"][b, :4].T), dec["single"][b, 4:].T
                mb, mc, ms = nms_select(bm, sm)
                per_head["single"].append((unletter(mb), mc, ms))
            gts.append(gt_for(stem, W, H))
    ms_fwd = fwd_time(S)
    extra = {}
    if DUAL:
        # D1 saturation: images whose O2O output (score >= 0.001) fills the whole cap
        extra["o2o_saturated_frac"] = float(np.mean([len(d[2]) >= args.maxdet for d in per_head["o2o"]]))
        extra["o2m_saturated_frac"] = float(np.mean([len(d[2]) >= args.maxdet for d in per_head["o2m"]]))
        # D4: GTs found by O2M at the operating point but not by O2O -> does O2O have ANY same-class box (IoU>=0.5)
        # at any score >= 0.001 ("present, low score" = calibration/ranking) or none ("absent" = assignment)?
        n_miss = n_present = n_miss_s = n_present_s = 0
        dup_pairs = n_kept = 0
        for (ob, oc, osc), (mb, mc, msc), (gb, gc) in zip(per_head["o2o"], per_head["o2m"], gts):
            m_o = osc >= args.conf
            if m_o.sum() > 1:                                   # duplicate pairs among confident O2O outputs
                I = box_iou(ob[m_o], ob[m_o]) * (oc[m_o][:, None] == oc[m_o][None, :])
                dup_pairs += int(torch.triu(I > 0.7, 1).sum()); n_kept += int(m_o.sum())
            elif m_o.sum() == 1:
                n_kept += 1
            if len(gc) == 0:
                continue
            def hit(b, c, sc, thr):
                m = sc >= thr
                if not m.any():
                    return torch.zeros(len(gc), dtype=torch.bool, device=DEV)
                return ((box_iou(b[m], gb) * (c[m][:, None] == gc[None, :])) >= 0.5).any(0)
            o2o_hi, o2m_hi, o2o_any = hit(ob, oc, osc, args.conf), hit(mb, mc, msc, args.conf), hit(ob, oc, osc, 0.001)
            miss = o2m_hi & ~o2o_hi
            small = size_bin((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])) == 0
            n_miss += int(miss.sum()); n_present += int((miss & o2o_any).sum())
            n_miss_s += int((miss & small).sum()); n_present_s += int((miss & small & o2o_any).sum())
        extra.update({"d4_o2m_only_gt": n_miss, "d4_present_low_score_frac": n_present / max(n_miss, 1),
                      "d4_o2m_only_gt_small": n_miss_s, "d4_present_low_score_frac_small": n_present_s / max(n_miss_s, 1),
                      "o2o_dup_rate": dup_pairs / max(n_kept, 1)})
    for h, dets in per_head.items():
        r = evaluate(dets, gts)
        r.update({"head": h, "imgsz": S, "fwd_ms_gpu_bs1": round(ms_fwd, 2), "maxdet": args.maxdet})
        if h == "o2o":
            r.update(extra)
        results.append(r)
    print(f"  imgsz {S}: done in {time.time() - t0:.0f} s", flush=True)

print(f"\n================ DIAG: {args.tag}  ({len(files)} images, {results[0]['n_gt']} GT: "
      f"{results[0]['n_gt_small']} small / {results[0]['n_gt_medium']} medium / {results[0]['n_gt_large']} large) ================")
hdr = f"{'head':7s}{'imgsz':>6s}{'AP50':>7s}{'AP':>7s}{'APs':>7s}{'APm':>7s}{'APl':>7s}{'R':>7s}{'Rs':>7s}{'Rm':>7s}{'Rl':>7s}{'ms':>7s}"
print(hdr)
for r in results:
    print(f"{r['head']:7s}{r['imgsz']:6d}{r['AP50']:7.2f}{r['AP']:7.2f}{r['AP_small']:7.2f}{r['AP_medium']:7.2f}"
          f"{r['AP_large']:7.2f}{r['recall']:7.3f}{r['recall_small']:7.3f}{r['recall_medium']:7.3f}{r['recall_large']:7.3f}"
          f"{r['fwd_ms_gpu_bs1']:7.2f}")
print("(AP in %, R = recall at conf", args.conf, "| ms = A100 FP16 batch-1 forward, relative cost only | cap", args.maxdet, ")")
if DUAL:
    print(f"{'imgsz':>6s}{'O2O sat':>9s}{'O2M sat':>9s}{'O2M-only GT':>13s}{'present':>9s}{'small':>7s}{'present':>9s}{'O2O dup':>9s}")
    for r in results:
        if r["head"] == "o2o":
            print(f"{r['imgsz']:6d}{r['o2o_saturated_frac']:9.3f}{r['o2m_saturated_frac']:9.3f}{r['d4_o2m_only_gt']:13d}"
                  f"{r['d4_present_low_score_frac']:9.3f}{r['d4_o2m_only_gt_small']:7d}{r['d4_present_low_score_frac_small']:9.3f}"
                  f"{r['o2o_dup_rate']:9.4f}")
    print("(sat = fraction of images whose output fills the cap | O2M-only GT = objects O2M finds at conf", args.conf,
          "but O2O misses | present = share of those where O2O still has a matching box at a lower score (>= 0.001) |"
          " dup = same-class O2O pairs with IoU > 0.7 per confident O2O box)")
(BASE / "logs").mkdir(exist_ok=True)
json.dump({"tag": args.tag, "weights": args.weights, "images": args.images, "n_images": len(files), "results": results},
          open(BASE / "logs" / f"diag_{args.tag}.json", "w"), indent=2)
print(f"wrote logs/diag_{args.tag}.json")
