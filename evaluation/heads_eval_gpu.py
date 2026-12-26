"""Both heads of every trained model, best.pt and last.pt, under both class rules. Evaluation only, no training.

All model runs, NMS, matching and AP are done on the GPU; the CPU only opens the image files.
For each weights file, image set and input size, the same images go through both heads, and these outputs are scored:
  NMS head     several classes per box, NMS IoU 0.7 (accuracy-test rule), at 300 and 500 boxes; NMS IoU 0.5 at 300
  NMS head     best class per box only, NMS IoU 0.7 (prediction rule), at 300 and 500 boxes
  NMS-free     several classes per box, 300 and 500 boxes; best class only, 300; copies removed (NMS IoU 0.5 on the 300 boxes)
AP is the COCO average over IoU 0.50-0.95 and all classes. Counts of detections and correct detections at score
thresholds 0.01-0.99 (IoU 0.5) and the AP of every class are saved too.

Usage:  python evaluation/heads_eval_gpu.py visdrone    |    python evaluation/heads_eval_gpu.py uavdt
Output: heads_eval/<set>.jsonl (one line per weights file, image set and size), heads_eval/matches/*.npz
A second start skips lines that are already there.
"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, torch, torchvision, ultralytics
from torchvision.ops import batched_nms, box_iou
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("set", choices=["visdrone", "uavdt"])
ap.add_argument("--runs", default="runs/visdrone")
ap.add_argument("--data", default="datasets")
ap.add_argument("--out", default="heads_eval")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--only", default="", help="test: only this run name")
ap.add_argument("--sizes", type=int, nargs="*", help="test: only these sizes")
ap.add_argument("--splits", nargs="*", help="test: only these image sets")
ap.add_argument("--cpu", action="store_true", help="slow; for short tests with --only")
a = ap.parse_args()
if not a.cpu and not torch.cuda.is_available():
    raise SystemExit("No GPU visible. Add --cpu for a short test.")
DEV = torch.device("cpu" if a.cpu else "cuda")
torch.set_num_threads(2); cv2.setNumThreads(1)
OUT = Path(a.out); (OUT / "matches").mkdir(parents=True, exist_ok=True)
LOG = OUT / f"{a.set}.jsonl"
T = torch.arange(.5, .96, .05, device=DEV)
THR = torch.arange(1, 100, device=DEV) / 100

if a.set == "visdrone":
    D, NC = Path(a.data) / "VisDrone10", 10
    R640 = [f"yolo26s_vd10_s{i}" for i in range(3)] + [f"yolo26n_vd10_s{i}" for i in range(4)] + [f"yolov10n_vd10_s{i}" for i in range(4)] \
        + [f"yolo11n_vd10_s{i}" for i in range(4)] + [f"yolo11s_vd10_s{i}" for i in range(3)]
    R960 = [f"yolo26n_vd10_i960_s{i}" for i in ("0", "1-3", "2")] + [f"yolo11n_vd10_i960_s{i}" for i in ("0", "1-2", "2")]
    S26 = R640[:3]
    PLAN = [("Valid", 640, R640), ("Valid", 1280, S26), ("TestDev", 640, R640), ("Valid", 960, R640 + R960), ("TestDev", 960, R960),
            ("Valid", 1280, R640[3:11] + R960), ("TestDev", 1280, S26)]
else:
    D, NC = Path(a.data) / "UAVDT", 3
    RU = [f"{m}_uavdt_s{i}" for m in ("yolo26n", "yolov10n", "yolo11n") for i in range(3)]
    PLAN = [("Valid", 640, RU), ("Valid", 960, RU)]


def native(run):
    return 960 if "_i960_" in run else 640


def load_images(split, S):
    files = sorted((D / split / "images").glob("*.jpg"))

    def one(f):
        im = cv2.imread(str(f)); H, W = im.shape[:2]; r = min(S / H, S / W); nh, nw = round(H * r), round(W * r)
        t, l = (S - nh) // 2, (S - nw) // 2
        can = np.full((S, S, 3), 114, np.uint8); can[t:t + nh, l:l + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        p = D / split / "labels" / f"{f.stem}.txt"
        rows = [[float(v) for v in q.split()[:5]] for q in p.read_text().splitlines() if len(q.split()) >= 5] if p.exists() else []
        g = np.array(rows, np.float32).reshape(-1, 5); xc, yc, w, h = g[:, 1] * W * r + l, g[:, 2] * H * r + t, g[:, 3] * W * r, g[:, 4] * H * r
        return can[:, :, ::-1].transpose(2, 0, 1), np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1), g[:, 0].astype(np.int64)
    X, G, C = [], [], []
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(files), 64):
            z = list(ex.map(one, files[i:i + 64]))
            X.append(torch.from_numpy(np.stack([q[0] for q in z])).to(DEV))
            G += [torch.from_numpy(q[1]).to(DEV) for q in z]; C += [torch.from_numpy(q[2]).to(DEV) for q in z]
    return torch.cat(X), G, C


def load_model(w):
    m = YOLO(str(w)).model.to(DEV).eval().float(); h = m.model[-1]            # not fused: fusing would delete the NMS head
    dual = getattr(h, "one2one_cv2", None) is not None and getattr(h, "cv2", None) is not None
    return m, h, dual, (not dual) or ((not getattr(h, "end2end", False)) and (not getattr(h, "xyxy", False)))


def split_out(d, xywh):
    d = d.float(); b, s = d[:, :4].transpose(1, 2), d[:, 4:].transpose(1, 2)
    if xywh:
        c, wh = b[..., :2], b[..., 2:] / 2; b = torch.cat([c - wh, c + wh], -1)
    return b, s


def pairs(b, s, single):
    if single:
        sc, c = s.max(1); i = (sc >= .001).nonzero()[:, 0]; c, sc = c[i], sc[i]
    else:
        i, c = (s >= .001).nonzero(as_tuple=True); sc = s[i, c]
    if len(sc) > 30000:
        q = sc.topk(30000).indices; i, c, sc = i[q], c[q], sc[q]
    return b[i], c, sc


def outputs(bm, sm, bo, so):
    """All scored outputs of one image: name -> (boxes, classes, scores), best score first."""
    r = {}
    b, c, s = pairs(bm, sm, False)
    k = batched_nms(b, s, c, .7); r["nms_multi_iou0.7_300"], r["nms_multi_iou0.7_500"] = [(b[k[:K]], c[k[:K]], s[k[:K]]) for K in (300, 500)]
    k = batched_nms(b, s, c, .5)[:300]; r["nms_multi_iou0.5_300"] = (b[k], c[k], s[k])
    b, c, s = pairs(bm, sm, True)
    k = batched_nms(b, s, c, .7); r["nms_single_iou0.7_300"], r["nms_single_iou0.7_500"] = [(b[k[:K]], c[k[:K]], s[k[:K]]) for K in (300, 500)]
    if bo is not None:
        b, c, s = pairs(bo, so, False)
        k = s.topk(min(500, len(s))).indices; r["free_multi_300"], r["free_multi_500"] = [(b[k[:K]], c[k[:K]], s[k[:K]]) for K in (300, 500)]
        b3, c3, s3 = r["free_multi_300"]; k = batched_nms(b3, s3, c3, .5); r["free_copies_removed_300"] = (b3[k], c3[k], s3[k])
        b, c, s = pairs(bo, so, True); k = s.topk(min(300, len(s))).indices; r["free_single_300"] = (b[k], c[k], s[k])
    return r


def match(dets, gts):
    """COCO matching, best score first, for many outputs at once. Returns correct flags (output, detection, IoU level)."""
    nd, ng = max(max(len(d[0]) for d in dets), 1), max(max(len(g[1]) for g in gts), 1)
    I = torch.zeros(len(dets), nd, ng, device=DEV)
    for n, ((b, c, _), (g, gc)) in enumerate(zip(dets, gts)):
        if len(c) and len(gc):
            I[n, :len(c), :len(gc)] = box_iou(b, g) * (c[:, None] == gc[None])
    free = torch.ones(len(dets), len(T), ng, dtype=torch.bool, device=DEV); tp = torch.zeros(len(dets), nd, len(T), dtype=torch.bool, device=DEV)
    for k in range(nd):
        v, j = (I[:, k, None] * free).max(-1); ok = v >= T - 1e-6; tp[:, k] = ok
        free.scatter_(2, j[..., None], free.gather(2, j[..., None]) & ~ok[..., None])
    return tp


R = torch.linspace(0, 1, 101, device=DEV, dtype=torch.float64)


def ap_table(s, c, tp, N):
    """AP for every class (row) and IoU level (column), 101-point COCO interpolation."""
    out = torch.zeros(NC, len(T), dtype=torch.float64, device=DEV)
    for k in range(NC):
        q = c == k
        if not q.any() or N[k] == 0: continue
        t = tp[q][s[q].argsort(descending=True, stable=True)].double().cumsum(0)
        pr = (t / torch.arange(1, len(t) + 1, device=DEV)[:, None]).flip(0).cummax(0).values.flip(0); rc = (t / N[k]).T.contiguous()
        ix = torch.searchsorted(rc, (R - 1e-12)[None].expand(len(T), -1).contiguous())
        out[k] = torch.where(ix < len(t), pr.T.gather(1, ix.clamp(max=len(t) - 1)), 0.).mean(1)
    return out[N > 0]


def main():
    print(f"ultralytics {ultralytics.__version__}, torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEV}", flush=True)
    done = {tuple(json.loads(q)["key"]) for q in LOG.read_text().splitlines() if q.strip()} if LOG.exists() else set()
    todo = [(sp, S, r, w) for sp, S, runs in PLAN for r in runs for w in ("best", "last")
            if (not a.only or r == a.only) and (not a.sizes or S in a.sizes) and (not a.splits or sp in a.splits) and (sp, str(S), r, w) not in done]
    miss = sorted({str(Path(a.runs) / r / "weights" / f"{w}.pt") for _, _, r, w in todo if not (Path(a.runs) / r / "weights" / f"{w}.pt").exists()})
    miss += [str(D / sp) for sp in sorted({q[0] for q in todo}) if not (D / sp / "images").is_dir()]
    if miss: raise SystemExit("MISSING, nothing was run:\n  " + "\n  ".join(miss))
    print(f"{len(todo)} evaluations to do, {len(done)} already done", flush=True)
    now, t00 = None, time.time()
    for n, (sp, S, run, w) in enumerate(todo, 1):
        if now != (sp, S):
            X = G = C = None; t = time.time(); X, G, C = load_images(sp, S); now = (sp, S); GC = torch.cat(C); N = torch.bincount(GC, minlength=NC)
            print(f"--- {sp} {S}: {len(X)} images, {len(GC)} objects, loaded in {time.time() - t:.0f} s", flush=True)
        t = time.time(); m, h, dual, xywh = load_model(Path(a.runs) / run / "weights" / f"{w}.pt"); acc = {}
        with torch.no_grad():
            for i in range(0, len(X), a.batch):
                y = m(X[i:i + a.batch].float() / 255)
                if dual: (bm, sm), (bo, so) = [split_out(h._inference(y[1][k]), xywh) for k in ("one2many", "one2one")]
                else: (bm, sm), bo, so = split_out(y[0], True), None, None
                O = [outputs(bm[j], sm[j], bo[j] if dual else None, so[j] if dual else None) for j in range(len(bm))]; V = list(O[0])
                tp = match([o[v] for o in O for v in V], [(G[i + j], C[i + j]) for j in range(len(O)) for _ in V])
                for j, o in enumerate(O):
                    for q, v in enumerate(V):
                        _, c, s = o[v]; acc.setdefault(v, []).append((s, c, tp[j * len(V) + q, :len(s)]))
        row = {"key": [sp, str(S), run, w], "images": len(X), "objects": len(GC), "objects_per_class": N.tolist(), "outputs": {}}; keep = {}
        for v, z in acc.items():
            s, c, p = (torch.cat(q) for q in zip(*z)); A = ap_table(s, c, p, N) * 100
            order = s.sort().values; ge = lambda x: (len(x) - torch.searchsorted(x, THR)).tolist()
            row["outputs"][v] = {"AP": round(A.mean().item(), 4), "AP50": round(A[:, 0].mean().item(), 4), "AP75": round(A[:, 5].mean().item(), 4),
                                 "AP_per_class": [round(q, 3) for q in A.mean(1).tolist()], "detections_at_threshold": ge(order),
                                 "correct_at_threshold": ge(s[p[:, 0]].sort().values)}
            if S == native(run) and v in ("nms_multi_iou0.7_300", "nms_single_iou0.7_300", "free_multi_300"):
                code = c + (p.long() << torch.arange(4, 14, device=DEV)).sum(1)      # bits 0-3 class, bits 4-13 correct at IoU 0.50 ... 0.95
                keep.update({f"{v}|score": s.cpu().numpy(), f"{v}|code": code.cpu().numpy().astype(np.uint16),
                             f"{v}|n": np.array([len(q[0]) for q in z], np.int16)})
        if keep: np.savez_compressed(OUT / "matches" / f"{sp}_{S}_{run}_{w}.npz", **keep)
        with open(LOG, "a") as f: f.write(json.dumps(row) + "\n")
        g = {v: q["AP"] for v, q in row["outputs"].items()}; f3 = g.get("free_multi_300")
        print(f"[{n}/{len(todo)}] {sp} {S} {run} {w}: NMS {g['nms_multi_iou0.7_300']:.2f} (best class only {g['nms_single_iou0.7_300']:.2f})"
              + (f" | NMS-free {f3:.2f} | gap {f3 - g['nms_multi_iou0.7_300']:+.2f}, unequal rule {f3 - g['nms_single_iou0.7_300']:+.2f}" if dual else "")
              + f" | {time.time() - t:.0f} s, total {(time.time() - t00) / 60:.1f} min", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
