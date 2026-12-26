"""Data for Figure 3: every box above the score threshold BEFORE and AFTER the selection step of each head.
YOLO26n, 640 px, on the photos in figdata/images. Runs on GPU if there is one, otherwise CPU (8 photos, seconds).
usage: python evaluation/make_fig3_data.py --weights runs/visdrone/yolo26n_vd10_s0/weights/best.pt      writes data/fig3_boxes.npz"""
import argparse, sys
from pathlib import Path
import numpy as np, cv2, torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--root", default=None); a = ap.parse_args()
ROOT = Path(a.root) if a.root else Path(__file__).resolve().parent.parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
S, KEEP, LOW, IOU, K = 640, 0.05, 0.001, 0.5, 300   # IoU 0.5 = predict default, as in the timing
m = YOLO(a.weights).model.to(DEV).eval().float(); head = m.model[-1]
out = {}
for f in sorted((ROOT / "figdata/images").glob("*.jpg")):
    img = cv2.imread(str(f)); H, W = img.shape[:2]; r = min(S / H, S / W); nh, nw = round(H * r), round(W * r)
    top, left = (S - nh) // 2, (S - nw) // 2
    can = np.full((S, S, 3), 114, np.uint8); can[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(can[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(DEV).float() / 255
    with torch.no_grad(): raw = m(x)[1]
    for h, k in (("nms", "one2many"), ("free", "one2one")):
        d = head._inference(raw[k])[0]; b, s = d[:4].T, d[4:].T                  # boxes, class scores
        if not getattr(head, "end2end", False) and not getattr(head, "xyxy", False):   # centre format -> corners
            b = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        assert len(b) == 8400 and (b[:, 2] > b[:, 0]).float().mean() > .99
        i, c = (s >= LOW).nonzero(as_tuple=True)
        if h == "nms": q = batched_nms(b[i], s[i, c], c, IOU)[:K]; ai, ac = i[q], c[q]
        else:
            o = s.max(1).values.topk(K).indices; _, fl = s[o].flatten().topk(K); ai, ac = o[fl // s.shape[1]], fl % s.shape[1]
        i2, c2 = (s >= KEEP).nonzero(as_tuple=True)
        off = torch.tensor([left, top, left, top], device=DEV)
        for nm, ii, cc in (("before", i2, c2), ("after", ai, ac)):
            out[f"{f.stem}|{h}|{nm}"] = torch.cat([(b[ii] - off) / r, s[ii, cc][:, None], cc[:, None].float()], 1).cpu().numpy()
        out[f"{f.stem}|{h}|n_low"] = np.array(len(i))
    n = lambda h, t: int((out[f"{f.stem}|{h}|{t}"][:, 4] >= .25).sum())
    print(f.stem, "| pairs >= 0.001:", int(out[f"{f.stem}|nms|n_low"]), int(out[f"{f.stem}|free|n_low"]),
          "| score >= 0.25 before -> after: NMS", n("nms", "before"), "->", n("nms", "after"), " NMS-free", n("free", "before"), "->", n("free", "after"))
np.savez_compressed(ROOT / "data/fig3_boxes.npz", **out)
