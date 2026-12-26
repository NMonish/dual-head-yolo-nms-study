"""Data for Figure 6: score of every grid position (highest class score), both heads of YOLO26n, on the photos in figdata/images.
The three grids (8, 16, 32 px) are merged on the 8 px grid by taking the highest value. No smoothing.
usage: python evaluation/make_fig6_data.py --weights runs/visdrone/yolo26n_vd10_s0/weights/best.pt      writes data/fig6_maps.npz"""
import argparse
from pathlib import Path
import numpy as np, cv2, torch
from ultralytics import YOLO

ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); a = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"; S = 640
m = YOLO(a.weights).model.to(DEV).eval().float(); out = {}
for f in sorted((ROOT / "figdata/images").glob("*.jpg")):
    img = cv2.imread(str(f)); H, W = img.shape[:2]; r = min(S / H, S / W); nh, nw = round(H * r), round(W * r)
    top, left = (S - nh) // 2, (S - nw) // 2
    can = np.full((S, S, 3), 114, np.uint8); can[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(can[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(DEV).float() / 255
    with torch.no_grad(): raw = m(x)[1]
    for h, k in (("nms", "one2many"), ("free", "one2one")):
        s = raw[k]["scores"][0].sigmoid().max(0).values.cpu().numpy(); full = np.zeros((80, 80), np.float32); i = 0
        for st in (8, 16, 32):
            g = S // st; full = np.maximum(full, np.kron(s[i:i + g * g].reshape(g, g), np.ones((st // 8, st // 8)))); i += g * g
        out[f"{f.stem}|{h}"] = full.astype(np.float32)
    out[f"{f.stem}|lb"] = np.array([r, left, top, W, H], float)
np.savez_compressed(ROOT / "data/fig6_maps.npz", **out); print("saved", len(out) // 3, "photos")
