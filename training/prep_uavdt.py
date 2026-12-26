"""UAVDT-Benchmark-M (DET) -> YOLO format in <OUT>/{Train,Valid}   (Valid = official test split)
   usage: python training/prep_uavdt.py FOLDER_WITH_THE_TWO_ZIPS datasets/UAVDT [--step 5]
   - reads images straight from UAV-benchmark-M.zip (no 6.8 GB extraction), every --step-th frame
   - annotations: GT/<seq>_gt_whole.txt  ->  frame,id,left,top,w,h,out_of_view,occlusion,category(1 car,2 truck,3 bus)
   - ignore regions: GT/<seq>_gt_ignore.txt  -> painted grey (114) in the image, as is common for UAVDT; boxes
     that lie mostly (>50%) inside an ignore region are dropped
   - test sequences = the 20 sequences with official detector results in RES_DET/det_FRCNN; the rest are train
   CPU note: one process; only frames that contain ignore regions are decoded/re-encoded (PIL), the rest are copied
   as bytes. Expect a few minutes.
"""
import sys, re, zipfile, io, argparse
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("zdir"); ap.add_argument("out"); ap.add_argument("--step", type=int, default=5)
a = ap.parse_args()
ZD, OUT = Path(a.zdir), Path(a.out)
tk = zipfile.ZipFile(ZD / "UAV-benchmark-MOTD_v1.0.zip")
ds = zipfile.ZipFile(ZD / "UAV-benchmark-M.zip")
NAMES = ["car", "truck", "bus"]

tk_names = tk.namelist()
test_seqs = sorted({m.group(1) for n in tk_names if "RES_DET/det_FRCNN/" in n for m in [re.search(r"(M\d{4})", n)] if m})
gt_seqs = sorted({re.search(r"(M\d{4})_gt_whole", n).group(1) for n in tk_names if n.endswith("_gt_whole.txt")})
print(f"sequences with DET GT: {len(gt_seqs)} | test sequences (RES_DET): {len(test_seqs)}")
if len(test_seqs) != 20:
    sys.exit("expected 20 test sequences - stop and check the toolkit layout")

imgs = defaultdict(dict)                       # seq -> frame -> member name
for n in ds.namelist():
    m = re.search(r"(M\d{4})/img(\d{6})\.jpg$", n)
    if m:
        imgs[m.group(1)][int(m.group(2))] = n
print(f"sequences with images: {len(imgs)}")

def read_rows(member):
    rows = defaultdict(list)
    for line in tk.read(member).decode().strip().splitlines():
        v = line.strip().split(",")
        if len(v) >= 6:
            rows[int(v[0])].append([float(x) for x in v])
    return rows

def frac_inside(b, r):                         # share of box b inside rect r (x,y,w,h)
    ix = max(0, min(b[0] + b[2], r[0] + r[2]) - max(b[0], r[0]))
    iy = max(0, min(b[1] + b[3], r[1] + r[3]) - max(b[1], r[1]))
    return ix * iy / max(b[2] * b[3], 1e-9)

stats = {}
for split, seqs in (("Train", [s for s in gt_seqs if s not in test_seqs]), ("Valid", test_seqs)):
    oi, ol = OUT / split / "images", OUT / split / "labels"
    oi.mkdir(parents=True, exist_ok=True); ol.mkdir(parents=True, exist_ok=True)
    n_img = n_box = n_drop = n_masked = 0
    cnt = [0, 0, 0]
    for s in seqs:
        gtm = f"UAV-benchmark-MOTD_v1.0/GT/{s}_gt_whole.txt"
        igm = f"UAV-benchmark-MOTD_v1.0/GT/{s}_gt_ignore.txt"
        gt = read_rows(gtm)
        ig = read_rows(igm) if igm in tk_names else {}
        for f in sorted(imgs[s])[:: a.step]:
            raw = ds.read(imgs[s][f])
            im = Image.open(io.BytesIO(raw)); W, H = im.size
            regs = [r[2:6] for r in ig.get(f, [])]
            name = f"{s}_img{f:06d}"
            if regs:
                im = im.convert("RGB"); d = ImageDraw.Draw(im)
                for x, y, w, h in regs:
                    d.rectangle([x, y, x + w, y + h], fill=(114, 114, 114))
                im.save(oi / f"{name}.jpg", quality=95); n_masked += 1
            else:
                (oi / f"{name}.jpg").write_bytes(raw)
            lines = []
            for r in gt.get(f, []):
                x, y, w, h, c = r[2], r[3], r[4], r[5], int(r[8]) - 1
                if not 0 <= c <= 2 or w <= 0 or h <= 0:
                    n_drop += 1; continue
                if any(frac_inside((x, y, w, h), g) > 0.5 for g in regs):
                    n_drop += 1; continue
                x0, y0 = max(0, x), max(0, y); x1, y1 = min(W, x + w), min(H, y + h)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    n_drop += 1; continue
                lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                cnt[c] += 1
            (ol / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1; n_box += len(lines)
    print(f"\n== {split}: sequences={len(seqs)} images={n_img} boxes={n_box} dropped={n_drop} masked_images={n_masked} size={W}x{H}")
    for i, nm in enumerate(NAMES):
        print(f"   {i} {nm:6s} {cnt[i]}")
print("\nALL DONE")
