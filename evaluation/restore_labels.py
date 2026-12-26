"""Put the VisDrone ground truth and the eight example photos back into the shared result files.
The ground truth and photos belong to the VisDrone data set, so this repository does not contain them. This script takes them from your own
download of the official files and checks that the result is identical to the files used in the paper. Run it once, after unpacking detections.zip.
usage: python evaluation/restore_labels.py VisDrone2019-DET-val.zip VisDrone2019-DET-test-dev.zip"""
import hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHA = json.load(open(ROOT / "data/ground_truth_sha256.json"))


def rows(z, index, stem, W, H, digits):
    """class, x centre, y centre, width, height (relative, rounded like the YOLO label files)"""
    out = []
    for line in z.read(index[stem]).decode().split():
        v = line.strip(",").split(",")
        if len(v) < 6 or v[4] == "0" or not 1 <= int(v[5]) <= 10: continue
        x, y, w, h = map(float, v[:4])
        if w > 0 and h > 0: out.append([int(v[5]) - 1] + [float(f"{q:.{digits}f}") for q in ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H)])
    return np.array(out, np.float32).reshape(-1, 5)


def corners(a, W, H, r=1.0, left=0.0, top=0.0):
    W, H, r, left, top = (np.float32(q) for q in (W, H, r, left, top))
    xc, yc, w, h = a[:, 1] * W * r + left, a[:, 2] * H * r + top, a[:, 3] * W * r, a[:, 4] * H * r
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1)


def digest(*arrays): return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()


val, test = (zipfile.ZipFile(p) for p in sys.argv[1:3])
idx = {id(z): {Path(n).stem: n for n in z.namelist() if "/annotations/" in n and n.endswith(".txt")} for z in (val, test)}
for folder, z, digits in (("headmatch", val, 6), ("headmatch_testdev", test, 8)):
    for key in ("y26", "y10"):
        f = ROOT / "data" / folder / f"{key}.npz"
        if not f.exists(): print("not found, skipped:", f.relative_to(ROOT)); continue
        d = dict(np.load(f)); B, C, I = [], [], []
        for i, name in enumerate(d["files"]):
            r, left, top, W, H = d["letterbox"][i]; a = rows(z, idx[id(z)], str(name)[:-4], W, H, digits)
            B.append(corners(a, W, H, r, left, top)); C.append(a[:, 0].astype(np.int64)); I.append(np.full(len(a), i))
        d["gt_box"], d["gt_cls"], d["gt_img"] = map(np.concatenate, (B, C, I))
        assert digest(d["gt_box"], d["gt_cls"]) == SHA[folder], f"{folder}: ground truth differs from the one used in the paper; check the zip file"
        np.savez_compressed(f, **d); print(f"{f.relative_to(ROOT)}: {len(d['gt_cls'])} objects restored, identical to the paper")
f = ROOT / "figdata/dets.json"; D = json.load(open(f)); (ROOT / "figdata/images").mkdir(parents=True, exist_ok=True)
photos = {Path(n).name: n for n in val.namelist() if n.endswith(".jpg")}
for stem, e in D.items():
    a = rows(val, idx[id(val)], stem, e["W"], e["H"], 6)
    e["gt"] = {"boxes": corners(a, e["W"], e["H"]).round().tolist(), "cls": a[:, 0].astype(int).tolist()}
    (ROOT / "figdata/images" / e["file"]).write_bytes(val.read(photos[e["file"]]))
json.dump(D, open(f, "w")); print(f"figdata: {len(D)} example photos and their ground truth restored")
