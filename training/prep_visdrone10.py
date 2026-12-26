"""Official VisDrone2019-DET (10 classes) -> YOLO format in <OUT>/{Train,Valid,TestDev}.
   Ultralytics convention: skip score==0 (ignored regions), class = category-1, keep classes 0..9.
   Light file work only (unzip + text files + image copy). No heavy compute.
   usage: python training/prep_visdrone10.py FOLDER_WITH_THE_THREE_ZIPS datasets/VisDrone10
   CHECK: the validation set must have 8844 pedestrians, 14064 cars and 251 buses."""
import sys, zipfile, shutil
from pathlib import Path
from PIL import Image

ZDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SPLITS = [("VisDrone2019-DET-train", "Train"), ("VisDrone2019-DET-val", "Valid"), ("VisDrone2019-DET-test-dev", "TestDev")]
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]

for zname, split in SPLITS:
    src = ZDIR / zname
    if not (src / "annotations").exists():
        print(f"unzipping {zname} ..."); zipfile.ZipFile(ZDIR / f"{zname}.zip").extractall(ZDIR)
    oi, ol = OUT / split / "images", OUT / split / "labels"
    oi.mkdir(parents=True, exist_ok=True); ol.mkdir(parents=True, exist_ok=True)
    n_img = n_box = n_skip = 0
    cnt = [0] * 10
    for f in sorted((src / "annotations").glob("*.txt")):
        img = src / "images" / (f.stem + ".jpg")
        if not img.exists():
            print("MISSING image", img.name); continue
        w, h = Image.open(img).size
        lines = []
        for row in f.read_text().strip().splitlines():
            r = row.strip().rstrip(",").split(",")
            if len(r) < 6:
                continue
            if r[4] == "0":
                n_skip += 1; continue
            c = int(r[5]) - 1
            x, y, bw, bh = map(float, r[:4])
            if not 0 <= c <= 9 or bw <= 0 or bh <= 0:
                n_skip += 1; continue
            lines.append(f"{c} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
            cnt[c] += 1
        (ol / f.name).write_text("\n".join(lines) + ("\n" if lines else ""))
        shutil.copy2(img, oi / img.name)
        n_img += 1; n_box += len(lines)
    print(f"\n== {split}: images={n_img} boxes={n_box} skipped={n_skip}")
    for i, nm in enumerate(NAMES):
        print(f"   {i} {nm:16s} {cnt[i]}")
    if split == "Valid":
        ok = (cnt[0], cnt[3], cnt[8]) == (8844, 14064, 251)
        print("   CHECK validation counts (pedestrian/car/bus = 8844/14064/251):", "PASS" if ok else "FAIL")
print("\nALL DONE")
