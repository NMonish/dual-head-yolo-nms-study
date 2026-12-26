"""Train one model on VisDrone (10 classes) or UAVDT with the settings of the paper.
Everything that is not set here is the default of Ultralytics 8.4.226 (optimizer=auto, mosaic off for the last 10 epochs, ...).
COCO-pretrained weights (yolo26n.pt, yolo26s.pt, yolov10n.pt, yolo11n.pt, yolo11s.pt) are downloaded by Ultralytics on first use.

  python training/train.py --model yolo26n.pt --data configs/visdrone10.yaml --seeds 0 1 2 3
  python training/train.py --model yolo26n.pt --data configs/visdrone10.yaml --seeds 0 1 2 --imgsz 960
  python training/train.py --model yolo26n.pt --data configs/uavdt.yaml --seeds 0 1 2
Output: runs/visdrone/<model>_<vd10|uavdt>[_i960]_s<seed>/weights/best.pt and last.pt
"""
import argparse
from pathlib import Path
import ultralytics
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
if ultralytics.__version__ != "8.4.226":
    print(f"Note: the paper used ultralytics 8.4.226, this is {ultralytics.__version__}; defaults may differ.")

name = "uavdt" if "uavdt" in Path(args.data).stem else "vd10"
for seed in args.seeds:
    run = f"{Path(args.model).stem}_{name}{'_i960' if args.imgsz == 960 else ''}_s{seed}"
    YOLO(args.model).train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=seed, deterministic=True,
                           patience=10_000, device=0, workers=8, project=str(Path("runs/visdrone").resolve()), name=run, plots=True)
