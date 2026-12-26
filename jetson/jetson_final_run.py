"""Final Jetson run: engines, saved detections and the timing of Table 8. Three jobs:
  1. rebuild the six INT8 engines, calibrated on 300 random TRAINING images (seed 0), not on validation images
  2. save every detection of every engine on the 548 validation images (score >= 0.001), for accuracy at any setting
  3. time all variants again: 5 repeats, random order, clocks locked, images already in memory, board power sampled
     variants: NMS-free | NMS-free + removing copies | NMS head | INT8 NMS head
     NMS is timed with both library versions: compiled (torchvision) and plain Python (Ultralytics' own)

Old engines and old results are not changed. Finished steps are skipped, so it is safe to stop and start again.

  sudo jetson_clocks                              # lock the clocks first (needed again after every restart)
  python jetson_final_run.py --quick              # test, a few minutes, no INT8 building
  nohup python jetson_final_run.py > final_run.log 2>&1 &
Output: results_final/  (timing.csv, times_*.npz, dets_*.npz, int8_accuracy.csv, setup.json, calib_images.txt)
"""
import argparse, csv, gc, glob, json, os, pty, random, re, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path
import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="short test: 640 only, 20 images, 1 repeat, no INT8")
ap.add_argument("--zip", default=str(HERE / "VisDrone2019-DET-train.zip"))
ap.add_argument("--data", default=str(HERE / "data10"))
ap.add_argument("--weights", default=str(HERE / "weights"))
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--lat-images", type=int, default=200)
ap.add_argument("--calib", type=int, default=300)
ap.add_argument("--allow-unlocked", action="store_true")
ap.add_argument("--fake", action="store_true", help="debug on a PC: .pt models in place of engines")
a = ap.parse_args()
SIZES = [640] if a.quick else [640, 960]
REPS, NLAT = (1, 20) if a.quick else (a.reps, a.lat_images)
OUT = HERE / ("results_final_test" if a.quick else "results_final"); OUT.mkdir(exist_ok=True)
ENG = HERE / "engines"; ENG.mkdir(exist_ok=True)
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
MODELS = {"y26n_vd10": True, "y10n_vd10": True, "y11n_vd10": False}                # True = has an NMS-free head

import cv2
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils import nms as unms
YOLO_IMPORT_LOADS_TORCHVISION = "torchvision" in sys.modules
import torchvision

DEV = 0 if torch.cuda.is_available() else "cpu"
if DEV == "cpu" and not a.fake: sys.exit("No GPU: activate the environment with CUDA PyTorch first.")
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)

# ---------- NMS version switch
nms_compiled = lambda boxes, scores, iou, rotated=False: torchvision.ops.nms(boxes, scores, iou)
nms_python = lambda boxes, scores, iou, rotated=False: unms.TorchNMS.nms(boxes, scores, iou)
def use_nms(kind): unms.nms_boxes = {"compiled": nms_compiled, "python": nms_python}[kind]


class RemoveCopies(DetectionPredictor):
    """NMS-free output + one overlap check (IoU 0.5, same class) on the few boxes above the score threshold."""
    def construct_results(self, preds, img, orig_imgs):
        preds = [p[unms.nms_boxes(p[:, :4] + p[:, 5:6] * 7680, p[:, 4], 0.5)] if len(p) else p for p in preds]
        return super().construct_results(preds, img, orig_imgs)


# ---------- board state
def read(p):
    try: return Path(p).read_text().strip()
    except Exception: return ""


def clocks():
    g = next(iter(glob.glob("/sys/class/devfreq/*gpu*")), "")
    c = "/sys/devices/system/cpu/cpu0/cpufreq/"
    s = {"gpu_min": read(g + "/min_freq"), "gpu_max": read(g + "/max_freq"), "gpu_cur": read(g + "/cur_freq"),
         "cpu_min": read(c + "scaling_min_freq"), "cpu_max": read(c + "scaling_max_freq")}
    s["locked"] = bool(s["gpu_min"]) and s["gpu_min"] == s["gpu_max"] and s["cpu_min"] == s["cpu_max"]
    return s


class Power:
    """tegrastats every 100 ms, each line stamped when it arrives"""
    def __init__(self):
        self.rows, self.p = [], None
        if not shutil.which("tegrastats"): return
        m, s = pty.openpty()
        self.p = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=s, stderr=subprocess.DEVNULL); os.close(s)
        threading.Thread(target=self._read, args=(m,), daemon=True).start()

    def _read(self, fd):
        with os.fdopen(fd, errors="ignore") as f:
            try:
                for l in f:
                    g = lambda r: float((re.search(r, l) or [0, "nan"])[1])
                    self.rows.append((time.monotonic(), g(r"VDD_IN (\d+)mW"), g(r"VDD_CPU_GPU_CV (\d+)mW"), g(r"gpu@([\d.]+)C")))
            except OSError: pass

    def mean(self, t0, t1):
        q = np.array([r[1:] for r in list(self.rows) if t0 + 0.2 <= r[0] <= t1])
        return (*np.nanmean(q, 0).round(1), len(q)) if len(q) else ("", "", "", 0)

    def stop(self):
        if self.p: self.p.terminate()


ck = clocks(); log("clocks", ck)
if not ck["locked"] and not (a.allow_unlocked or a.fake):
    sys.exit("The clocks are not locked. Run:  sudo jetson_clocks   and start again.")
try: PM = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10).stdout.strip()
except Exception: PM = "unknown"
val_dir = Path(a.data).resolve() / "Valid"
val = sorted((val_dir / "images").glob("*.jpg"))
if not val: sys.exit(f"No validation images in {val_dir}/images")
log(f"ultralytics {ultralytics.__version__}, torch {torch.__version__}, {len(val)} val images; power mode: {PM!r}; "
    f"library default NMS version: {'compiled' if YOLO_IMPORT_LOADS_TORCHVISION else 'python (unless torchvision is loaded later)'}")

# ---------- 1. INT8 engines calibrated on training images
def engine(m, v, S): return ENG / f"{m}_{v}_{S}.engine"


def prepare_calibration():
    d = HERE / "calib_train"
    if len(list((d / "Valid/images").glob("*.jpg"))) != a.calib:
        (d / "Valid/images").mkdir(parents=True, exist_ok=True); (d / "Valid/labels").mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(a.zip) as z:
            allj = sorted(n for n in z.namelist() if "/images/" in n and n.endswith(".jpg"))
            pick = sorted(random.Random(0).sample(allj, a.calib))
            for n in pick:
                raw = z.read(n); s = Path(n).stem; (d / f"Valid/images/{s}.jpg").write_bytes(raw)
                H, W = cv2.imdecode(np.frombuffer(raw, np.uint8), 1).shape[:2]; lab = []
                for l in z.read(n.replace("/images/", "/annotations/").replace(".jpg", ".txt")).decode().split():
                    x, y, w, h, sc, c = map(int, l.strip(",").split(",")[:6])
                    if 1 <= c <= 10 and sc and w > 0 and h > 0: lab.append(f"{c-1} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
                (d / f"Valid/labels/{s}.txt").write_text("\n".join(lab))
        log(f"calibration set: {len(pick)} of {len(allj)} training images")
    stems = sorted(p.stem for p in (d / "Valid/images").glob("*.jpg"))
    assert not set(stems) & {p.stem for p in val}, "calibration images overlap the validation set"
    (OUT / "calib_images.txt").write_text("\n".join(stems))
    return write_yaml("calib_train.yaml", d)


def write_yaml(name, root):
    f = HERE / name
    f.write_text(f"path: {root}\ntrain: Valid/images\nval: Valid/images\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    return f


calib = prepare_calibration()
if not a.quick:
    for S in SIZES:
        for m in MODELS:
            e = engine(m, "int8train", S)
            if e.exists(): log("already built", e.name); continue
            log("building", e.name); t = time.time()
            try:
                f = YOLO(f"{a.weights}/{m}.pt").export(format="engine", imgsz=S, batch=1, device=0, workspace=2.0, quantize=8,
                                                       simplify=True, data=str(calib), fraction=1.0)
                shutil.move(str(f), e); log("built", e.name, f"{(time.time() - t) / 60:.1f} min")
            except Exception as x: log("BUILD FAILED", e.name, repr(x)[:300])
            gc.collect(); torch.cuda.is_available() and torch.cuda.empty_cache()

# ---------- helpers
def load(m, v, S):
    if a.fake: return YOLO(f"{a.weights}/{m}.pt"), {"nms": False if v == "fp16_e2e" else None}
    return YOLO(str(engine(m, v, S)), task="detect"), {}


def variants(m): return (["fp16_e2e"] if MODELS[m] else []) + ["fp16_nms"] + ([] if a.quick else ["int8train"])


def ready(m, v, S): return a.fake or engine(m, v, S).exists()


# ---------- 2. all detections, and Ultralytics accuracy of the new INT8 engines
use_nms("compiled")
for S in SIZES:
    for m in MODELS:
        for v in variants(m):
            f = OUT / f"dets_{m}_{v}_{S}.npz"
            if f.exists(): continue
            if not ready(m, v, S): log("MISSING ENGINE", m, v, S); continue
            y, kw = load(m, v, S); D, I = [], []
            for i, p in enumerate(val[:20] if a.quick else val):
                b = y.predict(str(p), imgsz=S, device=DEV, conf=0.001, iou=0.7, max_det=300, verbose=False, **kw)[0].boxes.data.cpu().numpy()
                D.append(b); I.append(np.full(len(b), i))
            np.savez_compressed(f, files=np.array([p.name for p in val]), det=np.concatenate(D), img=np.concatenate(I))
            log("detections saved", f.name, len(np.concatenate(I)))
            if v == "int8train" and not a.fake:
                r = YOLO(str(engine(m, v, S)), task="detect").val(data=str(write_yaml("val10.yaml", val_dir.parent)), imgsz=S, batch=1,
                        device=0, plots=False, verbose=False, project=str(OUT / "val"), name=f.stem, exist_ok=True)
                with open(OUT / "int8_accuracy.csv", "a", newline="") as fh:
                    csv.writer(fh).writerow([m, v, S, round(r.box.map * 100, 2), round(r.box.map50 * 100, 2)])
                log("ACCURACY", m, v, S, f"AP {r.box.map * 100:.2f}")
            del y; gc.collect()

# ---------- 3. timing
RUNS = []                                                       # (label, model, engine variant, NMS version, remove copies)
for m, dual in MODELS.items():
    if dual:
        RUNS += [("nmsfree", m, "fp16_e2e", "compiled", False), ("nmsfree_clean", m, "fp16_e2e", "compiled", True),
                 ("nmsfree_clean_py", m, "fp16_e2e", "python", True)]
    RUNS += [("nms", m, "fp16_nms", "compiled", False), ("nms_py", m, "fp16_nms", "python", False)]
    if not a.quick: RUNS += [("int8_nms", m, "int8train", "compiled", False)]
FIELDS = ["label", "model", "imgsz", "rep", "pre_ms", "inf_ms", "post_ms", "total_ms", "post_p99_ms", "total_p99_ms", "wall_ms",
          "boxes_per_image", "vdd_in_mw", "vdd_cpu_gpu_cv_mw", "gpu_temp_c", "power_samples", "energy_mj_per_image", "clocks_locked", "time"]
csvf = OUT / "timing.csv"
done = {(r["label"], r["model"], r["imgsz"], r["rep"]) for r in csv.DictReader(open(csvf))} if csvf.exists() else set()
if not csvf.exists(): csv.writer(open(csvf, "w", newline="")).writerow(FIELDS)
pick = [val[i] for i in np.linspace(0, len(val) - 1, NLAT).round().astype(int)]
imgs = [cv2.imread(str(p)) for p in pick]
pw = Power(); time.sleep(1)
t0 = time.monotonic(); time.sleep(3 if a.quick else 20); idle = pw.mean(t0, time.monotonic()); log("idle board power (mW)", idle)
json.dump({"ultralytics": ultralytics.__version__, "torch": torch.__version__, "torchvision": torchvision.__version__, "power_mode": PM,
           "clocks": ck, "idle": [str(x) for x in idle], "library_loads_torchvision": YOLO_IMPORT_LOADS_TORCHVISION, "reps": REPS,
           "timing_images": [p.name for p in pick], "conf": 0.25, "nms_iou": 0.5}, open(OUT / "setup.json", "w"), indent=1)
for rep in range(REPS):
    todo = [(S, *r) for S in SIZES for r in RUNS]; random.Random(rep).shuffle(todo)
    for S, lab, m, v, kind, clean in todo:
        if (lab, m, str(S), str(rep)) in done or not ready(m, v, S): continue
        use_nms(kind); y, kw = load(m, v, S)
        kw.update(imgsz=S, device=DEV, conf=0.25, iou=0.5, verbose=False)
        if clean: kw["predictor"] = RemoveCopies
        for im in (imgs * 2)[:5 if a.quick else 30]: y.predict(im, **kw)
        T, n = [], []; t0 = time.monotonic()
        for im in imgs:
            r = y.predict(im, **kw)[0]; T.append([r.speed[k] for k in ("preprocess", "inference", "postprocess")]); n.append(len(r.boxes))
        t1 = time.monotonic(); T = np.array(T); tot = T.sum(1); wall = (t1 - t0) * 1000 / len(imgs); vin, vcg, tc, ns = pw.mean(t0, t1)
        row = [lab, m, S, rep, *T.mean(0).round(3), round(tot.mean(), 3), round(np.percentile(T[:, 2], 99), 3), round(np.percentile(tot, 99), 3),
               round(wall, 3), round(np.mean(n), 2), vin, vcg, tc, ns, round(vin * wall / 1000, 2) if ns else "", clocks()["locked"], time.strftime("%F %T")]
        csv.writer(open(csvf, "a", newline="")).writerow(row)
        np.savez_compressed(OUT / f"times_{lab}_{m}_{S}_r{rep}.npz", ms=T, boxes=n)
        log(f"rep {rep + 1}/{REPS} {lab:17s}{m} {S}  engine {T[:, 1].mean():6.2f}  post {T[:, 2].mean():5.2f}  total {tot.mean():6.2f} ms  "
            f"boxes {np.mean(n):.1f}  power {vin} mW")
        del y; gc.collect(); torch.cuda.is_available() and torch.cuda.empty_cache()
pw.stop()
log("ALL DONE ->", OUT)
