"""Tuned-threshold run on the Jetson (Section 6.4 and Table 10). Timing only: nothing is built, no accuracy test.
Every engine is timed at two confidence thresholds in the same session, 5 repeats, random order, clocks locked, 200 images in memory:
  0.25    the fixed threshold used in Table 8 (repeated here as the reference)
  tuned   the threshold with the best F1 on the validation images for that engine (data/engine_accuracy.csv, Figure 12)
Variants: NMS head | NMS-free | NMS-free + duplicate suppression | INT8 NMS head, all with compiled NMS.
Old engines and old results are not changed. Finished steps are skipped, so it is safe to stop and start again.

  sudo jetson_clocks                              # lock the clocks first (needed again after every restart)
  python jetson_tuned_run.py --quick              # test, about a minute
  nohup python jetson_tuned_run.py > tuned_run.log 2>&1 &
Output: results_tuned/  (timing_tuned.csv, times_*.npz, setup.json)
"""
import argparse, csv, gc, glob, json, os, pty, random, re, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="short test: 640 only, 20 images, 1 repeat")
ap.add_argument("--data", default=str(HERE / "data10"))
ap.add_argument("--weights", default=str(HERE / "weights"))
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--lat-images", type=int, default=200)
ap.add_argument("--allow-unlocked", action="store_true")
ap.add_argument("--fake", action="store_true", help="debug on a PC: .pt models in place of engines")
a = ap.parse_args()
SIZES = [640] if a.quick else [640, 960]
REPS, NLAT = (1, 20) if a.quick else (a.reps, a.lat_images)
OUT = HERE / ("results_tuned_test" if a.quick else "results_tuned"); OUT.mkdir(exist_ok=True)
ENG = HERE / "engines"
MODELS = {"y26n_vd10": True, "y10n_vd10": True, "y11n_vd10": False}                # True = has an NMS-free head

# best-F1 threshold of each engine on the 548 validation images (data/engine_accuracy.csv)
TUNED = {
    ("y26n_vd10", 640): {"nms": 0.219, "nmsfree": 0.189, "nmsfree_clean": 0.173, "int8_nms": 0.218},
    ("y10n_vd10", 640): {"nms": 0.22, "nmsfree": 0.209, "nmsfree_clean": 0.196, "int8_nms": 0.204},
    ("y11n_vd10", 640): {"nms": 0.231, "int8_nms": 0.228},
    ("y26n_vd10", 960): {"nms": 0.248, "nmsfree": 0.216, "nmsfree_clean": 0.186, "int8_nms": 0.254},
    ("y10n_vd10", 960): {"nms": 0.241, "nmsfree": 0.241, "nmsfree_clean": 0.19, "int8_nms": 0.253},
    ("y11n_vd10", 960): {"nms": 0.274, "int8_nms": 0.267},
}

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


class SuppressDuplicates(DetectionPredictor):
    """NMS-free output + one suppression step (IoU 0.5, same class) on the few boxes above the score threshold."""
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

def engine(m, v, S): return ENG / f"{m}_{v}_{S}.engine"


# ---------- helpers
def load(m, v, S):
    if a.fake: return YOLO(f"{a.weights}/{m}.pt"), {"nms": False if v == "fp16_e2e" else None}
    return YOLO(str(engine(m, v, S)), task="detect"), {}


def ready(m, v, S): return a.fake or engine(m, v, S).exists()


# ---------- timing
RUNS = []                                                       # (label, model, engine variant, suppress duplicates)
for m, dual in MODELS.items():
    if dual: RUNS += [("nmsfree", m, "fp16_e2e", False), ("nmsfree_clean", m, "fp16_e2e", True)]
    RUNS += [("nms", m, "fp16_nms", False), ("int8_nms", m, "int8train", False)]
RUNS = [(t, *r) for r in RUNS for t in ("fixed", "tuned")]
missing = [engine(m, v, S).name for S in SIZES for _, _, m, v, _ in RUNS if not ready(m, v, S)]
if missing: sys.exit(f"Missing engines in {ENG}: {sorted(set(missing))}")
FIELDS = ["threshold", "conf", "label", "model", "imgsz", "rep", "pre_ms", "inf_ms", "post_ms", "total_ms", "post_p99_ms", "total_p99_ms", "wall_ms",
          "boxes_per_image", "vdd_in_mw", "vdd_cpu_gpu_cv_mw", "gpu_temp_c", "power_samples", "energy_mj_per_image", "clocks_locked", "time"]
csvf = OUT / "timing_tuned.csv"
done = {(r["threshold"], r["label"], r["model"], r["imgsz"], r["rep"]) for r in csv.DictReader(open(csvf))} if csvf.exists() else set()
if not csvf.exists(): csv.writer(open(csvf, "w", newline="")).writerow(FIELDS)
pick = [val[i] for i in np.linspace(0, len(val) - 1, NLAT).round().astype(int)]
imgs = [cv2.imread(str(p)) for p in pick]
pw = Power(); time.sleep(1)
t0 = time.monotonic(); time.sleep(3 if a.quick else 20); idle = pw.mean(t0, time.monotonic()); log("idle board power (mW)", idle)
json.dump({"ultralytics": ultralytics.__version__, "torch": torch.__version__, "torchvision": torchvision.__version__, "power_mode": PM,
           "clocks": ck, "idle": [str(x) for x in idle], "library_loads_torchvision": YOLO_IMPORT_LOADS_TORCHVISION, "reps": REPS,
           "timing_images": [p.name for p in pick], "conf_fixed": 0.25, "conf_tuned": {f"{k[0]}_{k[1]}": v for k, v in TUNED.items()}, "nms_iou": 0.5}, open(OUT / "setup.json", "w"), indent=1)
for rep in range(REPS):
    todo = [(S, *r) for S in SIZES for r in RUNS]; random.Random(rep).shuffle(todo)
    for S, thr, lab, m, v, clean in todo:
        if (thr, lab, m, str(S), str(rep)) in done: continue
        conf = 0.25 if thr == "fixed" else TUNED[m, S][lab]
        use_nms("compiled"); y, kw = load(m, v, S)
        kw.update(imgsz=S, device=DEV, conf=conf, iou=0.5, verbose=False)
        if clean: kw["predictor"] = SuppressDuplicates
        for im in (imgs * 2)[:5 if a.quick else 30]: y.predict(im, **kw)
        T, n = [], []; t0 = time.monotonic()
        for im in imgs:
            r = y.predict(im, **kw)[0]; T.append([r.speed[k] for k in ("preprocess", "inference", "postprocess")]); n.append(len(r.boxes))
        t1 = time.monotonic(); T = np.array(T); tot = T.sum(1); wall = (t1 - t0) * 1000 / len(imgs); vin, vcg, tc, ns = pw.mean(t0, t1)
        row = [thr, conf, lab, m, S, rep, *T.mean(0).round(3), round(tot.mean(), 3), round(np.percentile(T[:, 2], 99), 3), round(np.percentile(tot, 99), 3),
               round(wall, 3), round(np.mean(n), 2), vin, vcg, tc, ns, round(vin * wall / 1000, 2) if ns else "", clocks()["locked"], time.strftime("%F %T")]
        csv.writer(open(csvf, "a", newline="")).writerow(row)
        np.savez_compressed(OUT / f"times_{thr}_{lab}_{m}_{S}_r{rep}.npz", ms=T, boxes=n)
        log(f"rep {rep + 1}/{REPS} {lab:14s}{m} {S} conf {conf:.3f}  engine {T[:, 1].mean():6.2f}  post {T[:, 2].mean():5.2f}  total {tot.mean():6.2f} ms  "
            f"boxes {np.mean(n):.1f}  power {vin} mW")
        del y; gc.collect(); torch.cuda.is_available() and torch.cuda.empty_cache()
pw.stop()
log("ALL DONE ->", OUT)
