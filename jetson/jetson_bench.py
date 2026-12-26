"""Jetson Orin Nano engines and accuracy test. The paper uses its FP16 engines and their AP (Table 9).
Its INT8 engines were calibrated on validation images and are NOT used in the paper: jetson_final_run.py rebuilds them with training images.
Its timing comes from an earlier session and is not used either.

For every model x input size x deployment variant it:
  1. builds a TensorRT engine ON THE JETSON (Ultralytics 8.4.226 export; INT8 calibrated on VisDrone val images),
  2. records which head the engine really contains (from its output tensor shape and the export log):
        NMS-free one-to-one  -> output (1, 300, 6)              ("o2o")
        dense, NMS on host   -> output (1, 4+nc, anchors)       ("dense")
  3. measures accuracy on VisDrone val (548 images, Ultralytics val, batch 1),
  4. measures latency per image on a fixed set of images (warm-up first): preprocess / inference / postprocess
     (postprocess = NMS for dense engines, nothing but box scaling for NMS-free ones), mean and p99,
  5. samples tegrastats during the latency loop: board input power (VDD_IN), CPU+GPU+CV rail, GPU temperature.
Rows are appended to results/jetson_bench.csv as each variant finishes (safe to stop and resume: finished rows are skipped).

Variants:
  y26 (YOLO26): fp16_e2e  (FP16, nms=False -> NMS-free head)
                fp16_nms  (FP16, nms=None  -> one-to-many head + host NMS)
                int8_e2e  (INT8, nms=False -> on TensorRT 10.3 / JetPack 6 Ultralytics falls back to one-to-many)
                int8_nms  (INT8, nms=None)
  y11 (YOLO11): fp16_nms, int8_nms

Usage (on the Jetson; set the power mode first and keep it fixed):
  python jetson_bench.py --data data10 --weights weights/y26n_vd10.pt weights/y10n_vd10.pt weights/y11n_vd10.pt --imgsz 640 960
"""
import argparse, csv, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--weights", nargs="+", required=True)
ap.add_argument("--data", default=str(HERE / "data"), help="folder containing Valid/images and Valid/labels")
ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 960])
ap.add_argument("--variants", nargs="+", default=None, help="subset, e.g. fp16_e2e fp16_nms")
ap.add_argument("--lat-images", type=int, default=200, help="images used for the latency loop")
ap.add_argument("--warmup", type=int, default=30)
ap.add_argument("--workspace", type=float, default=2.0, help="TensorRT builder workspace (GiB)")
ap.add_argument("--fraction", type=float, default=0.5, help="share of val images used for INT8 calibration")
ap.add_argument("--out", default=str(HERE / "results" / "jetson_bench.csv"))
args = ap.parse_args()

import torch
import tensorrt as trt
import ultralytics
from ultralytics import YOLO

if not torch.cuda.is_available():
    sys.exit("CUDA not available in this environment - activate the environment with CUDA PyTorch first.")

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
data_dir = Path(args.data).expanduser().resolve()
if not (data_dir / "Valid" / "images").is_dir():
    sys.exit(f"VisDrone val not found at {data_dir}/Valid/images")
yaml_path = HERE / "visdrone_jetson.yaml"
yaml_path.write_text("path: " + str(data_dir) + "\ntrain: Valid/images\nval: Valid/images\nnames:\n" +
                     "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))

ENG_DIR = HERE / "engines"; ENG_DIR.mkdir(exist_ok=True)
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
FIELDS = ["model", "variant", "imgsz", "precision", "nms_arg", "head_in_engine", "engine_outputs", "export_warning",
          "map50_95", "map50", "precision_P", "recall_R",
          "pre_ms", "inf_ms_mean", "inf_ms_p99", "post_ms_mean", "post_ms_p99", "total_ms_mean", "total_ms_p99", "fps_total",
          "vdd_in_mw", "vdd_cpu_gpu_cv_mw", "gpu_temp_c", "energy_mj_per_frame",
          "power_mode", "tensorrt", "ultralytics", "torch", "engine_build_s", "engine_mb", "time"]
done = set()
if out.exists():
    for r in csv.DictReader(open(out, encoding="utf-8")):
        done.add((r["model"], r["variant"], r["imgsz"]))

try:
    pm = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10).stdout
    POWER_MODE = (re.search(r"NV Power Mode:\s*(\S+)", pm) or [None, "unknown"])[1]
except Exception:
    POWER_MODE = "unknown"
print(f"tensorrt {trt.__version__} | ultralytics {ultralytics.__version__} | torch {torch.__version__} | "
      f"power mode {POWER_MODE}", flush=True)

VARIANTS = {"fp16_e2e": ("fp16", False), "fp16_nms": ("fp16", None),
            "int8_e2e": ("int8", False), "int8_nms": ("int8", None)}


def engine_outputs(path):
    """Return the output tensor shapes of a serialized engine (Ultralytics prefixes a JSON metadata header)."""
    logger = trt.Logger(trt.Logger.ERROR)
    with open(path, "rb") as f:
        raw = f.read()
    try:                                               # Ultralytics layout: 4-byte length + JSON metadata + engine
        n = int.from_bytes(raw[:4], "little")
        json.loads(raw[4:4 + n].decode())
        raw = raw[4 + n:]
    except Exception:
        pass
    eng = trt.Runtime(logger).deserialize_cuda_engine(raw)
    outs = []
    for i in range(eng.num_io_tensors):
        name = eng.get_tensor_name(i)
        if eng.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            outs.append(tuple(eng.get_tensor_shape(name)))
    return outs


def head_from_shapes(outs):
    s = outs[0] if outs else ()
    if len(s) == 3 and s[-1] == 6:
        return "o2o"
    if len(s) == 3 and s[1] == 4 + len(NAMES):
        return "dense"
    return "unknown"


class Tegra:
    """Background tegrastats sampler (100 ms)."""
    RE_IN = re.compile(r"VDD_IN (\d+)mW")
    RE_CG = re.compile(r"VDD_CPU_GPU_CV (\d+)mW")
    RE_T = re.compile(r"gpu@([\d.]+)C")

    def __enter__(self):
        self.log = HERE / "results" / "_tegra.log"
        self.p = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=open(self.log, "w"),
                                  stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
        time.sleep(0.5)
        return self

    def __exit__(self, *a):
        try:
            os.killpg(os.getpgid(self.p.pid), signal.SIGTERM)
        except Exception:
            pass
        self.p.wait(timeout=5)
        txt = self.log.read_text()
        f = lambda r: [float(x) for x in r.findall(txt)]
        self.vin, self.vcg, self.temp = f(self.RE_IN), f(self.RE_CG), f(self.RE_T)

    def mean(self, xs):
        return round(float(np.mean(xs)), 1) if xs else ""


lat_imgs = sorted((data_dir / "Valid" / "images").iterdir())[:args.lat_images]
variants_all = args.variants

for w in args.weights:
    w = Path(w).expanduser().resolve()
    is26 = getattr(YOLO(str(w)).model.model[-1], "one2one_cv2", None) is not None
    vlist = variants_all or (["fp16_e2e", "fp16_nms", "int8_e2e", "int8_nms"] if is26 else ["fp16_nms", "int8_nms"])
    for S in args.imgsz:
        for v in vlist:
            if v not in VARIANTS or (v.endswith("_e2e") and not is26):
                continue
            key = (w.stem, v, str(S))
            if key in done:
                print("skip (already in csv):", key, flush=True)
                continue
            prec, nms_arg = VARIANTS[v]
            print(f"\n===== {w.stem} | {v} | {S} =====", flush=True)
            # ---- 1. build engine (Ultralytics writes <stem>.engine next to the .pt; we move it away)
            eng = ENG_DIR / f"{w.stem}_{v}_{S}.engine"
            t0 = time.time()
            exp_kwargs = dict(format="engine", imgsz=S, batch=1, device=0, workspace=args.workspace,
                              quantize=16 if prec == "fp16" else 8, simplify=True)
            if nms_arg is not None:
                exp_kwargs["nms"] = nms_arg
            if prec == "int8":
                exp_kwargs.update(data=str(yaml_path), fraction=args.fraction)
            from ultralytics.utils import LOGGER
            msgs = []
            reuse = eng.exists()
            h = type("H", (), {"write": lambda s, m: msgs.append(m), "flush": lambda s: None})()
            import logging
            handler = logging.StreamHandler(h); LOGGER.addHandler(handler)
            try:
                f = None if reuse else YOLO(str(w)).export(**exp_kwargs)
            finally:
                LOGGER.removeHandler(handler)
            warn = " | ".join(m.strip() for m in msgs if "one-to-many" in m or "end2end" in m)[:300]
            warn = warn.encode("ascii", "ignore").decode().strip()        # drop emoji/non-ASCII (CSV-safe)
            build_s = "reused" if reuse else round(time.time() - t0, 1)
            if not reuse:
                shutil.move(str(f), eng)
            outs = engine_outputs(eng)
            head = head_from_shapes(outs)
            if reuse and nms_arg is False and head == "dense":
                warn = "NMS-free (nms=False) requested, engine contains the one-to-many (dense) head"
            print(f"engine {eng.name}: outputs {outs} -> head {head}; build {build_s}s", flush=True)
            if warn:
                print("export note:", warn, flush=True)
            # ---- 2. accuracy
            m = YOLO(str(eng), task="detect")
            r = m.val(data=str(yaml_path), imgsz=S, batch=1, device=0, plots=False, verbose=False,
                      project=str(HERE / "results" / "val"), name=eng.stem, exist_ok=True)
            # ---- 3. latency + power
            m = YOLO(str(eng), task="detect")
            for p in lat_imgs[:args.warmup]:
                m.predict(str(p), imgsz=S, device=0, verbose=False)
            pre, inf, post = [], [], []
            with Tegra() as tg:
                for p in lat_imgs:
                    res = m.predict(str(p), imgsz=S, device=0, verbose=False)[0]
                    pre.append(res.speed["preprocess"]); inf.append(res.speed["inference"]); post.append(res.speed["postprocess"])
            pre, inf, post = map(np.array, (pre, inf, post))
            tot = pre + inf + post
            vin = tg.mean(tg.vin)
            row = {"model": w.stem, "variant": v, "imgsz": S, "precision": prec, "nms_arg": str(nms_arg),
                   "head_in_engine": head, "engine_outputs": str(outs), "export_warning": warn,
                   "map50_95": round(float(r.box.map) * 100, 2), "map50": round(float(r.box.map50) * 100, 2),
                   "precision_P": round(float(r.box.mp) * 100, 2), "recall_R": round(float(r.box.mr) * 100, 2),
                   "pre_ms": round(pre.mean(), 2),
                   "inf_ms_mean": round(inf.mean(), 2), "inf_ms_p99": round(np.percentile(inf, 99), 2),
                   "post_ms_mean": round(post.mean(), 2), "post_ms_p99": round(np.percentile(post, 99), 2),
                   "total_ms_mean": round(tot.mean(), 2), "total_ms_p99": round(np.percentile(tot, 99), 2),
                   "fps_total": round(1000 / tot.mean(), 1),
                   "vdd_in_mw": vin, "vdd_cpu_gpu_cv_mw": tg.mean(tg.vcg), "gpu_temp_c": tg.mean(tg.temp),
                   "energy_mj_per_frame": round(vin * tot.mean() / 1000, 1) if vin != "" else "",
                   "power_mode": POWER_MODE, "tensorrt": trt.__version__, "ultralytics": ultralytics.__version__,
                   "torch": torch.__version__, "engine_build_s": build_s,
                   "engine_mb": round(eng.stat().st_size / 1e6, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            new = not out.exists()
            with open(out, "a", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=FIELDS)
                if new:
                    wr.writeheader()
                wr.writerow(row)
            print(f"RESULT {w.stem} {v} {S}: head={head} mAP50-95={row['map50_95']} total={row['total_ms_mean']}ms "
                  f"(inf {row['inf_ms_mean']}, post {row['post_ms_mean']}) fps={row['fps_total']} "
                  f"VDD_IN={vin}mW", flush=True)
            torch.cuda.empty_cache()

print(f"\nall done -> {out}")
