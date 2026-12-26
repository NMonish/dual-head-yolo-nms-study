"""Run every analysis and draw every figure of the paper from the shared result files. CPU only; no model is run.
First unpack detections.zip into this folder and run evaluation/restore_labels.py (see README).
usage: python run_all.py VisDrone2019-DET-val.zip"""
import subprocess, sys, time
from pathlib import Path

if len(sys.argv) != 2: sys.exit(__doc__)
ROOT = Path(__file__).resolve().parent; (ROOT / "figures").mkdir(exist_ok=True); VAL = str(Path(sys.argv[1]).resolve())
STEPS = [("analysis/why_gap_all_runs.py",), ("analysis/limit_and_f1_recovery.py",), ("analysis/engine_accuracy.py",), ("analysis/ablation_and_tuned.py",), ("analysis/suppression_iou_check.py",),
         ("analysis/threshold_test_check.py",), ("analysis/analyse_head_gap.py",), ("analysis/size_gap_seed0.py",), ("plotting/fig1_architecture.py",), ("plotting/fig2_training.py",),
         ("plotting/fig3_output_paths.py",), ("plotting/fig4_jetson_pipeline.py",), ("plotting/fig5_accuracy_gap.py",), ("plotting/fig6_score_maps.py",), ("plotting/fig7_detections.py",),
         ("plotting/fig8_threshold.py",), ("plotting/fig9_jetson.py",), ("plotting/fig10_day_dusk_night.py", VAL), ("plotting/fig11_failures.py",), ("plotting/fig12_guide.py",), ("analysis/tables.py",)]
bad = []
for s, *a in STEPS:
    t = time.time(); p = subprocess.run([sys.executable, str(ROOT / s), *a], cwd=ROOT, capture_output=True, text=True)
    print(f"{'ok    ' if p.returncode == 0 else 'FAILED'} {s}  ({time.time() - t:.0f} s)", flush=True)
    if p.returncode: bad.append(s); print(p.stderr[-800:])
sys.exit(f"{len(bad)} step(s) failed: {', '.join(bad)}" if bad else 0)
