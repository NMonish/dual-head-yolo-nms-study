# Result files

| File | Contents | Written by |
|---|---|---|
| `heads_visdrone.jsonl`, `heads_uavdt.jsonl` | One line per checkpoint, image set and input size: AP (all, per class) and counts of detections and true positives at thresholds 0.01–0.99, for every head, class-selection rule and detection limit | `evaluation/heads_eval_gpu.py` |
| `per_seed_perclass.csv` | AP by object size, four training runs, 640 px (`o2m` = NMS head, `o2o` = NMS-free head) | `evaluation/object_size_ap.py` |
| `nms_settings_check_640.csv` | AP with other NMS settings and with detections in ignored regions excluded (seed 0) | `evaluation/nms_settings_check.py` |
| `fig3_boxes.npz`, `fig6_maps.npz`, `../figdata/dets.json` | Boxes and score maps for the example photos | `evaluation/make_fig3_data.py`, `make_fig6_data.py`, `make_fig7_data.py` |
| `results_final/timing.csv`, `setup.json`, `int8_accuracy.csv`, `calib_images.txt` | Main Jetson session: five repeats, board state, AP of the INT8 engines, names of the 300 calibration images | `jetson/jetson_final_run.py` |
| `timing_tuned.csv`, `setup_tuned.json` | Second Jetson session: threshold 0.25 and tuned thresholds | `jetson/jetson_tuned_run.py` |
| `jetson_bench_vd10.csv` | AP of the FP16 engines. Its timing columns and INT8 rows come from an earlier session and are not used in the paper | `jetson/jetson_bench.py` |
| `ground_truth_sha256.json` | Check values used by `evaluation/restore_labels.py` | – |

All other files here are outputs of the scripts in `analysis/` and `plotting/`; `run_all.py` writes them again.

Names: `y26n`, `y10n`, `y11n` = YOLO26n, YOLOv10n, YOLO11n. `nms` = NMS head, `nmsfree` = NMS-free head, `nmsfree_clean` or `copies_removed` = NMS-free head with duplicate suppression. `Valid` is the VisDrone validation set, or the UAVDT test set. `i960` = trained at 960 px. In `yolo26n_vd10_i960_s1-3` and `yolo11n_vd10_i960_s1-2` the number after the hyphen only means that the run was started again; the seed is 1 and all 100 epochs are complete.
