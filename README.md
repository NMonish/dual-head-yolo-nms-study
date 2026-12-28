# NMS-Free Versus NMS-Based Inference in Dual-Head YOLO Models

Code, results and trained weights for the paper **"NMS-Free Versus NMS-Based Inference in Dual-Head YOLO Models: Accuracy, Latency and Energy Trade-offs for Aerial Object Detection on an Edge Device"** by Monish Sai Krishna Namana and B. Udaya Kumar (GITAM, Visakhapatnam, India).

YOLO26 and YOLOv10 are trained with two heads: one needs non-maximum suppression (NMS), the other does not. We compare both heads **of the same trained checkpoint** on drone images (VisDrone, UAVDT) and measure their latency and energy on an NVIDIA Jetson Orin Nano Super.

## Main results

| VisDrone, 640 px | NMS head, AP (val) | NMS-free head, AP (val) | F1 gap closed by duplicate suppression (test-dev) |
|---|---|---|---|
| YOLO26n | 18.28 | 17.69 | 77% |
| YOLO26s | 22.59 | 21.96 | 78% |
| YOLOv10n | 18.53 | 18.12 | 75% |

- The NMS head has the higher AP in all 112 paired VisDrone comparisons. Different class-selection rules for the two heads can reverse this.
- With compiled NMS, the NMS-free head saves 7–12% latency and 5–9% energy per image on the Jetson. Against NMS written in Python it is about 5.6 times faster at 640 pixels and 4.3 times at 960 pixels.

## Folders

| Folder | Contents |
|---|---|
| `training/`, `configs/` | Data preparation and training |
| `evaluation/` | Scripts that run the models and save detections or AP |
| `jetson/` | TensorRT export, latency and energy measurement |
| `analysis/` | Statistics and tables from the saved results |
| `plotting/` | One script per figure |
| `data/`, `figdata/`, `jetson_figs/` | Result files ([description](data/README.md)) and board photos |
| `training_logs/` | Ultralytics arguments and per-epoch results of all 33 training runs |

**Files in the Release** (too large for the repository): `detections.zip` (saved detections and per-image times), `weights_visdrone.zip` and `weights_uavdt.zip` (best and final checkpoint of every run), `SHA256SUMS.txt`.

## 1. Reproduce the tables and figures (CPU, no model needed)

```bash
pip install -r requirements.txt
unzip detections.zip                       # from the Release, inside this folder
python evaluation/restore_labels.py VisDrone2019-DET-val.zip VisDrone2019-DET-test-dev.zip
python run_all.py VisDrone2019-DET-val.zip
```

This takes about 15 minutes on a laptop. The figures are written to `figures/` and the tables to `results/tables/`. The images and annotations of VisDrone are not included here. `restore_labels.py` takes them from your own download of the [official data set](https://github.com/VisDrone/VisDrone-Dataset) and checks that they match the files used in the paper.

| Paper | Script |
|---|---|
| Tables 4, 5 and the 112 comparisons | `analysis/tables.py` |
| Table 6 | `analysis/why_gap_all_runs.py` |
| Table 7, limit of 500 detections (5.5) | `analysis/limit_and_f1_recovery.py` |
| Tables 8, 9 | `plotting/fig9_jetson.py`, `analysis/engine_accuracy.py` |
| Table 10, tuned thresholds (6.4) | `analysis/ablation_and_tuned.py` |
| Suppression IoU (5.3) | `analysis/suppression_iou_check.py` |
| Object classes and equal object weights (5.4) | `analysis/analyse_head_gap.py`, `analysis/why_gap_all_runs.py` |
| Object size (5.4) | `data/per_seed_perclass.csv`; seed-0 check in `analysis/size_gap_seed0.py` |
| Figures 1–12 | `plotting/fig1_*.py` to `plotting/fig12_*.py` |

Tables 1–3 are descriptive; the counts in Table 2 are printed by the two data preparation scripts.

## 2. Evaluate the weights (GPU)

```bash
unzip weights_visdrone.zip && unzip weights_uavdt.zip      # creates runs/visdrone/<run>/weights/best.pt and last.pt
python training/prep_visdrone10.py FOLDER_WITH_THE_THREE_ZIPS datasets/VisDrone10
python training/prep_uavdt.py FOLDER_WITH_THE_TWO_ZIPS datasets/UAVDT
python evaluation/heads_eval_gpu.py visdrone
python evaluation/heads_eval_gpu.py uavdt
```

Results are written to `heads_eval/`. Do not fuse the models before the comparison: fusing removes the NMS head.

UAVDT has no separate validation set, so its `best.pt` files were selected on the test images. The paper therefore bases its UAVDT conclusions on `last.pt`.

## 3. Train

```bash
python training/train.py --model yolo26n.pt --data configs/visdrone10.yaml --seeds 0 1 2 3
```

Set the data path in the YAML file first. The other runs are listed at the top of `training/train.py`. Training used NVIDIA A100 GPUs.

## 4. Jetson

Tested on a Jetson Orin Nano Super with JetPack 6.2.1, TensorRT 10.3, PyTorch 2.5.0 (NVIDIA build) and Ultralytics 8.4.226, in 15 W mode. Copy the scripts in `jetson/` to the board, with the seed-0 `best.pt` files as `weights/y26n_vd10.pt`, `weights/y10n_vd10.pt` and `weights/y11n_vd10.pt`, the validation images and labels in `data10/Valid/`, and `VisDrone2019-DET-train.zip` for INT8 calibration.

```bash
python jetson_bench.py --data data10 --weights weights/y26n_vd10.pt weights/y10n_vd10.pt weights/y11n_vd10.pt --variants fp16_e2e fp16_nms   # FP16 engines and AP
sudo jetson_clocks
python jetson_final_run.py      # INT8 engines, saved detections, timing of Table 8
python jetson_tuned_run.py      # timing at tuned thresholds
```

With TensorRT 10.3 an INT8 engine of the NMS-free head cannot be built; Ultralytics then uses the NMS head instead.

## Licence

The code and the trained weights are released under [AGPL-3.0](LICENSE), the licence of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), on which they are based. VisDrone and UAVDT belong to their owners; please follow their terms.

## Citation and contact

Please cite the paper; the reference will be added after publication. Contact: Monish Sai Krishna N, mnamana@gitam.in.
