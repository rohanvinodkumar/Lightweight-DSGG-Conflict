# Phase-1: PredCLS Diagnostic Baseline

## Credits & Reference Links
- **Original Paper:** *OED: Towards One-stage End-to-End Dynamic Scene Graph Generation* (CVPR 2024) by **Guan Wang, Zhimin Li, Qingchao Chen, and Yang Liu** — [CVPR 2024 Open Access Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_OED_Towards_One-stage_End-to-End_Dynamic_Scene_Graph_Generation_CVPR_2024_paper.html)
- **Official Codebase:** [`guanw-pku/OED`](https://github.com/guanw-pku/OED) by Guan Wang and collaborators

## Introduction: Project, Paper & Why Phase-1
Conventional Dynamic Scene Graph Generation (DSGG) pipelines in video often split visual relationship understanding across separate stages—such as object detection, temporal association, and multi-relation classification—which can be optimized independently and lead to sub-optimal end-to-end behavior. In **OED** (*Towards One-stage End-to-End Dynamic Scene Graph Generation*, CVPR 2024), Guan Wang et al. formulate DSGG as a unified one-stage set-prediction problem using pair-wise subject-object representations and temporal refinement to generate `<subject, predicate, object>` triplets on benchmarks like Action Genome.

In our broader project (`Lightweight-DSGG-Conflict`), we adapt OED toward real-time violence and conflict detection (`abuse`, `Hitting`, `hair pulling`, `Dragging`). **Phase-1** is our controlled diagnostic baseline: before optimizing for lightweight edge inference in Phase-2, we used **Predicate Classification (PredCLS)** with a **ResNet-50** backbone to validate our conflict dataset pipeline, Action Genome label/predicate mappings, OED annotation preprocessor compatibility, 15-epoch training stability, and test-split evaluation.

## What We Built & Adapted in Phase-1
- **Conflict-to-Action Genome Mapping:** Filtered source clips to four conflict folders (`abuse`, `Hitting`, `hair pulling`, `Dragging`) and mapped each action onto Action Genome relationship categories (`36` object classes, `3` attention classes, `6` spatial classes, and `17` contacting classes) along with spatial geometry rules (`above`, `beneath`, `on_the_side_of`, `in_front_of`).
- **Automated Frame & Human Proposal Pipeline:** Extracted frames at `2` FPS via `ffmpeg` (or symlinked existing frame directories), ran `yolov8n.pt` to detect subject and interacting person bounding boxes, added a fallback box when a second person is occluded, and generated an `80/20` video-level train/test split (`seed=42`).
- **OED Preprocessor & Runtime Compatibility Fixes:** Normalized relationship labels back to string representations for `datasets/prep_annotation.py`, compiled `ag_train_coco_style.json` and `ag_test_coco_style.json`, patched box-area computation in `models/cdn_single_xcls.py`, configured CUDA NVRTC paths, and patched `torch.load` (`weights_only=False`) in `main.py` for PyTorch 2.6+ checkpoint evaluation.

## Prerequisites & Expected Paths
- **Environment:** GPU-enabled Colab/Jupyter runtime with `ffmpeg` installed and [`guanw-pku/OED`](https://github.com/guanw-pku/OED) cloned at `/content/OED`.
- **Input Dataset:** Videos or pre-extracted frame folders under `/content/drive/MyDrive/computer vision/dataset/<action>/` for `abuse`, `Hitting`, `hair pulling`, and `Dragging`.
- **Working & Backup Paths:**
  - Sampled 2 FPS frames: `/content/frames/`
  - Generated pickles, split manifests, and COCO JSONs: `/content/annotations/` and `/content/data/action-genome/annotations/`
  - Google Drive annotation backup: `/content/drive/MyDrive/computer vision/annotations_backup/`
  - Training checkpoints & logs: `/content/drive/MyDrive/computer vision/oed_15epochs/`

## How to Run (Step-by-Step)
Run the cells in `Phase-1/predcls_baseline.ipynb` sequentially:

1. **Install Detection Dependency**
   - Installs `ultralytics` so `yolov8n.pt` can detect human bounding boxes (`class == 0`, confidence `>= 0.50`).

2. **Extract Frames, Detect Humans & Build Annotations**
   - Extracts video files at `2` FPS (`-r 2 -q:v 3`) via `ffmpeg` into `/content/frames/` (or symlinks frame folders).
   - Detects human boxes with `yolov8n.pt`, computes spatial relationships, applies a fallback target box if needed, splits videos `80/20` into `train.csv` and `test.csv` (`seed=42`), and saves `person_bbox.pkl`, `object_bbox_and_relationship.pkl`, and `frame_list.txt` in `/content/annotations/`.

3. **Normalize Predicates & Compile COCO JSONs**
   - Restores string class/relationship labels in `object_bbox_and_relationship.pkl`, runs `python datasets/prep_annotation.py` in `/content/OED`, standardizes `ag_train_coco_style.json` and `ag_test_coco_style.json`, and mirrors backups to Google Drive.

4. **Download Weights, Embeddings & Apply Compatibility Patches**
   - Downloads base DETR-R50 weights to `exps/params/detr/detr-r50-pre-2stage_e29.pth` and GloVe 6B 200d embeddings to `data/glove.6B/glove.6B.200d`.
   - Patches box area calculation in `models/cdn_single_xcls.py` and updates CUDA library paths (`LD_LIBRARY_PATH` and `ldconfig`).

5. **Train the PredCLS Baseline (15 Epochs)**
   - Runs `torchrun` on `main.py` with `--backbone resnet50 --num_queries 100 --dec_layers_hopd 3 --dec_layers_interaction 3 --batch_size 2 --epochs 15 --lr_drop 10 --dsgg_task predcls` and writes checkpoints to `/content/drive/MyDrive/computer vision/oed_15epochs`.

6. **Evaluate on the Test Split**
   - Patches `torch.load` in `/content/OED/main.py` to use `weights_only=False` for PyTorch 2.6+ compatibility.
   - Executes `main.py` with `--eval` and `--resume` pointing to `checkpoint_last.pth`.

## Things to Watch Out For
- **Exact Folder Names:** Keep folder names under `DATASET_ROOT` matching `abuse`, `Hitting`, `hair pulling`, and `Dragging`.
- **PyTorch 2.6+ Checkpoints:** Make sure the `weights_only=False` patch runs before `--eval` when loading saved checkpoints.
- **Notebook Hygiene:** Clear cell outputs before committing `.ipynb` updates so verbose training/test logs do not bloat the repository.
