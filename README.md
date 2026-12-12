# Phase-1: PredCLS Diagnostic Baseline

Proof-of-concept baseline for violence and conflict detection adapted from the CVPR 2024 **OED** (`guanw-pku/OED`) Dynamic Scene Graph Generation codebase using **PredCLS** (Predicate Classification) with a **ResNet-50** backbone on Google Colab/Jupyter.

## What Phase-1 Covers
- **Target Conflict Classes:** `abuse`, `Hitting`, `hair pulling`, and `Dragging`.
- **Scene Graph Schema:** Maps conflict actions onto Action Genome relationship categories (`36` object classes, `3` attention classes, `6` spatial classes, and `17` contacting classes) using spatial geometry helpers and action-to-predicate mappings.
- **Model Configuration:** `predcls` task, `resnet50` backbone, `100` queries, `3` HOPD decoder layers, `3` interaction decoder layers, `batch_size=2`, `epochs=15`, `lr_drop=10`, and `seed=42`.

## Prerequisites & Expected Paths
- **Environment:** GPU-enabled Colab/Jupyter runtime with `ffmpeg` available on the system and the `guanw-pku/OED` repository cloned at `/content/OED`.
- **Input Dataset:** Raw video clips or pre-extracted frame folders organized under `/content/drive/MyDrive/computer vision/dataset/<action>/` for the four target action folders (`abuse`, `Hitting`, `hair pulling`, `Dragging`).
- **Working & Backup Paths:**
  - Extracted 2 FPS frames: `/content/frames/`
  - Generated pickles, split CSVs, and COCO JSONs: `/content/annotations/` and `/content/data/action-genome/annotations/`
  - Drive annotation backup: `/content/drive/MyDrive/computer vision/annotations_backup/`
  - Training output & checkpoints: `/content/drive/MyDrive/computer vision/oed_15epochs/`

## How to Run (Step-by-Step)
Follow the cells in `Phase-1/predcls_baseline.ipynb` in order:

1. **Install Detection Dependency**
   - Installs `ultralytics` so `yolov8n.pt` can detect human bounding boxes (`class == 0`, confidence `>= 0.50`) across extracted frames.

2. **Extract Frames, Detect Humans & Build Annotations**
   - Extracts video files at `2` FPS (`-r 2 -q:v 3`) via `ffmpeg` into `/content/frames/` (or symlinks existing frame folders).
   - Runs `yolov8n.pt` to get subject and interacting human boxes, computes spatial relations (`above`, `beneath`, `on_the_side_of`, `in_front_of`), assigns a fallback target box if a second person is occluded, and performs an `80/20` video-level train/test split (`seed=42`).
   - Writes `person_bbox.pkl`, `object_bbox_and_relationship.pkl`, `frame_list.txt`, `train.csv`, and `test.csv` to `/content/annotations/`.

3. **Normalize Predicates & Compile COCO JSONs**
   - Converts integer class/relationship IDs in `object_bbox_and_relationship.pkl` back to string labels expected by OED's annotation preprocessor.
   - Runs `python datasets/prep_annotation.py` inside `/content/OED`, copies `*_with_one_frame.json` to `ag_train_coco_style.json` and `ag_test_coco_style.json`, and mirrors backups to Google Drive.

4. **Download Weights, Embeddings & Apply Compatibility Patches**
   - Downloads base DETR-R50 weights to `exps/params/detr/detr-r50-pre-2stage_e29.pth` and GloVe 6B 200d embeddings to `data/glove.6B/glove.6B.200d`.
   - Patches box area computation in `models/cdn_single_xcls.py` and configures CUDA NVRTC library paths (`LD_LIBRARY_PATH` + `ldconfig`).

5. **Train the PredCLS Baseline (15 Epochs)**
   - Launches single-process distributed training via `torchrun` on `main.py` with `--backbone resnet50 --num_queries 100 --dec_layers_hopd 3 --dec_layers_interaction 3 --batch_size 2 --epochs 15 --lr_drop 10 --dsgg_task predcls` and saves checkpoints to `/content/drive/MyDrive/computer vision/oed_15epochs`.

6. **Evaluate on the Test Split**
   - Patches `torch.load` in `/content/OED/main.py` to pass `weights_only=False` for PyTorch 2.6+ compatibility when loading full checkpoint dictionaries.
   - Runs `main.py` with `--eval` and `--resume` pointing to `checkpoint_last.pth` on the test split.

## Things to Watch Out For
- **Action Folder Casing:** The script looks for exact folder names under `DATASET_ROOT`: `abuse`, `Hitting`, `hair pulling`, and `Dragging`.
- **PyTorch 2.6+ Checkpoint Loading:** If resuming or evaluating checkpoints fails with `WeightsUnpickler` errors, ensure the `weights_only=False` patch in Step 6 has been applied before running `--eval`.
- **Clean Before Committing:** Clear cell outputs before committing notebook changes so large `torchrun` training logs don't bloat Git history.
