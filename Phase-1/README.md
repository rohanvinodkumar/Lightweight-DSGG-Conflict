# Phase-1: PredCLS Diagnostic Baseline

Proof-of-concept baseline for real-time violence and conflict detection adapted from the CVPR 2024 **Open-Vocabulary / Action Genome Scene Graph Detection (OED)** pipeline (`guanw-pku/OED`) using **Predicate Classification (PredCLS)** and a **ResNet-50** backbone.

## Overview
- **Task:** `predcls` with `100` queries, `3` HOPD decoder layers, and `3` interaction decoder layers over `15` epochs (`batch_size=2`, `lr=1e-4`, `lr_drop=10`).
- **Target Conflict Classes:** `abuse`, `Hitting`, `hair pulling`, and `Dragging`, mapped onto Action Genome object (`36` classes), attention (`3`), spatial (`6`), and contacting (`17`) relationships.
- **Data Pipeline:** Extracts frames at 2 FPS via `ffmpeg`, detects human subjects/targets with `yolov8n.pt`, splits videos 80/20 into train/test manifests (`train.csv` / `test.csv`), normalizes relationship labels, and compiles COCO-style JSON annotations (`ag_train_coco_style.json`, `ag_test_coco_style.json`).
- **Setup & Evaluation:** Downloads DETR-R50 (`detr-r50-pre-2stage_e29.pth`) and GloVe 200d embeddings, patches box area calculation in `models/cdn_single_xcls.py`, patches `torch.load` (`weights_only=False`) in `main.py` for PyTorch 2.6+ checkpoints, trains `oed_15epochs`, and evaluates `checkpoint_last.pth` with `--eval`.

## Notebook
- `predcls_baseline.ipynb` — End-to-end Colab/Jupyter workflow covering dataset preparation, weight/embedding setup, 15-epoch ResNet-50 PredCLS training, and test-split evaluation.

## Attribution
Adapted from the official **OED** codebase (`guanw-pku/OED`) and Action Genome annotation conventions.
