# Lightweight-DSGG-Conflict

Real-time violence and conflict detection using a lightweight adaptation of the **OED** (CVPR 2024) Dynamic Scene Graph Generation architecture.

## Repository Structure
- `Phase-1/` — Diagnostic baseline using **PredCLS**, pre-detected bounding boxes, and a **ResNet-50** backbone (`predcls_baseline.ipynb`).
- `Phase-2/` — Lightweight real-time pipeline using **SGDET** from scratch, a pruned **MobileNetV3-Large** backbone, $Q=64$ queries, Stage-2 Temporal PRM, and ONNX export (`oed_mobile.onnx`).

## Conflict & Scene Graph Context
- **Target Conflict Classes:** `abuse`, `Hitting`, `hair pulling`, and `Dragging`.
- **Scene Graph Formulation:** Models human subject/object interactions with spatial contact relationships on top of Action Genome style annotations.

## Attribution
Adapted from the official **OED** implementation (`guanw-pku/OED`, CVPR 2024). Please refer to the original repository for upstream architecture and license details.
