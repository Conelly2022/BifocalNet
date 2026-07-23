# BifocalNet: A Hierarchical Dual-Stream Graph Network with Dynamic Attention for Fine-Grained 3D Dental Segmentation


**BifocalNet** is a hierarchical dual-stream graph network designed for high-precision 3D tooth segmentation. It innovatively fuses global macro-structural information with local micro-geometric details, significantly improving the segmentation quality of intraoral scan (IOS) data.

## Highlights

- **Bifocal Hybrid-Stream Module**: A global stream (Dilated Graph Convolution) explicitly guides the local stream (Topologically-Guided ScoreNet), enabling deep interaction between multi-scale contexts.
- **Hierarchical Attention Refinement Head (HARH)** + **Laplacian Consistency Regularization**: Produces sharper boundaries and smoother surfaces.
- **State-of-the-art on 3D-IOSSeg** public benchmark: **OA 95.87%**, **mIoU 92.35%**, **Dice 95.07%**.
- Outperforms HiCA, TSGCNet, and other leading methods on private clinical datasets.
- Full PyTorch implementation, supports `.ply` format dental mesh data, ready to use out of the box.

## Table of Contents

- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Data Preprocessing](#data-preprocessing)
- [Training](#training)
- [Inference](#inference)
- [Model Architecture](#model-architecture)
- [Evaluation Metrics](#evaluation-metrics)

## Project Structure

```
BifocalNet/
├── Bifocal.py           # Core model: BifocalNet + dilated conv + HARH
├── blocks.py            # KPConv-based building blocks
├── train.py             # Training script with SmoothnessLoss
├── pred.py              # Inference & evaluation script
├── dataloader.py        # Dataset loader for .ply dental meshes
├── process_data.py      # Preprocessing: .ply → .pt with normalization
├── utils.py             # Evaluation utilities (IoU, Dice, per-sample metrics)
├── PAConv_util.py       # PAConv-style ScoreNet & graph feature helpers
├── cuda_lib/            # CUDA-accelerated DGCNN assemble ops
├── kernels/             # Kernel point definitions & I/O utilities
├── requirement.txt      # Python dependencies
└── README.md
```

## Installation

```bash
conda create -n bifocalnet python=3.11
conda activate bifocalnet
pip install -r requirement.txt
```

Additional dependencies (ensure they are installed):
```bash
pip install trimesh tensorboardX scipy
```

## Dataset Preparation

The 3D-IOSSeg dataset can be obtained at: https://reurl.cc/0vjLXY

Organize the data as follows:

```
data/
├── train/      # Training .ply files (colored/facial meshes)
├── test/       # Testing .ply files
```

Each `.ply` file should be a triangle mesh with per-face RGB labels encoding tooth categories.

## Data Preprocessing

Before training, preprocess the raw `.ply` files into normalized `.pt` tensors:

```bash
python process_data.py
```

This script:
1. Reads each `.ply` mesh and extracts per-face features (24-dimensional: 3 vertex coordinates + center + 3 vertex normals + face normal).
2. Centers the mesh at the origin and applies Z-score/Mix-Max normalization.
3. Generates boundary labels from face adjacency for boundary-aware learning.
4. Saves `{name}_features.pt`, `{name}_region_labels.pt`, and `{name}_boundary_labels.pt` to `data/processed/`.

## Training

```bash
python train.py
```

Key training configurations (editable in `train.py`):
| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` | 2 | Batch size per GPU |
| `k` | 24 | Number of nearest neighbors |
| `lr` | 1e-3 | Initial learning rate (Adam) |
| `step_size` | 20 | LR scheduler decay step (gamma=0.5) |
| `epochs` | 200 | Total training epochs |
| `smooth_weight` | 0.1 | Laplacian consistency regularization weight |

**Loss functions:**
- **NLLLoss**: Main cross-entropy segmentation loss.
- **SmoothnessLoss**: Laplacian consistency regularization encouraging logit smoothness in KNN neighborhoods.

Training logs, checkpoints, and TensorBoard events are saved under `experiment/maiqi/`.

## Inference

```bash
python pred.py
```

Update `MODEL_PATH` in `pred.py` to point to your trained checkpoint. The script outputs:
- Overall mean IoU (mIoU)
- Overall mean Dice (mDice)
- Overall average accuracy
- Per-sample per-tooth metrics

## Model Architecture

BifocalNet consists of three key components:

### 1. Spatial Transformer Networks (STNkd)
Two T-Nets independently align the input coordinate (12-dim) and normal (12-dim) features before fusion.

### 2. Bifocal Hybrid-Stream Module
Three cascaded dual-stream blocks, each containing:
- **Global Stream (Dilated Edge Graph Convolution)**: Uses dilated KNN + FPS to capture large-scale contextual information with `local_global` edge functions.
- **Local Stream (Topologically-Guided ScoreNet)**: PAConv-style dynamic kernel assembly guided by topological scores, processing fine-grained geometric details.
- **Fusion MLP**: Concatenates both streams and projects to higher dimensions.

### 3. Hierarchical Attention Refinement Head (HARH)
- Aggregates a 4-level feature pyramid (64, 128, 256, 512 channels).
- Generates level-wise attention weights conditioned on coarse logits and pyramid features.
- Applies a correction vector to refine coarse predictions into sharp, accurate segmentation.

| Input | Output |
|-------|--------|
| `(B, 24, N)` face features | `(B, N, C)` log-softmax scores |

## Evaluation Metrics

The model is evaluated using standard semantic segmentation metrics:

| Metric | Formula | Description |
|--------|---------|-------------|
| **Overall Accuracy (OA)** | `correct / total` | Percentage of correctly classified faces |
| **mIoU** | `mean(IoU per class)` | Average intersection-over-union across all tooth classes |
| **mDice** | `mean(Dice per class)` | Average Dice coefficient across all tooth classes |

Per-sample and per-class breakdowns are reported during evaluation.

