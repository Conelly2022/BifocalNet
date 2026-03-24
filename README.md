# BifocalNet: A Hierarchical Dual-Stream Graph Network with Dynamic Attention for Fine-Grained 3D Dental Segmentation


**BifocalNet** 是一个专为高精度 3D 牙齿分割设计的层次双流图网络，创新性地融合全局宏观结构与局部微观几何细节，显著提升口内扫描（IOS）数据的分割质量。

## ✨ Highlights
- 提出 **Bifocal Hybrid-Stream Module**：全局流（Dilated Graph Convolution）显式指导局部流（Topologically-Guided ScoreNet），实现深度交互。
- 创新 **Hierarchical Attention Refinement Head (HARH)** + **Laplacian Consistency Regularization**，边界更锐利、表面更光滑。
- 在 **3D-IOSSeg 公开数据集** 上取得 SOTA：**OA 95.87%**，**mIoU 92.35%**，**Dice 95.07%**。
- 同时在私有临床数据集上大幅超越 HiCA、TSGCNet 等主流方法。
- 完整 PyTorch 实现，支持 .ply 格式牙齿网格数据，开箱即用。

## 📋 Table of Contents
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Inference](#inference)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

## Installation

```bash
conda create -n bifocalnet python=3.11
conda activate bifocalnet
pip install -r requirement.txt
```

## Dataset Preparation
The 3D-IOSSeg dataset we proposed can be obtained at the following link: https://reurl.cc/0vjLXY
data/
├── train/      # train.ply files
├── test/       # test.ply files

##  Training

```
python train.py
```

##  Inference

```
python pred.py
```

