# Linear Cross-Attention Guided Feature Pyramid Networks for Crowd Counting (ICASSP26)

## Introduction

Drastic scale variations and the semantic gap between features from different network depths impede crowd counting. We address this by conceptualizing these features as distinct pseudo-modalities and propose the Linear Cross-Attention Module (LCAM) to explicitly bridge their information gap. This module anchors our Linear Cross-Attention guided FPN (LCA-FPN), achieving superior multi-scale feature fusion. We further develop Visual Mamba for Crowd Counting (VMambaCC), a novel architecture leveraging LCA-FPN for feature alignment and Mamba's selective state space model to efficiently capture long-range dependencies. Extensive experiments on five challenging datasets validate our approach. VMambaCC achieves competitive performance, demonstrating substantial improvements in counting and localization, particularly in highly congested scenes.

## Key Contributions

### Linear Cross-Attention guided FPN (LCA-FPN)
- Uses LCAM as the core component
- Achieves superior multi-scale feature fusion
- Handles strong scale variations in dense scenes

### Visual Mamba for Crowd Counting (VMambaCC)
- Employs LCA-FPN for feature alignment across depths
- Leverages Mamba's selective state space model to capture long-range dependencies efficiently
- Improves both accuracy and efficiency over traditional approaches

## Datasets and Results

We conduct extensive experiments on five challenging datasets:
- SHHA
- UCF
- WHEAT
- JHU
- UCC

VMambaCC delivers competitive performance with notable gains in both counting and localization, especially under extreme crowd congestion.

## Repository Structure

```
vmamba-main/
  - configs/            # Configurations
  - crowd_datasets/     # Dataset loaders
  - models/             # Model definitions
    - vmamba.py         # Visual Mamba base model
    - VmambaCC.py       # VMambaCC model for crowd counting
    - LCAFPN.py         # LCA-FPN implementation
    - pretrain_loss.py  # Pretraining losses
  - train.py            # Training script
  - test.py             # Evaluation script
```

## Getting Started

### Installation
```bash
pip install -r requirements.txt
```

### Training
```bash
python train.py --config configs/vmamba_base_224.yaml
```

### Evaluation
```bash
python test.py --config configs/vmamba_base_224.yaml --checkpoint path/to/checkpoint
```

## Comparison Table: Transformer vs Improved LCAM

Markdown table comparing Parameters and FLOPs under different input sizes.

| Metric      | Method         | 256×16×16 | 512×16×16 | 1024×16×16 |
|-------------|----------------|-----------|-----------|------------|
| Parameters  | Transformer    | 262.40 K  | 1.05 M    | 4.20 M     |
| Parameters  | LCAM  | 11.02 K   | 38.42 K   | 142.35 K   |
| FLOPs       | Transformer    | 134.22 M  | 536.87 M  | 2.15 G     |
| FLOPs       | LCAM  | 1.86 M    | 3.74 M    | 7.61 M     |

## Qualitative Results

Sample detection/estimation result:

![Detection result](imgs/res.png)

## Citation
If you find this repository useful, please cite:

```
@article{LCA-ma,
  title={Linear Cross-Attention Guided Feature Pyramid Networks for Crowd Counting},
  author={Ma, Hao-Yuan and Zhang, Li and Shi, Shuai},
  journal={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year={2026}
}
```


