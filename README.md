# GCB-Net

Official PyTorch implementation of:

> **Generating crisp boundaries using multi-scale features and mixed loss function**
>
> [Changsong Liu](https://scholar.google.com/citations?user=lN1MQt0AAAAJ&hl=zh-CN), Wei Zhang, Yanyan Liu, Yuming Li, Rudong Jing
>
> *Applied Intelligence*, 2024, 54: 10731–10747. https://doi.org/10.1007/s10489-024-05784-5

## Introduction

CNN-based edge detectors tend to produce blurred edge maps with thick and noisy boundaries. GCB-Net adopts a simple yet effective fully convolutional U-shape encoder-decoder architecture:

- **Encoder**: VGG-16 (with BN) pre-trained on ImageNet.
- **Decoder**: a feature enhancement module (FEM) and a feature fusion module (FFM) that enhance and integrate hierarchical features from various layers.
- **Mixed loss**: an improved Tversky loss fused with cross-entropy, which guides the network to generate high-quality and crisp edge maps without postprocessing (NMS or morphological thinning).

### Results

| Dataset | ODS F-score |
|---|---|
| BSDS500 | 0.824 |
| NYUD-V2 | 0.766 |

## Requirements

- Python 3.8+
- PyTorch >= 1.10, torchvision >= 0.11
- CUDA-capable GPU

```bash
pip install -r requirements.txt
```

## Data preparation

### BSDS500

Augment BSDS500 following the paper: random scaling (0.7–1.3), rotation (every 15° from 0° to 345°) and flipping, which expands the 200 training images to 28,800 images. Organize the folder as:

```
data/BSDS500_flipped_rotated/
├── image-train.lst          # one pair per line: "images/train/xxx.jpg labels/train/xxx.png"
└── images/
    └── test/
        ├── 100007.jpg
        ├── ...
```

The labels for training are binary edge maps (0/255 grayscale images). Test images are the standard 200 BSDS500 test images (481×481).

### NYUD-V2

```
data/NYUD/
├── image-train.lst          # RGB pairs
├── hha-train.lst            # HHA pairs (optional)
├── images/test/*.png        # RGB test images
└── hha/test/*.png           # HHA test images (optional)
```

The RGB model and the HHA model are trained separately; the final prediction is the average of the two.

## Training

```bash
bash train.sh
```

Key hyperparameters (paper §4.1): mini-batch size 8, initial learning rate 1e-4, learning rate decayed by 0.1 every 5 epochs, weight decay 5e-4, 40 epochs, Adam optimizer.

## Testing

```bash
bash test.sh    # multi-scale testing (0.5x, 1x, 2x pyramid)
```

Predictions are saved as `.png` images and `.mat` files. The `.mat` files can be evaluated with the standard [BSDS500 benchmark code](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) to compute ODS/OIS/AP F-scores. For "correct" boundaries, apply the standard postprocessing (NMS + morphological thinning) before evaluation; for "crisp" boundaries, evaluate the raw predictions directly.

## Citation

If you find this code useful for your research, please cite:

```bibtex
@article{liu2024generating,
  title   = {Generating crisp boundaries using multi-scale features and mixed loss function},
  author  = {Liu, Changsong and Zhang, Wei and Liu, Yanyan and Li, Yuming and Jing, Rudong},
  journal = {Applied Intelligence},
  volume  = {54},
  pages   = {10731--10747},
  year    = {2024},
  doi     = {10.1007/s10489-024-05784-5}
}
```

## License

This project is released under the [MIT License](LICENSE).
