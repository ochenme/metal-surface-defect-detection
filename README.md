# Metal Surface Defect Detection (Faster R-CNN + EfficientNet-B3)

Object detection for six classes of hot-rolled steel surface defects: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches` (the NEU-DET classes).

Originally my individual final project for the Machine Learning course at National Yang Ming Chiao Tung University (spring 2025), evaluated on a private Kaggle leaderboard, where it was selected as a Best Project.

## Approach

- **Detector:** torchvision Faster R-CNN.
- **Backbone:** ImageNet-pretrained EfficientNet-B3 feature extractor (1536 channels, single feature map) in place of the default ResNet-50 FPN.
- **Anchors:** custom `AnchorGenerator` with sizes 32–512 and aspect ratios 0.5 / 1 / 2 to cover thin scratches as well as large patches.
- **Training:** AdamW (lr 1e-4) with cosine annealing, batch size 4, photometric augmentation (color jitter); the checkpoint with the lowest training loss is kept.
- **Validation split (course version):** the 360 training images most similar (by MSE) to the test images were held out as a validation set.

In the course experiments, the Kaggle baseline reached about 0.55 mAP before these changes.

## Usage

```bash
pip install -r requirements.txt
python train.py --data-root /path/to/Dataset --epochs 30
```

`--data-root` must contain `train_images/` + `train_annotations/` (Pascal VOC XML, same file stems) and `validation_images/` (unlabeled). The script writes `best_model.pth` and a Kaggle-style `submission.csv` (`ID, label, cf, xmin, ymin, xmax, ymax`, with space-separated values per box). The course dataset is not redistributed here.

## Changes from the course submission

- **Class indices start at 1.** torchvision reserves label 0 for background; the course code mapped `crazing` to 0, so that class was effectively treated as background.
- **Removed horizontal flip.** It flipped images without flipping their boxes.
- Turned the Colab notebook into a command-line script.

These fixes were checked with an end-to-end smoke test on synthetic images (training, checkpointing, inference and CSV export). The full model has not been retrained on NEU-DET since, so no new mAP is reported.

## License

[MIT](LICENSE)
