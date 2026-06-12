# Weakly Supervised Medical Image Segmentation via CAM Guided SAM

Weakly supervised abdominal organ segmentation using Swin Transformer, Grad-CAM, and SAM3. The project uses image-level supervision to produce class activation maps, converts those maps into prompts or priors, and refines the resulting regions with SAM3 to obtain higher-quality pseudo masks for medical image segmentation.

## Overview

Manual pixel-level annotation for abdominal organ segmentation is expensive, time-consuming, and highly dependent on clinical expertise. This project explores a weakly supervised pipeline where coarse image-level labels are used to guide segmentation mask generation.

The core idea is:

1. Train a Swin Transformer classifier using weak image-level labels.
2. Generate Grad-CAM heatmaps from the trained classifier.
3. Convert CAM responses into spatial cues such as points, boxes, or coarse masks.
4. Use SAM3 to refine CAM-guided regions into pseudo segmentation masks.
5. Train or evaluate a downstream segmentation model using the generated pseudo masks.

## Key Features

- Weakly supervised segmentation for abdominal medical images.
- Swin Transformer backbone for feature learning and classification.
- Grad-CAM based localization of target organs.
- CAM-guided SAM3 prompting for mask refinement.
- Pseudo-label generation pipeline for segmentation training.
- Evaluation support for segmentation metrics such as Dice score and IoU.

## Method

```text
Medical Images
      |
      v
Swin Transformer Classifier
      |
      v
Grad-CAM Heatmaps
      |
      v
CAM Post-processing
      |
      v
SAM3 Prompting / Refinement
      |
      v
Pseudo Segmentation Masks
      |
      v
Segmentation Training and Evaluation
```

## Project Structure

The repository can be organized as follows:

```text
.
+-- configs/                 # Training and inference configuration files
+-- data/                    # Dataset directory or dataset links
+-- notebooks/               # Experiments and visualization notebooks
+-- scripts/                 # Training, CAM generation, SAM refinement, evaluation
+-- src/                     # Core implementation
|   +-- models/              # Swin Transformer and segmentation models
|   +-- cam/                 # Grad-CAM generation utilities
|   +-- sam/                 # SAM3 prompting and mask refinement
|   +-- datasets/            # Dataset loaders and transforms
|   +-- utils/               # Metrics, visualization, preprocessing
+-- outputs/                 # Generated CAMs, masks, checkpoints, logs
+-- requirements.txt
+-- README.md
```

Adjust the structure above to match the actual implementation if the repository uses different file names.

## Installation

Create a virtual environment:

```bash
conda create -n cam-guided-sam python=3.10
conda activate cam-guided-sam
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Common dependencies for this type of project include:

- PyTorch
- torchvision
- timm
- opencv-python
- numpy
- pandas
- scikit-learn
- matplotlib
- tqdm
- monai
- segment-anything / SAM3-compatible package

## Dataset

Place the dataset under `data/` or update the configuration files to point to the correct dataset path.

Example layout:

```text
data/
+-- images/
|   +-- train/
|   +-- val/
|   +-- test/
+-- masks/
|   +-- val/
|   +-- test/
+-- splits/
    +-- train.txt
    +-- val.txt
    +-- test.txt
```

For weak supervision, the training stage may only require image-level labels. Pixel-level masks are usually reserved for validation and testing.

## Usage

### 1. Train the Swin Transformer classifier

```bash
python scripts/train_classifier.py --config configs/classifier.yaml
```

### 2. Generate Grad-CAM heatmaps

```bash
python scripts/generate_cam.py \
  --config configs/cam.yaml \
  --checkpoint outputs/checkpoints/classifier_best.pth
```

### 3. Generate SAM3-refined pseudo masks

```bash
python scripts/refine_with_sam.py \
  --config configs/sam_refinement.yaml \
  --cam-dir outputs/cams \
  --output-dir outputs/pseudo_masks
```

### 4. Train the segmentation model

```bash
python scripts/train_segmenter.py \
  --config configs/segmenter.yaml \
  --pseudo-mask-dir outputs/pseudo_masks
```

### 5. Evaluate segmentation performance

```bash
python scripts/evaluate.py \
  --config configs/evaluation.yaml \
  --checkpoint outputs/checkpoints/segmenter_best.pth
```

If your repository uses different script names, update the commands above before publishing.

## Evaluation Metrics

Typical metrics for abdominal organ segmentation:

- Dice Similarity Coefficient
- Intersection over Union
- Precision
- Recall
- Hausdorff Distance, if boundary quality is evaluated

Add your final quantitative results after running experiments:

| Method          | Supervision                   | Dice | IoU |
| --------------- | ----------------------------- | ---: | --: |
| Swin + Grad-CAM | Image-level                   |  TBD | TBD |
| CAM Guided SAM3 | Image-level + SAM3 refinement |  TBD | TBD |

## Results

Add qualitative examples here after generating prediction images:

```text
outputs/
+-- visualizations/
|   +-- original_image.png
|   +-- grad_cam.png
|   +-- sam3_mask.png
|   +-- final_prediction.png
```

Recommended figures:

- Original medical image
- Grad-CAM heatmap
- CAM-guided SAM3 mask
- Ground-truth mask, if available
- Final segmentation prediction

## Notes and Limitations

- CAM heatmaps may highlight only the most discriminative region instead of the full organ boundary.
- SAM3 refinement quality depends strongly on prompt quality and medical image domain shift.
- Weak labels can introduce noisy pseudo masks, especially for small organs or low-contrast boundaries.
- Quantitative claims should be reported only after evaluation on a held-out test set.

## Future Work

- Improve CAM post-processing with threshold tuning, connected components, and uncertainty filtering.
- Compare different weak supervision strategies.
- Add multi-organ and multi-label support.
- Add cross-validation for more reliable medical imaging evaluation.
- Explore domain-specific SAM adaptation or fine-tuning.

## Citation

If this project is useful for your work, please cite or acknowledge the repository:

```bibtex
@misc{cam_guided_sam_medical_segmentation,
  title  = {Weakly Supervised Medical Image Segmentation via CAM Guided SAM},
  author = {Your Name},
  year   = {2026},
  note   = {GitHub repository}
}
```

## License

Specify the license before publishing the repository. For academic projects, common choices include MIT, Apache-2.0, or a custom research-only license depending on dataset and model restrictions.

## Acknowledgements

This project builds on ideas from weakly supervised learning, Class Activation Mapping, Swin Transformer, and Segment Anything style promptable segmentation.
