# AHED-Fracture-Detection
Attention-augmented Holistically-nested Edge Detection (AHED) for automated segmentation and quantification of fractures induced by CO2 blasting from rock images.

This repository provides the implementation used in the manuscript:

Automated segmentation and quantification of fractures induced by CO2 blasting from rock images based on deep learning.

## Overview

This repository implements a reproducible workflow for deep learning–based fracture segmentation from rock images and quantitative fracture characterization. The workflow includes:

- Automatic 8:2 training/test split of paired rock images and binary fracture masks
- Attention-augmented HED (AHED) network training with deep supervision 
- Pixel-level evaluation (accuracy, precision, recall, and F1-score) and training diagnostics export

All analyses are based on two-dimensional (2D) rock images.

## Software and Frameworks

- Deep learning framework: TensorFlow / Keras (Python 3.8+)
- Image processing: OpenCV (`opencv-python`), Pillow (`Pillow`)
- Data handling and metrics: NumPy, scikit-learn, openpyxl
- GPU support: CUDA-enabled GPU (TensorFlow detects physical GPUs automatically)

## Repository Structure

```text
.
├── AHED.py                      # Main entry point: data split, training, prediction, and evaluation
├── fracture_analysis.py         # Geometry quantification from binary masks: skeleton -> polyline -> width
├── src/
│   └── networks/
│       ├── __init__.py
│       ├── ahed.py              # AHED network architecture (attention-augmented HED)
│       └── hed.py               # Holistically-nested edge detection (HED) baseline/backbone
├── data/
│   ├── expanded_data/           # Input rock images (.jpg / .png)
│   └── expanded_gt/             # Corresponding binary fracture masks (.png / .jpg / .jpeg)
├── predictions-AHED/            # Generated automatically: predicted masks, CSV metrics, Excel loss log
├── requirements.txt
└── README.md
