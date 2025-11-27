# 🌄 Landscape Geometry Optimization

This project explores how neural network loss surfaces behave during training — focusing on the connection between **loss geometry**, **optimization dynamics**, and **generalization ability**.

---

## 📌 What’s Inside

This repository contains a full workflow to train models and analyze their surrounding loss landscape.  
It includes tools for:

- **Model architectures**
  - `src/models/models.py`
  - Includes a lightweight MLP and a compact ResNet-20 variant

- **Training utilities**
  - `src/training/trainer.py`
  - SGD-based training loop with checkpoint saving and evaluation

- **Landscape analysis**
  - Hessian computation using power iteration
  - 1D loss interpolation along random directions
  - 2D loss contour visualizations for local geometry

- **Experiment runner**
  - `experiments/train_and_analyze.py`
  - Automates training + landscape analysis in one script

- **Dataset builder**
  - `data_preparation.py` (in root directory)
  - Handles CIFAR-10 loading, preprocessing, and synthetic samples

---

This structure makes it easy to experiment with architectures, compare optimization behaviors, and visualize how different solutions shape the landscape.


---

## Installation

```bash
python -m pip install -r requirements.txt
```

The repository uses **PyTorch**, **torchvision**, **matplotlib**, and a few utility libraries.

---

# Running the Experiment

## Default offline experiment (synthetic data + MLP)

```bash
python experiments/train_and_analyze.py --dataset synthetic --model mlp
```

## Use CIFAR-10 (cache or download)

If the CIFAR-10 cache already exists under `data/`, nothing will be downloaded:

```bash
python experiments/train_and_analyze.py --dataset cifar10 --data_root data
```

If you want CIFAR-10 downloaded:

```bash
python experiments/train_and_analyze.py --dataset cifar10 --data_root data --download_data
```

### Key flags

* `--model resnet20` – switch to ResNet-20
* `--save_dir <path>` – where all outputs are stored (default: `experiments/outputs`)
* `--analysis_samples N` – how many samples are used for Hessian/interpolation analysis
* `--epochs N` – number of training epochs
* `--lr <value>` – SGD learning rate

---

# Pipeline Stages

Every run executes the following:

---

### **1. Data Preparation**

Dataset creation is now entirely handled by the new top-level script:

```
data_preparation.py
```

This module contains:

* CIFAR-10 loader with caching logic
* Synthetic dataset builder
* Analysis subset builder
* Normalization transforms
* Train/test dataloaders

`train_and_analyze.py` **imports all dataset loaders from this file.**

---

### **2. Model Construction**

`src/models/models.py` provides:

* `MLP`
* `ResNet20`

Both comply with a unified API so that the landscape analysis pipeline works identically across architectures.

---

### **3. Training**

`src/training/trainer.py` implements:

* SGD + momentum
* Accuracy and loss logging
* Best-checkpoint saving (`model.pth`)
* CUDA-aware training loop

---

### **4. Landscape Geometry Analysis**

Computed using utilities in `src/landscape/`:

#### Hessian Eigenvalue

Power iteration computes the **top curvature mode**.

#### 1-D Loss Interpolation

Moves model weights along a random normalized direction.
Produces `interp_1d.png`.

#### 2-D Contour Visualization

Generates a grid of loss values over two random directions.
Produces `contour_2d.png`.

---

### **5. Artifact Export**

All results are saved to `--save_dir`, typically:

```
experiments/outputs/
├── model.pth
├── hessian.png
├── interp_1d.png
└── contour_2d.png
```

---

# Repository Structure (Updated)

```
landscape_geometry_optimization/
├─ data_preparation.py        # NEW: All dataset logic moved here
│
├─ experiments/
│  ├─ train_and_analyze.py    # Uses data_preparation.py for all datasets
│  └─ outputs/                # Saved results
│
├─ src/
│  ├─ models/
│  ├─ training/
│  └─ landscape/
│
├─ requirements.txt
├─ README.md
└─ walkthrough.md
```

---

# Extending the Framework

### Add a new model

Add a class in:

```
src/models/models.py
```

Then register it in the CLI (`train_and_analyze.py`).

---

### Add a new dataset

Add its loader to:

```
data_preparation.py
```

Expose it through the `--dataset` flag.

---

### Add new landscape metrics

Extend:

```
src/landscape/metrics.py
```

and use them in the experiment driver.

---

# Verification

A full integration test with:

```bash
python experiments/train_and_analyze.py --dataset synthetic --model mlp
```

produces:

* `model.pth`
* `hessian.png`
* `interp_1d.png`
* `contour_2d.png`

confirming that the updated two-file split (`train_and_analyze.py` + `data_preparation.py`) works cleanly.


