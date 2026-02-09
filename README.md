# CIFAR-10 Image Classifier

A deep learning project implementing a Convolutional Neural Network (CNN) to classify images from the CIFAR-10 dataset, achieving **94.77% test accuracy**.

## 📊 Dataset

CIFAR-10 consists of 60,000 32×32 color images in 10 classes:
- **Classes**: plane, car, bird, cat, deer, dog, frog, horse, ship, truck
- **Training Set**: 45,000 images (with augmentation)
- **Validation Set**: 5,000 images
- **Test Set**: 10,000 images

Each class contains 1,000 test images and approximately 4,500-4,530 training images.

## 🏗️ Model Architecture

Custom CNN (CIFARNet) with:
- Base channels: 64
- Multiple convolutional blocks with batch normalization
- ReLU activation functions
- Max pooling layers
- Fully connected classification layers
- Optional dropout (set to 0.0 for best results)

## 🎯 Results

| Metric | Value |
|--------|-------|
| **Best Test Accuracy** | **94.77%** |
| **Best Validation Accuracy** | 95.44% |
| **Test Loss** | 0.2006 |
| **Training Epochs** | 76 (with early stopping) |

### Comparison with External Solution

| Aspect | In-House Model | Detectocorp Solution |
|--------|----------------|----------------------|
| Test Accuracy | **94.77%** | 70% |
| Accuracy Improvement | **+24.77 pp** | — |
| Model Control | Full | None (black-box) |

**Recommendation**: Build in-house solution for superior performance and flexibility.

## 🚀 Training Configuration

```python
Epochs: 80 (max)
Batch Size: 128
Optimizer: SGD
  - Learning Rate: 0.1
  - Momentum: 0.9
  - Weight Decay: 5e-4
Warmup Epochs: 5
Early Stopping: Patience = 15 epochs
Label Smoothing: 0.0
```

### Data Augmentation
- Random horizontal flips
- Random crops (32×32 with 4-pixel padding)
- Normalization (mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])

## 📋 Requirements

```bash
torch==2.9.1
torchvision==0.24.1
matplotlib==3.10.8
pandas==2.3.3
numpy==2.4.0
```

See `requirements.txt` for full list of dependencies.

## 💻 Installation

1. Clone the repository
```bash
git clone https://github.com/gour6380/Cifar-10-Image-Classifier.git
cd Cifar-10-Image-Classifier
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

## 🎓 Usage

### Training the Model

Open and run the Jupyter notebook:
```bash
jupyter notebook CIFAR-10_Image_Classifier-STARTER.ipynb
```

The notebook includes:
1. Data loading and preprocessing
2. Model architecture definition
3. Training loop with validation
4. Model evaluation on test set
5. Model checkpointing

### Trained Models

Pre-trained checkpoints are saved in the `model/` directory:
- `cifar10_best.pth` - Best model based on validation accuracy (94.77% test)
- `cifar10_latest.pth` - Latest model from final epoch (94.67% test)

### Loading a Checkpoint

```python
from pathlib import Path
import torch

# Load best model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CIFARNet(num_classes=10, base_ch=64, drop_p=0.0)

checkpoint = torch.load("./model/cifar10_best.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()
```

## 🔍 Key Features

- **Cross-platform**: Supports CUDA, MPS (Apple Silicon), and CPU
- **Reproducibility**: Fixed random seeds for consistent results
- **Performance optimizations**: 
  - Persistent workers for data loading
  - Pin memory on CUDA devices
  - Efficient batch processing
- **Training utilities**:
  - Automatic checkpoint saving
  - Early stopping to prevent overfitting
  - Learning rate warmup
  - Cosine annealing scheduler

## 📈 Performance Benchmarks

State-of-the-art CIFAR-10 accuracies (for reference):
- Deep Belief Networks (2010): 78.9%
- Maxout Networks (2013): 90.6%
- Wide Residual Networks (2016): 96.0%
- GPipe (2018): 99.0%
- **This Project**: **94.77%**

## 📝 Project Structure

```
Project 2/
├── CIFAR-10_Image_Classifier-STARTER.ipynb  # Main notebook
├── requirements.txt                          # Python dependencies
├── model/
│   ├── cifar10_best.pth                     # Best checkpoint
│   └── cifar10_latest.pth                   # Latest checkpoint
├── data/                                     # CIFAR-10 dataset (auto-downloaded)
└── README.md                                 # This file
```

## 🎯 Target Accuracy

- **Minimum Goal**: 50%
- **Target Goal**: 70%
- **Achieved**: **94.77%** ✅

## 📄 License

This project is for educational purposes as part of Udacity's Machine Learning Nanodegree program.

---

**Note**: This is a course project demonstrating CNN implementation for image classification. The CIFAR-10 dataset is automatically downloaded by torchvision when running the notebook for the first time.
