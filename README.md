# ACB-TriNet: Asymmetric Convolutions and Triplet Attention for Effective Malware Classification

<div align="center">

[![Conference](https://img.shields.io/badge/ICETCS%202025-Best%20Technical%20Paper-gold?style=for-the-badge)](https://icetcs.org)
[![Status](https://img.shields.io/badge/Status-Accepted-success?style=for-the-badge)]()
[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)](https://www.tensorflow.org/)

**🏆 Best Technical Paper Award**  
*International Conference on Emerging Trends in Cybersecurity (ICETCS 2025, UK)*

</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Results](#-results)
- [Installation](#-installation)
- [Dataset](#-dataset)
- [Usage](#-usage)
- [Model Components](#-model-components)
- [Citation](#-citation)
- [Authors](#-authors)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

---

## 🎯 Overview

**ACB-TriNet** is a novel deep learning architecture for malware classification that combines **Asymmetric Convolution Blocks (ACB)** and **Triplet Attention** mechanisms with advanced preprocessing and training strategies. This work represents a significant advancement in visual malware detection, achieving state-of-the-art performance on the MalImg benchmark dataset.

### Why ACB-TriNet?

Traditional malware detection approaches often struggle with:
- Limited feature representation from single-channel grayscale images
- Inefficient spatial-channel attention mechanisms
- Class imbalance in malware datasets
- Computational constraints for deployment

**ACB-TriNet addresses these challenges through:**
- 🔬 **Multi-Channel Preprocessing**: Gray + Entropy + Sobel edge features
- 🧠 **Asymmetric Convolutions**: Enhanced receptive fields without increasing parameters significantly
- 👁️ **Triplet Attention**: Cross-dimensional interaction for richer feature learning
- ⚖️ **Class-Balanced Focal Loss**: Handles severe class imbalance effectively
- 🚀 **Dual-Branch Architecture**: Combines ResNet-style and VGG-style feature extraction

---

## ✨ Key Features

### Novel Architecture Components
- **Asymmetric Convolution Blocks (ACB)**: Combines 3×3, 1×3, and 3×1 convolutions for enhanced feature extraction
- **Triplet Attention Mechanism**: Captures cross-dimensional dependencies across channel, height, and width
- **Global Attention Block (GAB)**: Light global attention with SE-like channel and spatial gating
- **Dual-Branch Fusion**: Parallel ResNet and VGG-style paths for comprehensive feature learning

### Advanced Training Strategies
- **Multi-Channel Preprocessing**: 
  - Channel 1: Grayscale intensity
  - Channel 2: Local entropy (texture information)
  - Channel 3: Sobel magnitude (edge information)
- **Data Augmentation**: MixUp, CutMix, Random Erase, and mild crop jitter
- **Class-Balanced Focal Loss with Deferred Re-Weighting (DRW)**: Addresses class imbalance
- **Warm-up Cosine Learning Rate Schedule**: Stable convergence
- **Knowledge Distillation**: Optional student models for deployment

### Performance Metrics
| Metric | Score |
|--------|-------|
| **Accuracy** | 98.82% |
| **Macro F1-Score** | 97.67% |
| **Weighted F1-Score** | 98.82% |
| **Top-5 Accuracy** | 100.0% |
| **ROC AUC (Macro)** | 99.95% |

---

## 🏗️ Architecture

The ACB-TriNet architecture consists of the following components:

```
Input (32×32×3)
    ↓
┌───────────────────────────────────────┐
│  Dual-Branch Feature Extraction       │
│  ┌──────────┐      ┌──────────┐      │
│  │ ResNet   │      │  VGG     │      │
│  │ Branch   │      │  Branch  │      │
│  │          │      │          │      │
│  │ ACB +    │      │ ACB +    │      │
│  │ TripAttn │      │ TripAttn │      │
│  └─────┬────┘      └────┬─────┘      │
│        └────────┬────────┘            │
└─────────────────┼─────────────────────┘
                  ↓
         Feature Fusion (1×1 Conv)
                  ↓
      Global Attention Block (GAB)
                  ↓
      Global Average Pooling
                  ↓
         Dense Layer (Logits)
                  ↓
            Output (25 classes)
```

### Key Components:

1. **Asymmetric Convolution Block (ACB)**
   ```python
   Output = BN(Conv3×3(x) + Conv1×3(x) + Conv3×1(x))
   Activation = GELU
   ```

2. **Triplet Attention**
   - Branch 1: Channel-wise attention
   - Branch 2: Height-wise attention (via permutation)
   - Branch 3: Width-wise attention (via permutation)
   - Final output: Average of three branches

3. **Global Attention Block**
   - Channel attention (SE-like mechanism)
   - Spatial attention (convolutional gate)

---

## 📊 Results

### Classification Performance on MalImg Dataset

The model was evaluated on 934 validation samples across 25 malware families:

```
┌──────────────────────┬───────────┬────────────┬────────┬───────┬─────────┐
│ Malware Family       │ Precision │ Recall     │ F1     │ Supp. │ Correct │
├──────────────────────┼───────────┼────────────┼────────┼───────┼─────────┤
│ Allaple.A            │  1.0000   │   0.9932   │ 0.9966 │  295  │  293    │
│ Allaple.L            │  0.9876   │   1.0000   │ 0.9938 │  159  │  159    │
│ VB.AT                │  0.9762   │   1.0000   │ 0.9880 │   41  │   41    │
│ Yuner.A              │  1.0000   │   1.0000   │ 1.0000 │   80  │   80    │
│ Fakerean             │  1.0000   │   1.0000   │ 1.0000 │   38  │   38    │
│ Instantaccess        │  1.0000   │   1.0000   │ 1.0000 │   43  │   43    │
│ ...                  │   ...     │    ...     │  ...   │  ...  │  ...    │
└──────────────────────┴───────────┴────────────┴────────┴───────┴─────────┘

Overall Metrics:
  • Accuracy:           98.82%
  • Macro F1:           97.67%
  • Weighted F1:        98.82%
  • Top-5 Accuracy:     100.0%
  • ROC AUC (Macro):    99.95%
```

### Ablation Study Results

| Configuration | Val Macro-F1 |
|---------------|--------------|
| **Full Model (ACB-TriNet)** | **98.9%** |
| Gray only | 98.2% |
| Gray + Entropy | 98.7% |
| Gray + Entropy + Sobel | **98.9%** |
| Without ACB | 98.4% |
| Without Triplet Attention | 98.5% |
| Without GAB | 98.6% |
| CE Loss | 98.4% |
| Focal Loss | 98.7% |
| **CB-Focal + DRW** | **98.9%** |

---

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-enabled GPU (recommended: Tesla P100, V100, or T4)
- 16GB+ RAM

### Dependencies

```bash
# Clone the repository
git clone https://github.com/yourusername/ACBNet.git
cd ACBNet

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

Create a `requirements.txt` file with:
```txt
tensorflow>=2.8.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
pandas>=1.3.0
Pillow>=9.0.0
```

---

## 📦 Dataset

This research uses the **MalImg Dataset** - a benchmark dataset for visual malware classification.

### Dataset Information
- **Source**: [MalImg Dataset by Vision Research Lab](http://old.vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)
- **Size**: 9,339 malware images
- **Classes**: 25 malware families
- **Format**: Grayscale images (binary executables converted to images)
- **Split**: 90% training (8,405 images) / 10% validation (934 images)

### Malware Families Included:
```
Adialer.C, Agent.FYI, Allaple.A, Allaple.L, Alueron.gen!J, 
Autorun.K, C2LOP.P, C2LOP.gen!g, Dialplatform.B, Dontovo.A, 
Fakerean, Instantaccess, Lolyda.AA1, Lolyda.AA2, Lolyda.AA3, 
Lolyda.AT, Malex.gen!J, Obfuscator.AD, Rbot!gen, Skintrim.N, 
Swizzor.gen!E, Swizzor.gen!I, VB.AT, Wintrim.BX, Yuner.A
```

### Download Instructions
1. Visit the [MalImg dataset page](https://www.kaggle.com/datasets/your-dataset-link)
2. Download and extract to `./data/malimg_paper_dataset_imgs/`
3. Each family should be in a separate subfolder

---

## 🚀 Usage

### Training the Model

```python
# Open and run the Jupyter notebook
jupyter notebook ACBNet.ipynb

# Or run as a Python script (after converting the notebook)
python train.py
```

### Training Configuration

Key hyperparameters:
```python
IMG_SIZE = 32              # Input image size
NUM_CHANNELS = 3           # Gray, Entropy, Sobel
BATCH_SIZE = 32            # Batch size
EPOCHS = 50                # Maximum epochs
BASE_LR = 3e-4             # Base learning rate
WEIGHT_DECAY = 1e-4        # AdamW weight decay
WARMUP_EPOCHS = 5          # LR warmup period
TEMPERATURE = 3.0          # For knowledge distillation
```

### Model Inference

```python
import tensorflow as tf
from tensorflow import keras

# Load trained model
model = keras.models.load_model('best_teacher_same.weights.h5')

# Prepare input image (32x32x3: Gray, Entropy, Sobel)
img = preprocess_image(image_path)  # Your preprocessing function
img = tf.expand_dims(img, 0)  # Add batch dimension

# Predict
logits = model(img, training=False)
probs = tf.nn.softmax(logits)
predicted_class = tf.argmax(probs, axis=1)

print(f"Predicted: {class_names[predicted_class]}")
print(f"Confidence: {tf.reduce_max(probs):.4f}")
```

### Visualizing Results

The notebook includes comprehensive visualization tools:
- Multi-channel preprocessing visualization
- Augmentation examples
- Confusion matrices
- Per-class performance analysis
- ROC and Precision-Recall curves
- t-SNE embeddings
- Grad-CAM attention maps

---

## 🔬 Model Components

### 1. Multi-Channel Preprocessing

```python
def build_three_channels(image_path):
    """
    Creates 3-channel representation:
    - Channel 0: Grayscale (pixel intensity)
    - Channel 1: Local entropy (texture)
    - Channel 2: Sobel magnitude (edges)
    """
    img = load_and_resize(image_path, 32, 32)
    gray = img / 255.0
    entropy = compute_local_entropy(gray, window=5)
    sobel = compute_sobel_magnitude(gray)
    
    return np.stack([gray, entropy, sobel], axis=-1)
```

### 2. Asymmetric Convolution Block

```python
class AsymmetricConvBlock(layers.Layer):
    """
    Combines multiple kernel shapes for enhanced receptive field:
    - 3×3 convolution (standard)
    - 1×3 convolution (horizontal patterns)
    - 3×1 convolution (vertical patterns)
    """
    def call(self, x):
        y = conv3x3(x) + conv1x3(x) + conv3x1(x)
        y = batch_norm(y)
        return gelu(y)
```

### 3. Triplet Attention

```python
class TripletAttention(layers.Layer):
    """
    Cross-dimensional attention across C, H, W:
    - Branch 1: Attention across channels
    - Branch 2: Attention across height
    - Branch 3: Attention across width
    """
    def call(self, x):
        b1 = channel_attention(x)
        b2 = height_attention(x)  # via permutation
        b3 = width_attention(x)   # via permutation
        return (b1 + b2 + b3) / 3.0
```

### 4. Class-Balanced Focal Loss

```python
class CBFocalLoss:
    """
    Addresses class imbalance with:
    - Focal term: (1 - p_t)^gamma
    - Class balancing: effective number of samples
    - Deferred re-weighting (DRW): delayed activation
    """
    def call(self, y_true, y_pred):
        pt = sum(y_true * y_pred)
        focal = (1 - pt) ^ gamma
        alpha = class_weights if drw_enabled else 1.0
        return alpha * focal * -log(pt)
```

---

## 📖 Citation

If you use this code or refer to our work in your research, please cite:

```bibtex
@inproceedings{mahmud2025acbtrinet,
  title={ACB-TriNet: Asymmetric Convolutions and Triplet Attention for Effective Malware Classification},
  author={Mahmud, Shakil and [Co-authors]},
  booktitle={International Conference on Emerging Trends in Cybersecurity (ICETCS)},
  year={2025},
  address={United Kingdom},
  note={Best Technical Paper Award}
}
```

**Note**: This paper has been accepted at ICETCS 2025 but is not yet publicly available. Please contact the authors for pre-print access.

---

## 👥 Authors

**Shakil Mahmud Shuvo**  
[📧 Email](mailto:your.email@example.com) | [🔗 LinkedIn](https://www.linkedin.com/in/yourprofile) | [🐙 GitHub](https://github.com/yourusername)

### Contributions
- 🎯 Novel architecture design (ACB-TriNet)
- 🔬 Multi-channel preprocessing strategy
- 📊 Comprehensive experimental evaluation
- 💻 Complete implementation and reproducibility

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

**Academic Use**: This code is released for academic and research purposes. If you use this code in your research, please cite our paper.

**Commercial Use**: For commercial applications, please contact the authors for licensing arrangements.

---

## 🙏 Acknowledgments

- **Dataset**: MalImg dataset by Vision Research Lab
- **Conference**: ICETCS 2025 organizing committee
- **Framework**: TensorFlow and Keras teams
- **Hardware**: GPU resources provided by [Your Institution/Platform]
- **Inspiration**: 
  - Asymmetric Convolution Block (ACB) from [Ding et al., 2019]
  - Triplet Attention from [Misra et al., WACV 2021]
  - Class-Balanced Loss from [Cui et al., CVPR 2019]

---

## 📞 Contact

For questions, collaborations, or issues:

- **Email**: your.email@example.com
- **GitHub Issues**: [Report a bug](https://github.com/yourusername/ACBNet/issues)
- **Research Gate**: [Your Profile](https://www.researchgate.net/profile/yourprofile)

---

## 🔄 Updates

### Version 1.0.0 (Current)
- ✅ Initial release with ICETCS 2025 accepted version
- ✅ Complete training and evaluation code
- ✅ Comprehensive documentation
- ✅ Visualization tools and utilities

### Planned Features
- [ ] Pre-trained model weights release
- [ ] Inference API and demo
- [ ] Docker container for easy deployment
- [ ] Extended evaluation on additional datasets
- [ ] Lightweight student models for edge deployment

---

<div align="center">

**⭐ If you find this work useful, please consider starring the repository! ⭐**

[![GitHub stars](https://img.shields.io/github/stars/yourusername/ACBNet?style=social)](https://github.com/yourusername/ACBNet)
[![GitHub forks](https://img.shields.io/github/forks/yourusername/ACBNet?style=social)](https://github.com/yourusername/ACBNet/fork)

---

*Made with ❤️ for the research community*

</div>

