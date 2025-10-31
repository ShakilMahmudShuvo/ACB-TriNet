# ACB-TriNet Quick Start Guide

This guide will help you get started with ACB-TriNet in under 10 minutes.

## 📦 Step 1: Setup Environment

```bash
# Clone the repository
git clone https://github.com/yourusername/ACBNet.git
cd ACBNet

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📂 Step 2: Download Dataset

1. Download the MalImg dataset from [Kaggle](https://www.kaggle.com/datasets) or [official source]
2. Extract to project directory:
   ```
   ACBNet/
   ├── data/
   │   └── malimg_paper_dataset_imgs/
   │       ├── Adialer.C/
   │       ├── Agent.FYI/
   │       ├── Allaple.A/
   │       └── ... (25 families total)
   ```

## 🚀 Step 3: Train the Model

### Option A: Using Jupyter Notebook (Recommended)
```bash
jupyter notebook ACBNet.ipynb
```
Run all cells sequentially. Training takes approximately 2-3 hours on a Tesla P100 GPU.

### Option B: Using Python Script
```python
python train.py  # If you've converted the notebook to a script
```

## 🎯 Step 4: Evaluate Results

After training, the notebook will automatically:
- ✅ Display training curves (loss, accuracy, F1-score)
- ✅ Generate confusion matrix
- ✅ Show per-class performance metrics
- ✅ Create visualization plots

Expected Results:
```
Accuracy:        98.82%
F1 (macro):      97.67%
F1 (weighted):   98.82%
Top-5 Accuracy:  100.0%
```

## 💡 Step 5: Make Predictions

```python
import tensorflow as tf
import numpy as np

# Load trained model
model = tf.keras.models.load_model('best_teacher_same.weights.h5')

# Prepare your image (assuming preprocessing is done)
def predict_malware(image_path):
    # Preprocess: Gray + Entropy + Sobel (see notebook for full code)
    img = preprocess_image(image_path)  
    img = np.expand_dims(img, 0)
    
    # Predict
    logits = model(img, training=False)
    probs = tf.nn.softmax(logits)
    pred_idx = tf.argmax(probs, axis=1).numpy()[0]
    confidence = tf.reduce_max(probs).numpy()
    
    malware_families = [
        "Adialer.C", "Agent.FYI", "Allaple.A", "Allaple.L", 
        "Alueron.gen!J", "Autorun.K", "C2LOP.P", "C2LOP.gen!g",
        # ... (25 families)
    ]
    
    print(f"Predicted Family: {malware_families[pred_idx]}")
    print(f"Confidence: {confidence:.2%}")
    return malware_families[pred_idx], confidence

# Example usage
family, conf = predict_malware("path/to/malware/image.png")
```

## 🔧 Key Configuration Parameters

Edit these in the notebook or your script:

```python
# Data
IMG_SIZE = 32              # Image size (32x32)
NUM_CHANNELS = 3           # Gray, Entropy, Sobel
NUM_CLASSES = 25           # 25 malware families

# Training
BATCH_SIZE = 32
EPOCHS = 50
BASE_LR = 3e-4             # Learning rate
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 5

# Data Augmentation
alpha_mixup = 0.4
alpha_cutmix = 1.0
p_cutmix = 0.5             # 50% probability for CutMix

# Loss Function
beta = 0.9999              # Class-balanced loss beta
gamma = 1.5                # Focal loss gamma
drw_start_epoch = 10       # When to enable deferred re-weighting
```

## 📊 Understanding the Multi-Channel Preprocessing

ACB-TriNet uses 3 channels for richer feature representation:

```python
# Channel 0: Grayscale (pixel intensity)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Channel 1: Local Entropy (texture information)
entropy = compute_local_entropy(gray, window_size=5)

# Channel 2: Sobel Magnitude (edge information)
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
sobel = np.sqrt(sobel_x**2 + sobel_y**2)

# Combine into 3-channel image
multi_channel = np.stack([gray, entropy, sobel], axis=-1)
```

## 🐛 Common Issues & Solutions

### Issue 1: Out of Memory (OOM)
**Solution**: Reduce batch size
```python
BATCH_SIZE = 16  # or even 8
```

### Issue 2: Dataset Not Found
**Solution**: Check dataset path
```python
data = os.path.join("path/to/malimg_paper_dataset_imgs")
assert os.path.isdir(data), f"Dataset not found at {data}"
```

### Issue 3: CUDA Not Available
**Solution**: Check GPU setup
```python
import tensorflow as tf
print("GPUs Available:", tf.config.list_physical_devices('GPU'))

# If no GPU, training will use CPU (much slower)
```

### Issue 4: Slow Training
**Solutions**:
- Use mixed precision training: `tf.keras.mixed_precision.set_global_policy('mixed_float16')`
- Enable XLA: `tf.config.optimizer.set_jit(True)`
- Use TF data pipeline optimizations (already included in notebook)

## 📈 Monitoring Training

### TensorBoard (Optional)
```python
# Add to callbacks
tensorboard_callback = tf.keras.callbacks.TensorBoard(
    log_dir='./logs',
    histogram_freq=1
)

# Launch TensorBoard
# tensorboard --logdir=./logs
```

### Weights & Biases (Optional)
```python
import wandb
from wandb.keras import WandbCallback

wandb.init(project="acb-trinet", name="experiment-1")
# Add WandbCallback to your callbacks list
```

## 🎓 Understanding Model Architecture

```python
# View model summary
teacher.summary()

# Expected output:
# Total params: ~2-5M (depending on configuration)
# Trainable params: ~2-5M
# Non-trainable params: ~10-50K (BatchNorm parameters)

# Architecture breakdown:
# 1. Input: (32, 32, 3)
# 2. ResNet Branch: 3 ACB+TripletAttention blocks
# 3. VGG Branch: 3 ACB+TripletAttention blocks
# 4. Fusion: Concatenate + 1x1 Conv
# 5. Global Attention Block
# 6. Global Average Pooling
# 7. Dense: (25 classes)
```

## 📚 Next Steps

1. **Experiment with hyperparameters**: Try different learning rates, batch sizes
2. **Ablation studies**: Remove components (ACB, Triplet Attention, GAB) to see impact
3. **Test on new data**: Evaluate on your own malware samples
4. **Deploy**: Create inference API or web service
5. **Extend**: Try the architecture on other image classification tasks

## 🆘 Getting Help

- **Documentation**: See [README.md](README.md) for detailed information
- **Issues**: Report bugs on [GitHub Issues](https://github.com/yourusername/ACBNet/issues)
- **Email**: your.email@example.com
- **Paper**: Read the full paper for theoretical background

## 🏆 Reproduce Paper Results

To exactly reproduce the paper results:

1. Use the exact same dataset split (seed=42)
2. Train for 50 epochs
3. Use the configurations specified in the notebook
4. Expected validation metrics:
   - Accuracy: 98.82%
   - Macro F1: 97.67%

```python
# Set all seeds for reproducibility
import numpy as np
import tensorflow as tf
import random

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
```

---

## ⏱️ Time Estimates

| Task | Time (GPU) | Time (CPU) |
|------|-----------|-----------|
| Environment Setup | 5 min | 5 min |
| Dataset Download | 10 min | 10 min |
| **Training (50 epochs)** | **2-3 hours** | **20-30 hours** |
| Evaluation | 5 min | 10 min |
| Inference (1 image) | <1 sec | ~1 sec |

*Times based on Tesla P100 GPU and modern CPU*

---

**Ready to start? Open `ACBNet.ipynb` and begin training!** 🚀

For questions or issues, please refer to the main [README.md](README.md) or open an issue on GitHub.

