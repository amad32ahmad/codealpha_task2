# Task 3 — Handwritten Character Recognition

A complete CNN-based solution to recognise handwritten digits and characters.

---

## Files

| File | Purpose |
|------|---------|
| `train.py` | Train a CNN on MNIST (digits 0-9) — **start here** |
| `train_emnist.py` | Train a deeper CNN on EMNIST Balanced (47 classes) |
| `predict.py` | Load a trained model and predict on any image |
| `requirements.txt` | Python dependencies |

---

## Dataset Info

### MNIST (recommended for beginners)
- **Auto-downloaded** by Keras — no manual steps needed
- 70,000 grayscale images, 28×28 pixels
- 10 classes: digits 0–9
- Expected accuracy: **~99.7%**

### EMNIST Balanced (extended)
- Download size: ~500 MB (cached after first run)
- 131,600 images, 28×28 pixels
- 47 classes: digits + uppercase + some lowercase letters
- Expected accuracy: **~88–92%**
- Install extra package: `pip install emnist`

---

## Quick Start

### Step 1 — Install dependencies
```bash
pip install tensorflow numpy matplotlib scikit-learn seaborn
```

### Step 2 — Train on MNIST
```bash
python train.py
```
This will:
- Download MNIST automatically
- Train the CNN for up to 15 epochs
- Save the best model as `mnist_cnn_model.h5`
- Save plots in the `plots/` folder

### Step 3 — Predict on a custom image
```bash
python predict.py --image your_digit.png
```
Or test on a random MNIST sample (no image needed):
```bash
python predict.py
```

### Step 4 — (Optional) Train on EMNIST
```bash
pip install emnist
python train_emnist.py
```

---

## CNN Architecture (MNIST)

```
Input (28×28×1)
  │
  ├─ Conv2D(32, 3×3) → BatchNorm → ReLU
  ├─ Conv2D(64, 3×3) → BatchNorm → ReLU
  ├─ MaxPooling2D(2×2)
  ├─ Dropout(0.25)
  │
  ├─ Conv2D(128, 3×3) → BatchNorm → ReLU
  ├─ MaxPooling2D(2×2)
  ├─ Dropout(0.25)
  │
  ├─ Flatten
  ├─ Dense(256) → BatchNorm → ReLU
  ├─ Dropout(0.5)
  └─ Dense(10) → Softmax
```

---

## Expected Outputs

After running `train.py`:
```
plots/
  training_curves.png     ← accuracy & loss over epochs
  confusion_matrix.png    ← which digits get confused
  sample_predictions.png  ← 24 random test predictions
mnist_cnn_model.h5        ← saved model weights
```

---

## Tips

- **GPU**: If you have an NVIDIA GPU, TensorFlow uses it automatically and training is ~10× faster.
- **No GPU?** MNIST trains in ~5–10 minutes on CPU.
- **Custom images**: Your image should be white digit on dark background. If it's the reverse (black on white, like paper), the script auto-inverts it.
- **Extending to words**: Look into CRNN (CNN + LSTM) with CTC loss for recognising full words.
