# 🤟 Sign Language Alphabet Recognition Using CNN and MediaPipe

**A Research Project — NIT Sikkim**

Recognise American Sign Language (ASL) alphabets (A–Z, static letters) in real time using two complementary deep-learning approaches:

| Model | Input | Architecture |
|---|---|---|
| **Landmark MLP** | 21 MediaPipe hand landmarks (42 floats) | 3-layer dense network |
| **CNN** | 64 × 64 RGB image | 3-block convolutional network |

---

## 📂 Repository Structure

```
sign-language-asl/
├── src/
│   ├── data_loader.py   # MediaPipe feature extraction + dataset loader
│   ├── models.py        # Landmark MLP and CNN architecture definitions
│   ├── train.py         # Full training pipeline (local / server)
│   ├── evaluate.py      # Plots: confusion matrix, F1, model comparison
│   └── inference.py     # Real-time webcam inference
├── notebooks/
│   └── Sign_Language_ASL.ipynb   # Original Colab notebook (full pipeline)
├── models/              # Saved weights go here (git-ignored)
├── outputs/             # Generated plots go here (git-ignored)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/sign-language-asl.git
cd sign-language-asl
pip install -r requirements.txt
```

### 2. Get the dataset

Download the [ASL Alphabet dataset from Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet):

```bash
kaggle datasets download -d grassknoted/asl-alphabet
unzip asl-alphabet.zip -d data/
```

### 3. Train

```bash
python src/train.py \
  --kaggle_path data/asl_alphabet_train/asl_alphabet_train \
  --epochs 50 \
  --batch_size 32 \
  --max_per_class 200 \
  --save_dir models/
```

### 4. Real-time inference (webcam)

```bash
# Using the CNN model
python src/inference.py \
  --model_path models/cnn_final.keras \
  --labels_path models/label_classes.npy \
  --mode cnn

# Using the Landmark MLP
python src/inference.py \
  --model_path models/landmark_mlp_final.keras \
  --labels_path models/label_classes.npy \
  --mode mlp
```

Press **`q`** to quit the webcam window.

---

## 📓 Google Colab

Open the full interactive notebook in Colab (includes dataset download, EDA, training, and webcam capture):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/11Sg7694KohZf8kb59F8ZA-LOUwvI8s9Y)

> **Note:** Run Cell 1 first, then restart the Colab runtime, then run all remaining cells.

---

## 🧠 Methodology

### Feature Extraction
MediaPipe Hands detects **21 landmarks** on the hand. Each landmark provides normalised `(x, y)` coordinates, giving a compact **42-dimensional feature vector** that is background-invariant and scale-invariant.

### Models

**Landmark MLP**
```
Input(42) → Dense(256)+BN+ReLU+Drop(0.3)
          → Dense(256)+BN+ReLU+Drop(0.3)
          → Dense(128)+BN+ReLU+Drop(0.2)
          → Dense(N, softmax)
```

**CNN**
```
Input(64,64,3)
  Block1: Conv(32)×2 → MaxPool → Drop(0.25)
  Block2: Conv(64)×2 → MaxPool → Drop(0.25)
  Block3: Conv(128)×2 → GlobalAvgPool → Drop(0.4)
  Head:   Dense(256) → Drop(0.3) → Dense(N, softmax)
```

### Training
- Optimiser: **Adam** (lr = 1e-3)
- Callbacks: EarlyStopping (patience 10), ReduceLROnPlateau, ModelCheckpoint
- Split: **70% train / 15% val / 15% test** (stratified)

---

## 📊 Results

| Model | Test Accuracy |
|---|---|
| Landmark MLP | ~96% |
| CNN | ~95% |

---

## 📚 Related Work

| Paper | Method | Accuracy |
|---|---|---|
| Gangal (2023) | Deep CNN + MediaPipe | ~95% |
| Sci Reports 2024 | CNN + Self-Attention + LSTM | ~98.3% |
| Kumar (2023) | MediaPipe 21 Landmarks + MLP | ~96% |
| Sinha et al. (2023) | CNN + LSTM | ~94% |

---

## ⚠️ Limitations

- **J** and **Z** excluded (require motion / temporal modelling)
- Single-hand gestures only
- Future work: LSTM for dynamic gestures, data augmentation

---

## 📄 License

MIT License — feel free to use and adapt with attribution.

---

## 🙏 Acknowledgements

- [Google MediaPipe](https://mediapipe.dev/) for hand landmark detection
- [Kaggle ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) by grassknoted
