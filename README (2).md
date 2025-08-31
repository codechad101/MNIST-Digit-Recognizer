# 🧠 MNIST Digit Recognizer – NumPy vs TensorFlow

This repository compares implementing a neural network to classify handwritten digits (MNIST dataset) using:
- **NumPy** (from scratch)
- **TensorFlow** (high-level library)

It was created as part of my deep learning journey to strengthen both **theory and implementation** skills.

---

## 📁 Project Structure
```
mnist-digit-recognizer/
├── main_usingNumPy.py       # NumPy implementation (from scratch)
├── main_usingtf.py          # TensorFlow implementation
├── mnist_train.csv          # Training data (Kaggle MNIST in CSV)
├── mnist_test.csv           # Testing data (Kaggle MNIST in CSV)
├── model.pkl                # Saved NumPy model
├── best_mnist_model.h5      # Best TensorFlow model (checkpoint)
├── mnist_tf_model/          # Final TensorFlow SavedModel
├── requirements.txt         # Dependencies
├── .gitignore               # Ignore unnecessary files
└── README.md                # Documentation
```

---

## 🚀 How to Run

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Run NumPy Model
```bash
python main_usingNumPy.py
```

### 3️⃣ Run TensorFlow Model
```bash
python main_usingtf.py
```

---

## 📊 Features

### 🔧 NumPy Version
- Mini-batch Gradient Descent with learning rate decay
- Forward & Backward Propagation (ReLU, Softmax)
- Cross Entropy Loss
- Accuracy & loss tracking with plots
- Model saved via Pickle

### ⚙️ TensorFlow Version
- Dense layers with Dropout regularization
- Adam optimizer & categorical crossentropy
- EarlyStopping & ModelCheckpoint callbacks
- Accuracy/loss curves plotted
- Confusion matrix & classification report
- Model saved as `.h5` and `SavedModel`

---

## 📈 Results (Typical)
| Metric     | NumPy Model | TensorFlow Model |
|------------|-------------|------------------|
| Accuracy   | ~88%        | ~92%             |
| Epochs     | 50          | ~10–20 (with early stopping) |
| Optimizer  | GD w/ decay | Adam             |

---

## 📚 Dataset
MNIST dataset downloaded from [Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv).

---

## 🏷️ Tags
`#MachineLearning` `#DeepLearning` `#NumPy` `#TensorFlow` `#MNIST` `#FromScratch` `#NeuralNetworks`

---
Happy Learning & Training 🚀
