# Real-Time Emotion Detection System using PyTorch and OpenCV

## 📌 Project Overview

This project is a Real-Time Emotion Detection System developed using Python, PyTorch, OpenCV, and Computer Vision techniques.

The system detects a person's face through a webcam and predicts their facial emotion in real time.

The trained model classifies facial expressions into the following emotions:

* Angry 😠
* Disgust 🤢
* Fear 😨
* Happy 😄
* Sad 😢
* Surprise 😲
* Neutral 😐

The project uses a Convolutional Neural Network (CNN) trained on the FER2013 facial expression dataset.

---

## 🎯 Objectives

* Detect faces from a live webcam feed.
* Predict facial emotions in real time.
* Display emotion labels with confidence scores.
* Learn practical applications of Deep Learning and Computer Vision.

---

## 🛠 Technologies Used

### Programming Language

* Python 3.10+

### Libraries

* PyTorch
* TorchVision
* OpenCV
* NumPy

### Tools

* Visual Studio Code
* Git & GitHub

### Dataset

* FER2013 Facial Expression Dataset

---

## 📂 Project Structure

emotion_detector/

├── dataset/

│ └── archive/

│ ├── train/

│ └── test/

│

├── model/

│ └── emotion_model.pth

│

├── src/

│ ├── train.py

│ ├── main.py

│

└── README.md

---

## 📊 Dataset Description

The project uses the FER2013 dataset which contains facial images categorized into seven emotions.

### Training Classes

* Angry
* Disgust
* Fear
* Happy
* Neutral
* Sad
* Surprise

Dataset Structure:

dataset/archive/

├── train/

│ ├── angry/

│ ├── disgust/

│ ├── fear/

│ ├── happy/

│ ├── neutral/

│ ├── sad/

│ └── surprise/

│

└── test/

├── angry/

├── disgust/

├── fear/

├── happy/

├── neutral/

├── sad/

└── surprise/

---

## 🧠 CNN Architecture

The model consists of:

### Convolution Layers

* Conv2D (1 → 32)

* ReLU Activation

* MaxPooling

* Conv2D (32 → 64)

* ReLU Activation

* MaxPooling

### Fully Connected Layers

* Linear (64×10×10 → 128)
* ReLU
* Linear (128 → 7)

### Output

* 7 Emotion Classes

---

## ⚙ Installation

### Clone Repository

```bash
git clone <repository-url>
cd emotion_detector
```

### Create Virtual Environment

```bash
python -m venv install
```

### Activate Environment

Windows:

```bash
install\Scripts\activate
```

### Install Dependencies

```bash
pip install torch torchvision
pip install opencv-python
pip install numpy
```

---

## 🚀 Model Training

Run:

```bash
python src/train.py
```

The model will:

1. Load dataset.
2. Train the CNN.
3. Save weights in:

```text
model/emotion_model.pth
```

---

## 🎥 Run Real-Time Emotion Detection

Execute:

```bash
python src/main.py
```

Features:

* Webcam access
* Face detection
* Emotion prediction
* Confidence score display
* Real-time inference

Press:

```text
q
```

to quit.

---

## 📈 Training Results

Training Loss Example:

Epoch 1: 393.67

Epoch 5: 307.09

Epoch 10: 220.80

Epoch 15: 121.99

The decreasing loss indicates successful learning by the CNN model.

---

## 🔍 Workflow

1. Webcam captures image.
2. OpenCV detects face.
3. Face region is cropped.
4. Image is resized to 48×48.
5. CNN predicts emotion.
6. Emotion label and confidence score are displayed.

---

## 💡 Future Improvements

* ResNet-based architecture
* Higher accuracy models
* Emotion analytics dashboard
* Mobile camera support
* Streamlit web application
* Flask deployment
* Multi-face emotion detection
* Emotion history tracking

---

## 🎓 Learning Outcomes

Through this project, the following concepts were explored:

* Deep Learning
* Computer Vision
* Facial Expression Recognition
* CNN Architecture
* Image Preprocessing
* PyTorch Model Training
* Real-Time Video Processing
* OpenCV Integration

---

## 👨‍💻 Author

Vivek Khandekar

Second Year Computer Science Engineering (AI & ML)

Academic Project – Real-Time Emotion Detection System
