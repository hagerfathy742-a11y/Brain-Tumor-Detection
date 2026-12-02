# 🧠 Brain Tumor Classification Using CNN

## 📌 Project Overview

This project uses Deep Learning and Convolutional Neural Networks (CNN) to classify brain MRI images into two categories:

* **No Tumor**
* **Tumor**

The project is implemented using Python and TensorFlow/Keras.

## 🎯 Project Objectives

* Build a CNN model for brain MRI image classification.
* Preprocess MRI images before training.
* Train and evaluate the model.
* Measure the model's classification performance.

## 🛠️ Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn
* Pillow

## ⚙️ Model Architecture

The CNN model consists of the following layers:

1. Conv2D
2. MaxPooling2D
3. Conv2D
4. MaxPooling2D
5. Flatten
6. Dense
7. Sigmoid Output Layer

## 🖼️ Image Preprocessing

The MRI images are processed before training:

* Resizing images to 64 × 64 pixels.
* Converting images to grayscale.
* Normalizing pixel values.
* Preparing images and labels for model training.

## 📊 Dataset

The dataset is divided into three subsets:

* Training Set: 70%
* Validation Set: 15%
* Testing Set: 15%

## 📈 Model Results

The model achieved the following results:

* **Test Accuracy:** 94.74%
* **Correct Predictions:** 36 out of 38 test images.

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/hagerfathy742-a11y/Brain-Tumor-Detection.git
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ How to Run

Run the Python file:

```bash
python main.py
```

## 📁 Project Structure

```text
Brain-Tumor-Detection/
│
├── main.py
├── requirements.txt
└── README.md
```

## ⚠️ Disclaimer

This project is for educational purposes only and is not intended for medical diagnosis. It should not be used as a substitute for professional medical advice.
