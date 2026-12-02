# 🧠 Brain Tumor Classification Using CNN

## 📌 Project Overview

This project uses Deep Learning and Convolutional Neural Networks (CNN) to classify brain MRI images into two categories:

* **No Tumor**
* **Tumor**

The goal is to build an image classification model using Python and TensorFlow/Keras.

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

The CNN model consists of:

* Conv2D
* MaxPooling2D
* Flatten
* Dense Layer
* Sigmoid Output Layer

## 📊 Dataset

The dataset contains brain MRI images divided into three subsets:

* Training Set: 70%
* Validation Set: 15%
* Testing Set: 15%

Images are resized to 64 × 64 pixels, converted to grayscale, and normalized before training.

## 📈 Model Results

* **Test Accuracy:** 94.74%
* **Correct Predictions:** 36 out of 38 test images

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/hagerfathy742-a11y/Brain-Tumor-Detection.git
```

Install the required libraries:

```bash
pip install -r requirements.txt
```



<WritingBlock id="58214" variant="standard">#### ▶️ How to Run

```bash
python main.py
```

## ⚠️ Disclaimer

This project is for educational purposes only and is not intended for medical diagnosis.


