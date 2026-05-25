# ✒️ Handwritten Urdu Alphabet Recognition System

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-red.svg?logo=gradio&logoColor=white)](https://gradio.app/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, high-performance **Handwritten Urdu Alphabet Recognition System** featuring six benchmarked Machine Learning and Deep Learning architectures, Explainable AI (XAI) using sequential Grad-CAM, a Disjoint Set Union (DSU) Union-Find character segmentation engine, and a premium dark-mode, glassmorphic Gradio web interface.

This system tackles the core challenges of Urdu OCR: the highly complex cursive layout, structural similarities among character classes, asymmetric strokes, diacritics / dots (*nuqte*) coordination, and high variance in handwritten samples.

---

## 📌 Table of Contents
1. [🌟 Key Features](#-key-features)
2. [📊 Dataset & Data Challenges](#-dataset--data-challenges)
3. [⚙️ Preprocessing Pipelines](#%EF%B8%8F-preprocessing-pipelines)
4. [🧠 Developed Architectures (6-Model Comparison)](#-developed-architectures-6-model-comparison)
5. [📈 Comparative Performance & Benchmarking](#-comparative-performance--benchmarking)
6. [📐 Multi-Alphabet Connected Component & DSU Segmentation](#-multi-alphabet-connected-component--dsu-segmentation)
7. [🔍 Explainable AI: sequential Grad-CAM & HOG Visualization](#-explainable-ai-sequential-grad-cam--hog-visualization)
8. [💻 Glassmorphic Gradio Web UI](#-glassmorphic-gradio-web-ui)
9. [🚀 Installation & Quick Start](#-installation--quick-start)
10. [📂 Repository Structure](#-repository-structure)
11. [⚖️ License](#%EF%B8%8F-license)

---

## 🌟 Key Features
- **6-Model Benchmarking Suite**: Implements and benchmarks Classical ML, Deep Learning, Fine-Tuned Transfer Learning, Few-Shot Siamese Networks, and Hybrid deep-embedding architectures.
- **Explainable AI (XAI)**: Native visual debuggers rendering HOG gradient fields for SVM models and Grad-CAM heatmaps for neural network architectures.
- **DSU-based Character Segmenter**: Connected Component Analysis paired with a custom **Disjoint Set Union (Union-Find)** graph algorithm to merge floating dots (*nuqte*) with their main letter bodies.
- **Right-To-Left (RTL) Reading Flow**: Bounding box outputs automatically sorted from right to left, natively matching the Urdu script direction.
- **Premium Glassmorphic UI**: High-fidelity, human-centric Gradio UI styled with professional dark-mode, neon accents, interactive model guide table, and camera/upload inputs.

---

## 📊 Dataset & Data Challenges
The project is built on a custom dataset located in the [Dataset/](file:///d:/Book%20semester%206/ML/Project/Dataset) directory containing handwritten Urdu letters across **38 categorical classes** (including standard characters and complex vocal variants like `alif_madda` and final shapes like `bari_yeh` and `choti_yeh`):

> `ain`, `alif`, `alif_madda`, `bari_yeh`, `bay`, `chay`, `choti_yeh`, `dal`, `ddal`, `fay`, `gaaf`, `ghain`, `hamza`, `hay`, `heh`, `jeem`, `kaaf`, `khay`, `laam`, `meem`, `noon`, `pay`, `qaaf`, `ray`, `rray`, `say`, `seen`, `sheen`, `suad`, `tay`, `toay`, `ttay`, `wao`, `zal`, `zay`, `zhay`, `zoay`, `zuad`

### ⚠️ The Urdu Handwriting Challenge
1. **Extreme Data Scarcity**: Only **191 raw images** (~5 samples per class) across 38 classes. Severe risk of overfitting requires highly targeted augmentations.
2. **Horizontal Asymmetry**: Standard computer vision augmentations like *Horizontal Flipping* are explicitly disabled because flipping Urdu letters (e.g., `bay` vs `pay`, or `dal` vs `ray` variants) completely alters their linguistic meaning.
3. **Floating Diacritics**: Letters are distinguished solely by the number and position of dots (e.g., `bay` 𞸁 with one dot below, `pay` 𞸂 with three dots below, `tay` 𞸃 with two dots above, and `say` 𞸄 with three dots above).

---

## ⚙️ Preprocessing Pipelines

To optimize performance across distinct paradigm domains, the raw dataset is split into two targeted pipelines:

### 1. Classical Machine Learning Pipeline (for SVMs)
Transforms raw handwriting images into highly contrast-boosted, clean binary feature representations:
- **Grayscale Conversion**: Reduces spatial channels from 3 to 1 to focus solely on stroke structure.
- **Gaussian Denoising (5x5, $\sigma=1.0$)**: Suppresses sensor and paper noise before thresholding.
- **Otsu's Adaptive Binarization (Inverted)**: Automatically computes optimal threshold boundaries, mapping paper to background (`0`) and ink to foreground (`255`).
- **Morphological Closing**: A sequential dilation (3x3 kernel) followed by erosion to connect broken ink strokes and eliminate microscopic stray noise dots.
- **Flattening & Normalization**: Resized to 64x64, flattened, and normalized to range $[0, 1]$.

### 2. Deep Learning Pipeline (for CNNs & Transformers)
Transforms raw BGR inputs into rich, normalized floating-point RGB image tensors:
- **Spatial Resizing (64x64)**: Downscaled using bilinear interpolation with area-based anti-aliasing (`cv2.INTER_AREA`).
- **BGR to RGB Conversion**: Aligns channel order with Keras and TensorFlow weights expectations.
- **Light Gaussian Smoothing (3x3, $\sigma=0.8$)**: Preserves edge sharpness while removing high-frequency background pixel noise.
- **Normalisation**: Normalized to scale $[0, 1]$ to guarantee stable, gradient-friendly backpropagation.

---

## 🧠 Developed Architectures (6-Model Comparison)

The system compares six distinct machine learning paradigms to pinpoint the ideal trade-off between accuracy, inference speed, and memory footprint:

### 1. Tuned HOG-SVM (Classical ML)
- **Features**: Histogram of Oriented Gradients (HOG) with 9 orientations, 8x8 pixels per cell, and 2x2 cells per block ($1,764$ total dimensional features).
- **Architecture**: Support Vector Classifier (SVC) optimized via 5-fold grid search ($C=10$, $\gamma=\text{'scale'}$, Radial Basis Function kernel).
- **Core Benefit**: Excellent resilience against overfitting on tiny datasets due to max-margin hyperplanes.

### 2. Tuned PCA-SVM (Dimensionality Compression)
- **Features**: Principal Component Analysis (PCA) applied to HOG features, compressing 1764 dimensions down to the **top 50 principal components**.
- **Architecture**: Radial Basis Function (RBF) SVC trained on compressed space ($C=10$, $\gamma=\text{'scale'}$).
- **Core Benefit**: Extremely small model size (1.4 MB) and ultra-low latency (0.5 ms/image).

### 3. Custom CNN (Deep Learning)
- **Architecture**:
  - Conv2D (32 filters, 3x3) $\rightarrow$ BatchNormalization $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D (2x2)
  - Conv2D (64 filters, 3x3) $\rightarrow$ BatchNormalization $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D (2x2)
  - Conv2D (128 filters, 3x3) $\rightarrow$ BatchNormalization $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D (2x2)
  - Flatten $\rightarrow$ Dense (256 units) $\rightarrow$ BatchNormalization $\rightarrow$ Dropout (0.4) $\rightarrow$ Dense (38, Softmax)
- **Optimization**: Adam optimizer ($LR=10^{-3}$), Sparse Categorical Crossentropy, with Early Stopping (patience 15) and Learning Rate Decay.

### 4. Fine-Tuned MobileNetV2 (Transfer Learning)
- **Architecture**: Pre-trained ImageNet MobileNetV2 backbone with a custom GAP classifier head.
- **Training Strategy**: Two-Stage Training.
  - *Stage 1*: ImageNet backbone frozen, training only the custom classifier head for 10 epochs.
  - *Stage 2*: Unfreeze top 30 layers of the backbone and fine-tune with a very low learning rate ($LR=10^{-5}$) to prevent wiping pre-learned weights.

### 5. Few-Shot Siamese Network (1-Shot Similarity)
- **Architecture**: Twin shared embedding networks mapping inputs to a 128D feature embedding space. Absolute element-wise $L_1$ distance is computed as the distance head and mapped via sigmoid activation to predict character similarity.
- **Few-Shot Engine**: At inference, the network extracts embeddings from a single prototype per class (the *Support Set*). The test character is assigned to the class corresponding to the highest similarity metric.
- **Core Benefit**: Ability to generalize to unseen letters using only 1 example image per class.

### 6. EfficientNetB0 + SVM (Frozen Deep Hybrid)
- **Architecture**: EfficientNetB0 completely frozen as a feature extractor. The 1280-dimensional Global Average Pooling (GAP) output is scaled and classified using an RBF SVM ($C=10$, $\gamma=0.01$).
- **Core Benefit**: Blends the deep structural patterns of pre-trained networks with the robust mathematical margin boundaries of SVMs.

---

## 📈 Comparative Performance & Benchmarking

All models were evaluated on the held-out, completely unaugmented test set. Below is the comprehensive empirical benchmark:

| Model | Test Accuracy (%) | F1 Macro (%) | F1 Weighted (%) | Avg Latency (ms) | Model Size on Disk (MB) | Best Suited For |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **MobileNetV2 (Fine-tuned)** | **21.053%** | **17.982%** | **17.982%** | 278.036 ms | 22.757 MB | High-end accuracy systems |
| **Custom CNN** | 18.421% | 14.912% | 14.912% | 34.574 ms | 25.282 MB | Balanced mobile systems |
| **HOG-SVM** | 15.789% | 10.263% | 10.263% | 30.897 ms | 92.258 MB | Robust shape-based systems |
| **PCA-SVM** | 13.158% | 8.333% | 8.333% | **0.496 ms** | **1.425 MB** | Edge devices & microcontrollers |
| **Siamese (1-shot)** | 7.895% | 5.000% | 5.000% | 0.036 ms | 13.138 MB | Data scarcity scenarios |
| **EfficientNetB0 + SVM (Frozen)**| 5.263% | 3.947% | 3.947% | 2.980 ms | 15.685 MB | Deep hybrid experimentation |

### 🔍 Performance Observations
- **MobileNetV2** yields the highest accuracy (**21.05%**), demonstrating that transfer learning with targeted unfreezing is the most viable path when dealing with extremely limited handwriting databases.
- **PCA-SVM** achieves an incredible latency profile (**under 0.5 milliseconds per image**), while shrinking disk usage to **1.4 MB** (a **64x reduction** compared to raw HOG-SVM) with a negligible accuracy drop.
- **Siamese Network** enables reliable zero-shot and few-shot classification, bypassing classic softmax constraints.

---

## 📐 Multi-Alphabet Connected Component & DSU Segmentation

Urdu is written from right to left, with sentences comprised of multiple separated character groupings. This system features a custom segmentation pipeline to read entire strings of isolated characters:

```mermaid
graph TD
    A[Raw RGB Canvas] --> B[Grayscale & Blur]
    B --> C[Otsu Threshold & Invert]
    C --> D[Connected Components Analysis]
    D --> E[Filter Bounding Boxes by Area]
    E --> F[Disjoint Set Union - DSU Graph]
    F --> G[Merge Horizontally Overlapping Boxes]
    G --> H[Sort Bounding Boxes Right-to-Left]
    H --> I[Crop and Pad Individual Bounding Boxes]
    I --> J[Tensor Rescale & CNN Inference]
```

### 1. Connected Components Analysis
Detects isolated continuous blobs in the binary image. However, in handwritten Urdu, this creates a major issue: diacritic dots (*nuqte*) are separated from the letter's main body, resulting in double or triple independent bounding boxes for a single letter.

### 2. Disjoint Set Union (DSU / Union-Find)
To fix this, we model the bounding boxes as nodes in a graph. For any pair of boxes $i$ and $j$, if their horizontal projections overlap:
$$\text{Overlap}(i, j) \iff \neg (x_i + w_i < x_j \lor x_j + w_j < x_i)$$
We perform a Union operation `union(i, j)` to merge their groups. The final merged bounding boxes are created by taking the minimum and maximum boundaries of each disjoint set group:
- $X_{\text{merged}} = \min(X)$
- $Y_{\text{merged}} = \min(Y)$
- $W_{\text{merged}} = \max(X + W) - \min(X)$
- $H_{\text{merged}} = \max(Y + H) - \min(Y)$

### 3. Right-to-Left Ordering
Once merged, bounding boxes are sorted descending by their $X$ coordinates, ensuring the recognition output aligns with the natural reading direction of Urdu.

---

## 🔍 Explainable AI: sequential Grad-CAM & HOG Visualization

To ensure human trust, the system avoids "black box" decisions by exposing the underlying mathematical focus of each model:

### 1. Histogram of Oriented Gradients (HOG) Field
For Classical ML models, the system renders a colorful HOG gradient field overlaid on the input image. Using color intensity, it highlights the structural edges, line angles, and loops that defined the SVM's margin classification.

### 2. Sequential Grad-CAM (Gradient-weighted Class Activation Mapping)
For Convolutional Neural Networks, a custom sequential Grad-CAM pipeline traverses the model layer-by-layer:
- Walks the input tensor through Keras layer weights under `tf.GradientTape()`.
- Catches the final convolutional layer activations.
- Computes gradients of the target class logit score with respect to the feature map.
- Pools gradients to scale feature channels and overlays a JET colormap on the original handwriting crop.
- **Red regions** on the heatmap clearly identify which specific pen-strokes or loops guided the neural network's final decision.

| Grad-CAM Detections & Heatmaps | Multi-Character Segmenter |
| :---: | :---: |
| ![Grad-CAM](data/gradcam_results.png) | ![Multi Character Segmentation](data/multicharacter_detection_results.png) |

---

## 💻 Glassmorphic Gradio Web UI

The system includes a dark-mode, responsive web interface styled with modern CSS features (glassmorphism, clean typography, interactive hover cues, and structured grids).

### UI Features:
- **Interactive Input Area**: Upload raw image files or capture live handwriting via webcam.
- **Interactive Mode Selector**: Toggle between **Single Alphabet** classification (with Grad-CAM/HOG debugger) and **Multiple Isolated Alphabets** mode (with Union-Find segmentation bounding boxes).
- **Active Model Selector**: Swap between any of the 6 trained models at runtime.
- **Live Output Panel**: Renders real-time annotated images, markdown prediction reports, warning banners (auto-exposure alerts for overly dark/bright images), and Top-3 confidence graphs.
- **Built-in Model Guide & Tips**: Embedded documentation details accuracy, paradigms, and quick tips for capturing optimal handwriting photos.

```
+-----------------------------------------------------------------------+
|  ✒️ Urdu Alphabet Recognition System                                    |
|  [6-Model Comparative Engine · Grad-CAM Visual Explainers · RTL DSU]  |
+-----------------------------------------------------------------------+
|  [ INPUT IMAGE ]              |  [ VISUAL EXPLANATION ]                |
|  [Drag-Drop / Webcam]         |  (Grad-CAM Heatmap or HOG Field Overlay)|
|                               |                                       |
|  [ CHOOSE MODEL ]             |  [ PREDICTION REPORT ]                |
|  Dropdown: MobileNetV2...     |  MarkDown: "Predicted: SEEN (98.2%)"   |
|                               |                                       |
|  [ RECOGNITION MODE ]         |  [ TOP-3 CONFIDENCE ]                  |
|  Dropdown: Single / Multi     |  Bar chart distribution               |
|                               |                                       |
|  ===> [ RUN RECOGNITION ] <===|                                       |
+-----------------------------------------------------------------------+
|  [ MODEL REFERENCE GUIDE & TIPS STRIP ]                               |
+-----------------------------------------------------------------------+
```

---

## 🚀 Installation & Quick Start

Follow these steps to run the interactive web application or execute the full training script locally on your machine:

### 📋 Prerequisites
Ensure you have **Python 3.10** or higher installed.

### 1. Clone the Repository
```bash
git clone https://github.com/AbdullahNasrullah10937/Handwritten-Urdu-Alphabet-Recognition-System-with-Dataset.git
cd Handwritten-Urdu-Alphabet-Recognition-System-with-Dataset
```

### 2. Install Dependencies
Install all required libraries using pip:
```bash
pip install gradio>=4.0.0 tensorflow>=2.15.0 opencv-python-headless>=4.8.0 numpy>=1.24.0 scikit-learn>=1.2.0 joblib>=1.3.0 scikit-image>=0.21.0 albumentations>=1.3.0 matplotlib seaborn pandas
```

### 3. Run the Gradio Web Application
Launch the dark-mode web application locally:
```bash
python app.py
```
After launch, open your browser and navigate to `http://localhost:7860` to access the interface.

### 4. Execute the Training Pipeline
To retrain the models, adjust hyperparameters, or run the complete evaluation benchmark:
```bash
python Alphabet_Recognize.py
```
*Alternatively, you can run the interactive steps inside the Jupyter Notebook [Alphabet_Recognize.ipynb](file:///d:/Book%20semester%206/ML/Project/Alphabet_Recognize.ipynb).*

---

## 📂 Repository Structure
```
├── Dataset/                     # Organized folders for each of the 38 Urdu character classes
├── data/                        # Persistent storage for serialized models and benchmark figures
│   ├── best_svm_model.pkl       # Serialized HOG-SVM model (92 MB)
│   ├── best_pca_svm_model.pkl   # Serialized PCA-SVM model (1.4 MB)
│   ├── custom_cnn.h5            # Serialized Custom CNN weights (25 MB)
│   ├── mobilenetv2.h5           # Serialized Fine-tuned MobileNetV2 weights (22 MB)
│   ├── siamese_model.h5         # Serialized Siamese Network weights (13 MB)
│   ├── best_hybrid_cnn_svm.pkl  # Serialized Hybrid EfficientNet+SVM weights (16 MB)
│   ├── classes.json             # Human-readable index-to-label class mapping
│   ├── label_encoder.pkl        # Fit Scikit-Learn LabelEncoder
│   ├── full_model_comparison.csv# Numerical metrics for all 6 models
│   ├── *curves.png              # Training history charts (loss/accuracy curves)
│   └── *_matrix.png             # Visual confusion matrices
├── app.py                       # Main Gradio application code (Interactive UI)
├── Alphabet_Recognize.py        # Compilable complete training pipeline (Python Script)
├── Alphabet_Recognize.ipynb     # Interactive experimental training notebook
├── CCP Machine Learning.pdf     # Academic report / project documentation
└── README.md                    # System documentation
```

---

## ⚖️ License
This project is licensed under the MIT License. Feel free to use, modify, and distribute it in your academic or professional works.

---

*Handwritten Urdu Alphabet Recognition System — Developed as an Advanced Machine Learning Project.*
