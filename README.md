# 🐱🐶 Cats vs Dogs — Unsupervised Spectral Clustering
Full Project: Training + GUI + Web App + Batch Tester

This project uses Spectral Clustering, a powerful unsupervised machine learning method, to separate cat and dog images without using labels during training.
It includes:

✔ A full training pipeline

✔ A Tkinter GUI for local testing

✔ A Flask web interface with upload + timing + correctness checks
<img width="1746" height="532" alt="Image" src="https://github.com/user-attachments/assets/a3ac4fbc-4dc7-4e8a-9d73-a2d4e6797df8" />

✔ A 15-image batch evaluation tool
<img width="1742" height="871" alt="Image" src="https://github.com/user-attachments/assets/9ef4358a-ad06-41f7-8833-71105455bdda" />


Because the learning is unsupervised, no labels guide the model.
Clusters are later mapped to "cat" or "dog" using filenames only for evaluation—not training.

📌 Why Spectral Clustering Shows Lower Accuracy
(Why this is expected and normal)

Spectral Clustering is mathematically strong but not ideal for separating cats and dogs in raw pixel-level feature space.

Reasons accuracy is limited

Cats and dogs overlap massively in low-level features

Fur colors appear in both

Backgrounds, lighting, and poses vary more than species

Histograms and HOG features capture texture + color, not species identity

Spectral Clustering assumes natural, geometric clusters
Cats and dogs do not form two neat clusters; instead their features form a noisy continuum.

Unsupervised = no feedback
The model only groups similar-looking images without knowing the true class.

Graph affinity sensitivity
The similarity graph depends heavily on:

number of neighbors

feature scaling

PCA dimensionality
Small changes = very different clusters.

Expected Result

Typical spectral clustering accuracy for Cats vs Dogs: 70%–90%, rarely above that.

This is a fundamental limitation of unsupervised clustering on natural images—not a coding issue.

🌈 How Spectral Clustering Works in This Project

The training pipeline extracts visual features, converts them into a similarity graph, computes graph Laplacian eigenvectors, and clusters them.

Pipeline Overview
Images → Feature Extraction → Standardization → PCA → Spectral Clustering → Cluster Labels

1. Feature Extraction

Implemented in src/utils.py:

RGB histograms

HOG (Histogram of Oriented Gradients)

Optionally combined into one feature vector

2. Scaling + PCA

Before clustering:

StandardScaler → normalize

PCA → reduce high-dimensional pixel features to 50–120 components

3. Graph Construction

Spectral Clustering builds a k-nearest neighbor graph:

Nodes = images
Edges = “this image looks similar to that one”

4. Laplacian Eigenmaps

Compute eigenvectors of the normalized Laplacian:

L = D^-1/2 (D - A) D^-1/2


These eigenvectors represent images in a new “spectral space” where clusters are more separable.

5. KMeans on Eigenvectors

Finally, scikit-learn runs KMeans on the eigen-space to produce clusters.

🚀 Better Machine Learning Methods (to improve accuracy)

Spectral Clustering works, but better alternatives exist.

1. CNN-based Supervised Classification (best accuracy)

Use models such as:

ResNet

EfficientNet

MobileNetV3

VGG16

Accuracy: 95%–99%

2. CNN Feature Extraction + Clustering

Use deep embeddings instead of raw histograms.

Methods:

KMeans

DBSCAN / HDBSCAN

Gaussian Mixture Models

Spectral Clustering (improved!)

Accuracy often >95%, still unsupervised.

3. Self-Supervised Learning

Modern SSL approaches:

SimCLR

BYOL

DINO

SwAV

They learn meaningful features without labels.

4. Semi-Supervised Learning

Use only small number of real labels:

Label Spreading

FixMatch

Pseudo-labeling

📂 Project Structure

(Matches your actual folder layout exactly)

CatsDogs_SpectralClustering/
│
├── dataset/train/               # 25k Kaggle cat & dog images (not included in repo)
│
├── notebooks/                   # Jupyter experiments & experiments (optional)
│
├── saved_models/                # Saved scaler, PCA, clusters, label map, etc.
│
├── src/
│   ├── check_models.py          # Verifies model files exist and load properly
│   ├── gui.py                   # Desktop Tkinter image predictor
│   ├── inspect_clusters.py      # Analyze clusters, compute mapping, evaluate purity
│   ├── train.py                 # FULL unsupervised spectral clustering pipeline
│   ├── utils.py                 # Image loading + feature extraction (HOG, histograms)
│   └── web.py                   # Flask web application (upload / batch testing)
│
├── templates/
│   ├── index.html               # Main upload UI
│   ├── batch.html               # Batch testing results
│
├── tmp_uploads/                 # Temporary upload directory used by Flask
│
├── .gitignore                   # Ignore dataset, model files, caches, etc.
├── README.md                    # This documentation
└── requirements.txt             # All dependencies

📘 File-by-File Explanation
🔧 src/train.py

The core training script:

Load dataset images

Extract features (RGB hist, HOG, combined)

Scale → PCA

Apply Spectral Clustering

Save:

scaler.pkl

pca_model.pkl

cluster_labels.npy

image_paths.npy

knn_classifier.pkl (used for fast prediction)

label_mapping.json (computed later)

📊 src/inspect_clusters.py

Cluster inspection + evaluation:

Determine majority label in each cluster

Compute cluster purity

Generate label_mapping.json

Optionally print statistics

This script does not use labels for training, only for mapping/evaluation.

🧪 src/check_models.py

Utility for debugging trained models:

Confirms models exist

Confirms they can be loaded

Reports missing files

Useful after retraining.

🖥 src/gui.py

Tkinter graphical interface:

Upload an image

Run prediction

Show result + runtime

Display correctness if filename includes “cat”/“dog”

🌐 src/web.py

Flask web application.

/

Upload a single image:

preview

processing speed

predicted label

correctness (if filename encodes truth)

/batch

Runs a 15-image benchmark, showing:

each image thumbnail

predicted label

true label

runtime

overall batch accuracy

🔧 src/utils.py

Core utility module:

image loading

resizing

RGB histogram extraction

HOG feature extraction

feature concatenation

batch feature extraction

🖼 templates/*.html

HTML templates for Flask UI (Bootstrap-styled).

🛠 Installation
pip install -r requirements.txt

🏋️‍♂️ Train the model
python src/train.py --dataset_dir dataset/train --feature combined --output_dir saved_models

🔍 Inspect clusters
python src/inspect_clusters.py --models_dir saved_models

🖥 Run GUI
python src/gui.py

🌐 Run Web App
python src/web.py


Visit:

http://127.0.0.1:5000

🔮 Future Enhancements
1. Use CNN embeddings instead of raw histograms

Massive accuracy boost without any labels.

2. Add interactive cluster visualization

t-SNE / UMAP 2D embeddings in the web UI.

3. Switch to self-supervised feature extraction

SimCLR / BYOL for semantic clustering.

4. Docker container for easy deployment

Add Dockerfile + docker-compose.yml.

5. GPU-accelerated feature extraction

Use torch/h5py to store deep embeddings.

6. Convert web UI into a full Gradio app

Easier to deploy on HuggingFace Spaces."# CatsDogs_SpectralClustering" 
