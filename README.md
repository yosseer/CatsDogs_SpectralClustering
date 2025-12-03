<h1 align="center">🐱🐶 Cats vs Dogs: Unsupervised Spectral Clustering</h1>

<p align="center"><strong>Full Project: Training + GUI + Web App + Batch Tester</strong></p>
<p align="center">
  <img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%" />
</p>

<p>
This project uses <strong>Spectral Clustering</strong>, a powerful unsupervised machine learning method, 
to separate cat and dog images <strong>without using labels during training</strong>.
It includes:
</p>

<ul>
  <li> A full training pipeline</li>
  <li> A Tkinter GUI for local testing</li>
  <li> A Flask web interface with upload + timing + correctness checks</li>
</ul>

<p>
  <img width="1746" height="532" src="https://github.com/user-attachments/assets/a3ac4fbc-4dc7-4e8a-9d73-a2d4e6797df8" alt="Web App Screenshot" />
</p>

<ul>
  <li> A 15-image batch evaluation tool</li>
</ul>

<p>
  <img width="1742" height="871" src="https://github.com/user-attachments/assets/9ef4358a-ad06-41f7-8833-71105455bdda" alt="Batch Tester Screenshot" />
</p>

<p>
Because the learning is <strong>unsupervised</strong>, no labels guide the model.<br>
Clusters are later mapped to "cat" or "dog" using filenames only for evaluation; not for training.
</p>

<h2>📌 Why Spectral Clustering Shows Lower Accuracy (Expected + Normal)</h2>

<p>
Spectral Clustering is mathematically strong but not ideal for separating cats and dogs in raw pixel-level feature space.
</p>

<p><strong>Reasons accuracy is limited:</strong></p>
<ul>
  <li>Cats and dogs overlap massively in low-level features</li>
  <li>Fur colors appear in both</li>
  <li>Backgrounds, lighting, and poses vary more than species</li>
  <li>Histograms and HOG features capture texture + color, not species identity</li>
  <li>Spectral Clustering assumes neat clusters; cat/dog images form a noisy continuum</li>
</ul>

<p><strong>Unsupervised = no feedback</strong><br>
The model groups similar-looking images without knowing the true class.</p>

<p><strong>Graph affinity sensitivity</strong><br>
Similarity depends on:
<ul>
  <li>k-nearest neighbors</li>
  <li>feature scaling</li>
</ul>
</p>

<p><strong>PCA dimensionality</strong><br>
Small changes → very different clusters.</p>

<h3>Expected Result</h3>
<p>Typical spectral clustering accuracy for Cats vs Dogs: <strong>60%–90%</strong>.<br>
Rarely above that — this is a fundamental limitation of unsupervised image clustering.</p>

<hr />

<h2>🌈 How Spectral Clustering Works in This Project</h2>

<p>The training pipeline extracts visual features, constructs a similarity graph, computes Laplacian eigenvectors, and clusters them.</p>

<h3>Pipeline Overview</h3>
<p><strong>Images → Feature Extraction → Standardization → PCA → Spectral Clustering → Cluster Labels</strong></p>

<h3>1. Feature Extraction</h3>
<p>Implemented in <code>src/utils.py</code>:</p>
<ul>
  <li>RGB histograms</li>
  <li>HOG (Histogram of Oriented Gradients)</li>
  <li>Optionally combined</li>
</ul>

<h3>2. Scaling + PCA</h3>
<ul>
  <li><code>StandardScaler</code></li>
  <li><code>PCA</code> to reduce to 50–120 components</li>
</ul>

<h3>3. Graph Construction</h3>
<p>Spectral clustering builds a k-NN graph:</p>
<ul>
  <li>Nodes = images</li>
  <li>Edges = visual similarity</li>
</ul>

<h3>4. Laplacian Eigenmaps</h3>

<pre>
L = D^{-1/2} (D - A) D^{-1/2}
</pre>

<h3>5. KMeans on Eigenvectors</h3>
<p>Final clustering step using scikit-learn.</p>

<hr />

<h2>🚀 Better Machine Learning Methods (Higher Accuracy)</h2>

<h3>1. CNN-based Supervised Classification</h3>
<ul>
  <li>ResNet</li>
  <li>EfficientNet</li>
  <li>MobileNetV3</li>
  <li>VGG16</li>
</ul>

<h3>2. CNN Feature Extraction + Clustering</h3>
<ul>
  <li>KMeans</li>
  <li>DBSCAN / HDBSCAN</li>
  <li>GMM</li>
  <li>Spectral Clustering (improved)</li>
</ul>

<h3>3. Self-Supervised Learning</h3>
<ul>
  <li>SimCLR</li>
  <li>BYOL</li>
  <li>DINO</li>
  <li>SwAV</li>
</ul>

<h3>4. Semi-Supervised Learning</h3>
<ul>
  <li>Label Spreading</li>
  <li>FixMatch</li>
  <li>Pseudo-labeling</li>
</ul>

<hr />

<h2>📂 Project Structure</h2>

<pre>
CatsDogs_SpectralClustering/
│
├── dataset/train/               # Kaggle dataset (not included)
│
├── notebooks/                   # Jupyter notebooks
│
├── saved_models/                # PCA, scaler, labels, etc.
│
├── src/
│   ├── check_models.py
│   ├── gui.py
│   ├── inspect_clusters.py
│   ├── train.py
│   ├── utils.py
│   └── web.py
│
├── templates/
│   ├── index.html
│   ├── batch.html
│
├── tmp_uploads/
│
├── .gitignore
├── README.md
└── requirements.txt
</pre>

<h2>📖 Dataset</h2>
<p>
We use the dataset from the <a href="https://www.kaggle.com/competitions/dogs-vs-cats/rules" target="_blank" rel="noopener noreferrer">
Kaggle “Dogs vs. Cats” competition
</a> — the training images should be placed under <code>dataset/train/</code>.  
Note: The dataset is not included in this repository.
</p>


<h2>📘 File-by-File Explanation</h2>

<h3>🔧 src/train.py</h3>
<ul>
  <li>Loads dataset</li>
  <li>Extracts features (hist, HOG, combined)</li>
  <li>Scale → PCA → Spectral Clustering</li>
  <li>Saves models:</li>
  <ul>
    <li>scaler.pkl</li>
    <li>pca_model.pkl</li>
    <li>cluster_labels.npy</li>
    <li>image_paths.npy</li>
    <li>knn_classifier.pkl</li>
    <li>label_mapping.json</li>
  </ul>
</ul>

<h3>📊 src/inspect_clusters.py</h3>
<ul>
  <li>Inspect clusters</li>
  <li>Compute purity</li>
  <li>Generate label mapping</li>
</ul>

<h3>🧪 src/check_models.py</h3>
<ul>
  <li>Verifies model files</li>
  <li>Checks loadability</li>
</ul>

<h3>🖥 src/gui.py</h3>
<ul>
  <li>Tkinter GUI</li>
  <li>Image upload + prediction + runtime</li>
</ul>

<h3>🌐 src/web.py</h3>
<ul>
  <li>Flask web interface</li>
  <li>Single image prediction</li>
  <li>Batch (15-image) benchmark</li>
</ul>

<h3>🔧 src/utils.py</h3>
<ul>
  <li>Image loading</li>
  <li>Histogram extraction</li>
  <li>HOG features</li>
  <li>Batch processing</li>
</ul>

<hr />

<h2>🛠 Installation</h2>

<pre>pip install -r requirements.txt</pre>

<h2>🏋️‍♂️ Train the model</h2>

<pre>python src/train.py --dataset_dir dataset/train --feature combined --output_dir saved_models</pre>

<h2>🔍 Inspect clusters</h2>

<pre>python src/inspect_clusters.py --models_dir saved_models</pre>

<h2>🖥 Run GUI</h2>

<pre>python src/gui.py</pre>

<h2>🌐 Run Web App</h2>

<pre>python src/web.py</pre>

<p>Visit: <code>http://127.0.0.1:5000</code></p>

<hr />

<h2>🔮 Future Enhancements</h2>

<ol>
  <li>Use CNN embeddings instead of raw histograms</li>
  <li>Add visual cluster exploration (t-SNE, UMAP)</li>
  <li>Switch to self-supervised models (SimCLR/BYOL)</li>
  <li>Add Docker container</li>
  <li>GPU-accelerated feature extraction</li>
  <li>Convert to Gradio app</li>
</ol>
<p align="center">
  <img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%" />
</p>
