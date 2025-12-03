import os
import glob
import random
import argparse
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import SpectralClustering
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score

from src.utils import batch_extract, batch_extract_features


def find_image_files(dataset_dir):
    exts = ("*.jpg", "*.jpeg", "*.png")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(dataset_dir, e)))
    files = sorted(files)
    return files


def main(dataset_dir, sample_size, output_dir, bins, pca_components, neighbors, feature, hog_size):
    os.makedirs(output_dir, exist_ok=True)
    print("Collecting image files...")
    files = find_image_files(dataset_dir)
    if len(files) == 0:
        raise SystemExit(f"No images found in {dataset_dir}")
    print(f"Found {len(files)} images")

    if sample_size is not None and sample_size < len(files):
        files = random.sample(files, sample_size)
        print(f"Sampling {len(files)} images for training")

    print(f"Extracting features (type={feature}) (this may take a while)...")
    if feature == "hist":
        X, valid_paths = batch_extract_features(files, bins=bins, size=(150, 150), feature="hist")
    elif feature == "hog":
        X, valid_paths = batch_extract_features(files, feature="hog", hog_size=hog_size)
    elif feature == "combined":
        X, valid_paths = batch_extract_features(files, bins=bins, size=(150, 150), feature="combined", hog_size=hog_size)
    else:
        raise SystemExit(f"Unknown feature type: {feature}")
    if X.shape[0] == 0:
        raise SystemExit("No valid images to process")
    print(f"Extracted features for {X.shape[0]} images -> feature dim: {X.shape[1]}")

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca = PCA(n_components=min(pca_components, Xs.shape[1]), random_state=42)
    Xp = pca.fit_transform(Xs)
    print(f"PCA reduced to {Xp.shape[1]} components")

    print("Running Spectral Clustering (affinity=nearest_neighbors)...")
    spectral = SpectralClustering(
        n_clusters=2,
        affinity="nearest_neighbors",
        n_neighbors=neighbors,
        assign_labels="kmeans",
        random_state=42,
        n_jobs=-1,
    )
    labels = spectral.fit_predict(Xp)
    print("Clustering finished")

    if len(set(labels)) > 1:
        sil = silhouette_score(Xp, labels)
        print(f"Silhouette Score: {sil:.4f}")
    else:
        sil = None
        print("Only one cluster found; silhouette score not available")

    # Train a small labeler so GUI can predict new samples
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(Xp, labels)

    # Save models and metadata
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    joblib.dump(pca, os.path.join(output_dir, "pca_model.pkl"))
    joblib.dump(knn, os.path.join(output_dir, "classifier.pkl"))
    np.save(os.path.join(output_dir, "image_paths.npy"), np.array(valid_paths))
    np.save(os.path.join(output_dir, "cluster_labels.npy"), np.array(labels))

    print(f"Saved scaler, PCA and classifier to {output_dir}")
    if sil is not None:
        print(f"Final silhouette score: {sil:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train spectral clustering on images")
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Path to dataset folder")
    parser.add_argument("--sample_size", type=int, default=1500, help="Number of images to sample (for memory efficiency)")
    parser.add_argument("--output_dir", type=str, default="saved_models", help="Directory to save models")
    parser.add_argument("--bins", type=int, default=32, help="Histogram bins per channel")
    parser.add_argument("--pca_components", type=int, default=30, help="Number of PCA components")
    parser.add_argument("--neighbors", type=int, default=10, help="Neighbors for affinity graph")
    parser.add_argument("--feature", type=str, default="combined", choices=["hist", "hog", "combined"], help="Feature type: hist, hog, or combined")
    parser.add_argument("--hog_size", type=int, nargs=2, default=[128, 128], help="HOG window size (width height), e.g. --hog_size 128 128")
    args = parser.parse_args()

    hog_size = tuple(args.hog_size)
    main(args.dataset_dir, args.sample_size, args.output_dir, args.bins, args.pca_components, args.neighbors, args.feature, hog_size)
