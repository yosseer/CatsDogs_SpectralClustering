import os
import json
import numpy as np
from collections import Counter
from pathlib import Path


def infer_true_label_from_filename(path):
    name = Path(path).name.lower()
    if name.startswith('cat'):
        return 'cat'
    if name.startswith('dog'):
        return 'dog'
    # fallback: try to find substring
    if 'cat' in name:
        return 'cat'
    if 'dog' in name:
        return 'dog'
    return 'unknown'


def compute_mapping(models_dir):
    models_dir = Path(models_dir)
    paths_p = models_dir / 'image_paths.npy'
    labels_p = models_dir / 'cluster_labels.npy'
    if not (paths_p.exists() and labels_p.exists()):
        raise FileNotFoundError("Required files not found in models_dir: image_paths.npy and cluster_labels.npy")

    paths = np.load(paths_p)
    labels = np.load(labels_p)
    if len(paths) != len(labels):
        raise ValueError("image_paths.npy and cluster_labels.npy lengths differ")

    mapping = {}
    cluster_info = {}
    total_correct = 0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        true_labels = [infer_true_label_from_filename(paths[i]) for i in idx]
        cnt = Counter(true_labels)
        most_common, most_count = cnt.most_common(1)[0]
        cluster_info[int(c)] = {
            'size': int(len(idx)),
            'majority_label': most_common,
            'majority_count': int(most_count),
            'counts': dict(cnt)
        }
        total_correct += most_count

    overall_purity = total_correct / len(labels)
    # mapping: cluster -> majority_label
    for c, info in cluster_info.items():
        mapping[int(c)] = info['majority_label']

    out = {
        'mapping': mapping,
        'cluster_info': cluster_info,
        'overall_purity': float(overall_purity),
        'n_samples': int(len(labels))
    }

    out_p = models_dir / 'label_mapping.json'
    with open(out_p, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    print(f"Saved label mapping and stats to: {out_p}")
    print(f"Overall purity (approx. accuracy if filenames indicate true labels): {overall_purity:.4f}")
    for c, info in cluster_info.items():
        print(f"Cluster {c}: size={info['size']}, majority={info['majority_label']} ({info['majority_count']})")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Inspect cluster assignments and build mapping to true labels (if filenames indicate).')
    parser.add_argument('--models_dir', type=str, default='../saved_models', help='Directory with image_paths.npy and cluster_labels.npy')
    args = parser.parse_args()
    compute_mapping(args.models_dir)
