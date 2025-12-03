import os
import cv2
import numpy as np


def load_image(path, size=(150, 150)):
    """Load an image from `path`, convert to RGB and resize."""
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"Unable to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def extract_rgb_hist(image_or_path, bins=32, size=(150, 150)):
    """Extract normalized RGB histogram (concatenated) with `bins` per channel.

    Returns a 1D numpy array of length 3*bins.
    """
    if isinstance(image_or_path, str):
        img = load_image(image_or_path, size)
    else:
        img = image_or_path
    chans = cv2.split(img)
    hist_list = []
    for ch in chans:
        h = cv2.calcHist([ch], [0], None, [bins], [0, 256])
        h = h.flatten()
        hist_list.append(h)
    hist = np.concatenate(hist_list).astype("float32")
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def batch_extract(paths, bins=32, size=(150, 150)):
    """Extract histograms for a list of file paths. Returns (X, valid_paths).

    Skips unreadable images.
    """
    features = []
    valid_paths = []
    for p in paths:
        try:
            h = extract_rgb_hist(p, bins=bins, size=size)
            features.append(h)
            valid_paths.append(p)
        except Exception:
            # skip bad image
            continue
    if len(features) == 0:
        return np.empty((0, bins * 3), dtype="float32"), []
    X = np.vstack(features)
    return X, valid_paths


def extract_hog(image_or_path, size=(128, 128), win_size=(128, 128), cell_size=(8, 8), block_size=(16, 16), nbins=9):
    """Extract HOG features using OpenCV HOGDescriptor.

    The image is converted to grayscale and resized to `size` before computing HOG.
    Returns a 1D numpy array of HOG descriptors (float32).
    """
    if isinstance(image_or_path, str):
        img = load_image(image_or_path, size=size)
        # load_image returns RGB; convert to gray
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        img = image_or_path
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    win_w, win_h = win_size
    # cv2.HOGDescriptor expects sizes as (width, height)
    hog = cv2.HOGDescriptor(_winSize=(win_w, win_h),
                            _blockSize=(block_size[0], block_size[1]),
                            _blockStride=(cell_size[0], cell_size[1]),
                            _cellSize=(cell_size[0], cell_size[1]),
                            _nbins=nbins)

    # ensure gray image matches win_size
    gray_rs = cv2.resize(gray, (win_w, win_h), interpolation=cv2.INTER_AREA)
    desc = hog.compute(gray_rs)
    if desc is None:
        return np.zeros((0,), dtype="float32")
    desc = desc.flatten().astype("float32")
    # L2-normalize
    norm = np.linalg.norm(desc)
    if norm > 0:
        desc /= norm
    return desc


def batch_extract_features(paths, bins=32, size=(150, 150), feature="hist", hog_size=(128, 128)):
    """Extract features for a list of file paths.

    feature: 'hist', 'hog', or 'combined'
    Returns (X, valid_paths)
    """
    features = []
    valid_paths = []
    for p in paths:
        try:
            if feature == "hist":
                h = extract_rgb_hist(p, bins=bins, size=size)
            elif feature == "hog":
                h = extract_hog(p, size=hog_size, win_size=hog_size)
            elif feature == "combined":
                h_hist = extract_rgb_hist(p, bins=bins, size=size)
                h_hog = extract_hog(p, size=hog_size, win_size=hog_size)
                if h_hist.size == 0 or h_hog.size == 0:
                    continue
                h = np.concatenate([h_hist, h_hog]).astype("float32")
            else:
                raise ValueError(f"Unknown feature type: {feature}")
            if h.size == 0:
                continue
            features.append(h)
            valid_paths.append(p)
        except Exception:
            continue
    if len(features) == 0:
        return np.empty((0, 0), dtype="float32"), []
    X = np.vstack(features)
    return X, valid_paths
