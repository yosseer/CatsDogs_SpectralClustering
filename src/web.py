import os
import time
import json
import urllib.parse
from pathlib import Path
from io import BytesIO

from flask import Flask, render_template, request, send_file, redirect, url_for
from PIL import Image
import numpy as np
import joblib

from src.utils import extract_rgb_hist


APP_ROOT = Path(__file__).resolve().parents[1]


def load_models(models_dir: str):
    models_dir = Path(models_dir)
    scaler = joblib.load(models_dir / 'scaler.pkl')
    pca = joblib.load(models_dir / 'pca_model.pkl')
    clf = joblib.load(models_dir / 'classifier.pkl')
    mapping = None
    mapping_p = models_dir / 'label_mapping.json'
    if mapping_p.exists():
        try:
            with open(mapping_p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            mapping = {int(k): v for k, v in data.get('mapping', {}).items()}
        except Exception:
            mapping = None
    return scaler, pca, clf, mapping


app = Flask(__name__, template_folder=str(APP_ROOT / 'templates'))

# Configure default models folder
DEFAULT_MODELS = APP_ROOT / 'saved_models'
scaler, pca, clf, label_mapping = load_models(DEFAULT_MODELS)


def predict_from_image_pil(img_pil):
    # convert to RGB and extract histogram
    img = img_pil.convert('RGB')
    # Save to temporary BytesIO for utils which accepts path or array
    arr = np.array(img)
    feat = extract_rgb_hist(arr)
    feat = feat.reshape(1, -1)
    Xs = scaler.transform(feat)
    Xp = pca.transform(Xs)
    pred = int(clf.predict(Xp)[0])
    proba = None
    try:
        proba = float(np.max(clf.predict_proba(Xp)))
    except Exception:
        proba = None
    human = None
    if label_mapping is not None:
        human = label_mapping.get(pred, None)
    return pred, human, proba


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    uploaded_img_url = None
    if request.method == 'POST':
        f = request.files.get('image')
        if f:
            img = Image.open(f.stream).convert('RGB')
            start = time.perf_counter()
            pred, human, proba = predict_from_image_pil(img)
            elapsed = time.perf_counter() - start

            # Determine 'true' label if filename contains cat/dog
            filename = f.filename or ''
            fname_low = filename.lower()
            true_label = None
            if 'cat' in fname_low:
                true_label = 'cat'
            elif 'dog' in fname_low:
                true_label = 'dog'

            mapped = human if human is not None else f'cluster {pred}'
            correct = None
            if true_label is not None:
                correct = (mapped.lower().startswith(true_label))

            # To display the uploaded image, encode into bytes and serve via send_file route
            bio = BytesIO()
            img.save(bio, format='JPEG')
            bio.seek(0)
            token = str(int(time.time() * 1000))
            tmp_dir = APP_ROOT / 'tmp_uploads'
            tmp_dir.mkdir(exist_ok=True)
            out_p = tmp_dir / f'{token}.jpg'
            with open(out_p, 'wb') as outfh:
                outfh.write(bio.read())

            uploaded_img_url = url_for('serve_tmp', filename=f'{token}.jpg')
            result = {
                'pred_cluster': pred,
                'pred_label': mapped,
                'probability': proba,
                'time_s': elapsed,
                'true_label': true_label,
                'correct': correct,
            }
    return render_template('index.html', result=result, uploaded_img_url=uploaded_img_url)


@app.route('/serve_tmp/<path:filename>')
def serve_tmp(filename):
    p = APP_ROOT / 'tmp_uploads' / filename
    if not p.exists():
        return 'Not found', 404
    return send_file(str(p), mimetype='image/jpeg')


@app.route('/batch', methods=['GET'])
def batch_test():
    # sample 15 random images from saved_models/image_paths.npy
    images_p = DEFAULT_MODELS / 'image_paths.npy'
    if not images_p.exists():
        return 'No image_paths.npy found in saved_models', 400
    paths = np.load(images_p)
    if len(paths) == 0:
        return 'No images recorded', 400
    rng = np.random.default_rng(seed=int(time.time()))
    idx = rng.choice(len(paths), size=min(15, len(paths)), replace=False)
    chosen = paths[idx]

    results = []
    total_time = 0.0
    for p in chosen:
        # load image
        try:
            img = Image.open(p).convert('RGB')
        except Exception:
            continue
        start = time.perf_counter()
        pred, human, proba = predict_from_image_pil(img)
        elapsed = time.perf_counter() - start
        total_time += elapsed
        # infer true label from filename
        name = Path(p).name.lower()
        true_label = None
        if name.startswith('cat') or 'cat' in name:
            true_label = 'cat'
        elif name.startswith('dog') or 'dog' in name:
            true_label = 'dog'
        mapped = human if human is not None else f'cluster {pred}'
        correct = None
        if true_label is not None:
            correct = mapped.lower().startswith(true_label)
        results.append({
            'path': str(p),
            'pred_cluster': int(pred),
            'pred_label': mapped,
            'probability': proba,
            'time_s': elapsed,
            'true_label': true_label,
            'correct': correct,
        })

    acc = sum(1 for r in results if r['correct']) / len(results) if results else 0.0
    avg_time = total_time / len(results) if results else 0.0

    # For time complexity note: KNN predict on PCA features is O(n_features * k) per sample (approx)
    time_note = 'Empirical average prediction time shown; theoretical KNN predict complexity is O(n_features * k) per sample.'

    # Provide image URLs for display (encoded path)
    for r in results:
        r['url'] = url_for('serve_file', path=urllib.parse.quote(r['path']))

    return render_template('batch.html', results=results, accuracy=acc, avg_time=avg_time, time_note=time_note)


@app.route('/file')
def serve_file():
    q = request.args.get('path')
    if not q:
        return 'Missing path', 400
    p = urllib.parse.unquote(q)
    p = Path(p)
    if not p.exists():
        return 'File not found', 404
    return send_file(str(p), mimetype='image/jpeg')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
