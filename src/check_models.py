import traceback
import joblib
import json
from pathlib import Path

models = Path(__file__).resolve().parents[1] / 'saved_models'
print('Checking models in:', models)
try:
    print('Loading scaler...')
    scaler = joblib.load(models / 'scaler.pkl')
    print('scaler type:', type(scaler))

    print('Loading PCA...')
    pca = joblib.load(models / 'pca_model.pkl')
    try:
        ncomp = getattr(pca, 'n_components_', getattr(pca, 'n_components', None))
    except Exception:
        ncomp = None
    print('pca n_components:', ncomp)

    print('Loading classifier...')
    clf = joblib.load(models / 'classifier.pkl')
    print('classifier type:', type(clf))

    mp = models / 'label_mapping.json'
    if mp.exists():
        with open(mp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print('label_mapping keys:', list(data.get('mapping', {}).keys()))

    paths_p = models / 'image_paths.npy'
    if paths_p.exists():
        import numpy as np
        paths = np.load(paths_p)
        print('image_paths.npy length:', len(paths))

    print('Model check completed successfully')
except Exception:
    traceback.print_exc()
