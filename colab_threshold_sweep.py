import json
import sys

import h5py
import numpy as np

sys.path[:0] = ['webapp', '.']
import pipeline
from tensorflow.keras.models import load_model
from sample_eval import sample_metrics

with h5py.File('data/gtsrb_full.h5', 'r') as f:
    x, y = f['X_test'][()], f['Y_test'][()]

for kind in ('patch', 'blended', 'invisible', 'dynamic'):
    model = load_model('models/bench_%s.h5' % kind)
    runs = [sample_metrics(model, x, y, [33], trigger_type=kind, seed=s)['sweep'] for s in range(5)]
    for rate in runs[0]:
        values = []
        for key in ('accuracy', 'precision', 'recall', 'f1_score', 'fpr', 'fnr'):
            v = np.array([r[rate][key] for r in runs]) * 100
            values.append('%s=%.2f+-%.2f' % (key, v.mean(), v.std()))
        print('SWEEP', kind, rate, ' '.join(values), flush=True)
print('SWEEPDONE')
