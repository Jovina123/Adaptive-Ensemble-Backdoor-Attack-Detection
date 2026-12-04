import json
import os
import sys

import h5py
import numpy as np
from torchvision.datasets import GTSRB

sys.path[:0] = ['webapp', '.']
import pipeline
from sample_eval import sample_metrics


def load(split):
    data = GTSRB('/content/gtsrb', split=split, download=True)
    x = np.stack([np.asarray(im.convert('RGB').resize((32, 32)), dtype='float32') for im, _ in data])
    y = np.eye(43, dtype='float32')[[label for _, label in data]]
    return x, y


path = os.path.join(pipeline.DATA_DIR, 'gtsrb_full.h5')
x_train, y_train = load('train')
x_test, y_test = load('test')
with h5py.File(path, 'w') as f:
    for key, value in (('X_train', x_train), ('Y_train', y_train), ('X_test', x_test), ('Y_test', y_test)):
        f.create_dataset(key, data=value)

from tensorflow.keras.models import load_model

results = {}
for kind in ('patch', 'blended', 'invisible', 'dynamic'):
    trained = pipeline.train_model(path, 'bench_%s.h5' % kind, mode='poison', target_labels=[33],
                                   inject_ratio=0.1, epochs=10, trigger_type=kind,
                                   log=lambda m: print(m, flush=True))
    result = sample_metrics(load_model(trained['model_path']), x_test, y_test, [33], trigger_type=kind)
    result['clean_accuracy'] = trained['metrics']['test_accuracy']
    result['execution_time_sec'] = result['sample_time_sec']
    results[kind] = result
    print('RESULT', kind, json.dumps(result), flush=True)
    with open('benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)
