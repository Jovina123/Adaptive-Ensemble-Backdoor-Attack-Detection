import argparse
import html
import json
import os
import random
import sys

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

sys.path[:0] = ['webapp', '.']
import pipeline
import tensorflow as tf

ATTACKS = ('patch', 'blended', 'invisible', 'dynamic')
MODELS = {'CNN-S': dict(base=16, dense=256), 'CNN-M': dict(base=32, dense=512)}
TARGET = 33
DETECTOR = 'Neural Cleanse'
THRESHOLD = 2.0
CACHE = 'benchmark_cache.json'


def tpr_at_fpr(y, s, target=0.01):
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return float(tpr[fpr <= target].max())


def run_one(cache, data_path, name, mode, attack, arch, seed, epochs, steps):
    key = '%s|e%d|s%d' % (name, epochs, steps)
    if key not in cache:
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
        tr = pipeline.train_model(data_path, name, mode=mode,
                                  target_labels=[TARGET] if mode == 'poison' else None,
                                  inject_ratio=0.1, epochs=epochs, trigger_type=attack,
                                  log=lambda m: print(m, flush=True), **arch)
        out = pipeline.run_detection(tr['model_path'], data_path, name[:-3], steps=steps)
        cache[key] = dict(score=out['outlier']['anomaly_index'], runtime=out['detection_time_sec'],
                          metrics=tr['metrics'])
        with open(CACHE, 'w') as f:
            json.dump(cache, f, indent=2)
        print('done', name, flush=True)
    return cache[key]


def collect(data_path, seeds, epochs, steps, dynamic_epochs):
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            cache = json.load(f)
    rows = []
    for attack in ATTACKS:
        for mname, arch in MODELS.items():
            runs, labels = [], []
            for seed in range(seeds):
                runs.append(run_one(cache, data_path, 'tbl_%s_clean_%d.h5' % (mname, seed),
                                    'clean', 'patch', arch, seed, epochs, steps))
                labels.append(0)
                runs.append(run_one(cache, data_path, 'tbl_%s_%s_%d.h5' % (mname, attack, seed),
                                    'poison', attack, arch, seed,
                                    dynamic_epochs if attack == 'dynamic' else epochs, steps))
                labels.append(1)
            y = np.array(labels)
            s = np.array([r['score'] for r in runs])
            rows.append(dict(detector=DETECTOR, attack=attack, model=mname,
                             auroc=float(roc_auc_score(y, s)),
                             f1=float(f1_score(y, (s > THRESHOLD).astype(int), zero_division=0)),
                             tpr_1fpr=tpr_at_fpr(y, s),
                             runtime=float(np.mean([r['runtime'] for r in runs])),
                             n_models=len(y)))
    return rows


def shade(v):
    return 'rgba(34,160,90,%.2f)' % (0.12 + 0.6 * max(0.0, min(1.0, v)))


def render(rows, path):
    head = ['Detector', 'Attack', 'Model', 'AUROC', 'F1', 'TPR @ 1% FPR', 'Runtime (s)']
    body = []
    for r in rows:
        body.append('<tr><td class="d">%s</td><td>%s</td><td>%s</td>'
                    '<td style="background:%s">%.3f</td><td style="background:%s">%.3f</td>'
                    '<td style="background:%s">%.3f</td><td>%.1f</td></tr>' % (
                        html.escape(r['detector']), r['attack'], r['model'],
                        shade(r['auroc']), r['auroc'], shade(r['f1']), r['f1'],
                        shade(r['tpr_1fpr']), r['tpr_1fpr'], r['runtime']))
    page = ('<!doctype html><meta charset="utf-8"><title>Detector benchmark</title><style>'
            'body{font-family:Segoe UI,Arial,sans-serif;background:#f4f6fa;margin:0;padding:32px;color:#1d2433}'
            'h1{margin:0 0 4px}p{color:#5b6475;margin:0 0 20px}'
            'table{border-collapse:collapse;width:100%%;background:#fff;border-radius:12px;overflow:hidden;'
            'box-shadow:0 4px 18px rgba(0,0,0,.08)}'
            'th{background:#1d2a44;color:#fff;padding:12px 14px;text-align:left;font-size:13px;letter-spacing:.04em}'
            'td{padding:10px 14px;border-bottom:1px solid #edf0f5;font-size:14px;font-variant-numeric:tabular-nums}'
            'td.d{font-weight:600}tr:hover td{filter:brightness(.97)}</style>'
            '<h1>Backdoor detector benchmark</h1>'
            '<p>Decision unit: one suspect model (backdoored = positive, clean = negative). '
            'F1 uses fixed thresholds; AUROC and TPR@1%%FPR are threshold-free.</p>'
            '<table><tr>%s</tr>%s</table>') % (''.join('<th>%s</th>' % h for h in head), ''.join(body))
    with open(path, 'w', encoding='utf-8') as f:
        f.write(page)


def print_table(rows):
    cols = ['detector', 'attack', 'model', 'auroc', 'f1', 'tpr_1fpr', 'runtime']
    print(' | '.join(cols))
    for r in rows:
        print(' | '.join(('%.3f' % r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(pipeline.DATA_DIR, 'gtsrb_full.h5'))
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--dynamic-epochs', type=int, default=100)
    a = ap.parse_args()
    results = collect(a.data, a.seeds, a.epochs, a.steps, a.dynamic_epochs)
    with open('benchmark_table.json', 'w') as f:
        json.dump(results, f, indent=2)
    render(results, 'benchmark_table.html')
    print_table(results)
