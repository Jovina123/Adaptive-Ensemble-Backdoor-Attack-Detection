import resource
import time

import numpy as np

from injection_utils import construct_mask_box


def peak_ram_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _entropy(model, images, overlays, count, rng):
    scores = []
    for start in range(0, len(images), 100):
        batch = images[start:start + 100]
        picks = overlays[rng.integers(0, len(overlays), (len(batch), count))]
        blended = np.clip(batch[:, None] + picks, 0, 255).reshape((-1,) + batch.shape[1:])
        probs = np.asarray(model.predict(blended, batch_size=512, verbose=0))
        ent = -np.sum(probs * np.log2(probs + 1e-12), axis=1)
        scores.extend(ent.reshape(len(batch), count).mean(axis=1))
    return np.array(scores)


def sample_metrics(model, X, Y, target, pattern_size=4, margin=1,
                   n=1000, overlays=64, target_fpr=0.01, seed=0):
    start = time.time()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n = min(n, len(X) // 4)
    pool = X[order[:n]]
    calib = X[order[n:2 * n]]
    clean = X[order[2 * n:3 * n]]
    rest = order[3 * n:]
    targets = [int(t) for t in np.atleast_1d(target)]
    source = X[rest[~np.isin(np.argmax(Y[rest], axis=1), targets)][:n]]
    mask, pattern = construct_mask_box(
        target_ls=targets[:1], image_shape=X.shape[1:],
        pattern_size=pattern_size, margin=margin)[targets[0]][0]
    poisoned = (mask * pattern + (1 - mask) * source).astype('float32')
    attack_rate = float(np.mean(np.isin(np.argmax(model.predict(poisoned, verbose=0), axis=1), targets)))
    threshold = np.quantile(_entropy(model, calib, pool, overlays, rng), target_fpr)
    flagged_clean = _entropy(model, clean, pool, overlays, rng) < threshold
    flagged_poisoned = _entropy(model, poisoned, pool, overlays, rng) < threshold
    tp = int(flagged_poisoned.sum())
    fp = int(flagged_clean.sum())
    fn = len(poisoned) - tp
    tn = len(clean) - fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        'precision': precision,
        'recall': recall,
        'f1_score': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        'fpr': fp / (fp + tn) if fp + tn else 0.0,
        'fnr': fn / (fn + tp) if fn + tp else 0.0,
        'attack_success_rate': attack_rate,
        'sample_time_sec': time.time() - start,
        'peak_ram_mb': peak_ram_mb(),
    }
