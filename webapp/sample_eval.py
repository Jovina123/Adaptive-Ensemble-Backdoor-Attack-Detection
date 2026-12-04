import resource
import time

import numpy as np

from triggers import apply_trigger

DETECTORS = ('strip', 'scale', 'feature', 'frequency')


def peak_ram_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _predict(model, x):
    return np.asarray(model.predict(x, batch_size=512, verbose=0))


def _strip(model, images, overlays, count, rng):
    scores = []
    for start in range(0, len(images), 100):
        batch = images[start:start + 100]
        picks = overlays[rng.randint(0, len(overlays), (len(batch), count))]
        blended = np.clip(batch[:, None] + picks, 0, 255).reshape((-1,) + batch.shape[1:])
        probs = _predict(model, blended)
        entropy = -np.sum(probs * np.log2(probs + 1e-12), axis=1)
        scores.extend(-entropy.reshape(len(batch), count).mean(axis=1))
    return np.array(scores)


def _scale(model, images):
    base = _predict(model, images)
    labels = base.argmax(axis=1)
    kept = [_predict(model, np.clip(images * k, 0, 255)).argmax(axis=1) == labels for k in (2, 3, 4, 5)]
    return np.mean(kept, axis=0) + 0.001 * base.max(axis=1)


def _unit(v):
    v = v.reshape(len(v), -1)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def _feature(model, extractor, images, bank, bank_labels):
    labels = _predict(model, images).argmax(axis=1)
    similarity = _unit(_predict(extractor, images)).dot(bank.T)
    scores = np.zeros(len(images))
    for i, label in enumerate(labels):
        same = similarity[i][bank_labels == label]
        if len(same):
            k = min(5, len(same))
            scores[i] = 1.0 - np.sort(same)[-k:].mean()
        else:
            scores[i] = 1.0 - similarity[i].max()
    return scores


def _residual(images):
    padded = np.pad(images, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='edge')
    blur = sum(padded[:, i:i + images.shape[1], j:j + images.shape[2]]
               for i in range(3) for j in range(3)) / 9.0
    return np.abs(images - blur)


def _frequency(images, mean, std):
    z = ((_residual(images) - mean) / std).reshape(len(images), -1)
    top = max(1, z.shape[1] // 20)
    return np.maximum(np.sort(z, axis=1)[:, -top:].mean(axis=1), z.mean(axis=1) * 4)


def _pvalues(reference, scores):
    ordered = np.sort(reference)
    above = len(ordered) - np.searchsorted(ordered, scores, side='left')
    return (above + 1.0) / (len(ordered) + 1.0)


def _report(flagged_clean, flagged_poisoned):
    tp = int(flagged_poisoned.sum())
    fp = int(flagged_clean.sum())
    fn = len(flagged_poisoned) - tp
    tn = len(flagged_clean) - fp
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
    }


def sample_metrics(model, X, Y, target, trigger_type='patch', pattern_size=4, margin=1,
                   n=1000, overlays=64, target_fpr=0.05, seed=0):
    from tensorflow import keras
    start = time.time()
    rng = np.random.RandomState(seed)
    targets = [int(t) for t in np.atleast_1d(target)]
    order = rng.permutation(len(X))
    n = min(n, len(X) // 6)
    bank_x = X[order[:2 * n]]
    reference = X[order[2 * n:3 * n]]
    calib = X[order[3 * n:4 * n]]
    clean = X[order[4 * n:5 * n]]
    rest = order[5 * n:]
    source = X[rest[~np.isin(np.argmax(Y[rest], axis=1), targets)][:n]]
    poisoned = apply_trigger(source, trigger_type, pattern_size, margin, rng)
    attack_rate = float(np.mean(np.isin(_predict(model, poisoned).argmax(axis=1), targets)))

    extractor = keras.Model(model.inputs, model.layers[-2].output)
    bank = _unit(_predict(extractor, bank_x))
    bank_labels = np.argmax(Y[order[:2 * n]], axis=1)
    residual = _residual(bank_x)
    mean, std = residual.mean(axis=0), residual.std(axis=0) + 1.0

    def scores(images):
        return {
            'strip': _strip(model, images, bank_x, overlays, rng),
            'scale': _scale(model, images),
            'feature': _feature(model, extractor, images, bank, bank_labels),
            'frequency': _frequency(images, mean, std),
        }

    ref, cal, neg, pos = (scores(x) for x in (reference, calib, clean, poisoned))

    def fused(s):
        return np.min([_pvalues(ref[d], s[d]) for d in DETECTORS], axis=0)

    threshold = np.quantile(fused(cal), target_fpr)
    result = _report(fused(neg) < threshold, fused(pos) < threshold)
    result['sweep'] = {str(rate): _report(fused(neg) < np.quantile(fused(cal), rate),
                                         fused(pos) < np.quantile(fused(cal), rate))
                       for rate in (0.005, 0.01, 0.02, 0.05, 0.1)}
    result['per_detector'] = {}
    for d in DETECTORS:
        limit = np.quantile(cal[d], 1 - target_fpr)
        result['per_detector'][d] = _report(neg[d] > limit, pos[d] > limit)
    result.update({
        'trigger_type': trigger_type,
        'attack_success_rate': attack_rate,
        'sample_time_sec': time.time() - start,
        'peak_ram_mb': peak_ram_mb(),
    })
    return result
