import numpy as np

TRIGGER_TYPES = ('patch', 'blended', 'invisible', 'dynamic')


def apply_trigger(images, kind='patch', pattern_size=4, margin=1, rng=None):
    if kind not in TRIGGER_TYPES:
        raise ValueError('unknown trigger type: %s' % kind)
    out = np.array(images, dtype='float32')
    n, h, w, c = out.shape
    fixed = np.random.RandomState(1234)
    if kind == 'patch':
        out[:, h - margin - pattern_size:h - margin, w - margin - pattern_size:w - margin] = 255.0
    elif kind == 'blended':
        pattern = fixed.randint(0, 256, (h, w, c)).astype('float32')
        out = 0.8 * out + 0.2 * pattern
    elif kind == 'invisible':
        noise = fixed.choice([-6.0, 6.0], (h, w, c)).astype('float32')
        out = out + noise
    else:
        rng = rng or np.random
        size = max(pattern_size, 5)
        board = ((np.indices((size, size)).sum(axis=0) % 2) * 255.0)[..., None]
        for img in out:
            y = rng.randint(0, h - size + 1)
            x = rng.randint(0, w - size + 1)
            img[y:y + size, x:x + size] = board
    return np.clip(out, 0, 255).astype('float32')
