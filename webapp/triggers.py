import numpy as np
from scipy.ndimage import map_coordinates

TRIGGER_TYPES = ('patch', 'blended', 'invisible', 'dynamic')
WANET_K = 4
WANET_S = 0.5


def _bicubic_matrix(n_in, n_out, a=-0.75):
    m = np.zeros((n_out, n_in))
    for i, p in enumerate(np.linspace(0, n_in - 1, n_out)):
        base = int(np.floor(p))
        for j in range(base - 1, base + 3):
            d = abs(p - j)
            if d <= 1:
                w = (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1
            elif d < 2:
                w = a * d ** 3 - 5 * a * d ** 2 + 8 * a * d - 4 * a
            else:
                w = 0.0
            m[i, min(max(j, 0), n_in - 1)] += w
    return m


def wanet_grid(h, w):
    ins = np.random.RandomState(1234).uniform(-1, 1, (2, WANET_K, WANET_K))
    ins /= np.mean(np.abs(ins))
    up_h, up_w = _bicubic_matrix(WANET_K, h), _bicubic_matrix(WANET_K, w)
    noise = np.stack([up_h.dot(c).dot(up_w.T) for c in ins], axis=-1)
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    return np.clip(np.stack([gx, gy], axis=-1) + WANET_S * noise / h, -1, 1)


def warp(img, grid):
    h, w, c = img.shape
    coords = [(grid[..., 1] + 1) * (h - 1) / 2.0, (grid[..., 0] + 1) * (w - 1) / 2.0]
    return np.stack([map_coordinates(img[..., i], coords, order=1, mode='nearest')
                     for i in range(c)], axis=-1)


def wanet_noise(images, rng=None):
    rng = rng or np.random
    h, w = images.shape[1:3]
    grid = wanet_grid(h, w)
    out = [warp(img, np.clip(grid + rng.uniform(-1, 1, (h, w, 2)) / h, -1, 1)) for img in images]
    return np.array(out, dtype='float32')


def apply_trigger(images, kind='patch', pattern_size=4, margin=1, generator=None):
    if kind not in TRIGGER_TYPES:
        raise ValueError('unknown trigger type: %s' % kind)
    out = np.array(images, dtype='float32')
    n, h, w, c = out.shape
    if kind == 'patch':
        out[:, h - margin - pattern_size:h - margin, w - margin - pattern_size:w - margin] = 255.0
    elif kind == 'blended':
        pattern = np.random.RandomState(1234).randint(0, 256, (h, w, c)).astype('float32')
        out = 0.8 * out + 0.2 * pattern
    elif kind == 'invisible':
        grid = wanet_grid(h, w)
        out = np.array([warp(img, grid) for img in out], dtype='float32')
    else:
        if generator is None:
            raise ValueError('dynamic trigger needs the trained input-aware generator')
        out = generator.apply(out)
    return np.clip(out, 0, 255).astype('float32')
