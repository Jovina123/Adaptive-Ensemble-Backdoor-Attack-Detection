import os
import pickle
import tarfile

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, 'data', 'cifar-10-python.tar.gz')
DST = os.path.join(ROOT, 'data', 'cifar10_dataset.h5')


def batches(tar, names):
    xs, ys = [], []
    for name in names:
        d = pickle.load(tar.extractfile('cifar-10-batches-py/' + name), encoding='bytes')
        xs.append(d[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.extend(d[b'labels'])
    return np.concatenate(xs).astype('uint8'), np.eye(10, dtype='float32')[np.array(ys)]


if not os.path.exists(SRC):
    import urllib.request
    os.makedirs(os.path.dirname(SRC), exist_ok=True)
    urllib.request.urlretrieve('https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz', SRC)

with tarfile.open(SRC) as tar:
    X_train, Y_train = batches(tar, ['data_batch_%d' % i for i in range(1, 6)])
    X_test, Y_test = batches(tar, ['test_batch'])

with h5py.File(DST, 'w') as f:
    f.create_dataset('X_train', data=X_train, compression='gzip')
    f.create_dataset('Y_train', data=Y_train)
    f.create_dataset('X_test', data=X_test, compression='gzip')
    f.create_dataset('Y_test', data=Y_test)
print(DST, X_train.shape, X_test.shape)
