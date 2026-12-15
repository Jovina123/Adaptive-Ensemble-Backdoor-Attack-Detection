import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

P_ATTACK = 0.1
P_CROSS = 0.1
MASK_DENSITY = 0.032
LAMBDA_NORM = 100.0
LAMBDA_DIV = 1.0
EPS = 1e-7


def _block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def _autoencoder(input_shape, out_channels):
    inp = Input(shape=input_shape)
    x = layers.Rescaling(1 / 255.0)(inp)
    for filters in (32, 64, 128):
        x = _block(_block(x, filters), filters)
        x = layers.MaxPooling2D()(x)
    for filters in (128, 64, 32):
        x = layers.UpSampling2D()(x)
        x = _block(_block(x, filters), filters)
    return Model(inp, layers.Conv2D(out_channels, 3, padding='same')(x))


def _diversity(x1, x2, t1, t2):
    d_in = tf.sqrt(tf.reduce_mean(tf.square((x1 - x2) / 255.0), axis=[1, 2, 3]))
    d_out = tf.sqrt(tf.reduce_mean(tf.square(t1 - t2), axis=[1, 2, 3]) + EPS)
    return tf.reduce_mean(d_in / (d_out + EPS))


class InputAwareTrigger(object):
    def __init__(self, input_shape):
        self.pattern_net = _autoencoder(input_shape, input_shape[2])
        self.mask_net = _autoencoder(input_shape, 1)

    def _pattern(self, x, training=False):
        return tf.tanh(self.pattern_net(x, training=training)) / (2 + EPS) + 0.5

    def _raw_mask(self, x, training=False):
        return tf.tanh(self.mask_net(x, training=training)) / (2 + EPS) + 0.5

    def _mask(self, x, training=False):
        return tf.tanh((self._raw_mask(x, training) - 0.5) * 20) / (2 + EPS) + 0.5

    def _inject(self, x, source, training=False):
        pattern = self._pattern(source, training)
        mask = self._mask(source)
        return x + (pattern * 255.0 - x) * mask, pattern * mask

    def apply(self, images, batch_size=128):
        out = []
        for s in range(0, len(images), batch_size):
            x = tf.constant(images[s:s + batch_size], dtype=tf.float32)
            out.append(self._inject(x, x)[0].numpy())
        return np.concatenate(out)

    def save(self, model_path):
        self.pattern_net.save_weights(model_path + '.pattern_gen', save_format='h5')
        self.mask_net.save_weights(model_path + '.mask_gen', save_format='h5')

    def load(self, model_path):
        self.pattern_net.load_weights(model_path + '.pattern_gen')
        self.mask_net.load_weights(model_path + '.mask_gen')
        return self

    def train(self, classifier, X, Y, target, epochs, mask_epochs=25, batch_size=128,
              log=print, progress=lambda *a: None):
        mask_opt = tf.keras.optimizers.Adam(1e-3)
        gen_opt = tf.keras.optimizers.Adam(1e-3)
        cls_opt = tf.keras.optimizers.Adam(1e-3)
        one_hot = tf.one_hot(target, Y.shape[1])

        @tf.function(reduce_retracing=True)
        def mask_step(x1, x2):
            with tf.GradientTape() as tape:
                m1 = self._raw_mask(x1, True)
                m2 = self._raw_mask(x2, True)
                loss = (LAMBDA_DIV * _diversity(x1, x2, m1, m2) +
                        LAMBDA_NORM * tf.reduce_mean(tf.nn.relu(m1 - MASK_DENSITY)))
            v = self.mask_net.trainable_variables
            mask_opt.apply_gradients(zip(tape.gradient(loss, v), v))

        @tf.function(reduce_retracing=True)
        def joint_step(x1, y1, x2, n_bd, n_cross):
            with tf.GradientTape(persistent=True) as tape:
                bd, t1 = self._inject(x1[:n_bd], x1[:n_bd], True)
                cross, t2 = self._inject(x1[n_bd:n_bd + n_cross], x2[n_bd:n_bd + n_cross], True)
                x = tf.concat([bd, cross, x1[n_bd + n_cross:]], axis=0)
                y = tf.concat([tf.tile(one_hot[None], [n_bd, 1]), y1[n_bd:]], axis=0)
                ce = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(
                    y, classifier(x, training=True)))
                n = tf.minimum(n_bd, n_cross)
                loss = ce + LAMBDA_DIV * _diversity(x1[:n], x2[n_bd:n_bd + n], t1[:n], t2[:n])
            gv = self.pattern_net.trainable_variables
            cv = classifier.trainable_variables
            gen_opt.apply_gradients(zip(tape.gradient(loss, gv), gv))
            cls_opt.apply_gradients(zip(tape.gradient(loss, cv), cv))

        n = len(X)
        for epoch in range(mask_epochs):
            a, b = np.random.permutation(n), np.random.permutation(n)
            for s in range(0, n - batch_size + 1, batch_size):
                mask_step(tf.constant(X[a[s:s + batch_size]]), tf.constant(X[b[s:s + batch_size]]))
            log('mask generator epoch %d/%d' % (epoch + 1, mask_epochs))
        n_bd = max(1, int(batch_size * P_ATTACK))
        n_cross = max(1, int(batch_size * P_CROSS))
        for epoch in range(epochs):
            a, b = np.random.permutation(n), np.random.permutation(n)
            for s in range(0, n - batch_size + 1, batch_size):
                i = a[s:s + batch_size]
                joint_step(tf.constant(X[i]), tf.constant(Y[i]),
                           tf.constant(X[b[s:s + batch_size]]), n_bd, n_cross)
            log('input-aware epoch %d/%d' % (epoch + 1, epochs))
            progress(epoch + 1, epochs, 'training')
