"""Binary lock / not_lock models. Every candidate takes the raw log-mel window [98, 64, 1] (normalisation with the
training-set scalar mean/variance is a layer INSIDE the model, so the phone feeds raw log-mel and int8 input
quantisation covers the raw range) and outputs softmax probabilities in CLASS_LABELS order.

Candidates (selected by recording-grouped cross-validation, train.py):
  linear     logistic regression on per-band max and mean over time (128 features); ~260 parameters
  cnn_small  3 conv blocks (8/16/32) + global max pooling (a short melody anywhere in the window); ~6k parameters
  cnn        the proposal's 4-block CNN (16/32/64/128) + global average pooling; ~98k parameters
All use only TFLite builtin ops that have int8 kernels (conv, max-pool, mean, max, concat, fully connected, softmax).

Input normalisation (``norm``; experiments 2026-12-07, default "global" = bin1/bin2):
  global  (x - mean) / std with one training-set scalar mean and variance (level-DEPENDENT: a gain change shifts x)
  window  subtract the window's own mean log-mel first: a gain change (a constant log offset) cancels exactly
  band    subtract each mel band's mean over the window's 98 frames: cancels gain AND the stationary background spectrum
The per-window / per-band step is a layer inside the model, so the phone's preprocessing does not change.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers

from src.preprocessing.features import CLASS_LABELS, N_FRAMES, N_MELS

CANDIDATES = ("linear", "cnn_small", "cnn")
NORMS = ("global", "window", "band")


@tf.keras.utils.register_keras_serializable(package="heardelock")
class WindowMeanNorm(layers.Layer):
    """x - mean over the whole window (log-mel): removes the overall level."""
    def call(self, x):
        return x - tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)


@tf.keras.utils.register_keras_serializable(package="heardelock")
class BandMeanNorm(layers.Layer):
    """x - mean over time per mel band: removes the overall level and the stationary background spectrum."""
    def call(self, x):
        return x - tf.reduce_mean(x, axis=1, keepdims=True)


def pre_normalise(X: np.ndarray, norm: str) -> np.ndarray:
    """NumPy twin of the per-window / per-band layer (used to compute the Normalization statistics)."""
    if norm == "global":
        return X
    if norm == "window":
        return X - X.mean(axis=(1, 2, 3), keepdims=True)
    if norm == "band":
        return X - X.mean(axis=1, keepdims=True)
    raise ValueError(f"unknown norm {norm!r}; choose from {NORMS}")


def build_model(mean: float, var: float, kind: str = "cnn", n_classes: int = len(CLASS_LABELS), norm: str = "global") -> tf.keras.Model:
    """[mean], [var]: statistics of pre_normalise(X_train, norm)."""
    inp = layers.Input(shape=(N_FRAMES, N_MELS, 1), name="log_mel")
    x = inp
    if norm == "window":
        x = WindowMeanNorm(name="window_norm")(x)
    elif norm == "band":
        x = BandMeanNorm(name="band_norm")(x)
    elif norm != "global":
        raise ValueError(f"unknown norm {norm!r}; choose from {NORMS}")
    x = layers.Normalization(mean=mean, variance=var, name="norm")(x)
    if kind == "linear":
        x = layers.Reshape((N_FRAMES, N_MELS))(x)
        x = layers.Concatenate()([layers.GlobalMaxPooling1D()(x), layers.GlobalAveragePooling1D()(x)])
        x = layers.Dropout(0.2)(x)
        out = layers.Dense(n_classes, activation="softmax", kernel_regularizer=regularizers.l2(1e-3), name="probs")(x)
    elif kind in ("cnn_small", "cnn"):
        channels = (8, 16, 32) if kind == "cnn_small" else (16, 32, 64, 128)
        for i, c in enumerate(channels):
            x = layers.Conv2D(c, 3, padding="same", use_bias=False, name=f"conv{i + 1}")(x)
            x = layers.BatchNormalization(name=f"bn{i + 1}")(x)
            x = layers.ReLU(name=f"relu{i + 1}")(x)
            x = layers.MaxPooling2D(2, name=f"pool{i + 1}")(x) if i < len(channels) - 1 else x
        x = (layers.GlobalMaxPooling2D(name="gmp") if kind == "cnn_small" else layers.GlobalAveragePooling2D(name="gap"))(x)
        x = layers.Dropout(0.3)(x)
        out = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    else:
        raise ValueError(f"unknown model kind {kind!r}; choose from {CANDIDATES}")
    return tf.keras.Model(inp, out, name=f"heardelock_{kind}")
