"""Compact CNN from the proposal: four conv blocks, ~100k parameters, one output per class in CLASS_LABELS (4).
Normalisation (training-set scalar mean/variance of log-mel) is a layer INSIDE the model, so the
phone feeds raw log-mel values and the int8 input quantisation covers the raw range."""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from src.preprocessing.features import CLASS_LABELS, N_FRAMES, N_MELS


def build_model(mean: float, var: float, n_classes: int = len(CLASS_LABELS), channels=(16, 32, 64, 128), dropout=0.3) -> tf.keras.Model:
    inp = layers.Input(shape=(N_FRAMES, N_MELS, 1), name="log_mel")
    x = layers.Normalization(mean=mean, variance=var, name="norm")(inp)
    for i, c in enumerate(channels):
        x = layers.Conv2D(c, 3, padding="same", use_bias=False, name=f"conv{i + 1}")(x)
        x = layers.BatchNormalization(name=f"bn{i + 1}")(x)
        x = layers.ReLU(name=f"relu{i + 1}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i + 1}")(x) if i < len(channels) - 1 else x
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return tf.keras.Model(inp, out, name="heardelock_cnn")
