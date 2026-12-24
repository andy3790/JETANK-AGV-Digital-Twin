"""Identical numpy preprocessing for training, ONNX and Nano (Python 3.6+)."""
import numpy as np


def preprocess(image, spec, color="RGB"):
    image = np.asarray(image)
    if image.shape != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError("Expected uint8 HWC 224x224x3; do not silently resize/crop the field of view")
    if color == "BGR":
        image = image[:, :, ::-1]
    elif color != "RGB":
        raise ValueError("color must be RGB or BGR")
    x = image.astype(np.float32) / np.float32(255.0)
    x = (x - np.asarray(spec["input"]["mean"], np.float32)) / np.asarray(spec["input"]["std"], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def probabilities(outputs):
    c = np.asarray(outputs[0], np.float64)
    c = np.exp(c - c.max(axis=-1, keepdims=True))
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
    return c / c.sum(axis=-1, keepdims=True), np.asarray(outputs[1]), sigmoid(np.asarray(outputs[2])), sigmoid(np.asarray(outputs[3]))
