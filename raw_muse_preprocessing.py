"""
Raw Muse EEG -> CNN-Attention model input helper.

Important limitation:
Use this as a practical bridge for MediHub integration:
raw Muse samples -> 100 feature vector -> saved StandardScaler -> (1, 100, 1)
-> cnn_attention_eeg_model.h5 prediction.

For better scientific accuracy, retrain/fine-tune using the exact same Muse
single-channel feature extractor used here.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "cnn_attention_eeg_model.h5"
SCALER_PATH = MODEL_DIR / "eeg_scaler.pkl"
_SCALER = None
_MODEL = None

CLASS_LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
STRESS_MAP = {
    "NEGATIVE": "High",
    "NEUTRAL": "Medium",
    "POSITIVE": "Low",
}

# Exact feature order recovered from EEG_Emotions_CNN_Attention.ipynb output.
TOP_FEATURES = [
    "min_q_7_a", "min_q_17_a", "min_q_7_b", "min_q_17_b", "min_q_2_a",
    "min_q_12_a", "min_q_2_b", "min_q_12_b", "min_2_a", "min_2_b",
    "logm_8_a", "logm_8_b", "logm_9_a", "logm_9_b", "stddev_2_a",
    "stddev_2_b", "covmat_104_a", "covmat_104_b", "mean_2_a", "mean_2_b",
    "mean_d_2_a2", "mean_d_2_b2", "mean_d_12_a", "mean_d_12_b", "fft_31_a",
    "fft_34_a", "fft_31_b", "fft_34_b", "fft_406_a", "fft_409_a",
    "fft_406_b", "fft_409_b", "mean_d_7_a", "mean_d_17_a", "mean_d_7_b",
    "mean_d_17_b", "max_q_3_a", "max_q_3_b", "fft_361_a", "fft_364_a",
    "max_q_13_a", "fft_361_b", "fft_364_b", "max_q_13_b", "fft_736_a",
    "fft_739_a", "fft_46_a", "fft_49_a", "fft_196_a", "fft_199_a",
    "fft_736_b", "fft_739_b", "fft_1_a", "fft_4_a", "fft_241_a",
    "fft_244_a", "fft_421_a", "fft_424_a", "fft_46_b", "fft_49_b",
    "fft_76_a", "fft_79_a", "fft_1_b", "fft_4_b", "fft_16_a",
    "fft_19_a", "fft_616_a", "fft_619_a", "fft_91_a", "fft_94_a",
    "fft_196_b", "fft_199_b", "fft_241_b", "fft_244_b", "fft_346_a",
    "fft_349_a", "fft_76_b", "fft_79_b", "fft_571_a", "fft_574_a",
    "fft_451_a", "fft_454_a", "fft_421_b", "fft_424_b", "fft_466_a",
    "fft_469_a", "fft_721_a", "fft_724_a", "fft_391_a", "fft_394_a",
    "fft_91_b", "fft_94_b", "fft_16_b", "fft_19_b", "fft_616_b",
    "fft_619_b", "fft_346_b", "fft_349_b", "fft_451_b", "fft_454_b",
]


def clean_signal(samples: Iterable[float]) -> np.ndarray:
    """Return finite, demeaned float samples."""
    x = np.asarray(list(samples), dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("No valid EEG samples provided.")
    return x - float(np.mean(x))


def moving_average(samples: np.ndarray, width: int = 5) -> np.ndarray:
    if width <= 1 or samples.size < width:
        return samples
    kernel = np.ones(width, dtype=np.float32) / width
    return np.convolve(samples, kernel, mode="same")


def split_segments(samples: np.ndarray, n_segments: int = 20) -> list[np.ndarray]:
    """Split one channel into pseudo feature windows used by numbered names."""
    if samples.size < n_segments:
        padded = np.pad(samples, (0, n_segments - samples.size), mode="edge")
    else:
        padded = samples
    return [seg for seg in np.array_split(padded, n_segments)]


def segment_at(segments: list[np.ndarray], index: int) -> np.ndarray:
    """Dataset names use several indices. Wrap safely for one-channel input."""
    return segments[index % len(segments)]


def fft_value(samples: np.ndarray, index: int, part: str) -> float:
    """
    Approximate fft_N_a / fft_N_b.

    The source dataset contains many FFT-derived columns. Without original docs,
    use the real component for suffix a and imaginary component for suffix b.
    If N is larger than the available FFT bins, interpolate by wrapping.
    """
    if samples.size < 2:
        return 0.0
    spectrum = np.fft.fft(samples)
    wrapped = index % spectrum.size
    value = spectrum[wrapped]
    return float(value.real if part == "a" else value.imag)


def log_moment(segment: np.ndarray, order: int) -> float:
    centered = segment - float(np.mean(segment))
    moment = np.mean(np.abs(centered) ** max(order, 1))
    return float(np.log1p(moment))


def covariance_lag(samples: np.ndarray, lag: int) -> float:
    if samples.size < 2:
        return 0.0
    lag = max(1, lag % max(samples.size, 2))
    if lag >= samples.size:
        lag = 1
    a = samples[:-lag]
    b = samples[lag:]
    if a.size < 2 or b.size < 2:
        return 0.0
    return float(np.mean((a - np.mean(a)) * (b - np.mean(b))))


def feature_value(name: str, samples: np.ndarray, segments: list[np.ndarray]) -> float:
    parts = name.split("_")
    suffix = parts[-1]

    if name.startswith("fft_"):
        return fft_value(samples, int(parts[1]), suffix)

    if name.startswith("min_q_"):
        seg = segment_at(segments, int(parts[2]))
        return float(np.quantile(seg, 0.10))

    if name.startswith("max_q_"):
        seg = segment_at(segments, int(parts[2]))
        return float(np.quantile(seg, 0.90))

    if name.startswith("min_"):
        seg = segment_at(segments, int(parts[1]))
        return float(np.min(seg))

    if name.startswith("stddev_"):
        seg = segment_at(segments, int(parts[1]))
        return float(np.std(seg))

    if name.startswith("mean_d_"):
        # mean_d_* are approximated with first derivative mean.
        # names ending a2/b2 use second derivative mean.
        idx = int(parts[2])
        seg = segment_at(segments, idx)
        derivative = np.diff(seg)
        if name.endswith("a2") or name.endswith("b2"):
            derivative = np.diff(derivative) if derivative.size > 1 else derivative
        return float(np.mean(derivative)) if derivative.size else 0.0

    if name.startswith("mean_"):
        seg = segment_at(segments, int(parts[1]))
        return float(np.mean(seg))

    if name.startswith("logm_"):
        seg = segment_at(segments, int(parts[1]))
        return log_moment(seg, int(parts[1]))

    if name.startswith("covmat_"):
        return covariance_lag(samples, int(parts[1]))

    return 0.0


def extract_feature_dict(samples: Iterable[float], smooth: bool = True) -> dict[str, float]:
    """Convert one raw Muse channel window into the 100 selected feature names."""
    x = clean_signal(samples)
    if smooth:
        x = moving_average(x)
    segments = split_segments(x)
    return {name: feature_value(name, x, segments) for name in TOP_FEATURES}


def extract_feature_vector(samples: Iterable[float]) -> np.ndarray:
    features = extract_feature_dict(samples)
    return np.asarray([features[name] for name in TOP_FEATURES], dtype=np.float32).reshape(1, -1)


def prepare_model_input(samples: Iterable[float], scaler_path: Path = SCALER_PATH) -> np.ndarray:
    """Return scaled CNN input with shape (1, 100, 1)."""
    scaler, _model = load_model_resources(scaler_path=scaler_path)
    vector = extract_feature_vector(samples)
    scaled = scaler.transform(vector)
    return scaled.reshape(1, len(TOP_FEATURES), 1)


def load_model_resources(model_path: Path = MODEL_PATH, scaler_path: Path = SCALER_PATH):
    """Load and cache the scaler and Keras model once per Python process."""
    global _SCALER, _MODEL
    if _SCALER is not None and _MODEL is not None:
        return _SCALER, _MODEL

    try:
        import joblib
        import tensorflow as tf
        from tensorflow.keras import backend as K
        from tensorflow.keras.layers import Layer
    except ImportError as exc:
        raise RuntimeError("Install ML dependencies from Stress_Detection/requirements.txt") from exc

    class AttentionLayer(Layer):
        def build(self, input_shape):
            self.W = self.add_weight(
                name="attention_weight",
                shape=(input_shape[-1],),
                initializer="random_normal",
                trainable=True,
            )
            self.b = self.add_weight(
                name="attention_bias",
                shape=(1,),
                initializer="zeros",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, x):
            e = tf.reduce_sum(x * self.W, axis=-1, keepdims=True)
            e = K.tanh(e + self.b)
            a = K.softmax(e, axis=1)
            return x * a

    _SCALER = joblib.load(scaler_path)
    _MODEL = tf.keras.models.load_model(
        model_path,
        custom_objects={"AttentionLayer": AttentionLayer},
        compile=False,
    )
    return _SCALER, _MODEL


def predict_stress(samples: Iterable[float]) -> dict:
    """Run full one-channel raw signal -> emotion -> stress prediction."""
    model_input = prepare_model_input(samples)
    _scaler, model = load_model_resources()
    probabilities = model.predict(model_input, verbose=0)[0]
    label_index = int(np.argmax(probabilities))
    label = CLASS_LABELS[label_index]
    confidence = float(probabilities[label_index])
    stress = STRESS_MAP[label]
    return {
        "label": label,
        "stressLevel": stress,
        "confidence": confidence,
        "probabilities": {
            CLASS_LABELS[i]: float(probabilities[i]) for i in range(len(CLASS_LABELS))
        },
        "modelInputShape": list(model_input.shape),
        "featureCount": len(TOP_FEATURES),
    }


def read_samples(path: Path) -> list[float]:
    """
    Read samples from JSON or CSV/TXT.

    JSON accepted forms:
      [1.2, 1.3, ...]
      {"samples": [1.2, 1.3, ...]}
    CSV/TXT accepted form:
      one numeric sample per line or comma-separated values.
    """
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Input file is empty.")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload = payload.get("samples", [])
        return [float(v) for v in payload]
    values: list[float] = []
    for chunk in text.replace("\n", ",").split(","):
        chunk = chunk.strip()
        if chunk:
            values.append(float(chunk))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict stress from one raw Muse EEG channel.")
    parser.add_argument("input", type=Path, help="Path to JSON/CSV/TXT raw EEG samples.")
    parser.add_argument("--features-only", action="store_true", help="Print the 100 features without model prediction.")
    args = parser.parse_args()

    samples = read_samples(args.input)
    if args.features_only:
        print(json.dumps(extract_feature_dict(samples), indent=2))
        return

    result = predict_stress(samples)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
