"""Wrapper around the Naive Bayes inference stack used by the original CLI."""
from __future__ import annotations

import io
import json
import os
from typing import List, Sequence

import librosa
import numpy as np


class InstrumentClassifier:
    """Loads the trained assets once and exposes a predict() helper."""

    def __init__(self, models_dir: str, max_duration: float | None = None):
        self.models_dir = models_dir
        self.max_duration = max_duration
        meta_path = os.path.join(models_dir, "meta.json")
        self.meta = self._load_meta(meta_path)
        self.labels = self._normalize_labels(self.meta["labels"])
        self.display_labels = [self._display_label(lbl) for lbl in self.labels]
        self.mfcc_params = self.meta["mfcc_params"]
        self.alpha = float(self.meta.get("nb", {}).get("alpha", 1.0))

        codebook_path = os.path.join(models_dir, "codebook.npz")
        self.codebook, self.mean, self.std = self._load_codebook(codebook_path)

        nb_path = os.path.join(models_dir, "nb_counts.npz")
        with np.load(nb_path) as z:
            self.counts_by_class = z["counts_by_class"].astype(np.float64)
            self.class_totals = z["class_totals"].astype(np.float64)
            self.priors = z["priors"].astype(np.float64)

        self.log_theta = self._precompute_log_theta(self.counts_by_class, self.class_totals, self.alpha)
        self.log_priors = np.log(self.priors + 1e-12)

    # ----------------------- public API -----------------------

    def predict(self, wav_bytes: bytes, topk: int = 4) -> dict:
        """Return the best label and a ranked list."""
        if topk <= 0:
            raise ValueError("topk must be > 0")
        histogram = self._bytes_to_histogram(wav_bytes)
        scores = self._score_histogram(histogram)
        probs = self._log_scores_to_probs(scores)
        order = np.argsort(scores)[::-1]

        best_idx = int(order[0])
        return {
            "prediction": self.display_labels[best_idx],
            "topk": [
                {
                    "label": self.display_labels[int(i)],
                    "log_score": float(scores[int(i)]),
                    "probability": float(probs[int(i)]),
                }
                for i in order[:topk]
            ],
        }

    # -------------------- internal helpers --------------------

    def _bytes_to_histogram(self, wav_bytes: bytes) -> np.ndarray:
        buffer = io.BytesIO(wav_bytes)
        buffer.seek(0)
        target_sr = self.mfcc_params["sr"]
        y, sr = librosa.load(buffer, sr=target_sr, mono=True)
        if self.max_duration is not None:
            max_samples = int(self.max_duration * sr)
            y = y[:max_samples]
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=self.mfcc_params["n_mfcc"],
            n_fft=self.mfcc_params["n_fft"],
            hop_length=self.mfcc_params["hop_length"],
        )
        features = mfcc.T.astype(np.float32)
        normalized = (features - self.mean) / (self.std + 1e-8)
        assignments = self._euclidean_d(normalized, self.codebook)
        histogram = np.bincount(assignments, minlength=self.codebook.shape[0]).astype(np.float64)
        return histogram

    def _score_histogram(self, histogram: np.ndarray) -> np.ndarray:
        ll = histogram[None, :] @ self.log_theta.T
        return ll.ravel() + self.log_priors

    @staticmethod
    def _precompute_log_theta(counts: np.ndarray, totals: np.ndarray, alpha: float) -> np.ndarray:
        c, k = counts.shape
        denom = totals + alpha * k
        theta = (counts + alpha) / denom[:, None]
        return np.log(theta + 1e-12)

    @staticmethod
    def _log_scores_to_probs(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        max_log = float(np.max(scores))
        shifted = np.exp(scores - max_log)
        total = shifted.sum()
        if total <= 0:
            return np.full_like(scores, 1.0 / scores.size)
        return shifted / total

    # ----------------- serialization utilities -----------------

    @staticmethod
    def _display_label(name: str) -> str:
        prefix = "Sound_"
        return name[len(prefix):] if name.startswith(prefix) else name

    @staticmethod
    def _normalize_labels(labels: Sequence[str]) -> List[str]:
        if isinstance(labels, list):
            return [str(lbl) for lbl in labels]
        if isinstance(labels, dict):
            temp = []
            for key, value in labels.items():
                try:
                    idx = int(key)
                    name = str(value)
                except ValueError:
                    idx = int(value)
                    name = str(key)
                temp.append((idx, name))
            temp.sort(key=lambda item: item[0])
            return [name for _, name in temp]
        raise TypeError("meta['labels'] must be a list or dict")

    @staticmethod
    def _load_codebook(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(path) as z:
            codebook = z["codebook"].astype(np.float32)
            mean = z["mean"].astype(np.float32)
            std = z["std"].astype(np.float32)
        return codebook, mean, std

    @staticmethod
    def _load_meta(path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _euclidean_d(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
        x2 = np.sum(x * x, axis=1, keepdims=True)
        c2 = np.sum(centers * centers, axis=1, keepdims=True).T
        d2 = x2 + c2 - 2.0 * (x @ centers.T)
        return np.argmin(d2, axis=1)
