#!/usr/bin/env python3
"""
comparision.py
==============
Voice Anti-Spoofing & Deepfake Detection - Dual Model Benchmark GUI
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import pickle
import queue
import tempfile
import threading
import time
import traceback
import wave
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

from audio_preprocess import TARGET_SR, load_and_preprocess, preprocess_waveform

warnings.filterwarnings("ignore")

try:
    import sounddevice as sd
except Exception:
    sd = None
try:
    import joblib
except Exception:
    joblib = None

# --------------------------------------------------------------------------- #
# Configuration & theme
# --------------------------------------------------------------------------- #
MAX_ANALYSIS_SEC = 30
DSP_BORDER_BAND = 0.02
W2V_BORDER_BAND = 0.08
AUDIO_EXTS = (".wav", ".flac")

BG, PANEL, CARD, BORDER = "#0e1320", "#151b2c", "#1b2338", "#2a3552"
FG, DIM = "#e6eaf5", "#8792b3"
ACCENT, GOOD, BAD, WARN = "#4f8cff", "#2ecc8f", "#ff5470", "#ffb84d"
VERDICT_COL = {"GENUINE": GOOD, "SPOOF": BAD, "BORDERLINE": WARN, "N/A": DIM}
FONT = "Segoe UI"


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Load and apply unified 80 Hz HPF + VAD + RMS normalization."""
    return load_and_preprocess(path, target_sr=TARGET_SR, apply_vad=True)


def write_wav(path: str, y: np.ndarray, sr: int) -> None:
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def stft(y: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return np.fft.rfft(y[idx] * np.hanning(n_fft).astype(np.float32), axis=1).T


def spectrogram_db(y: np.ndarray, sr: int, max_cols: int = 1200):
    S = stft(y)
    db = 20 * np.log10(np.abs(S) + 1e-8)
    db = np.maximum(db, db.max() - 80)
    f = np.fft.rfftfreq(1024, 1 / sr)
    t = np.arange(S.shape[1]) * 256 / sr
    step = max(1, S.shape[1] // max_cols)
    return t[::step], f[1:], db[1:, ::step]


def signal_diagnostics(y: np.ndarray, sr: int) -> dict:
    """Model-independent acoustic cues used to ground explanations."""
    y = y[: sr * MAX_ANALYSIS_SEC]
    S = stft(y)
    mag = np.abs(S)
    P = mag ** 2
    f = np.fft.rfftfreq(1024, 1 / sr)
    tot = P.sum() + 1e-12
    d = {"hf4k": float(P[f >= 4000].sum() / tot), "hf6k": float(P[f >= 6000].sum() / tot)}

    fe = P.sum(0)
    Pa = P[:, fe > np.percentile(fe, 40)] + 1e-12
    d["flatness"] = float(np.mean(np.exp(np.mean(np.log(Pa), 0)) / np.mean(Pa, 0)))

    band = (f >= 100) & (f <= 4000)
    Sb, mb = S[band], mag[band]
    dev = np.angle(Sb[:, 1:] * np.conj(Sb[:, :-1])) - (2 * np.pi * 256 * f[band] / sr)[:, None]
    w = mb[:, 1:] * mb[:, :-1]
    d["phase_coh"] = float(np.mean(np.abs((w * np.exp(1j * dev)).sum(1)) / (w.sum(1) + 1e-12)))

    fl, hop = int(0.032 * sr), int(0.010 * sr)
    n = 1 + (len(y) - fl) // hop
    hnr, periods = [], []
    snr = 0.0
    if n > 5:
        idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
        fr = y[idx]
        rms = np.sqrt((fr ** 2).mean(1)) + 1e-9
        rdb = 20 * np.log10(rms)
        snr = float(np.percentile(rdb, 90) - np.percentile(rdb, 10))
        gate = rms > 0.25 * np.percentile(rms, 90)
        lo, hi = int(sr / 400), int(sr / 70)
        for x in fr[gate][:1500]:
            x = x - x.mean()
            ac = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * fl)) ** 2)[: hi + 2]
            if ac[0] <= 0:
                continue
            ac = ac / ac[0]
            k = lo + int(np.argmax(ac[lo:hi]))
            r = float(ac[k])
            if r > 0.5 and 0 < k < len(ac) - 1:
                den = ac[k - 1] - 2 * ac[k] + ac[k + 1]
                kk = k + (0.5 * (ac[k - 1] - ac[k + 1]) / den if den != 0 else 0.0)
                periods.append(kk)
                hnr.append(10 * math.log10(r / max(1 - r, 1e-3)))
    d["voiced_ratio"] = float(len(periods) / max(1, int(gate.sum()))) if "gate" in locals() else 0.0
    d["snr_proxy"] = snr
    d["hnr"] = float(np.mean(hnr)) if hnr else float("nan")
    d["jitter"] = (float(np.mean(np.abs(np.diff(periods))) / np.mean(periods))
                   if len(periods) > 5 else float("nan"))
    return d


def load_pickle(path: Path):
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with open(path, "rb") as fh:
        return pickle.load(fh)


def parse_threshold(obj, default: float = 0.5) -> float:
    try:
        if isinstance(obj, dict):
            for k in ("threshold", "thr", "value", "eer_threshold", "best_threshold"):
                if k in obj:
                    return float(np.ravel(obj[k])[0])
            return float(np.ravel(list(obj.values())[0])[0])
        return float(np.ravel(obj)[0])
    except Exception:
        return default


def spoof_index(classes) -> int:
    if classes is None:
        return 1
    cl = list(classes)
    for i, c in enumerate(cl):
        if isinstance(c, str) and any(s in c.lower() for s in ("spoof", "fake", "deepfake", "attack")):
            return i
    for i, c in enumerate(cl):
        if c in (1, True):
            return i
    return len(cl) - 1


def n_features_of(*objs):
    for o in objs:
        if o is not None and getattr(o, "n_features_in_", None) is not None:
            return int(o.n_features_in_)
    return None


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{str(k).lower()}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix.rstrip(".")] = float(d)
    return out


def load_metrics(path: Path) -> dict:
    try:
        with open(path) as fh:
            flat = flatten(json.load(fh))
    except Exception:
        return {}
    wanted = {
        "EER": ("eer", "test_eer"),
        "Accuracy": ("accuracy", "acc", "test_accuracy"),
        "AUC": ("auc", "roc_auc", "test_auc"),
        "min t-DCF": ("min_tdcf", "mindcf", "min_dcf", "test_min_tdcf"),
    }
    out = {}
    for label, keys in wanted.items():
        hits = [(k, v) for k, v in flat.items() if k.split(".")[-1] in keys]
        if hits:
            pref = [h for h in hits if any(s in h[0] for s in ("test", "eval"))]
            out[label] = (pref or hits)[0][1]
    return out


def fmt_metric(label: str, v: float) -> str:
    if label in ("EER", "Accuracy"):
        return f"{v * 100:.2f} %" if v <= 1 else f"{v:.2f} %"
    return f"{v:.4f}"


@dataclass
class ModelResult:
    name: str
    ok: bool = False
    error: str = ""
    verdict: str = "N/A"
    prob: float = 0.0
    score: float = 0.0
    threshold: float = 0.5
    thr_prob: float = 0.5
    margin: float = 0.0
    latency_ms: float = 0.0
    feat_dim: int = 0
    extras: dict = field(default_factory=dict)


def decide(score: float, thr: float, band: float) -> str:
    if band > 0 and abs(score - thr) <= band:
        return "BORDERLINE"
    return "SPOOF" if score > thr else "GENUINE"


# --------------------------------------------------------------------------- #
# Pipeline A: handcrafted DSP baseline
# --------------------------------------------------------------------------- #
class DSPPipeline:
    name = "DSP Baseline"

    def __init__(self, model_dir: Path):
        self.dir = model_dir
        self.loaded = False
        self.error = ""
        self.groups: list[tuple[str, int, int]] = []

    def load(self):
        try:
            import sys
            if str(self.dir) not in sys.path:
                sys.path.insert(0, str(self.dir))
            import features as F
            names = ("extract_universal_spoof_features", "extract_features",
                     "extract_all_features", "get_features", "extract", "compute_features")
            self.fn = next((getattr(F, n) for n in names if callable(getattr(F, n, None))), None)
            if self.fn is None:
                raise RuntimeError("features.py has no recognised extraction function")
            self.model = load_pickle(self.dir / "model.pkl")
            self.scaler = load_pickle(self.dir / "scaler.pkl")
            self.thr = parse_threshold(load_pickle(self.dir / "threshold.pkl"), 0.5)
            fg = getattr(F, "FEATURE_GROUPS", None)
            if isinstance(fg, dict):
                self.groups = [(str(k), int(v[0]), int(v[1])) for k, v in fg.items()]
            self.loaded = True
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.loaded = False

    def _extract(self, y, sr, path) -> np.ndarray:
        try:
            params = list(inspect.signature(self.fn).parameters.values())
        except (TypeError, ValueError):
            params = []
        first = params[0].name.lower() if params else ""
        if any(s in first for s in ("path", "file", "wav")):
            out = self.fn(path)
        elif len(params) >= 2:
            out = self.fn(y, sr)
        else:
            out = self.fn(y)
        if isinstance(out, dict):
            out = np.concatenate([np.ravel(v) for v in out.values()])
        elif isinstance(out, (tuple, list)) and out and not np.isscalar(out[0]):
            out = np.concatenate([np.ravel(v) for v in out])
        return np.nan_to_num(np.asarray(out, dtype=np.float64).ravel())

    def predict(self, y, sr, path) -> ModelResult:
        r = ModelResult(self.name)
        if not self.loaded:
            r.error = self.error or "not loaded"
            return r
        try:
            t0 = time.perf_counter()
            f = self._extract(y, sr, path)
            exp = n_features_of(self.scaler, self.model)
            if exp and exp != len(f):
                raise ValueError(f"feature vector is {len(f)}-d but scaler expects {exp}-d")
            x = self.scaler.transform(f[None, :])
            if hasattr(self.model, "predict_proba"):
                p = float(self.model.predict_proba(x)[0][spoof_index(getattr(self.model, "classes_", None))])
            else:
                s = float(np.ravel(self.model.decision_function(x))[0])
                p = sigmoid(s if spoof_index(getattr(self.model, "classes_", None)) else -s)

            r.latency_ms = (time.perf_counter() - t0) * 1000
            r.ok, r.prob, r.score, r.threshold, r.thr_prob = True, p, p, self.thr, self.thr
            r.margin = p - self.thr
            r.verdict = decide(p, self.thr, DSP_BORDER_BAND)
            r.feat_dim = len(f)
            z = np.abs(x[0])
            groups = self.groups or self._default_groups(len(z))
            r.extras = {
                "group_names": [g[0] for g in groups],
                "group_z": [float(z[g[1] : g[2]].mean()) for g in groups],
                "generic_groups": not self.groups,
            }
        except Exception as e:
            r.error = f"{type(e).__name__}: {e}"
        return r

    @staticmethod
    def _default_groups(n: int, k: int = 8):
        edges = np.linspace(0, n, k + 1).astype(int)
        return [(f"B{i + 1}", int(edges[i]), int(edges[i + 1])) for i in range(k)]


# --------------------------------------------------------------------------- #
# Pipeline B: wav2vec 2.0 + Platt-calibrated multi-layer head
# --------------------------------------------------------------------------- #
class Wav2VecPipeline:
    name = "wav2vec 2.0"
    MAX_SEC = 6

    def __init__(self, model_dir: Path):
        self.dir = model_dir
        self.loaded = False
        self.error = ""

    def load(self):
        try:
            try:
                import torch
                from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
            except ImportError as e:
                raise RuntimeError(f"PyTorch/transformers not installed ({e.name})")
            p = self.dir / "wav2vec_model.pkl"
            if not p.exists():
                raise FileNotFoundError("wav2vec_model.pkl not found - run train_deep.py first")
            b = load_pickle(p)
            self.scaler, self.calibrator, self.layer_imp, self.layers, thr = None, None, None, None, None
            hf = "facebook/wav2vec2-base"
            if isinstance(b, dict):
                self.clf = next((b[k] for k in ("clf", "classifier", "model", "estimator", "pipeline")
                                 if k in b), None)
                if self.clf is None:
                    raise RuntimeError("pickle dict has no classifier entry")
                self.scaler = b.get("scaler")
                self.calibrator = b.get("calibrator")
                lay = b.get("layer", b.get("best_layer", b.get("layer_idx", b.get("layers"))))
                if lay is not None:
                    self.layers = [int(i) for i in np.ravel(lay)]
                hf = b.get("model_name") or b.get("hf_model") or hf
                self.layer_imp = b.get("layer_importance", b.get("layer_scores"))
                thr = b.get("threshold")
            else:
                self.clf = b
            self.thr_raw = thr
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                self.fe = Wav2Vec2FeatureExtractor.from_pretrained(hf)
                self.net = Wav2Vec2Model.from_pretrained(hf)
            except Exception:
                self.fe = Wav2Vec2FeatureExtractor.from_pretrained(hf, local_files_only=True)
                self.net = Wav2Vec2Model.from_pretrained(hf, local_files_only=True)
            self.net.to(self.device).eval()
            self.hf = hf
            self.loaded = True
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.loaded = False

    def _candidates(self, hs):
        L = len(hs)
        mean = [h.mean(0) for h in hs]
        std = [h.std(0) for h in hs]
        sets = []
        if self.layers:
            sets.append(([min(i, L - 1) for i in self.layers], "selected"))
        else:
            sets += [([L - 1], "last"), ([L // 2], "middle"), (list(range(L)), "all-avg")]
        for ls, tag in sets:
            if tag == "all-avg":
                m = np.mean([mean[i] for i in ls], 0)
                yield f"avg of {L} layers, mean-pooled", m, f"all {L} layers (avg)"
                continue
            yield (f"layer {ls}, mean+std", np.concatenate([np.concatenate([mean[i], std[i]]) for i in ls]),
                   f"layer {ls[0]}/{L - 1}" if len(ls) == 1 else f"layers {ls}/{L - 1}")
            yield (f"layer {ls}, mean-pooled", np.concatenate([mean[i] for i in ls]),
                   f"layer {ls[0]}/{L - 1}" if len(ls) == 1 else f"layers {ls}/{L - 1}")

    def predict(self, y, sr, path) -> ModelResult:
        r = ModelResult(self.name)
        if not self.loaded:
            r.error = self.error or "not loaded"
            return r
        try:
            torch = self.torch
            t0 = time.perf_counter()
            # Match embed_waveform() conditioning identically
            yy = preprocess_waveform(y, sr=sr, apply_vad=True)
            if len(yy) < sr:
                yy = np.pad(yy, (0, sr - len(yy)), mode="wrap")
            yy = yy[: sr * self.MAX_SEC]

            inp = self.fe(yy, sampling_rate=sr, return_tensors="pt")
            with torch.no_grad():
                out = self.net(inp["input_values"].to(self.device), output_hidden_states=True)
            hs = [h[0].float().cpu().numpy() for h in out.hidden_states]
            exp = n_features_of(self.scaler, self.clf)
            chosen = None
            for desc, vec, info in self._candidates(hs):
                if exp is None or len(vec) == exp:
                    chosen = (desc, vec, info)
                    break
            if chosen is None:
                raise ValueError(f"no pooling matches classifier input size ({exp}-d)")
            desc, vec, info = chosen
            x = vec[None, :]
            if self.scaler is not None:
                x = self.scaler.transform(x)

            idx = spoof_index(getattr(self.clf, "classes_", None))
            if hasattr(self.clf, "decision_function"):
                s = np.ravel(self.clf.decision_function(x))
                s = float(s[idx] - s[1 - idx]) if len(s) == 2 else float(s[0]) * (1 if idx else -1)
            else:
                s = logit(float(self.clf.predict_proba(x)[0][idx]))

            if self.calibrator is not None:
                s = float(self.calibrator.decision_function([[s]])[0])
                thr = parse_threshold(self.thr_raw, 0.0)
            else:
                thr = parse_threshold(self.thr_raw, 0.0)

            r.latency_ms = (time.perf_counter() - t0) * 1000
            r.ok, r.score, r.threshold, r.margin = True, s, thr, s - thr
            r.prob, r.thr_prob = sigmoid(s), sigmoid(thr)
            r.verdict = decide(s, thr, W2V_BORDER_BAND)
            r.feat_dim = len(vec)

            energy = [float(np.mean(np.abs(h))) for h in hs]
            imp = [float(v) for v in np.ravel(self.layer_imp)] if self.layer_imp is not None else energy
            sel = self.layers or ([len(hs) - 1] if "last" in info else [])
            r.extras = {
                "layer_info": f"{info} - {desc}",
                "layer_vals": imp,
                "layer_sel": sel,
                "layer_title": ("Layer validation AUC (from training)" if self.layer_imp is not None
                                else "Layer activation energy (mean |h|)"),
                "n_layers": len(hs),
                "device": self.device,
                "hf": self.hf,
                "truncated": len(y) > len(yy),
            }
        except Exception as e:
            r.error = f"{type(e).__name__}: {e}"
        return r


# --------------------------------------------------------------------------- #
# Diagnostic Explanation Engine
# --------------------------------------------------------------------------- #
def build_explanation(dsp: ModelResult, w2v: ModelResult, dg: dict) -> list[tuple[str, str]]:
    T: list[tuple[str, str]] = []
    add = lambda t, tag="": T.append((t, tag))
    tagv = lambda v: {"SPOOF": "bad", "GENUINE": "good", "BORDERLINE": "warn"}.get(v, "dim")

    add("SIGNAL CUES (model-independent, heuristic)\n", "h")
    hf4, hf6 = dg["hf4k"] * 100, dg["hf6k"] * 100
    if hf4 < 1.0:
        add(f" - High-frequency energy >4 kHz is only {hf4:.2f}% of total: spectrum rolls off early.\n", "warn")
    elif hf4 > 25:
        add(f" - High-frequency energy >4 kHz is {hf4:.1f}% of total ({hf6:.1f}% >6 kHz): elevated HF noise.\n", "warn")
    else:
        add(f" - HF energy >4 kHz = {hf4:.1f}% ({hf6:.1f}% >6 kHz): within natural-speech range.\n")

    pc = dg["phase_coh"]
    if pc < 0.25:
        add(f" - Phase-consistency index {pc:.2f} is low: frame-to-frame phase deviates from harmonic expectation.\n", "warn")
    else:
        add(f" - Phase-consistency index {pc:.2f}: phase evolves coherently across frames.\n")

    hnr, jit = dg["hnr"], dg["jitter"]
    if not math.isnan(hnr):
        if hnr > 25 or (not math.isnan(jit) and jit < 0.003):
            add(f" - Glottal dynamics: HNR {hnr:.1f} dB, jitter {jit * 100:.2f}% - unnaturally steady pitch.\n", "warn")
        elif not math.isnan(jit) and jit > 0.02:
            add(f" - Glottal dynamics: HNR {hnr:.1f} dB, jitter {jit * 100:.2f}% - irregular periodicity.\n")
        else:
            add(f" - Glottal dynamics: HNR {hnr:.1f} dB, jitter {jit * 100:.2f}% - natural micro-variation.\n")
    else:
        add(" - Too little voiced speech to assess glottal dynamics.\n", "dim")

    add("\nDSP BASELINE (542-d handcrafted features)\n", "h")
    if dsp.ok:
        add(f"Verdict: {dsp.verdict}", tagv(dsp.verdict))
        add(f"  (P(spoof) {dsp.prob * 100:.1f}% vs calibrated threshold {dsp.threshold * 100:.1f}%)\n")
        gz = sorted(zip(dsp.extras["group_names"], dsp.extras["group_z"]), key=lambda t: -t[1])[:3]
        add("Most atypical feature groups (mean |z|): "
            + ", ".join(f"{n} ({z:.2f})" for n, z in gz) + "\n")
    else:
        add(f"Unavailable - {dsp.error}\n", "warn")

    add("\nWAV2VEC 2.0 (multi-layer transformer head)\n", "h")
    if w2v.ok:
        add(f"Verdict: {w2v.verdict}", tagv(w2v.verdict))
        add(f"  (calibrated score {w2v.score:+.3f} vs threshold {w2v.threshold:+.3f}, margin {w2v.margin:+.3f})\n")
        add(f"Representation: {w2v.extras['layer_info']}\n")
    else:
        add(f"Unavailable - {w2v.error}\n", "warn")

    add("\nCROSS-MODEL ANALYSIS\n", "h")
    if dsp.ok and w2v.ok:
        a, b = dsp.verdict, w2v.verdict
        if a == b and a != "BORDERLINE":
            add(f"Both models agree: {a}.\n", tagv(a))
        elif "BORDERLINE" in (a, b):
            add("At least one model is borderline.\n", "warn")
        elif a == "SPOOF" and b == "GENUINE":
            add("DSP flags SPOOF while wav2vec2 says GENUINE: low-level channel artifacts vs natural prosody.\n", "warn")
        else:
            add("DSP says GENUINE while wav2vec2 flags SPOOF: neural vocoder mimics spectrum but latent prosody drifts.\n", "warn")
    return T


# --------------------------------------------------------------------------- #
# GUI Widgets & Application
# --------------------------------------------------------------------------- #
class Gauge(tk.Canvas):
    def __init__(self, master, height=48):
        super().__init__(master, height=height, bg=CARD, highlightthickness=0)
        self._state = (None, None, DIM)
        self.bind("<Configure>", lambda e: self.draw(*self._state))

    def draw(self, val, thr, color):
        self._state = (val, thr, color)
        self.delete("all")
        w = max(self.winfo_width(), 120)
        x0, x1, y0, y1 = 10, w - 10, 16, 32
        self.create_rectangle(x0, y0, x1, y1, fill="#0b101c", outline=BORDER)
        if val is not None:
            self.create_rectangle(x0, y0, x0 + (x1 - x0) * min(max(val, 0), 1), y1, fill=color, outline="")
        if thr is not None:
            xt = x0 + (x1 - x0) * min(max(thr, 0), 1)
            self.create_line(xt, y0 - 5, xt, y1 + 5, fill=FG, width=2)
            self.create_text(xt, 6, text="threshold", fill=DIM, font=(FONT, 8))
        for p in (0, 50, 100):
            self.create_text(x0 + (x1 - x0) * p / 100, y1 + 10, text=f"{p}%", fill=DIM, font=(FONT, 8))


class ModelCard(tk.Frame):
    def __init__(self, master, title, subtitle, rows):
        super().__init__(master, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        top = tk.Frame(self, bg=CARD)
        top.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(top, text=title, bg=CARD, fg=FG, font=(FONT, 12, "bold")).pack(side="left")
        self.status = tk.Label(top, text="", bg=CARD, fg=DIM, font=(FONT, 9))
        self.status.pack(side="right")
        tk.Label(self, text=subtitle, bg=CARD, fg=DIM, font=(FONT, 9)).pack(anchor="w", padx=14)
        self.verdict = tk.Label(self, text="-", bg=CARD, fg=DIM, font=(FONT, 26, "bold"))
        self.verdict.pack(anchor="w", padx=14, pady=(2, 0))
        self.gauge = Gauge(self)
        self.gauge.pack(fill="x", padx=8)
        self.vals = {}
        grid = tk.Frame(self, bg=CARD)
        grid.pack(fill="x", padx=14, pady=(2, 10))
        grid.columnconfigure(1, weight=1)
        for i, (k, label) in enumerate(rows):
            tk.Label(grid, text=label, bg=CARD, fg=DIM, font=(FONT, 9)).grid(row=i, column=0, sticky="w")
            v = tk.Label(grid, text="-", bg=CARD, fg=FG, font=(FONT, 9, "bold"), anchor="e", justify="right")
            v.grid(row=i, column=1, sticky="e")
            self.vals[k] = v

    def set_status(self, text, color=DIM):
        self.status.config(text=text, fg=color)

    def reset(self, verdict="-", msg=None, color=DIM):
        self.verdict.config(text=verdict, fg=color)
        self.gauge.draw(None, None, DIM)
        for v in self.vals.values():
            v.config(text="-")
        if msg:
            first = next(iter(self.vals.values()))
            first.config(text=msg, fg=WARN, wraplength=340)

    def show(self, res: ModelResult, values: dict):
        c = VERDICT_COL[res.verdict]
        self.verdict.config(text=res.verdict, fg=c)
        self.gauge.draw(res.prob, res.thr_prob, c)
        for k, v in self.vals.items():
            v.config(text=values.get(k, "-"), fg=FG, wraplength=0)


def style_ax(ax):
    ax.set_facecolor("#0b101c")
    ax.tick_params(colors=DIM, labelsize=8)
    for s in ax.spines.values():
        s.set_color(BORDER)
    ax.title.set_color(FG)
    ax.xaxis.label.set_color(DIM)
    ax.yaxis.label.set_color(DIM)


class App(tk.Tk):
    def __init__(self, model_dir: Path):
        super().__init__()
        self.title("Voice Anti-Spoofing - Dual Model Benchmark (DSP vs wav2vec 2.0)")
        self.geometry("1560x980")
        self.minsize(1200, 760)
        self.configure(bg=BG)
        self.dir = model_dir
        self.dsp, self.w2v = DSPPipeline(model_dir), Wav2VecPipeline(model_dir)
        self.tasks: queue.Queue = queue.Queue()
        self.out: queue.Queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.job = 0
        self.y = None
        self.sr = TARGET_SR
        self.path = None
        self.lat = {"dsp": [], "w2v": []}
        self.metrics = {"dsp": {}, "w2v": {}}
        self.batch_paths: dict[str, str] = {}
        self.playing = False
        self.play_t0 = 0.0
        self.play_off = 0.0
        self._bg = None
        self.playheads: list = []
        self.last = {"dsp": None, "w2v": None}

        self._style()
        self._build_header()
        self._build_controls()
        self._build_dashboard()
        self._build_main()
        threading.Thread(target=self._worker, daemon=True).start()
        self.tasks.put(("load",))
        self.after(80, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=FG,
                    rowheight=24, borderwidth=0, font=(FONT, 9))
        s.configure("Treeview.Heading", background=PANEL, foreground=DIM, relief="flat", font=(FONT, 9, "bold"))
        s.map("Treeview", background=[("selected", "#2b3b66")])
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL, foreground=DIM, padding=(14, 6))
        s.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", FG)])
        s.configure("Horizontal.TProgressbar", troughcolor=PANEL, background=ACCENT, borderwidth=0)

    def _btn(self, parent, text, cmd, color=ACCENT):
        b = tk.Button(parent, text=text, command=cmd, bg=color, fg="white", activebackground=color,
                      activeforeground="white", relief="flat", bd=0, padx=14, pady=6,
                      font=(FONT, 10, "bold"), cursor="hand2")
        b.bind("<Enter>", lambda e: b.config(bg="#6aa0ff" if color == ACCENT else color))
        b.bind("<Leave>", lambda e: b.config(bg=color))
        return b

    def _build_header(self):
        h = tk.Frame(self, bg=PANEL)
        h.pack(fill="x")
        tk.Label(h, text="VOICE ANTI-SPOOFING  |  DUAL MODEL BENCHMARK", bg=PANEL, fg=FG,
                 font=(FONT, 15, "bold")).pack(side="left", padx=18, pady=10)
        self.file_lbl = tk.Label(h, text="No audio loaded", bg=PANEL, fg=DIM, font=(FONT, 10))
        self.file_lbl.pack(side="right", padx=18)

    def _build_controls(self):
        c = tk.Frame(self, bg=BG)
        c.pack(fill="x", padx=14, pady=8)
        self.action_btns = [
            self._btn(c, "Open File", self._open_file),
            self._btn(c, "Batch Folder", self._open_batch, "#5b6bd6"),
        ]
        rec = self._btn(c, "Record Mic", self._record, "#c0392b")
        self.action_btns.append(rec)
        for b in self.action_btns:
            b.pack(side="left", padx=(0, 8))
        tk.Label(c, text="sec", bg=BG, fg=DIM).pack(side="left")
        self.rec_sec = tk.Spinbox(c, from_=2, to=30, width=3, bg=CARD, fg=FG, relief="flat",
                                  buttonbackground=PANEL, insertbackground=FG)
        self.rec_sec.delete(0, "end")
        self.rec_sec.insert(0, "5")
        self.rec_sec.pack(side="left", padx=(4, 18))
        self.play_btn = self._btn(c, "Play", self._play, GOOD)
        self.play_btn.pack(side="left", padx=(0, 8))
        self._btn(c, "Stop", self._stop, "#6b7390").pack(side="left")
        self.progress = ttk.Progressbar(c, mode="indeterminate", length=160)
        self.progress.pack(side="right")
        self.status = tk.Label(c, text="Starting...", bg=BG, fg=DIM, font=(FONT, 9))
        self.status.pack(side="right", padx=10)
        if sd is None:
            rec.config(state="disabled")
            self.play_btn.config(state="disabled")
            self.status.config(text="sounddevice unavailable: mic & playback disabled")

    def _build_dashboard(self):
        d = tk.Frame(self, bg=BG)
        d.pack(fill="x", padx=14)
        d.columnconfigure((0, 1, 2), weight=1, uniform="x")
        self.card_dsp = ModelCard(d, "DSP Baseline", "542-d handcrafted features - calibrated classifier",
                                  [("p", "Spoof probability"), ("thr", "Calibrated threshold"),
                                   ("margin", "Confidence margin"), ("dim", "Feature dimension")])
        self.card_w2v = ModelCard(d, "Deep wav2vec 2.0", "Multi-layer transformer head - Platt calibrated",
                                  [("score", "Calibrated score"), ("layer", "Layer selection"),
                                   ("thr", "Decision threshold"), ("margin", "Confidence margin")])
        self.card_dsp.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.card_w2v.grid(row=0, column=1, sticky="nsew", padx=(0, 8))
        pnl = tk.Frame(d, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        pnl.grid(row=0, column=2, sticky="nsew")
        tk.Label(pnl, text="Comparative Performance", bg=CARD, fg=FG, font=(FONT, 12, "bold")
                 ).pack(anchor="w", padx=14, pady=(10, 4))
        self.table = ttk.Treeview(pnl, columns=("m", "d", "w"), show="headings", height=8)
        for col, txt, wd in (("m", "Metric", 120), ("d", "DSP", 100), ("w", "wav2vec2", 100)):
            self.table.heading(col, text=txt)
            self.table.column(col, width=wd, anchor="w" if col == "m" else "center")
        self.table.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self._refresh_table()

    def _build_main(self):
        pw = tk.PanedWindow(self, orient="horizontal", bg=BG, sashwidth=6, bd=0)
        pw.pack(fill="both", expand=True, padx=14, pady=10)
        left = tk.Frame(pw, bg=BG)
        self.fig = Figure(figsize=(9, 7), facecolor=BG)
        gs = self.fig.add_gridspec(3, 2, height_ratios=[1, 1.25, 1], hspace=0.55, wspace=0.28,
                                   left=0.07, right=0.98, top=0.95, bottom=0.07)
        self.ax_wave = self.fig.add_subplot(gs[0, :])
        self.ax_spec = self.fig.add_subplot(gs[1, :], sharex=self.ax_wave)
        self.ax_dsp = self.fig.add_subplot(gs[2, 0])
        self.ax_w2v = self.fig.add_subplot(gs[2, 1])
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._render_top(None)
        self._render_bottom()
        pw.add(left, minsize=620, stretch="always")

        nb = ttk.Notebook(pw)
        ex = tk.Frame(nb, bg=CARD)
        self.txt = tk.Text(ex, bg=CARD, fg=FG, wrap="word", relief="flat", font=(FONT, 10),
                          padx=12, pady=10, insertbackground=FG, state="disabled")
        sb = ttk.Scrollbar(ex, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(fill="both", expand=True)
        for tag, kw in {"h": dict(foreground=ACCENT, font=(FONT, 11, "bold"), spacing1=6),
                        "good": dict(foreground=GOOD, font=(FONT, 10, "bold")),
                        "bad": dict(foreground=BAD, font=(FONT, 10, "bold")),
                        "warn": dict(foreground=WARN), "dim": dict(foreground=DIM)}.items():
            self.txt.tag_configure(tag, **kw)
        self._set_text([("Load an audio file, record from the microphone, or run a batch folder to see "
                         "a live diagnostic explanation here.\n", "dim")])
        nb.add(ex, text="Diagnostic Explanation")

        bt = tk.Frame(nb, bg=CARD)
        cols = ("file", "dsp", "dp", "w2v", "ws", "agree")
        self.batch = ttk.Treeview(bt, columns=cols, show="headings")
        for c, t, w in (("file", "File", 180), ("dsp", "DSP", 80), ("dp", "P(spoof)", 70),
                        ("w2v", "wav2vec2", 80), ("ws", "Score", 60), ("agree", "Agree", 50)):
            self.batch.heading(c, text=t)
            self.batch.column(c, width=w, anchor="w" if c == "file" else "center")
        self.batch.pack(fill="both", expand=True, padx=6, pady=6)
        self.batch.bind("<Double-1>", self._batch_open)
        for v, col in VERDICT_COL.items():
            self.batch.tag_configure(v, foreground=col)
        nb.add(bt, text="Batch Results (double-click to inspect)")
        pw.add(nb, minsize=380, width=520)

    def _set_busy(self, busy: bool):
        for b in self.action_btns:
            if str(b.cget("state")) != "disabled" or busy is False:
                b.config(state="disabled" if busy else "normal")
        if sd is None:
            self.action_btns[2].config(state="disabled")
        (self.progress.start(12) if busy else self.progress.stop())

    def _open_file(self):
        p = filedialog.askopenfilename(title="Select audio",
                                       filetypes=[("Audio", "*.wav *.flac"), ("All files", "*.*")])
        if p:
            self._submit_analyze(p)

    def _submit_analyze(self, path):
        self._stop()
        self.job += 1
        self._set_busy(True)
        self.status.config(text="Analyzing...")
        self.tasks.put(("analyze", self.job, path))

    def _open_batch(self):
        d = filedialog.askdirectory(title="Select folder of .wav / .flac files")
        if not d:
            return
        files = sorted(str(p) for p in Path(d).rglob("*") if p.suffix.lower() in AUDIO_EXTS)
        if not files:
            messagebox.showinfo("Batch", "No .wav / .flac files found.")
            return
        self.batch.delete(*self.batch.get_children())
        self.batch_paths.clear()
        self.stop_flag.clear()
        self._set_busy(True)
        self.tasks.put(("batch", files))

    def _record(self):
        if sd is None:
            return
        self._stop()
        try:
            sec = max(1, min(60, int(self.rec_sec.get())))
        except ValueError:
            sec = 5
        self.stop_flag.clear()
        self._set_busy(True)
        self.job += 1
        self.tasks.put(("record", self.job, sec))

    def _play(self):
        if sd is None or self.y is None:
            return
        sd.stop()
        n = int(self.play_off * self.sr)
        if n >= len(self.y) - 100:
            self.play_off, n = 0.0, 0
        sd.play(self.y[n:], self.sr)
        self.play_t0 = time.perf_counter()
        self.playing = True
        self._tick()

    def _stop(self):
        self.stop_flag.set()
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass
        if self.playing:
            self.play_off = min(self.play_off + time.perf_counter() - self.play_t0,
                                len(self.y) / self.sr if self.y is not None else 0)
        self.playing = False

    def _tick(self):
        if not self.playing:
            return
        t = self.play_off + time.perf_counter() - self.play_t0
        dur = len(self.y) / self.sr
        if t >= dur:
            self.playing, self.play_off = False, 0.0
            t = 0.0
        self._move_playhead(t)
        if self.playing:
            self.after(40, self._tick)

    def _on_click(self, ev):
        if ev.inaxes in (self.ax_wave, self.ax_spec) and ev.xdata is not None and self.y is not None:
            self.play_off = float(min(max(ev.xdata, 0), len(self.y) / self.sr))
            self._move_playhead(self.play_off)
            if self.playing:
                self._play()

    def _on_draw(self, ev):
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        for ln, ax in self.playheads:
            ax.draw_artist(ln)

    def _move_playhead(self, t):
        for ln, _ in self.playheads:
            ln.set_xdata([t, t])
        if self._bg is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._bg)
        for ln, ax in self.playheads:
            ax.draw_artist(ln)
        self.canvas.blit(self.fig.bbox)
        self.canvas.flush_events()

    def _batch_open(self, _):
        sel = self.batch.selection()
        if sel and sel[0] in self.batch_paths:
            self._submit_analyze(self.batch_paths[sel[0]])

    def _close(self):
        self._stop()
        self.tasks.put(("quit",))
        self.destroy()

    def _worker(self):
        while True:
            task = self.tasks.get()
            kind = task[0]
            if kind == "quit":
                return
            try:
                if kind == "load":
                    self._do_load()
                elif kind == "analyze":
                    self._do_analyze(task[1], task[2])
                elif kind == "batch":
                    self._do_batch(task[1])
                elif kind == "record":
                    self._do_record(task[1], task[2])
            except Exception as e:
                self.out.put(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
                self.out.put(("busy", False))

    def _do_load(self):
        self.out.put(("status", "Loading models..."))
        t1 = threading.Thread(target=self.dsp.load)
        t2 = threading.Thread(target=self.w2v.load)
        t1.start(); t2.start(); t1.join(); t2.join()
        m = {
            "dsp": load_metrics(self.dir / "results.json"),
            "w2v": load_metrics(self.dir / "results_wav2vec.json"),
        }
        self.out.put(("loaded", m))

    def _run_models(self, y, sr, path):
        res = {}
        def run(key, p):
            res[key] = p.predict(y, sr, path)
        ts = [threading.Thread(target=run, args=("dsp", self.dsp)),
              threading.Thread(target=run, args=("w2v", self.w2v))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return res["dsp"], res["w2v"]

    def _do_analyze(self, job, path):
        y, sr = load_audio(path)
        y = y[: sr * MAX_ANALYSIS_SEC]
        self.out.put(("audio", path, y, sr, spectrogram_db(y, sr)))
        self.out.put(("status", "Running DSP + wav2vec2 in parallel..."))
        dsp, w2v = self._run_models(y, sr, path)
        self.out.put(("result", job, dsp, w2v, signal_diagnostics(y, sr), path))
        self.out.put(("busy", False))

    def _do_record(self, job, sec):
        sr = TARGET_SR
        self.out.put(("status", f"Recording {sec}s... speak now"))
        rec = sd.rec(int(sec * sr), samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        raw = rec[:, 0].copy()
        if len(raw) < sr // 2:
            raise ValueError("Recording too short")
        path = os.path.join(tempfile.gettempdir(), f"recording_{int(time.time())}.wav")
        write_wav(path, raw, sr)
        self.stop_flag.clear()
        self._do_analyze(job, path)

    def _do_batch(self, files):
        for i, p in enumerate(files, 1):
            if self.stop_flag.is_set():
                break
            self.out.put(("status", f"Batch {i}/{len(files)}: {Path(p).name}"))
            try:
                y, sr = load_audio(p)
                y = y[: sr * MAX_ANALYSIS_SEC]
                d, w = self._run_models(y, sr, p)
                self.out.put(("batch_row", p, d, w))
            except Exception as e:
                self.out.put(("batch_err", p, str(e)))
        self.out.put(("status", "Batch finished" if not self.stop_flag.is_set() else "Batch stopped"))
        self.out.put(("busy", False))

    def _poll(self):
        try:
            while True:
                msg = self.out.get_nowait()
                getattr(self, "_on_" + msg[0])(*msg[1:])
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _on_status(self, t):
        self.status.config(text=t)

    def _on_busy(self, b):
        self._set_busy(b)
        if not b and self.status.cget("text").startswith(("Analyzing", "Running", "Recording")):
            self.status.config(text="Ready")

    def _on_error(self, t):
        self.status.config(text="Error")
        messagebox.showerror("Error", t)

    def _on_loaded(self, metrics):
        self.metrics = metrics
        for card, p in ((self.card_dsp, self.dsp), (self.card_w2v, self.w2v)):
            if p.loaded:
                card.set_status("model ready", GOOD)
            else:
                card.set_status("unavailable", WARN)
                card.reset("N/A", f"{p.error}\nThis model is skipped; the other pipeline still runs.")
        self._refresh_table()
        self.status.config(text="Ready")

    def _on_audio(self, path, y, sr, spec):
        self.y, self.sr, self.path, self.play_off = y, sr, path, 0.0
        self.file_lbl.config(text=f"{Path(path).name}  |  {len(y) / sr:.2f}s @ {sr} Hz")
        self._render_top(spec)
        self.canvas.draw_idle()

    def _on_result(self, job, dsp, w2v, dg, path):
        if job != self.job:
            return
        self.last = {"dsp": dsp, "w2v": w2v}
        for key, r in (("dsp", dsp), ("w2v", w2v)):
            if r.ok:
                self.lat[key].append(r.latency_ms)
        self._show_card(self.card_dsp, dsp, self.dsp, lambda r: {
            "p": f"{r.prob * 100:.1f} %",
            "thr": f"{r.threshold * 100:.1f} %",
            "margin": f"{abs(r.margin) * 100:.1f} pp ({self._conf(abs(r.margin), 0.04, 0.18)})",
            "dim": f"{r.feat_dim}",
        })
        self._show_card(self.card_w2v, w2v, self.w2v, lambda r: {
            "score": f"{r.score:+.3f}",
            "layer": r.extras["layer_info"],
            "thr": f"{r.threshold:+.3f}",
            "margin": f"{abs(r.margin):.3f} ({self._conf(abs(r.margin), 0.3, 1.2)})",
        })
        self._refresh_table()
        self._render_bottom()
        self.canvas.draw_idle()
        self._set_text(build_explanation(dsp, w2v, dg))
        self.status.config(text="Done")

    @staticmethod
    def _conf(m, lo, hi):
        return "low" if m < lo else "moderate" if m < hi else "high"

    def _show_card(self, card, res, pipe, fmt):
        if res.ok:
            card.set_status(f"{res.latency_ms:.0f} ms", DIM)
            card.show(res, fmt(res))
        elif pipe.loaded:
            card.reset("ERROR", res.error, BAD)
        else:
            card.reset("N/A", f"{pipe.error}\nThis model is skipped; the other pipeline still runs.")

    def _on_batch_row(self, path, d, w):
        for key, r in (("dsp", d), ("w2v", w)):
            if r.ok:
                self.lat[key].append(r.latency_ms)
        agree = "yes" if d.ok and w.ok and d.verdict == w.verdict else ("-" if not (d.ok and w.ok) else "NO")
        worst = "SPOOF" if (d.verdict == "SPOOF" or w.verdict == "SPOOF") else (d.verdict if d.verdict != "N/A" else w.verdict)
        tag = worst if worst in VERDICT_COL else "N/A"
        iid = self.batch.insert("", "end", tags=(tag,), values=(
            Path(path).name, d.verdict, f"{d.prob * 100:.1f}%" if d.ok else "-",
            w.verdict, f"{w.score:+.2f}" if w.ok else "-", agree))
        self.batch_paths[iid] = path
        self.batch.see(iid)
        self._refresh_table()

    def _on_batch_err(self, path, err):
        iid = self.batch.insert("", "end", values=(Path(path).name, "ERR", "-", "ERR", "-", err[:30]))
        self.batch_paths[iid] = path

    def _refresh_table(self):
        t = self.table
        t.delete(*t.get_children())
        avg = lambda k: f"{np.mean(self.lat[k]):.0f} ms" if self.lat[k] else "-"
        last = lambda k: f"{self.lat[k][-1]:.0f} ms" if self.lat[k] else "-"
        rows = [
            ("Status", "ready" if self.dsp.loaded else "N/A", "ready" if self.w2v.loaded else "N/A"),
            ("Latency (last)", last("dsp"), last("w2v")),
            ("Latency (avg)", avg("dsp"), avg("w2v")),
            ("Feature dim", "542" if self.dsp.loaded else "-",
             (str(self.last["w2v"].feat_dim) if self.last["w2v"] and self.last["w2v"].ok else "-")),
        ]
        for lab in ("EER", "Accuracy", "AUC", "min t-DCF"):
            a, b = self.metrics["dsp"].get(lab), self.metrics["w2v"].get(lab)
            if a is not None or b is not None:
                rows.append((lab, fmt_metric(lab, a) if a is not None else "-",
                             fmt_metric(lab, b) if b is not None else "-"))
        if not (self.metrics["dsp"] or self.metrics["w2v"]):
            rows.append(("EER", "run train_dsp.py", "run train_deep.py"))
        for r in rows:
            t.insert("", "end", values=r)

    def _set_text(self, parts):
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        for text, tag in parts:
            self.txt.insert("end", text, tag)
        self.txt.config(state="disabled")

    def _render_top(self, spec):
        for ax in (self.ax_wave, self.ax_spec):
            ax.clear()
            style_ax(ax)
        self.playheads = []
        self.ax_wave.set_title("Waveform  (click to seek, Play to start)", fontsize=10, loc="left")
        self.ax_wave.set_ylabel("Amplitude")
        self.ax_spec.set_title("Log-frequency spectrogram (STFT, dB)", fontsize=10, loc="left")
        self.ax_spec.set_xlabel("Time (s)")
        self.ax_spec.set_ylabel("Frequency (Hz)")
        if self.y is None or spec is None:
            for ax in (self.ax_wave, self.ax_spec):
                ax.text(0.5, 0.5, "No audio loaded", transform=ax.transAxes, ha="center", color=DIM)
            return
        y, sr = self.y, self.sr
        tt = np.arange(len(y)) / sr
        step = max(1, len(y) // 20000)
        self.ax_wave.plot(tt[::step], y[::step], color=ACCENT, lw=0.6)
        self.ax_wave.set_xlim(0, tt[-1])
        t, f, db = spec
        self.ax_spec.pcolormesh(t, f, db, shading="auto", cmap="magma", rasterized=True)
        self.ax_spec.set_yscale("log")
        self.ax_spec.set_ylim(60, sr / 2)
        ticks = [t_ for t_ in (100, 250, 500, 1000, 2000, 4000, 8000) if t_ <= sr / 2]
        self.ax_spec.set_yticks(ticks)
        self.ax_spec.set_yticklabels([f"{x / 1000:g}k" if x >= 1000 else str(x) for x in ticks])
        self.ax_spec.yaxis.set_minor_formatter(NullFormatter())
        for ax in (self.ax_wave, self.ax_spec):
            ln = ax.axvline(0, color=GOOD, lw=1.4, animated=True)
            self.playheads.append((ln, ax))
        self._bg = None

    def _render_bottom(self):
        for ax in (self.ax_dsp, self.ax_w2v):
            ax.clear()
            style_ax(ax)
        d, w = self.last["dsp"], self.last["w2v"]
        self.ax_dsp.set_title("DSP feature-group deviation (mean |z|)", fontsize=9, loc="left")
        self.ax_w2v.set_title("wav2vec2 layer profile", fontsize=9, loc="left")
        if d and d.ok:
            z = d.extras["group_z"]
            self.ax_dsp.bar(range(len(z)), z, color=[BAD if v > 1.5 else WARN if v > 1 else ACCENT for v in z])
            self.ax_dsp.set_xticks(range(len(z)))
            self.ax_dsp.set_xticklabels(d.extras["group_names"], rotation=30, ha="right", fontsize=7)
            self.ax_dsp.axhline(1.0, color=DIM, lw=0.8, ls="--")
        else:
            self.ax_dsp.text(0.5, 0.5, "DSP model unavailable", transform=self.ax_dsp.transAxes,
                             ha="center", color=DIM)
        if w and w.ok:
            v = w.extras["layer_vals"]
            sel = set(w.extras["layer_sel"])
            self.ax_w2v.bar(range(len(v)), v, color=[GOOD if i in sel else "#5b6bd6" for i in range(len(v))])
            self.ax_w2v.set_xlabel(w.extras["layer_title"] + ("  (green = used)" if sel else ""), fontsize=7)
            self.ax_w2v.set_xticks(range(0, len(v), max(1, len(v) // 12)))
        else:
            msg = "wav2vec2 unavailable" + (f"\n{self.w2v.error[:60]}" if self.w2v.error else "")
            self.ax_w2v.text(0.5, 0.5, msg, transform=self.ax_w2v.transAxes, ha="center", color=WARN, fontsize=8)
        self._bg = None


def main():
    ap = argparse.ArgumentParser(description="Dual-model voice anti-spoofing benchmark GUI")
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parent),
                    help="folder containing features.py, *.pkl and results*.json")
    args = ap.parse_args()
    App(Path(args.model_dir)).mainloop()


if __name__ == "__main__":
    main()