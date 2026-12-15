# Voice Anti-Spoofing & Replay Detection: Dual-Model Benchmark (DSP Baseline vs. Frozen wav2vec 2.0) on Consumer Hardware

## Overview

This repository is a CPU-only, offline benchmark for voice replay attack detection. It compares two detectors under the same data, calibration procedure and evaluation protocol:

1. **DSP baseline (542-d).** Handcrafted features: MFCC, Δ, ΔΔ, 7-band spectral contrast, STFT statistics, 6-d Tonnetz, spectral centroid / rolloff / bandwidth / flatness, ZCR and RMS. These go through a `RobustScaler`, a domain-weighted `HistGradientBoostingClassifier`, and Platt sigmoid calibration.
2. **Frozen wav2vec 2.0 (6,144-d).** Hidden states from layers `{1, 2, 9, 12}` of `facebook/wav2vec2-base`, each pooled over time (mean + std), concatenated, and scored by a linear head (logistic regression) with a Platt-style calibrator on top.

No GPU and no fine-tuning of the wav2vec 2.0 backbone are required. The point is to see how far a classical feature pipeline and a frozen self-supervised encoder get on commodity hardware, and how each behaves when the recording domain shifts from the benchmark corpus to a laptop microphone.

## Dataset

All audio is 16 kHz mono PCM.

**Tier 1: ASVspoof 2019 Physical Access (PA)**

| Split | Clips |
|---|---|
| Train | 6,096 |
| Development | 1,726 |
| Evaluation (locked) | 13,306 |

The evaluation split is never used for training, layer selection, calibration or threshold selection.

**Tier 2: Local consumer hardware**

55 clips recorded on a Lenovo laptop with its Realtek microphone array:

- 35 live genuine utterances at 10–15 cm
- 20 iPhone loudspeaker replay clips at 15–20 cm, 80–90% playback volume

Each folder is split 70/30 by file into train and dev. Training clips get 3 RawBoost-style augmented copies each, dev clips get 1. This gives **152 train rows and 34 dev rows**. These rows are domain-weighted so that local data makes up roughly 22% of the effective training weight and 25% of the effective calibration weight, instead of being drowned out by the ASVspoof data.

## Benchmark results

13,306 ASVspoof 2019 PA evaluation clips, CPU only.

| Model | AUROC | EER | min t-DCF | Accuracy | Latency |
|---|---|---|---|---|---|
| 542-d DSP + HistGB + Platt | 0.8552 | 22.92% | 0.6178 | 64.42% | 405 ms/clip |
| Frozen wav2vec 2.0, layers `{1, 2, 9, 12}` | 0.8229 | 24.42% | 0.6808 | 72.43% | 386 ms/clip |

Notes:

- The DSP model has the better ranking quality (AUROC, EER, min t-DCF). The wav2vec 2.0 model has the better accuracy at its calibrated operating point and was noticeably more invariant to wind noise in our tests.
- Accuracy is computed at the threshold chosen on the (weighted) dev set, so it reflects calibration transfer as much as discrimination. EER and AUROC are threshold-free.
- `min t-DCF` here uses fixed priors (`P_target = 0.9405`, `P_spoof = 0.05`) and a simplified cost model normalized by the cheaper trivial system. It is a useful relative number between these two models, but it is not the official ASVspoof 2019 t-DCF, which requires ASV scores. Don't compare it directly against published t-DCF values.

### Local threshold centering

The thresholds trained on ASVspoof do not transfer cleanly to a new room and microphone, so we re-centered them on local recordings:

| Model | Threshold τ |
|---|---|
| DSP | 0.68 |
| wav2vec 2.0 | 1.48 (open balcony) / 0.50 (indoor reverberant room) |

With these values, both models agreed with each other and with ground truth on all **31 clean genuine** clips and all **20 iPhone replay** clips. This is a small, single-device, single-speaker-set check. It shows the calibration works for our setup, not that it generalizes to other hardware.

The wav2vec 2.0 threshold moving from 1.48 to 0.50 between environments is the clearest sign that its score is sensitive to room acoustics. Treat the threshold as environment-dependent.

## Repository structure

```
.
├── train_dsp.py                 # DSP features -> RobustScaler -> weighted HistGB -> Platt calibration
├── train_deep.py                # frozen wav2vec2-base layers {1,2,9,12} -> linear head + calibrator
├── verify_all.py                # four-stage offline integrity check
├── comparision.py               # Tkinter + Matplotlib desktop GUI (batch + live mic)
├── config.py                    # dataset paths (ASVspoof wav dirs and protocol files)
├── audio_preprocess.py          # load, resample to 16 kHz mono, VAD
├── rawboost.py                  # waveform augmentation
├── features.py                  # 542-d feature extraction and dataset cache builder
├── wav2vec_features.py          # wav2vec2 embedding extraction (all 13 layers, mean+std pooled)
├── record_calibration_clips.py  # records Tier-2 genuine / spoof clips
├── local_mic_genuine/           # Tier-2 genuine clips (.wav / .flac)
└── local_mic_spoof/             # Tier-2 replay clips (.wav / .flac)
```

- **`train_dsp.py`** loads (or builds) the cached 542-d librosa features, appends the Tier-2 clips with augmentation, fits `RobustScaler` and a domain-weighted `HistGradientBoostingClassifier`, then Platt-calibrates on the dev split. It writes `model.pkl`, `scaler.pkl`, `threshold.pkl` and `results.json`.
- **`train_deep.py`** loads cached `facebook/wav2vec2-base` hidden states for all 13 layers, adds embeddings for the local spoof clips, scores each layer with a per-layer logistic probe on the dev set, and keeps two complementary layers from the lower block (0–4) and two from the upper block (5–12). On our data this selects `{1, 2, 9, 12}`. It then trains the linear head and calibrator and writes `wav2vec_model.pkl` and `results_wav2vec.json`.
- **`verify_all.py`** runs four offline checks: script presence and syntax, cached `.npz` feature shapes, local calibration folder contents, and loading of both trained pipelines with an end-to-end synthetic-audio smoke test plus a read of the metrics JSON files.
- **`comparision.py`** is the desktop GUI. It supports batch evaluation of audio files and 4-second live microphone verification. For each clip it shows the waveform, a log-frequency STFT spectrogram, DSP feature-group `|z|`-scores, the 13-layer wav2vec 2.0 profile, and cross-model disagreement diagnostics.
- **`local_mic_genuine/` and `local_mic_spoof/`** hold the Tier-2 calibration audio.

## Setup

Tested with Python 3.12.

```bash
git clone https://github.com/<your-username>/voice-antispoofing-dual-benchmark.git
cd voice-antispoofing-dual-benchmark

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Data

ASVspoof 2019 PA and the large `.npz` feature caches are excluded via `.gitignore`, so a fresh clone will not run until you provide them.

1. Download ASVspoof 2019 Physical Access from the official source and extract it anywhere on disk.
2. Edit `config.py` so `TRAIN_WAV_DIR`, `DEV_WAV_DIR`, `EVAL_WAV_DIR` and the matching `*_PROTOCOL` paths point at your copy.
3. Put your Tier-2 recordings in `local_mic_genuine/` and `local_mic_spoof/`, or record them:

   ```bash
   python record_calibration_clips.py --mode genuine --clips 35
   python record_calibration_clips.py --mode spoof --clips 20
   ```

   The first run of the training scripts builds the feature caches (`dsp_*.npz`, `w2v_*.npz`). This is the slow step; later runs reuse them.

### Offline Hugging Face

Download `facebook/wav2vec2-base` once while online (any run of `wav2vec_features.py` will do it). After that, run everything fully offline:

```bash
export HF_HUB_OFFLINE=1            # Windows PowerShell: $env:HF_HUB_OFFLINE = "1"
```

## Usage

Train both models:

```bash
python train_dsp.py
python train_deep.py
```

Run the integrity check:

```bash
python verify_all.py
```

If it ends with `ALL CHECKS PASSED`, launch the GUI:

```bash
python comparision.py
```

## Limitations

- Tier 2 is 55 clips from one laptop, one phone and a small set of rooms. Local agreement numbers are a sanity check, not a generalization claim.
- ASVspoof 2019 PA is simulated replay. Real-world loudspeaker, room and microphone combinations will differ.
- Neither model is production-grade at 23–24% EER. This is a benchmark of two approaches under tight compute constraints.
- Thresholds are environment-dependent, especially for the wav2vec 2.0 model.

## Credits & citation

Developed for **23CSE301 – Machine Learning**, Department of Computer Science and Engineering, Amrita School of Computing, Bengaluru (Amrita Vishwa Vidyapeetham), by:

- Chittem Charan Raj (`BL.SC.U4CSE24211`)
- M. Nikhilesh (`BL.SC.U4CSE24228`)
- R. Arun Kumar (`BL.SC.U4CSE24238`)

Guided by **Dr. Debanjali Bhattacharya**.

Data and models used:

- ASVspoof 2019 Physical Access corpus (Wang et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech", *Computer Speech & Language*, 2020).
- wav2vec 2.0 (Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", NeurIPS 2020), via the `facebook/wav2vec2-base` checkpoint on Hugging Face.
