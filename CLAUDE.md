# CLAUDE.md

**Vault:** `C:\Users\Chris.Isaacson\Vault\projects\pytorch-audio-learning\README.md`

## Overview

Tutorial scripts for audio ML with PyTorch and TorchAudio. Six tutorials plus a
shared utility module covering audio loading, feature extraction, augmentation,
resampling, speech recognition (Wav2Vec2), and TorchCodec. Learning project.

## Tech Stack

- **Python 3.14.2**
- **PyTorch nightly** (CUDA 12.8): `torch`, `torchvision`, `torchaudio`
- **scipy** -- WAV file fallback when TorchCodec/FFmpeg unavailable
- **matplotlib** -- all visualization (waveforms, spectrograms, etc.)
- **numpy** -- audio format conversion in fallback path
- Optional: **torchcodec** (requires FFmpeg DLLs on Windows)
- Git repo with GitHub remote

## Setup

```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install scipy matplotlib
```

## Project Structure

```
audio_utils.py               # Shared helper: load_audio(), save_audio(), check_audio_backend()
01_audio_basics.py           # Loading, waveform viz, tensor ops, trimming, saving
02_feature_extraction.py     # Spectrogram, Mel spectrogram, MFCC, pitch, Griffin-Lim
03_data_augmentation.py      # RIR reverb, noise at SNR levels, SpecAugment, gain
04_resampling.py             # Basic/batch resampling, quality params, functional vs transform
05_speech_recognition.py     # Wav2Vec2 ASR, CTC greedy decoding, emission visualization
06_torchcodec_audio.py       # TorchCodec AudioDecoder, partial loading, on-the-fly resample
*.png                        # Generated visualization outputs (01_waveform, 02_*, etc.)
processed_audio.wav          # Output from 01
README.md
.gitignore
```

## How to Run

```bash
python 01_audio_basics.py
python 02_feature_extraction.py
# etc.
```

Scripts auto-download sample audio via `torchaudio.utils._download_asset()`.
Script 05 downloads the Wav2Vec2 model (~360 MB) on first run.

## Key Implementation Details

- **audio_utils.py** is imported by 02-05. It provides `load_audio()` with a
  scipy.io.wavfile fallback for when TorchCodec is not installed. Handles int16,
  int32, uint8, float32 PCM formats and converts to float32 [-1, 1] tensors
  with shape (channels, samples).
- **01_audio_basics.py** has its own inline `load_audio()` (duplicated from utils)
- **03_data_augmentation.py** uses 8kHz sample assets (different from other tutorials)
  and calls `torchaudio.save()` directly (may fail without TorchCodec)
- **05_speech_recognition.py** implements `GreedyCTCDecoder` as an nn.Module:
  argmax -> unique_consecutive -> remove blanks -> join characters
- **06_torchcodec_audio.py** gracefully skips TorchCodec examples if unavailable

## Audio Tensor Convention

- Shape: `(num_channels, num_samples)`, dtype float32, values in [-1, 1]
- Duration = num_samples / sample_rate

## Key Notes

- TorchAudio 2.9+ changed `load()`/`save()` to require TorchCodec internally
- On Windows without FFmpeg, the scipy fallback only handles .wav files
- Most speech models expect 16 kHz mono input -- 04 and 05 handle resampling
- Generated PNGs and .wav files are not tracked in git (via .gitignore)
