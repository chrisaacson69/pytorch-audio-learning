# PyTorch Audio Learning

**Vault:** `C:\Users\Chris.Isaacson\Vault\projects\pytorch-audio-learning\README.md`

Tutorial files for audio processing with PyTorch and TorchAudio.

## Setup

Python 3.14.2 with PyTorch nightly:
```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install scipy matplotlib
```

**Note:** TorchAudio 2.9+ uses TorchCodec for audio loading, which requires FFmpeg on Windows.
These tutorials include a scipy fallback for .wav files when FFmpeg is not installed.

### Optional: Full TorchCodec Support
For full audio format support (mp3, flac, etc.), install FFmpeg:
- **Windows**: Download 'ffmpeg-full-shared' from https://ffmpeg.org, add `bin` folder to PATH
- **Linux**: `apt install ffmpeg`
- **macOS**: `brew install ffmpeg`

Then install TorchCodec: `pip install torchcodec`

## Tutorial Files

| File | Topic | Key Concepts |
|------|-------|--------------|
| `01_audio_basics.py` | Loading audio | Waveform format, basic operations, saving |
| `02_feature_extraction.py` | Audio features | Spectrogram, Mel spectrogram, MFCC, pitch |
| `03_data_augmentation.py` | Augmentation | Reverb (RIR), noise addition, SpecAugment |
| `04_resampling.py` | Sample rate conversion | Resampling quality parameters |
| `05_speech_recognition.py` | ASR | Wav2Vec2, CTC decoding, transcription |
| `06_torchcodec_audio.py` | Modern audio loading | TorchCodec API (requires FFmpeg) |
| `audio_utils.py` | Helper module | Audio loading with scipy fallback |

## Running

```bash
cd pytorch-audio-learning
python 01_audio_basics.py
python 02_feature_extraction.py
# ... etc
```

## Library Status (2026)

### TorchAudio
- **Kept**: `transforms`, `functional`, `models`, `pipelines`
- **Changed**: `load()`/`save()` now require TorchCodec
- **Use for**: Feature extraction, transforms, pretrained models

### TorchCodec
- **Requires**: FFmpeg DLLs on Windows
- **Use for**: Loading audio/video files (all formats)
- **Advantages**: Efficient partial loading, on-the-fly resampling

## Quick Reference

### Loading Audio (with scipy fallback)
```python
from audio_utils import load_audio
waveform, sample_rate = load_audio("audio.wav")
```

### Feature Extraction
```python
import torchaudio.transforms as T

# Spectrogram
spec = T.Spectrogram(n_fft=512)(waveform)

# Mel Spectrogram
mel_spec = T.MelSpectrogram(sample_rate=16000, n_mels=128)(waveform)

# MFCC
mfcc = T.MFCC(sample_rate=16000, n_mfcc=40)(waveform)
```

### Resampling
```python
resampler = T.Resample(orig_sr, 16000)
waveform_16k = resampler(waveform)
```

### Speech Recognition
```python
from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H

bundle = WAV2VEC2_ASR_BASE_960H
model = bundle.get_model()
emission, _ = model(waveform)  # waveform must be 16 kHz
```

## Common Sample Rates

| Rate | Use Case |
|------|----------|
| 8000 Hz | Telephony |
| 16000 Hz | Speech recognition (most common) |
| 22050 Hz | General ML |
| 44100 Hz | CD quality |
| 48000 Hz | Professional audio |

## Audio Tensor Format

- **Shape**: `(num_channels, num_samples)`
- **Values**: float32 in range [-1, 1]
- **Duration**: `num_samples / sample_rate` seconds
