"""
PyTorch Audio Feature Extraction
https://docs.pytorch.org/audio/stable/tutorials/audio_feature_extractions_tutorial.html

This tutorial covers essential audio features for ML:
- Spectrogram
- Mel Spectrogram
- MFCC (Mel-Frequency Cepstral Coefficients)
- Pitch detection
"""

import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T

print(f"PyTorch version: {torch.__version__}")
print(f"TorchAudio version: {torchaudio.__version__}")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from torchaudio.utils import _download_asset

torch.random.manual_seed(0)

# Import audio loading helper
from audio_utils import load_audio

# Download sample audio
SAMPLE_SPEECH = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
)

# Load audio
SPEECH_WAVEFORM, SAMPLE_RATE = load_audio(SAMPLE_SPEECH)
print(f"Loaded audio: {SPEECH_WAVEFORM.shape}, {SAMPLE_RATE} Hz")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def plot_waveform(waveform, sr, title="Waveform", ax=None):
    """Plot audio waveform."""
    waveform = waveform.numpy()
    num_channels, num_frames = waveform.shape
    time_axis = torch.arange(0, num_frames) / sr

    if ax is None:
        _, ax = plt.subplots(1, 1)
    ax.plot(time_axis, waveform[0], linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, time_axis[-1]])
    ax.set_xlabel("Time (s)")
    ax.set_title(title)
    return ax


def plot_spectrogram(specgram, title=None, ylabel="Frequency Bin", ax=None):
    """Plot spectrogram with dB scale."""
    if ax is None:
        _, ax = plt.subplots(1, 1)
    if title is not None:
        ax.set_title(title)
    ax.set_ylabel(ylabel)

    # Convert to dB scale for better visualization
    power_to_db = T.AmplitudeToDB("power", top_db=80.0)
    specgram_db = power_to_db(specgram)

    im = ax.imshow(
        specgram_db.numpy(),
        origin="lower",
        aspect="auto",
        interpolation="nearest"
    )
    return ax, im


# =============================================================================
# SPECTROGRAM
# =============================================================================

print("\n--- Spectrogram ---")

# Spectrogram: time-frequency representation
# n_fft: FFT window size (frequency resolution vs time resolution tradeoff)
spectrogram_transform = T.Spectrogram(n_fft=512)
spec = spectrogram_transform(SPEECH_WAVEFORM)

print(f"Spectrogram shape: {spec.shape}")
print(f"  - Channels: {spec.shape[0]}")
print(f"  - Frequency bins: {spec.shape[1]} (n_fft/2 + 1)")
print(f"  - Time frames: {spec.shape[2]}")

# Plot waveform and spectrogram
fig, axes = plt.subplots(2, 1, figsize=(12, 6))
plot_waveform(SPEECH_WAVEFORM, SAMPLE_RATE, "Original Waveform", ax=axes[0])
plot_spectrogram(spec[0], "Spectrogram (n_fft=512)", ax=axes[1])
plt.tight_layout()
plt.savefig("02_spectrogram.png", dpi=150)
print("Saved to 02_spectrogram.png")
plt.show()

# =============================================================================
# EFFECT OF N_FFT ON SPECTROGRAM
# =============================================================================

print("\n--- Effect of n_fft ---")

n_ffts = [32, 128, 512, 2048]
hop_length = 64

fig, axes = plt.subplots(len(n_ffts), 1, figsize=(12, 8), sharex=True)
for i, n_fft in enumerate(n_ffts):
    spectrogram = T.Spectrogram(n_fft=n_fft, hop_length=hop_length)
    spec = spectrogram(SPEECH_WAVEFORM)
    plot_spectrogram(spec[0], f"n_fft={n_fft} ({spec.shape[1]} freq bins)", ax=axes[i])

plt.tight_layout()
plt.savefig("02_nfft_comparison.png", dpi=150)
print("Saved to 02_nfft_comparison.png")
plt.show()

# =============================================================================
# MEL SPECTROGRAM
# =============================================================================

print("\n--- Mel Spectrogram ---")

# Mel scale mimics human auditory perception
# Lower frequencies have more resolution than higher frequencies

n_fft = 1024
win_length = None
hop_length = 512
n_mels = 128  # Number of mel filter banks

mel_spectrogram = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=n_fft,
    win_length=win_length,
    hop_length=hop_length,
    center=True,
    pad_mode="reflect",
    power=2.0,
    norm="slaney",
    n_mels=n_mels,
    mel_scale="htk",
)

melspec = mel_spectrogram(SPEECH_WAVEFORM)
print(f"Mel Spectrogram shape: {melspec.shape}")
print(f"  - Mel bins: {melspec.shape[1]}")

fig, ax = plt.subplots(1, 1, figsize=(12, 4))
plot_spectrogram(melspec[0], "Mel Spectrogram", ylabel="Mel Bin", ax=ax)
plt.tight_layout()
plt.savefig("02_mel_spectrogram.png", dpi=150)
print("Saved to 02_mel_spectrogram.png")
plt.show()

# =============================================================================
# MFCC (MEL-FREQUENCY CEPSTRAL COEFFICIENTS)
# =============================================================================

print("\n--- MFCC ---")

# MFCCs are widely used features for speech recognition
# They capture the spectral envelope of audio

n_mfcc = 40  # Number of MFCC coefficients

mfcc_transform = T.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=n_mfcc,
    melkwargs={
        "n_fft": 2048,
        "n_mels": 128,
        "hop_length": 512,
        "mel_scale": "htk",
    },
)

mfcc = mfcc_transform(SPEECH_WAVEFORM)
print(f"MFCC shape: {mfcc.shape}")
print(f"  - MFCC coefficients: {mfcc.shape[1]}")

fig, ax = plt.subplots(1, 1, figsize=(12, 4))
im = ax.imshow(mfcc[0].numpy(), origin="lower", aspect="auto", interpolation="nearest")
ax.set_title("MFCC")
ax.set_ylabel("MFCC Coefficient")
ax.set_xlabel("Time Frame")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("02_mfcc.png", dpi=150)
print("Saved to 02_mfcc.png")
plt.show()

# =============================================================================
# PITCH DETECTION
# =============================================================================

print("\n--- Pitch Detection ---")

pitch = F.detect_pitch_frequency(SPEECH_WAVEFORM, SAMPLE_RATE)
print(f"Pitch shape: {pitch.shape}")

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

# Waveform
time_axis = torch.arange(0, SPEECH_WAVEFORM.shape[1]) / SAMPLE_RATE
axes[0].plot(time_axis, SPEECH_WAVEFORM[0].numpy(), linewidth=0.5, alpha=0.7)
axes[0].set_ylabel("Amplitude")
axes[0].set_title("Waveform")
axes[0].grid(True, alpha=0.3)

# Pitch
pitch_time = torch.linspace(0, SPEECH_WAVEFORM.shape[1] / SAMPLE_RATE, pitch.shape[1])
axes[1].plot(pitch_time, pitch[0].numpy(), color="green", linewidth=1)
axes[1].set_ylabel("Frequency (Hz)")
axes[1].set_xlabel("Time (s)")
axes[1].set_title("Detected Pitch")
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim([0, 500])  # Typical speech pitch range

plt.tight_layout()
plt.savefig("02_pitch.png", dpi=150)
print("Saved to 02_pitch.png")
plt.show()

# =============================================================================
# GRIFFIN-LIM: SPECTROGRAM TO WAVEFORM
# =============================================================================

print("\n--- Griffin-Lim Reconstruction ---")

# Griffin-Lim algorithm reconstructs waveform from magnitude spectrogram
n_fft = 1024
spectrogram = T.Spectrogram(n_fft=n_fft)
griffin_lim = T.GriffinLim(n_fft=n_fft)

spec = spectrogram(SPEECH_WAVEFORM)
reconstructed = griffin_lim(spec)

print(f"Original shape: {SPEECH_WAVEFORM.shape}")
print(f"Reconstructed shape: {reconstructed.shape}")

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
plot_waveform(SPEECH_WAVEFORM, SAMPLE_RATE, "Original", ax=axes[0])
plot_waveform(reconstructed, SAMPLE_RATE, "Reconstructed (Griffin-Lim)", ax=axes[1])
plt.tight_layout()
plt.savefig("02_griffin_lim.png", dpi=150)
print("Saved to 02_griffin_lim.png")
plt.show()

# =============================================================================
# KEY CONCEPTS
# =============================================================================

print("\n" + "=" * 60)
print("KEY CONCEPTS:")
print("=" * 60)
print("""
Spectrogram:
  - Time-frequency representation using STFT
  - n_fft controls frequency resolution vs time resolution
  - Larger n_fft = better frequency resolution, worse time resolution

Mel Spectrogram:
  - Spectrogram mapped to mel scale (mimics human hearing)
  - More resolution at lower frequencies
  - Common for speech/music ML tasks

MFCC:
  - Mel-Frequency Cepstral Coefficients
  - Compact representation of spectral envelope
  - Standard features for speech recognition
  - Typically use 13-40 coefficients

Feature Selection for ML:
  - Raw waveform: End-to-end learning (wav2vec, etc.)
  - Mel Spectrogram: Image-like input for CNNs
  - MFCC: Traditional speech recognition
  - Pitch: Speaker/emotion analysis
""")
