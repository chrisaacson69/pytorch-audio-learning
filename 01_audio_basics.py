"""
PyTorch Audio Basics - Loading and Playing Audio
https://docs.pytorch.org/audio/stable/

This tutorial covers the fundamentals of working with audio in PyTorch:
- Loading audio files
- Understanding audio tensor format
- Basic audio properties (sample rate, channels, duration)

Note: TorchAudio 2.9+ requires TorchCodec (which needs FFmpeg) for audio loading.
This tutorial provides a scipy fallback for Windows users without FFmpeg.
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
import os

# =============================================================================
# AUDIO LOADING HELPER (handles TorchCodec requirement)
# =============================================================================


def load_audio(filepath):
    """
    Load audio file, with scipy fallback if TorchCodec not available.
    Returns: (waveform, sample_rate) where waveform is (channels, samples)
    """
    try:
        # Try torchaudio first (requires TorchCodec on 2.9+)
        waveform, sample_rate = torchaudio.load(filepath)
        return waveform, sample_rate
    except (ImportError, RuntimeError) as e:
        # Fallback to scipy for .wav files
        print("  (Using scipy fallback for audio loading)")
        sample_rate, data = wavfile.read(filepath)

        # Convert to float32 in range [-1, 1]
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            data = (data.astype(np.float32) - 128) / 128.0

        # Convert to tensor with shape (channels, samples)
        waveform = torch.from_numpy(data)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # Mono: add channel dim
        else:
            waveform = waveform.T  # Stereo: transpose to (channels, samples)

        return waveform, sample_rate


# =============================================================================
# DOWNLOAD SAMPLE AUDIO
# =============================================================================

print("\n--- Downloading Sample Audio ---")

# TorchAudio provides sample assets for tutorials
SAMPLE_SPEECH = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
)
print(f"Downloaded: {os.path.basename(SAMPLE_SPEECH)}")

# =============================================================================
# LOADING AUDIO
# =============================================================================

print("\n--- Loading Audio ---")

waveform, sample_rate = load_audio(SAMPLE_SPEECH)

print("\n--- Audio Properties ---")
print(f"Waveform shape: {waveform.shape}")
print(f"Sample rate: {sample_rate} Hz")
print(f"Number of channels: {waveform.shape[0]}")
print(f"Number of samples: {waveform.shape[1]}")
print(f"Duration: {waveform.shape[1] / sample_rate:.2f} seconds")
print(f"Dtype: {waveform.dtype}")
print(f"Min value: {waveform.min():.4f}")
print(f"Max value: {waveform.max():.4f}")

# =============================================================================
# VISUALIZING AUDIO WAVEFORM
# =============================================================================


def plot_waveform(waveform, sample_rate, title="Waveform"):
    """Plot audio waveform."""
    waveform_np = waveform.numpy()
    num_channels, num_frames = waveform_np.shape
    time_axis = torch.arange(0, num_frames) / sample_rate

    fig, axes = plt.subplots(num_channels, 1, figsize=(10, 2 * num_channels))
    if num_channels == 1:
        axes = [axes]

    for c in range(num_channels):
        axes[c].plot(time_axis, waveform_np[c], linewidth=0.5)
        axes[c].grid(True, alpha=0.3)
        axes[c].set_ylabel(f"Ch {c + 1}")
        axes[c].set_xlim([0, time_axis[-1]])

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    plt.tight_layout()
    return fig


fig = plot_waveform(waveform, sample_rate, "Speech Waveform")
plt.savefig("01_waveform.png", dpi=150)
print("\nSaved waveform plot to 01_waveform.png")
plt.show()

# =============================================================================
# AUDIO TENSOR OPERATIONS
# =============================================================================

print("\n--- Tensor Operations ---")

# Normalize audio to [-1, 1] range
waveform_normalized = waveform / waveform.abs().max()
print(f"Normalized range: [{waveform_normalized.min():.4f}, {waveform_normalized.max():.4f}]")

# Convert stereo to mono (if stereo)
if waveform.shape[0] > 1:
    waveform_mono = waveform.mean(dim=0, keepdim=True)
    print(f"Mono shape: {waveform_mono.shape}")
else:
    waveform_mono = waveform
    print("Already mono")

# Trim silence (simple threshold-based)
threshold = 0.01
mask = waveform_mono.abs() > threshold
# Find first and last non-silent sample
nonzero = mask.squeeze().nonzero()
if len(nonzero) > 0:
    start_idx = nonzero[0].item()
    end_idx = nonzero[-1].item()
    waveform_trimmed = waveform_mono[:, start_idx:end_idx]
    print(f"Trimmed: {waveform_mono.shape[1]} -> {waveform_trimmed.shape[1]} samples")

# =============================================================================
# SAVING AUDIO
# =============================================================================

# Save processed audio using scipy
output_path = "processed_audio.wav"
# Convert to int16 for saving
audio_int16 = (waveform_mono.numpy() * 32767).astype(np.int16)
wavfile.write(output_path, sample_rate, audio_int16.T)
print(f"\nSaved processed audio to {output_path}")

# =============================================================================
# KEY CONCEPTS
# =============================================================================

print("\n" + "=" * 60)
print("KEY CONCEPTS:")
print("=" * 60)
print("""
Audio Tensor Format:
  - Shape: (num_channels, num_samples)
  - Values: typically float32 in range [-1, 1]
  - Sample rate: samples per second (e.g., 16000, 44100, 48000 Hz)

Loading Audio:
  - TorchAudio 2.9+ requires TorchCodec (needs FFmpeg on Windows)
  - scipy.io.wavfile works as fallback for .wav files
  - Always check waveform shape and dtype after loading

Common Sample Rates:
  - 8000 Hz  - Telephone quality
  - 16000 Hz - Speech recognition
  - 22050 Hz - Common for ML
  - 44100 Hz - CD quality
  - 48000 Hz - Professional audio

Duration Calculation:
  duration_seconds = num_samples / sample_rate

FFmpeg Installation (for full TorchCodec support):
  Windows: Download 'ffmpeg-full-shared' from ffmpeg.org
           Add bin folder to PATH
  Linux:   apt install ffmpeg
  macOS:   brew install ffmpeg
""")
