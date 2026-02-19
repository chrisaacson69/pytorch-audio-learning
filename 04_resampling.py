"""
PyTorch Audio Resampling
https://docs.pytorch.org/audio/stable/tutorials/audio_resampling_tutorial.html

Audio resampling: changing sample rate while preserving audio content.
Essential for working with audio from different sources.
"""

import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T

print(f"PyTorch version: {torch.__version__}")
print(f"TorchAudio version: {torchaudio.__version__}")

import math
import matplotlib.pyplot as plt
from torchaudio.utils import _download_asset
from audio_utils import load_audio

# =============================================================================
# LOAD SAMPLE AUDIO
# =============================================================================

SAMPLE_SPEECH = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
)
waveform, sample_rate = load_audio(SAMPLE_SPEECH)

print(f"Original: {waveform.shape}, {sample_rate} Hz")
print(f"Duration: {waveform.shape[1] / sample_rate:.2f} seconds")

# =============================================================================
# BASIC RESAMPLING
# =============================================================================

print("\n--- Basic Resampling ---")

# Common target sample rates
target_rates = [8000, 16000, 22050, 44100]

for target_rate in target_rates:
    resampler = T.Resample(sample_rate, target_rate, dtype=waveform.dtype)
    resampled = resampler(waveform)
    duration = resampled.shape[1] / target_rate

    print(f"{sample_rate} -> {target_rate} Hz: {waveform.shape[1]} -> {resampled.shape[1]} samples")
    print(f"  Duration preserved: {duration:.2f}s")

# =============================================================================
# FUNCTIONAL VS TRANSFORM API
# =============================================================================

print("\n--- Functional vs Transform API ---")

target_rate = 16000

# Functional API (computes filter each time)
resampled_func = F.resample(waveform, sample_rate, target_rate)

# Transform API (caches filter for reuse)
resampler = T.Resample(sample_rate, target_rate, dtype=waveform.dtype)
resampled_transform = resampler(waveform)

print(f"Functional result: {resampled_func.shape}")
print(f"Transform result: {resampled_transform.shape}")
print("Note: Transform API is faster when resampling multiple files with same rates")

# =============================================================================
# RESAMPLING QUALITY PARAMETERS
# =============================================================================

print("\n--- Resampling Quality Parameters ---")

# lowpass_filter_width: higher = better quality, slower
# rolloff: frequency cutoff (0.99 = less aliasing, 0.8 = faster rolloff)
# resampling_method: "sinc_interp_hann" or "sinc_interp_kaiser"

# High quality resampling
resampled_hq = F.resample(
    waveform,
    sample_rate,
    target_rate,
    lowpass_filter_width=64,
    rolloff=0.9475937167399596,
    resampling_method="sinc_interp_kaiser",
    beta=14.769656459379492,
)

# Fast resampling
resampled_fast = F.resample(
    waveform,
    sample_rate,
    target_rate,
    lowpass_filter_width=16,
    rolloff=0.85,
    resampling_method="sinc_interp_kaiser",
    beta=8.555504641634386,
)

print(f"High quality: lowpass_filter_width=64, rolloff=0.95")
print(f"Fast: lowpass_filter_width=16, rolloff=0.85")

# =============================================================================
# VISUALIZING RESAMPLING
# =============================================================================

print("\n--- Visualizing Resampling Effects ---")


def plot_specgram(waveform, sample_rate, title, ax):
    """Plot spectrogram."""
    ax.specgram(waveform[0].numpy(), Fs=sample_rate)
    ax.set_title(f"{title} ({sample_rate} Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")


# Downsample and upsample to see effects
original_rate = sample_rate
low_rate = sample_rate // 2
high_rate = sample_rate

# Downsample
downsampled = F.resample(waveform, original_rate, low_rate)
# Upsample back
upsampled = F.resample(downsampled, low_rate, high_rate)

fig, axes = plt.subplots(3, 1, figsize=(12, 9))

plot_specgram(waveform, original_rate, "Original", axes[0])
plot_specgram(downsampled, low_rate, f"Downsampled to {low_rate} Hz", axes[1])
plot_specgram(upsampled, high_rate, f"Upsampled back to {high_rate} Hz", axes[2])

plt.tight_layout()
plt.savefig("04_resampling_comparison.png", dpi=150)
print("Saved to 04_resampling_comparison.png")
plt.show()

# =============================================================================
# RESAMPLING FOR SPEECH RECOGNITION
# =============================================================================

print("\n--- Resampling for Speech Recognition ---")

# Most speech recognition models expect 16 kHz audio
TARGET_SR = 16000

# Create a reusable resampler
speech_resampler = T.Resample(sample_rate, TARGET_SR)

# Resample
waveform_16k = speech_resampler(waveform)

print(f"Original: {sample_rate} Hz, {waveform.shape[1]} samples")
print(f"For ASR: {TARGET_SR} Hz, {waveform_16k.shape[1]} samples")
print(f"Duration preserved: {waveform_16k.shape[1] / TARGET_SR:.2f}s")

# Save resampled audio
torchaudio.save("04_speech_16khz.wav", waveform_16k, TARGET_SR)
print("Saved to 04_speech_16khz.wav")

# =============================================================================
# BATCH RESAMPLING
# =============================================================================

print("\n--- Batch Resampling ---")

# Resample multiple audio files efficiently
# The Transform API caches the filter kernel

resampler = T.Resample(sample_rate, 16000)

# Simulate batch of audio (all same length for simplicity)
batch_size = 4
batch = waveform.repeat(batch_size, 1)  # Shape: (4, num_samples)
print(f"Batch shape: {batch.shape}")

# Resample entire batch at once
batch_resampled = resampler(batch)
print(f"Resampled batch shape: {batch_resampled.shape}")

# =============================================================================
# COMMON SAMPLE RATE CONVERSIONS
# =============================================================================

print("\n--- Common Sample Rate Conversions ---")

conversions = [
    (44100, 16000, "CD quality -> Speech recognition"),
    (48000, 16000, "Professional audio -> Speech recognition"),
    (16000, 8000, "Speech -> Telephony"),
    (22050, 16000, "Common ML -> Speech recognition"),
    (8000, 16000, "Telephony -> Speech recognition (upsampling)"),
]

for orig_sr, target_sr, description in conversions:
    ratio = target_sr / orig_sr
    direction = "downsample" if ratio < 1 else "upsample"
    print(f"{orig_sr} -> {target_sr} Hz ({direction}): {description}")

# =============================================================================
# KEY CONCEPTS
# =============================================================================

print("\n" + "=" * 60)
print("KEY CONCEPTS:")
print("=" * 60)
print("""
Why Resample?
  - Different audio sources have different sample rates
  - ML models expect specific sample rates (often 16 kHz for speech)
  - Reduce computation by downsampling
  - Match sample rates for mixing audio

API Choices:
  - F.resample(): Functional, computes filter each call
  - T.Resample(): Transform, caches filter (faster for repeated use)

Quality Parameters:
  - lowpass_filter_width: filter quality (6=fast, 64=high quality)
  - rolloff: frequency cutoff ratio (0.85=fast, 0.99=high quality)
  - resampling_method: "sinc_interp_hann" or "sinc_interp_kaiser"

Common Sample Rates:
  - 8000 Hz:  Telephony
  - 16000 Hz: Speech recognition (most common for ASR)
  - 22050 Hz: Common for ML
  - 44100 Hz: CD quality
  - 48000 Hz: Professional audio/video

Important Notes:
  - Downsampling loses high-frequency information (> Nyquist)
  - Upsampling doesn't recover lost information
  - Always resample before feature extraction
""")
