"""
PyTorch Audio Data Augmentation
https://docs.pytorch.org/audio/stable/tutorials/audio_data_augmentation_tutorial.html

Data augmentation techniques for audio ML:
- Room Impulse Response (reverb simulation)
- Adding background noise at various SNR levels
- Other augmentation techniques
"""

import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T

print(f"PyTorch version: {torch.__version__}")
print(f"TorchAudio version: {torchaudio.__version__}")

import matplotlib.pyplot as plt
from torchaudio.utils import _download_asset
from audio_utils import load_audio

# =============================================================================
# DOWNLOAD SAMPLE AUDIO FILES
# =============================================================================

print("Downloading sample audio files...")

SAMPLE_SPEECH = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042-8000hz.wav"
)
SAMPLE_RIR = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo-8000hz.wav"
)
SAMPLE_NOISE = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-rm1-babb-mc01-stu-clo-8000hz.wav"
)

print("Downloaded:")
print(f"  Speech: {SAMPLE_SPEECH}")
print(f"  Room Impulse Response: {SAMPLE_RIR}")
print(f"  Background Noise: {SAMPLE_NOISE}")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def plot_waveform(waveform, sample_rate, title="Waveform", xlim=None, ax=None):
    """Plot audio waveform."""
    waveform = waveform.numpy()
    num_channels, num_frames = waveform.shape
    time_axis = torch.arange(0, num_frames) / sample_rate

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 2))

    for c in range(num_channels):
        ax.plot(time_axis, waveform[c], linewidth=0.5, label=f"Ch {c+1}")
    ax.grid(True, alpha=0.3)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    if xlim:
        ax.set_xlim(xlim)
    return ax


def plot_specgram(waveform, sample_rate, title="Spectrogram", xlim=None, ax=None):
    """Plot spectrogram."""
    waveform = waveform.numpy()

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 2))

    ax.specgram(waveform[0], Fs=sample_rate)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    if xlim:
        ax.set_xlim(xlim)
    return ax


# =============================================================================
# LOAD AUDIO FILES
# =============================================================================

speech, sample_rate = load_audio(SAMPLE_SPEECH)
rir_raw, _ = load_audio(SAMPLE_RIR)
noise, _ = load_audio(SAMPLE_NOISE)

print(f"\nSpeech: {speech.shape}, {sample_rate} Hz")
print(f"RIR: {rir_raw.shape}")
print(f"Noise: {noise.shape}")

# =============================================================================
# ROOM IMPULSE RESPONSE (REVERB SIMULATION)
# =============================================================================

print("\n--- Room Impulse Response (Reverb) ---")

# Room Impulse Response (RIR) captures how sound reverberates in a space
# Convolving audio with RIR simulates being in that room

# Extract the main impulse (remove silence at the beginning)
rir = rir_raw[:, int(sample_rate * 1.01) : int(sample_rate * 1.3)]

# Normalize RIR
rir = rir / torch.linalg.vector_norm(rir, ord=2)

print(f"RIR shape (trimmed): {rir.shape}")

# Apply RIR using FFT convolution
augmented_reverb = F.fftconvolve(speech, rir)

print(f"Original speech shape: {speech.shape}")
print(f"With reverb shape: {augmented_reverb.shape}")

# Plot comparison
fig, axes = plt.subplots(3, 2, figsize=(14, 8))

plot_waveform(speech, sample_rate, "Original Speech", ax=axes[0, 0])
plot_specgram(speech, sample_rate, "Original Speech", ax=axes[0, 1])

plot_waveform(rir, sample_rate, "Room Impulse Response", ax=axes[1, 0])
plot_specgram(rir, sample_rate, "Room Impulse Response", ax=axes[1, 1])

plot_waveform(augmented_reverb, sample_rate, "Speech with Reverb", ax=axes[2, 0])
plot_specgram(augmented_reverb, sample_rate, "Speech with Reverb", ax=axes[2, 1])

plt.tight_layout()
plt.savefig("03_reverb_augmentation.png", dpi=150)
print("Saved to 03_reverb_augmentation.png")
plt.show()

# Save audio samples
torchaudio.save("03_original_speech.wav", speech, sample_rate)
torchaudio.save("03_speech_with_reverb.wav", augmented_reverb, sample_rate)
print("Saved audio files: 03_original_speech.wav, 03_speech_with_reverb.wav")

# =============================================================================
# ADDING BACKGROUND NOISE
# =============================================================================

print("\n--- Adding Background Noise ---")

# Truncate noise to match speech length
noise = noise[:, : speech.shape[1]]

# SNR (Signal-to-Noise Ratio) controls how much noise is added
# Higher SNR = cleaner audio, Lower SNR = noisier audio
snr_dbs = torch.tensor([20, 10, 3])

# Add noise at different SNR levels
noisy_speeches = F.add_noise(speech, noise, snr_dbs)

print(f"SNR levels: {snr_dbs.tolist()} dB")
print(f"Noisy speeches shape: {noisy_speeches.shape}")

# Plot comparison
fig, axes = plt.subplots(5, 2, figsize=(14, 12))

plot_waveform(speech, sample_rate, "Original Speech", ax=axes[0, 0])
plot_specgram(speech, sample_rate, "Original Speech", ax=axes[0, 1])

plot_waveform(noise, sample_rate, "Background Noise (babble)", ax=axes[1, 0])
plot_specgram(noise, sample_rate, "Background Noise (babble)", ax=axes[1, 1])

for i, snr_db in enumerate(snr_dbs):
    noisy_speech = noisy_speeches[i : i + 1]
    plot_waveform(noisy_speech, sample_rate, f"SNR: {snr_db} dB", ax=axes[i + 2, 0])
    plot_specgram(noisy_speech, sample_rate, f"SNR: {snr_db} dB", ax=axes[i + 2, 1])

plt.tight_layout()
plt.savefig("03_noise_augmentation.png", dpi=150)
print("Saved to 03_noise_augmentation.png")
plt.show()

# Save noisy audio samples
for i, snr_db in enumerate(snr_dbs):
    torchaudio.save(f"03_speech_snr_{snr_db}db.wav", noisy_speeches[i : i + 1], sample_rate)
print("Saved noisy audio files")

# =============================================================================
# COMBINING AUGMENTATIONS
# =============================================================================

print("\n--- Combining Augmentations ---")

# Apply both reverb and noise
# First add reverb, then add noise
augmented_combined = F.fftconvolve(speech, rir)
# Truncate to original length and match noise length
augmented_combined = augmented_combined[:, : noise.shape[1]]
augmented_combined = F.add_noise(augmented_combined, noise, torch.tensor([10]))

print(f"Combined augmentation shape: {augmented_combined.shape}")

fig, axes = plt.subplots(2, 2, figsize=(14, 6))
plot_waveform(speech, sample_rate, "Original", ax=axes[0, 0])
plot_specgram(speech, sample_rate, "Original", ax=axes[0, 1])
plot_waveform(augmented_combined[0:1], sample_rate, "Reverb + Noise (10dB SNR)", ax=axes[1, 0])
plot_specgram(augmented_combined[0:1], sample_rate, "Reverb + Noise (10dB SNR)", ax=axes[1, 1])

plt.tight_layout()
plt.savefig("03_combined_augmentation.png", dpi=150)
print("Saved to 03_combined_augmentation.png")
plt.show()

# =============================================================================
# OTHER AUGMENTATION TECHNIQUES
# =============================================================================

print("\n--- Other Augmentation Techniques ---")

# Time stretching (change speed without changing pitch)
# Note: This requires additional processing, shown conceptually

# Pitch shifting
# torchaudio doesn't have direct pitch shift, but you can use resampling tricks

# Volume augmentation
gain_db = torch.tensor([-6, 0, 6])  # Quieter, same, louder
for gain in gain_db:
    augmented = F.gain(speech, gain.item())
    print(f"Gain {gain:+.0f} dB: max amplitude = {augmented.abs().max():.4f}")

# Time masking (for SpecAugment)
time_masking = T.TimeMasking(time_mask_param=80)
spec = T.Spectrogram()(speech)
masked_spec = time_masking(spec)
print(f"Time masking applied to spectrogram")

# Frequency masking (for SpecAugment)
freq_masking = T.FrequencyMasking(freq_mask_param=27)
masked_spec = freq_masking(spec)
print(f"Frequency masking applied to spectrogram")

# =============================================================================
# KEY CONCEPTS
# =============================================================================

print("\n" + "=" * 60)
print("KEY CONCEPTS:")
print("=" * 60)
print("""
Room Impulse Response (RIR):
  - Simulates room acoustics/reverb
  - Convolve with audio using F.fftconvolve()
  - Creates realistic environmental effects

Adding Noise:
  - F.add_noise(signal, noise, snr_db)
  - SNR (Signal-to-Noise Ratio) in dB
  - 20 dB = light noise, 10 dB = moderate, 3 dB = heavy

SpecAugment (for spectrograms):
  - TimeMasking: mask random time segments
  - FrequencyMasking: mask random frequency bands
  - Very effective for speech recognition

Other Techniques:
  - Gain/volume changes: F.gain()
  - Time stretching: change speed
  - Pitch shifting: change pitch

Why Augmentation?
  - Increases training data diversity
  - Improves model robustness to real-world conditions
  - Reduces overfitting
""")
