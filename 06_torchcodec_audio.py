"""
TorchCodec Audio Loading (Modern Approach)

TorchCodec is PyTorch's new unified media decoding library.
It replaces torchaudio.load() for loading audio files.
"""

import torch

print(f"PyTorch version: {torch.__version__}")

# Check TorchCodec availability
TORCHCODEC_AVAILABLE = False
try:
    from torchcodec.decoders import AudioDecoder
    import torchcodec
    TORCHCODEC_AVAILABLE = True
    print(f"TorchCodec version: {torchcodec.__version__}")
except (ImportError, RuntimeError) as e:
    print("TorchCodec not available")
    print("  On Windows: Requires FFmpeg DLLs (install 'ffmpeg-full-shared' build)")
    print("  TorchAudio works fine for loading audio files.")

import torchaudio
from torchaudio.utils import _download_asset
import matplotlib.pyplot as plt

# =============================================================================
# DOWNLOAD SAMPLE AUDIO
# =============================================================================

print("\n--- Downloading Sample Audio ---")

SAMPLE_SPEECH = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
)
print(f"Sample audio: {SAMPLE_SPEECH}")

# =============================================================================
# COMPARISON: TORCHAUDIO VS TORCHCODEC
# =============================================================================

print("\n--- Loading with TorchAudio (Traditional) ---")

waveform_ta, sample_rate_ta = torchaudio.load(SAMPLE_SPEECH)
print(f"TorchAudio result:")
print(f"  Waveform shape: {waveform_ta.shape}")
print(f"  Sample rate: {sample_rate_ta} Hz")
print(f"  Dtype: {waveform_ta.dtype}")

if TORCHCODEC_AVAILABLE:
    print("\n--- Loading with TorchCodec (Modern) ---")

    # Create decoder
    decoder = AudioDecoder(SAMPLE_SPEECH)

    # Get metadata
    print(f"TorchCodec metadata: {decoder.metadata}")

    # Decode all samples
    audio_samples = decoder.get_all_samples()

    print(f"TorchCodec result:")
    print(f"  Waveform shape: {audio_samples.data.shape}")
    print(f"  Sample rate: {audio_samples.sample_rate} Hz")
    print(f"  Duration: {audio_samples.duration_seconds:.2f} seconds")
    print(f"  PTS (start time): {audio_samples.pts_seconds:.4f} seconds")
    print(f"  Dtype: {audio_samples.data.dtype}")

    # =============================================================================
    # TORCHCODEC FEATURES
    # =============================================================================

    print("\n--- TorchCodec Features ---")

    # 1. Load specific time range
    print("\n1. Loading specific time range:")
    clip = decoder.get_samples_played_in_range(
        start_seconds=0.5,
        stop_seconds=1.5
    )
    print(f"   Clip from 0.5s to 1.5s: {clip.data.shape}")
    print(f"   Clip duration: {clip.duration_seconds:.2f}s")

    # 2. Resample while loading
    print("\n2. Resampling while loading:")
    resampled = decoder.get_samples_played_in_range(
        start_seconds=0.0,
        stop_seconds=2.0,
        sample_rate=16000  # Resample to 16 kHz
    )
    print(f"   Original sample rate: {audio_samples.sample_rate} Hz")
    print(f"   Resampled to: {resampled.sample_rate} Hz")
    print(f"   Resampled shape: {resampled.data.shape}")

    # =============================================================================
    # VISUALIZE COMPARISON
    # =============================================================================

    print("\n--- Visualizing ---")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # TorchAudio loaded
    time_ta = torch.arange(0, waveform_ta.shape[1]) / sample_rate_ta
    axes[0].plot(time_ta, waveform_ta[0].numpy(), linewidth=0.5)
    axes[0].set_title(f"TorchAudio: {waveform_ta.shape}, {sample_rate_ta} Hz")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)

    # TorchCodec loaded
    time_tc = torch.arange(0, audio_samples.data.shape[1]) / audio_samples.sample_rate
    axes[1].plot(time_tc, audio_samples.data[0].numpy(), linewidth=0.5)
    axes[1].set_title(f"TorchCodec: {audio_samples.data.shape}, {audio_samples.sample_rate} Hz")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)

    # TorchCodec clip
    time_clip = torch.arange(0, clip.data.shape[1]) / clip.sample_rate + clip.pts_seconds
    axes[2].plot(time_clip, clip.data[0].numpy(), linewidth=0.5, color="green")
    axes[2].set_title(f"TorchCodec Clip (0.5s-1.5s): {clip.data.shape}")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Amplitude")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("06_torchcodec_comparison.png", dpi=150)
    print("Saved to 06_torchcodec_comparison.png")
    plt.show()

else:
    print("\nTorchCodec not available - skipping TorchCodec examples")

# =============================================================================
# MIGRATION GUIDE
# =============================================================================

print("\n" + "=" * 60)
print("MIGRATION GUIDE: TorchAudio -> TorchCodec")
print("=" * 60)

migration_guide = """
# OLD WAY (TorchAudio)
import torchaudio
waveform, sample_rate = torchaudio.load("audio.wav")

# NEW WAY (TorchCodec)
from torchcodec.decoders import AudioDecoder
decoder = AudioDecoder("audio.wav")
samples = decoder.get_all_samples()
waveform = samples.data
sample_rate = samples.sample_rate

# TorchCodec advantages:
# 1. Load specific time ranges efficiently
samples = decoder.get_samples_played_in_range(start_seconds=1.0, stop_seconds=2.0)

# 2. Resample on-the-fly
samples = decoder.get_samples_played_in_range(
    start_seconds=0.0,
    stop_seconds=10.0,
    sample_rate=16000  # Resample to 16 kHz
)

# 3. Unified API for audio and video
from torchcodec.decoders import VideoDecoder
video_decoder = VideoDecoder("video.mp4")
"""
print(migration_guide)

# =============================================================================
# KEY CONCEPTS
# =============================================================================

print("\n" + "=" * 60)
print("KEY CONCEPTS:")
print("=" * 60)
print("""
TorchCodec vs TorchAudio:
  - TorchCodec: New unified media library (audio + video)
  - TorchAudio: Still supported, uses TorchCodec internally
  - TorchCodec: More efficient for partial file loading

AudioDecoder Methods:
  - get_all_samples(): Load entire file
  - get_samples_played_in_range(start, stop): Load time range
  - get_samples_played_in_range(..., sample_rate=N): Resample on load

AudioSamples Object:
  - data: Tensor (num_channels, num_samples)
  - sample_rate: Sample rate in Hz
  - pts_seconds: Presentation timestamp (start time)
  - duration_seconds: Duration of samples

When to Use TorchCodec:
  - Loading large files (partial loading)
  - Need to resample while loading
  - Working with both audio and video
  - New projects (modern API)

When TorchAudio is Fine:
  - Simple load/save operations
  - Using torchaudio transforms/functional
  - Existing code that works
""")
