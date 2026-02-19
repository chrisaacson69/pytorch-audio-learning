"""
Audio Loading Utilities

Provides audio loading with scipy fallback when TorchCodec is not available.
TorchAudio 2.9+ requires TorchCodec (which needs FFmpeg) for audio loading.
"""

import torch
import torchaudio
import numpy as np
from scipy.io import wavfile


def load_audio(filepath):
    """
    Load audio file, with scipy fallback if TorchCodec not available.

    Args:
        filepath: Path to audio file (.wav supported via fallback)

    Returns:
        tuple: (waveform, sample_rate)
            - waveform: torch.Tensor of shape (channels, samples), float32
            - sample_rate: int, samples per second
    """
    try:
        waveform, sample_rate = torchaudio.load(filepath)
        return waveform, sample_rate
    except (ImportError, RuntimeError):
        # Fallback to scipy for .wav files
        sample_rate, data = wavfile.read(filepath)

        # Convert to float32 in range [-1, 1]
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            data = (data.astype(np.float32) - 128) / 128.0
        elif data.dtype == np.float32:
            pass  # Already correct format
        else:
            data = data.astype(np.float32)

        # Convert to tensor with shape (channels, samples)
        waveform = torch.from_numpy(data)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.T

        return waveform, sample_rate


def save_audio(filepath, waveform, sample_rate):
    """
    Save audio to file.

    Args:
        filepath: Output path (should end in .wav)
        waveform: torch.Tensor of shape (channels, samples)
        sample_rate: Sample rate in Hz
    """
    try:
        torchaudio.save(filepath, waveform, sample_rate)
    except (ImportError, RuntimeError):
        # Fallback to scipy
        audio_np = waveform.numpy()
        # Convert to int16
        audio_int16 = (audio_np * 32767).clip(-32768, 32767).astype(np.int16)
        wavfile.write(filepath, sample_rate, audio_int16.T)


def check_audio_backend():
    """Check which audio backend is available."""
    try:
        from torchcodec.decoders import AudioDecoder
        return "torchcodec"
    except (ImportError, RuntimeError):
        return "scipy_fallback"


if __name__ == "__main__":
    backend = check_audio_backend()
    print(f"Audio backend: {backend}")

    if backend == "scipy_fallback":
        print("\nTorchCodec not available. Using scipy for .wav files.")
        print("For full format support, install FFmpeg:")
        print("  Windows: Download 'ffmpeg-full-shared' from ffmpeg.org")
        print("  Linux:   apt install ffmpeg")
        print("  macOS:   brew install ffmpeg")
