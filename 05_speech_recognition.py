"""
PyTorch Audio Speech Recognition with Wav2Vec2

Automatic Speech Recognition (ASR) using pretrained Wav2Vec2 models.
This demonstrates how to transcribe speech to text.
"""

import torch
import torchaudio
from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H

print(f"PyTorch version: {torch.__version__}")
print(f"TorchAudio version: {torchaudio.__version__}")

import matplotlib.pyplot as plt
from torchaudio.utils import _download_asset
from audio_utils import load_audio

# =============================================================================
# SETUP DEVICE
# =============================================================================

device = (
    torch.accelerator.current_accelerator().type
    if torch.accelerator.is_available()
    else "cpu"
)
print(f"Using device: {device}")

# =============================================================================
# LOAD PRETRAINED MODEL
# =============================================================================

print("\n--- Loading Wav2Vec2 ASR Model ---")

# Wav2Vec2 is a self-supervised speech model fine-tuned for ASR
# WAV2VEC2_ASR_BASE_960H is trained on 960 hours of LibriSpeech

bundle = WAV2VEC2_ASR_BASE_960H

print(f"Model sample rate: {bundle.sample_rate} Hz")
print("Loading model weights (this may take a moment)...")

model = bundle.get_model().to(device)
model.eval()

print(f"Model loaded successfully")
print(f"Model type: {type(model).__name__}")

# =============================================================================
# LOAD AND PREPARE AUDIO
# =============================================================================

print("\n--- Loading Audio ---")

SAMPLE_SPEECH = _download_asset(
    "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
)

waveform, sample_rate = load_audio(SAMPLE_SPEECH)
print(f"Audio shape: {waveform.shape}")
print(f"Audio sample rate: {sample_rate} Hz")

# Resample if necessary (Wav2Vec2 expects 16 kHz)
if sample_rate != bundle.sample_rate:
    print(f"Resampling from {sample_rate} to {bundle.sample_rate} Hz")
    resampler = torchaudio.transforms.Resample(sample_rate, bundle.sample_rate)
    waveform = resampler(waveform)

# Move to device
waveform = waveform.to(device)
print(f"Prepared waveform shape: {waveform.shape}")

# =============================================================================
# RUN INFERENCE
# =============================================================================

print("\n--- Running Speech Recognition ---")

with torch.inference_mode():
    # Get emission probabilities (log probabilities for each character at each time step)
    emission, _ = model(waveform)

print(f"Emission shape: {emission.shape}")
print(f"  - Batch size: {emission.shape[0]}")
print(f"  - Time steps: {emission.shape[1]}")
print(f"  - Vocabulary size: {emission.shape[2]}")

# =============================================================================
# DECODE TO TEXT
# =============================================================================

print("\n--- Decoding to Text ---")

# Get the labels (characters) for the model
labels = bundle.get_labels()
print(f"Vocabulary: {labels}")
print(f"Vocabulary size: {len(labels)}")

# Simple greedy decoding: take the most likely character at each time step


class GreedyCTCDecoder(torch.nn.Module):
    def __init__(self, labels, blank=0):
        super().__init__()
        self.labels = labels
        self.blank = blank

    def forward(self, emission: torch.Tensor) -> str:
        # Get most likely token at each time step
        indices = torch.argmax(emission, dim=-1)  # Shape: (batch, time)
        indices = torch.unique_consecutive(indices, dim=-1)  # Remove consecutive duplicates

        # Convert indices to characters
        indices = indices[indices != self.blank]  # Remove blank tokens
        return "".join([self.labels[i] for i in indices])


decoder = GreedyCTCDecoder(labels)
transcript = decoder(emission[0])

print(f"\nTranscription: {transcript}")

# =============================================================================
# VISUALIZE EMISSION
# =============================================================================

print("\n--- Visualizing Emission ---")

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Waveform
time_axis = torch.arange(0, waveform.shape[1]) / bundle.sample_rate
axes[0].plot(time_axis.cpu(), waveform[0].cpu().numpy(), linewidth=0.5)
axes[0].set_title("Waveform")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True, alpha=0.3)

# Emission (log probabilities)
emission_cpu = emission[0].cpu()
im = axes[1].imshow(
    emission_cpu.T.numpy(),
    aspect="auto",
    origin="lower",
    interpolation="nearest"
)
axes[1].set_title("CTC Emission (Log Probabilities)")
axes[1].set_xlabel("Time Step")
axes[1].set_ylabel("Token Index")

# Add colorbar
plt.colorbar(im, ax=axes[1])

plt.tight_layout()
plt.savefig("05_asr_emission.png", dpi=150)
print("Saved to 05_asr_emission.png")
plt.show()

# =============================================================================
# USING DIFFERENT MODELS
# =============================================================================

print("\n--- Available ASR Pipelines ---")

asr_pipelines = [
    ("WAV2VEC2_ASR_BASE_960H", "Wav2Vec2 Base, 960h LibriSpeech"),
    ("WAV2VEC2_ASR_LARGE_960H", "Wav2Vec2 Large, 960h LibriSpeech"),
    ("WAV2VEC2_ASR_LARGE_LV60K_960H", "Wav2Vec2 Large LV-60k, 960h"),
    ("HUBERT_ASR_LARGE", "HuBERT Large"),
    ("HUBERT_ASR_XLARGE", "HuBERT XLarge"),
]

print("Available pretrained ASR models:")
for name, description in asr_pipelines:
    print(f"  torchaudio.pipelines.{name}")
    print(f"    {description}")

# =============================================================================
# PROCESSING YOUR OWN AUDIO
# =============================================================================

print("\n--- Processing Your Own Audio ---")

example_code = '''
# To transcribe your own audio:

import torch
import torchaudio
from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H

# Load model
bundle = WAV2VEC2_ASR_BASE_960H
model = bundle.get_model()
model.eval()

# Load your audio
waveform, sample_rate = torchaudio.load("your_audio.wav")

# Resample to 16 kHz if needed
if sample_rate != bundle.sample_rate:
    resampler = torchaudio.transforms.Resample(sample_rate, bundle.sample_rate)
    waveform = resampler(waveform)

# Run inference
with torch.inference_mode():
    emission, _ = model(waveform)

# Decode
# ... (use decoder as shown above)
'''
print(example_code)

# =============================================================================
# KEY CONCEPTS
# =============================================================================

print("\n" + "=" * 60)
print("KEY CONCEPTS:")
print("=" * 60)
print("""
Wav2Vec2:
  - Self-supervised speech representation model
  - Pretrained on large amounts of unlabeled audio
  - Fine-tuned on labeled data for ASR

CTC (Connectionist Temporal Classification):
  - Loss function for sequence-to-sequence without alignment
  - Model outputs probability at each time step
  - Blank token handles repeated characters

Decoding:
  - Greedy: take most likely token at each step (fast, simple)
  - Beam Search: consider multiple hypotheses (better accuracy)
  - Language Model: incorporate word probabilities

Model Selection:
  - Base models: faster, less accurate
  - Large models: slower, more accurate
  - XLarge models: best accuracy, most compute

Requirements:
  - Audio must be 16 kHz mono
  - Longer audio may need chunking for memory
  - GPU recommended for real-time processing
""")
