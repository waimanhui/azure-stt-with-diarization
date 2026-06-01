"""
audio_utils.py
--------------
Shared audio conversion utilities used by the transcription scripts.

Functions:
  convert_to_wav(input_path)  → str
      Converts any audio file to 16 kHz, 16-bit, mono WAV.
      Required by: speech_realtime.py (Azure Speech SDK)

  convert_to_pcm(input_path)  → bytes
      Converts any audio file to raw PCM16, 24 kHz, mono bytes.
      Required by: foundry_gpt_realtime_whisper.py (Azure OpenAI Realtime API)

Requirements:
  pip install pydub
  ffmpeg must be on PATH for MP3 / M4A decoding.
"""

import os
from pathlib import Path

try:
    from pydub import AudioSegment
except ImportError as exc:
    raise ImportError("pydub is required. Run: pip install pydub") from exc


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# WAV format expected by Azure Speech SDK
WAV_SAMPLE_RATE  = 16000   # Hz
WAV_CHANNELS     = 1       # mono
WAV_SAMPLE_WIDTH = 2       # bytes → 16-bit

# PCM format expected by Azure OpenAI Realtime API
PCM_SAMPLE_RATE  = 24000   # Hz
PCM_CHANNELS     = 1       # mono
PCM_SAMPLE_WIDTH = 2       # bytes → 16-bit


# ─────────────────────────────────────────────────────────────────────────────
def convert_to_wav(input_path: str | Path) -> str:
    """
    Convert any audio file to 16 kHz, 16-bit, mono WAV.

    If the input is already a WAV file it is returned unchanged.
    The converted file is cached alongside the source (suffix `_converted.wav`)
    so repeated calls are fast.

    Args:
        input_path: Path to the source audio file.

    Returns:
        Absolute path string of the WAV file ready for the Azure Speech SDK.
    """
    input_path = Path(input_path)

    if input_path.suffix.lower() == ".wav":
        return str(input_path)

    wav_path = input_path.with_name(input_path.stem + "_converted.wav")

    if wav_path.exists():
        print(f"🔄 Using cached WAV: {wav_path.name}")
        return str(wav_path)

    print(f"🎵 Converting {input_path.name} → WAV {WAV_SAMPLE_RATE} Hz mono …")
    try:
        audio = AudioSegment.from_file(str(input_path))
        audio = (audio
                 .set_frame_rate(WAV_SAMPLE_RATE)
                 .set_channels(WAV_CHANNELS)
                 .set_sample_width(WAV_SAMPLE_WIDTH))
        audio.export(str(wav_path), format="wav")
        duration_s = len(audio) / 1000
        print(f"   Duration : {duration_s:.1f} s  |  saved → {wav_path.name}")
    except Exception as exc:
        print(f"⚠ Conversion failed ({exc}). Using original file.")
        return str(input_path)

    return str(wav_path)


# ─────────────────────────────────────────────────────────────────────────────
def convert_to_pcm(input_path: str | Path) -> bytes:
    """
    Convert any audio file to raw PCM16, 24 kHz, mono bytes.

    Args:
        input_path: Path to the source audio file.

    Returns:
        Raw PCM16 bytes ready to stream to the Azure OpenAI Realtime API.
    """
    input_path = Path(input_path)
    print(f"🎵 Converting {input_path.name} → PCM16 {PCM_SAMPLE_RATE} Hz mono …")
    audio = AudioSegment.from_file(str(input_path))
    audio = (audio
             .set_frame_rate(PCM_SAMPLE_RATE)
             .set_channels(PCM_CHANNELS)
             .set_sample_width(PCM_SAMPLE_WIDTH))
    duration_s = len(audio) / 1000
    print(f"   Duration : {duration_s:.1f} s  |  "
          f"PCM size : {len(audio.raw_data) / 1024:.0f} KB")
    return audio.raw_data
