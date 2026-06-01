"""
foundry_gpt_realtime_whisper.py
--------------------------------
Stream a pre-recorded audio file through Azure OpenAI Realtime API
(gpt-4o-realtime-preview) using Whisper-based input transcription.

Note: this produces utterance segments only — no speaker diarization.

Env:
  AZURE_REALTIME_ENDPOINT     — Foundry project (*.services.ai.azure.com)
  AZURE_REALTIME_DEPLOYMENT   — realtime deployment name
  GPT_REALTIME_LANGUAGE       — optional Whisper code (en, zh, yue, ...)
  AUDIO_FILE                  — path to source audio

Auth: DefaultAzureCredential (az login / Managed Identity)
Deps: openai[realtime], azure-identity, python-dotenv; ffmpeg on PATH for non-WAV input
"""

import asyncio
import base64
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Project root (one level above scripts/)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audio_utils import convert_to_pcm

load_dotenv(ROOT / ".env")

# ── azure auth ────────────────────────────────────────────────────────────────
try:
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
except ImportError:
    print("❌ azure-identity not installed.  Run: pip install azure-identity")
    sys.exit(1)

# ── openai realtime ───────────────────────────────────────────────────────────
try:
    from openai import AsyncOpenAI
except ImportError:
    print('❌ openai[realtime] not installed.  Run: pip install "openai[realtime]"')
    sys.exit(1)

# ──────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────
DEPLOYMENT_NAME     = os.getenv("AZURE_REALTIME_DEPLOYMENT", "gpt-4o-realtime-preview")
DEFAULT_AUDIO_FILE  = os.getenv("AUDIO_FILE")

# PCM chunk size: 100 ms at 24 kHz, 16-bit, mono
CHUNK_BYTES = int(24000 * 1 * 2 * 0.10)

# How long to wait (s) after commit before giving up on pending transcriptions
DRAIN_TIMEOUT = 30


# ─────────────────────────────────────────────────────────────────────────────
class RealtimeWhisperTranscriber:
    """
    Transcribes a pre-recorded audio file using Azure OpenAI Realtime API
    with Whisper-based input transcription.
    """

    def __init__(self):
        self.endpoint   = os.getenv("AZURE_REALTIME_ENDPOINT", "").rstrip("/")
        self.deployment = os.getenv("AZURE_REALTIME_DEPLOYMENT", DEPLOYMENT_NAME)
        if not self.endpoint:
            raise ValueError("AZURE_REALTIME_ENDPOINT not set in .env")
        print(f"✓ Realtime endpoint : {self.endpoint}")
        print(f"✓ Deployment        : {self.deployment}")

    def transcribe(self, audio_file_path, output_file=None):
        """
        Transcribe an audio file via Realtime WebSocket + Whisper.

        output_file: optional path; both .json and .txt are saved with a timestamped stem.
        Returns {"utterances": [...], "metadata": {...}}.
        """
        audio_path = Path(audio_file_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        t_start    = time.monotonic()
        utterances = asyncio.run(self._transcribe_async(audio_path))
        elapsed    = time.monotonic() - t_start
        print(f"\n✓ Completed in {elapsed:.1f} s")

        results = {
            "metadata": {
                "script"    : "foundry_gpt_realtime_whisper.py",
                "endpoint"  : self.endpoint,
                "model"     : self.deployment,
                "audio_file": str(audio_path),
                "elapsed_s" : round(elapsed, 2),
                "utterances": len(utterances),
            },
            "utterances": utterances,
        }

        if output_file:
            self._save_results(results, output_file)

        return results

    async def _transcribe_async(self, audio_path: Path) -> list:
        """
        Stream audio through the Realtime API and collect input transcriptions.
        Returns a list of utterance dicts: {index, transcript, item_id}.

        Uses raw `websockets` (not the openai SDK) because Azure's Realtime
        transcription endpoint requires:
          - URL params  `?deployment=<NAME>&intent=transcription` (SDK sends `?model=`)
          - Token scope `https://ai.azure.com/.default`            (.services.ai.azure.com)
          - Session shape `session.type: "transcription"` with `audio.input` nesting
        """
        import websockets  # bundled with openai[realtime]

        # 1. Convert audio
        pcm_data = convert_to_pcm(audio_path)

        # 2. Bearer token — .services.ai.azure.com uses the ai.azure.com audience
        credential = DefaultAzureCredential()
        token_provider = get_bearer_token_provider(
            credential, "https://ai.azure.com/.default"
        )
        token = token_provider()

        # 3. Build WSS URL with Azure-specific query params
        host = self.endpoint.replace("https://", "").replace("http://", "").rstrip("/")
        wss_url = (
            f"wss://{host}/openai/v1/realtime"
            f"?deployment={self.deployment}&intent=transcription"
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "OpenAI-Beta": "realtime=v1",
        }
        print(f"🔌 Connecting to {wss_url}")

        utterances: list = []

        async with websockets.connect(wss_url, additional_headers=headers, max_size=None) as ws:
            # 4. Configure transcription-only session
            await ws.send(json.dumps({
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "transcription": {
                                "model": self.deployment,
                                # Whisper code: yue=Cantonese, zh=Mandarin, en=English; omit for auto-detect
                                **({"language": os.getenv("GPT_REALTIME_LANGUAGE")}
                                   if os.getenv("GPT_REALTIME_LANGUAGE") else {}),
                            },
                            "turn_detection": {
                                "type": "server_vad",
                                "threshold": 0.5,
                                "prefix_padding_ms": 300,
                                "silence_duration_ms": 500,
                            },
                        }
                    },
                }
            }))
            print("   Session configured ✓")

            speech_started = 0
            speech_completed = 0
            buffer_committed = False
            done = asyncio.Event()
            IDLE_TIMEOUT = DRAIN_TIMEOUT

            async def sender():
                total_chunks = (len(pcm_data) + CHUNK_BYTES - 1) // CHUNK_BYTES
                print(f"📤 Sending {total_chunks} audio chunks ({CHUNK_BYTES} bytes each) …")
                t0 = time.monotonic()
                for i in range(0, len(pcm_data), CHUNK_BYTES):
                    if done.is_set():
                        return
                    chunk = pcm_data[i : i + CHUNK_BYTES]
                    await ws.send(json.dumps({
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode(),
                    }))
                    # 100 ms of audio per chunk → pace at ~100 ms to mimic realtime
                    # (faster overruns the server). 50 ms is a safe compromise.
                    await asyncio.sleep(0.05)
                elapsed = time.monotonic() - t0
                print(f"   Sent in {elapsed:.1f} s. Waiting for server VAD to flush …")
                # NOTE: Do NOT send `input_audio_buffer.commit` here.
                # With `turn_detection: server_vad` the server auto-commits the
                # buffer on each detected silence. Sending a manual commit after
                # the last segment has already been auto-committed yields:
                #   input_audio_buffer_commit_empty: buffer only has 0.00ms
                # The receiver's POST_COMMIT_IDLE handles graceful shutdown.

            async def receiver():
                nonlocal speech_started, speech_completed, buffer_committed
                # Idle window AFTER commit: how long to keep waiting once the
                # buffer is committed but no new events have arrived. Tighter
                # than IDLE_TIMEOUT so we don't hang the full 30 s on the last
                # segment.
                POST_COMMIT_IDLE = 5
                while not done.is_set():
                    timeout = POST_COMMIT_IDLE if buffer_committed else IDLE_TIMEOUT
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                    except asyncio.TimeoutError:
                        if buffer_committed:
                            print(f"\n⏰ Idle for {POST_COMMIT_IDLE}s after commit — done.")
                            done.set()
                            return
                        continue
                    event = json.loads(raw)
                    etype = event.get("type", "")

                    if etype == "input_audio_buffer.speech_started":
                        speech_started += 1
                        print(f"   🎤 Speech detected (segment {speech_started}) …",
                              end="", flush=True)
                    elif etype == "input_audio_buffer.speech_stopped":
                        print(" stopped", flush=True)
                    elif etype == "input_audio_buffer.committed":
                        buffer_committed = True
                    elif etype in (
                        "conversation.item.input_audio_transcription.completed",
                        "transcription.text.done",
                        "transcript.done",
                    ):
                        transcript = (event.get("transcript")
                                      or event.get("text", "")).strip()
                        item_id = event.get("item_id", f"seg_{speech_completed + 1}")
                        speech_completed += 1
                        print(f"\n   📝 [{item_id}] {transcript}")
                        if transcript:
                            utterances.append({
                                "index": len(utterances) + 1,
                                "item_id": item_id,
                                "transcript": transcript,
                            })
                    elif etype == "conversation.item.input_audio_transcription.failed":
                        err = event.get("error", {})
                        print(f"\n   ⚠ Transcription failed: {err}")
                        speech_completed += 1
                    elif etype == "error":
                        err = event.get("error", event)
                        print(f"\n   ❌ Server error: {err}")
                        done.set()
                        return

            send_task = asyncio.create_task(sender())
            recv_task = asyncio.create_task(receiver())
            try:
                await asyncio.wait_for(recv_task, timeout=None)
            finally:
                send_task.cancel()
                try:
                    await send_task
                except (asyncio.CancelledError, Exception):
                    pass

        return utterances

    def _save_results(self, results, output_file):
        """Save results to JSON and/or TXT (mirrors other scripts' format)."""
        ext = os.path.splitext(output_file)[1].lower()

        if ext == ".json":
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"Results saved to: {output_file}")

        elif ext == ".txt":
            with open(output_file, "w", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write("AZURE OPENAI REALTIME WHISPER TRANSCRIPTION\n")
                f.write("=" * 80 + "\n")
                meta = results.get("metadata", {})
                f.write(f"Endpoint  : {meta.get('endpoint')}\n")
                f.write(f"Model     : {meta.get('model')}\n")
                f.write(f"Audio     : {meta.get('audio_file')}\n")
                f.write(f"Elapsed   : {meta.get('elapsed_s')} s\n")
                f.write(f"Segments  : {meta.get('utterances')}\n\n")

                f.write("FULL TRANSCRIPT:\n")
                f.write("-" * 80 + "\n")
                for u in results.get("utterances", []):
                    f.write(f"[segment {u['index']}] {u['transcript']}\n\n")
            print(f"Results saved to: {output_file}")

        else:
            print(f"Unsupported format: {ext}. Use .json or .txt")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Transcribe audio with Azure OpenAI Realtime API (Whisper)"
    )
    parser.add_argument(
        "audio", nargs="?", default=str(DEFAULT_AUDIO_FILE),
        help=f"Path to input audio file (default: {DEFAULT_AUDIO_FILE})"
    )
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"❌ Audio file not found: {audio_path}")
        sys.exit(1)

    TIMESTAMP  = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = ROOT / "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON = str(OUTPUT_DIR / f"realtime_whisper_{TIMESTAMP}.json")
    OUTPUT_TXT  = str(OUTPUT_DIR / f"realtime_whisper_{TIMESTAMP}.txt")

    print("=" * 70)
    print("  Azure OpenAI Realtime Whisper Transcription")
    print(f"  Audio file : {audio_path}")
    print("=" * 70)

    transcriber = RealtimeWhisperTranscriber()
    results = transcriber.transcribe(audio_file_path=str(audio_path), output_file=OUTPUT_JSON)
    transcriber._save_results(results, OUTPUT_TXT)


if __name__ == "__main__":
    main()
