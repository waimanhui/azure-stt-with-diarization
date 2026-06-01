"""
speech_llm_batch.py
--------------------
LLM Speech transcription with diarization via the `azure-ai-transcription` SDK
(Microsoft Foundry LLM Speech — the enhanced mode of Fast Transcription).

A multimodal LLM is layered on the speech model for better quality and prompt
tuning, returned synchronously in seconds. No Blob upload, no model URL.

Env:
  ENDPOINT or SPEECH_LLM_ENDPOINT   — Foundry / Speech resource
  SPEECH_LLM_PROMPT                 — optional pipe-separated style hints
                                      (LLM Speech does NOT accept a locale —
                                       use a prompt to steer language/style)

Docs: https://learn.microsoft.com/azure/ai-services/speech-service/llm-speech
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime, timedelta

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError, ServiceRequestError, ServiceResponseError

from azure.ai.transcription import TranscriptionClient
from azure.ai.transcription.models import (
    TranscriptionContent,
    TranscriptionOptions,
    TranscriptionDiarizationOptions,
    EnhancedModeProperties,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Retry config (per Microsoft docs recommendation: 5 attempts, exp backoff)
MAX_RETRIES = 5
RETRY_BACKOFF = [2, 4, 8, 16, 32]  # seconds


class LLMSpeechTranscriber:
    def __init__(self):
        # LLM Speech may live in a different region than the default Speech
        # resource — allow SPEECH_LLM_ENDPOINT to override ENDPOINT.
        self.endpoint = (
            os.getenv("SPEECH_LLM_ENDPOINT")
            or os.getenv("ENDPOINT", "")
        ).rstrip("/")
        self.speech_key = os.getenv("SPEECH_KEY") or os.getenv("AZURE_SPEECH_KEY")

        if not self.endpoint:
            raise ValueError("ENDPOINT (or SPEECH_LLM_ENDPOINT) not set in .env")

        if self.speech_key:
            credential = AzureKeyCredential(self.speech_key)
            print("✓ Auth: API key")
        else:
            credential = DefaultAzureCredential()
            print("✓ Auth: DefaultAzureCredential")

        self.client = TranscriptionClient(endpoint=self.endpoint, credential=credential)
        print(f"✓ Endpoint: {self.endpoint}")

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def transcribe(self, audio_file_path, output_file=None,
                   prompts=None, max_speakers=10):
        """
        Synchronously transcribe an audio file with LLM Speech + diarization.

        Args:
            audio_file_path: Local path to audio (.wav, .mp3, .flac, .ogg, etc.)
            output_file    : Optional JSON output path
            prompts        : Optional list[str] of prompts to guide style/language
                             (LLM Speech does NOT accept a locale parameter —
                              steer with prompts instead, e.g.
                              "Transcribe Hong Kong Cantonese conversation.")
            max_speakers   : Diarization upper bound (default 10)
        """
        print(f"\nProcessing: {audio_file_path}")
        print(f"API: LLM Speech (Fast Transcription enhanced mode)")
        print("Locale: auto-detect (LLM Speech ignores explicit locales — use SPEECH_LLM_PROMPT to steer)")

        # Build EnhancedMode (LLM Speech transcribe task)
        enhanced_mode = EnhancedModeProperties(
            task="transcribe",
            prompt=prompts or [],
        )

        diarization = TranscriptionDiarizationOptions(
            enabled=True,
            max_speakers=max_speakers,
        )

        options = TranscriptionOptions(
            enhanced_mode=enhanced_mode,
            diarization_options=diarization,
        )

        # Retry loop per docs recommendation
        result = self._transcribe_with_retry(audio_file_path, options)

        # Organize into our standard output structure
        organized = self._organize_results(result)

        if output_file:
            self._save_results(organized, result, output_file)

        return organized

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _transcribe_with_retry(self, audio_file_path, options):
        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                start = time.time()
                with open(audio_file_path, "rb") as audio:
                    content = TranscriptionContent(definition=options, audio=audio)
                    print(f"\n→ Submitting (attempt {attempt + 1}/{MAX_RETRIES}) …")
                    result = self.client.transcribe(content)
                elapsed = time.time() - start
                print(f"✓ Completed in {elapsed:.1f}s")
                return result
            except HttpResponseError as e:
                # Do not retry on client errors (4xx except 429)
                if e.status_code and 400 <= e.status_code < 500 and e.status_code != 429:
                    raise
                last_error = e
                self._sleep_backoff(attempt, f"HTTP {e.status_code}: {e.message}")
            except (ServiceRequestError, ServiceResponseError,
                    ConnectionError, TimeoutError, OSError) as e:
                last_error = e
                self._sleep_backoff(attempt, f"Network error: {e}")
        raise RuntimeError(f"Transcription failed after {MAX_RETRIES} attempts: {last_error}")

    @staticmethod
    def _sleep_backoff(attempt, reason):
        if attempt < MAX_RETRIES - 1:
            wait = RETRY_BACKOFF[attempt]
            print(f"⚠ {reason} — retrying in {wait}s …")
            time.sleep(wait)

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_timestamp(ms):
        return str(timedelta(milliseconds=int(ms))).split(".")[0]

    def _organize_results(self, result):
        """Convert SDK TranscriptionResult → repo-standard organized dict."""
        phrases = result.phrases or []
        duration_ms = result.duration_milliseconds or 0

        utterances = []
        by_speaker: dict[str, list] = {}

        for i, phrase in enumerate(phrases, 1):
            # In Foundry LLM Speech, speaker is an int (1..N) or None
            speaker_id = phrase.speaker
            speaker_key = (
                f"Speaker_{speaker_id}" if speaker_id is not None
                else "Speaker_Unknown"
            )
            text = (phrase.text or "").strip()
            offset_ms = phrase.offset_milliseconds or 0
            dur_ms = phrase.duration_milliseconds or 0
            locale = phrase.locale  # may be None when LID is off

            item = {
                "index": i,
                "speaker": speaker_key,
                "timestamp": self._format_timestamp(offset_ms),
                "offset_ms": offset_ms,
                "duration_ms": dur_ms,
                "text": text,
                "locale": locale,
                "confidence": phrase.confidence,
            }
            utterances.append(item)
            by_speaker.setdefault(speaker_key, []).append(item)

        statistics = {}
        for sid, items in by_speaker.items():
            locales = sorted({i["locale"] for i in items if i["locale"]})
            statistics[sid] = {
                "total_utterances": len(items),
                "total_duration_seconds": sum(i["duration_ms"] for i in items) / 1000,
                "total_words": sum(len(i["text"].split()) for i in items),
                "languages_detected": locales,
            }

        combined_text = ""
        if result.combined_phrases:
            combined_text = result.combined_phrases[0].text or ""

        return {
            "full_transcript": utterances,
            "by_speaker": by_speaker,
            "statistics": statistics,
            "duration_seconds": duration_ms / 1000,
            "combined_text": combined_text,
        }

    def _save_results(self, organized, raw_result, output_file):
        ext = Path(output_file).suffix.lower()

        if ext == ".json":
            payload = {
                "organized": organized,
                "raw": raw_result.as_dict() if hasattr(raw_result, "as_dict") else None,
            }
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
            print(f"Results saved to: {output_file}")

        elif ext == ".txt":
            with open(output_file, "w", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write("LLM SPEECH TRANSCRIPTION WITH SPEAKER DIARIZATION\n")
                f.write("=" * 80 + "\n")
                f.write(f"Endpoint: {self.endpoint}\n")
                f.write(f"Duration: {organized['duration_seconds']:.2f}s\n\n")

                f.write("FULL TRANSCRIPT:\n")
                f.write("-" * 80 + "\n")
                for item in organized["full_transcript"]:
                    loc = f" [{item['locale']}]" if item.get("locale") else ""
                    f.write(f"[{item['speaker']}] ({item['timestamp']}){loc}\n")
                    f.write(f"{item['text']}\n\n")

                f.write("\n" + "=" * 80 + "\n")
                f.write("SPEAKER STATISTICS:\n")
                f.write("-" * 80 + "\n")
                for sid, stats in organized["statistics"].items():
                    f.write(f"\n{sid}:\n")
                    f.write(f"  - Utterances: {stats['total_utterances']}\n")
                    f.write(f"  - Duration  : {stats['total_duration_seconds']:.2f}s\n")
                    f.write(f"  - Words     : {stats['total_words']}\n")
                    if stats["languages_detected"]:
                        f.write(
                            f"  - Languages : {', '.join(stats['languages_detected'])}\n"
                        )
            print(f"Results saved to: {output_file}")
        else:
            print(f"Unsupported format: {ext}. Use .json or .txt")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    AUDIO_FILE = os.getenv("AUDIO_FILE")
    PROMPT_ENV = os.getenv("SPEECH_LLM_PROMPT", "").strip()

    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = ROOT / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON = str(OUTPUT_DIR / f"llm_speech_batch_{TIMESTAMP}.json")
    OUTPUT_TXT  = str(OUTPUT_DIR / f"llm_speech_batch_{TIMESTAMP}.txt")

    if not AUDIO_FILE:
        print("Error: AUDIO_FILE is not set in .env")
        return
    audio_path = ROOT / AUDIO_FILE if not Path(AUDIO_FILE).is_absolute() else Path(AUDIO_FILE)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_path}")
        return

    # LLM Speech has no locale knob — steer language/style via SPEECH_LLM_PROMPT,
    # e.g. SPEECH_LLM_PROMPT=Transcribe Hong Kong Cantonese conversation.
    prompts = [p.strip() for p in PROMPT_ENV.split("|") if p.strip()] or None

    print("=" * 80)
    print("  LLM Speech Transcription (Foundry — azure-ai-transcription SDK)")
    print(f"  Audio: {audio_path}")
    print("=" * 80)

    try:
        transcriber = LLMSpeechTranscriber()
        results = transcriber.transcribe(
            audio_file_path=str(audio_path),
            output_file=OUTPUT_JSON,
            prompts=prompts,
        )
        transcriber._save_results(results, type("X", (), {"as_dict": lambda self: None})(), OUTPUT_TXT)

        print("\n" + "=" * 80)
        print("TRANSCRIPTION SUMMARY")
        print("=" * 80)
        print(f"Audio duration    : {results['duration_seconds']:.2f}s")
        print(f"Speakers detected : {len(results['by_speaker'])}")
        print(f"Total utterances  : {len(results['full_transcript'])}")

        for sid, stats in results["statistics"].items():
            print(f"\n  [{sid}]")
            print(f"    Utterances: {stats['total_utterances']}")
            print(f"    Duration  : {stats['total_duration_seconds']:.2f}s")
            print(f"    Words     : {stats['total_words']}")
            if stats["languages_detected"]:
                print(f"    Languages : {', '.join(stats['languages_detected'])}")

        print("\nPREVIEW (first 5 utterances):")
        print("-" * 80)
        for item in results["full_transcript"][:5]:
            loc = f" [{item['locale']}]" if item.get("locale") else ""
            print(f"[{item['speaker']}] ({item['timestamp']}){loc} {item['text']}")

    except Exception as e:
        print(f"\nError: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure your Foundry resource is in a region that supports LLM Speech")
        print("   (see https://learn.microsoft.com/azure/ai-services/speech-service/regions)")
        print("2. Run 'az login' or set SPEECH_KEY in .env")
        print("3. Verify ENDPOINT (or SPEECH_LLM_ENDPOINT) points to your Foundry resource")
        print("4. RBAC role required: 'Cognitive Services User'")


if __name__ == "__main__":
    main()
