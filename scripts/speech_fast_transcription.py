"""
Speech-to-Text using Fast Transcription API with Diarization
Synchronous REST API - faster than real-time, ideal for pre-recorded files.
Supports multilingual audio (English, Cantonese, Mandarin) via language identification.

API: POST {endpoint}/speechtotext/transcriptions:transcribe?api-version=2024-11-15
Docs: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/fast-transcription-create
"""

import os
import json
import time
import sys
import requests
from pathlib import Path
from datetime import datetime, timedelta
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential

# Project root (one level above scripts/)
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Local helper for stereo → mono conversion (diarization requires mono)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_utils import convert_to_wav  # noqa: E402

API_VERSION = "2024-11-15"

class FastTranscriber:
    def __init__(self):
        self.endpoint = os.getenv('ENDPOINT', '').rstrip('/')
        if not self.endpoint:
            raise ValueError("ENDPOINT not set in .env")
        self.speech_key = os.getenv('SPEECH_KEY') or os.getenv('AZURE_SPEECH_KEY')

        # Use DefaultAzureCredential if no key provided
        if not self.speech_key:
            print("Using Azure DefaultAzureCredential for authentication...")
            credential = DefaultAzureCredential()
            token = credential.get_token("https://cognitiveservices.azure.com/.default")
            self.auth_header = {"Authorization": f"Bearer {token.token}"}
        else:
            self.auth_header = {"Ocp-Apim-Subscription-Key": self.speech_key}

    def transcribe(self, audio_file_path, output_file=None):
        """
        Transcribe audio file using Fast Transcription API with speaker diarization.
        Supports multilingual audio: English (en-US), Cantonese (zh-HK), Mandarin (zh-CN).

        Args:
            audio_file_path: Path to the local audio file (MP3, WAV, etc.)
            output_file: Optional output JSON file path

        Returns:
            Organized transcription results dict
        """
        api_url = f"{self.endpoint}/speechtotext/transcriptions:transcribe?api-version={API_VERSION}"

        # Diarization requires MONO audio — the Fast Transcription API rejects
        # stereo with HTTP 422 "Stereo audio is not supported when using
        # diarization." Always downmix to 16 kHz mono WAV first.
        original_path = audio_file_path
        audio_file_path = convert_to_wav(audio_file_path)
        if audio_file_path != str(original_path):
            print(f"Converted stereo → mono: {Path(audio_file_path).name}")

        # Read locales from .env (comma-separated BCP-47 list). Multiple
        # locales enable Language Identification across the listed candidates.
        locales = [s.strip() for s in os.getenv("SPEECH_FAST_LOCALES", "en-US").split(",") if s.strip()]

        print(f"Processing: {audio_file_path}")
        print(f"API: Fast Transcription (synchronous REST)")
        print(f"Locales: {', '.join(locales)}{' (LID enabled)' if len(locales) > 1 else ' (no LID)'}")

        # Definition: diarization + locale(s) from .env
        # Audio is already mono after convert_to_wav(), so we do NOT send the
        # `channels` field — it is only valid for true multi-channel inputs.
        definition = {
            "locales": locales,
            "diarization": {"maxSpeakers": 10, "enabled": True},
            "wordLevelTimestampsEnabled": True,
        }

        print("\nSending request to Fast Transcription API...")
        start_time = time.time()

        with open(audio_file_path, 'rb') as audio_file:
            files = {
                "definition": (None, json.dumps(definition), "application/json"),
                "audio": (os.path.basename(audio_file_path), audio_file, "audio/wav"),
            }
            response = requests.post(api_url, headers=self.auth_header, files=files)

        elapsed = time.time() - start_time

        if response.status_code != 200:
            raise RuntimeError(f"API request failed: {response.status_code} - {response.text}")

        raw = response.json()
        print(f"Transcription completed in {elapsed:.1f}s")

        self._raw = raw   # stored for _save_results JSON output
        results = self._organize_results(raw)

        if output_file:
            self._save_results(results, output_file)

        return results

    def _organize_results(self, raw):
        """Organize raw API response into structured results"""
        organized = {
            "full_transcript": [],
            "by_speaker": {},
            "statistics": {},
            "duration_seconds": raw.get("durationMilliseconds", 0) / 1000
        }

        for phrase in raw.get("phrases", []):
            speaker_id = f"Speaker_{phrase.get('speaker', 0)}"
            offset_ms = phrase.get("offsetMilliseconds", 0)
            duration_ms = phrase.get("durationMilliseconds", 0)
            text = phrase.get("text", "")
            # Phrases only carry a `locale` field when Language Identification
            # is enabled. Otherwise leave it as None (not displayed).
            locale = phrase.get("locale")
            confidence = phrase.get("confidence", 0)
            timestamp = str(timedelta(milliseconds=offset_ms))

            entry = {
                "speaker": speaker_id,
                "timestamp": timestamp,
                "offset_ms": offset_ms,
                "duration_ms": duration_ms,
                "text": text,
                "locale": locale,
                "confidence": round(confidence, 4)
            }
            organized["full_transcript"].append(entry)

            if speaker_id not in organized["by_speaker"]:
                organized["by_speaker"][speaker_id] = []
            organized["by_speaker"][speaker_id].append(entry)

        # Statistics per speaker
        for speaker_id, utterances in organized["by_speaker"].items():
            total_duration_ms = sum(u["duration_ms"] for u in utterances)
            total_words = sum(len(u["text"].split()) for u in utterances)
            locales_used = sorted({u["locale"] for u in utterances if u["locale"]})
            organized["statistics"][speaker_id] = {
                "total_utterances": len(utterances),
                "total_duration_seconds": total_duration_ms / 1000,
                "total_words": total_words,
                "languages_detected": locales_used
            }

        return organized

    def _save_results(self, results, output_file):
        """Save results to JSON and/or TXT"""
        file_ext = os.path.splitext(output_file)[1].lower()

        if file_ext == ".json":
            raw = getattr(self, '_raw', {})
            payload = {"organized": results, "raw_api_response": raw}
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to: {output_file}")

        elif file_ext == ".txt":
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("FAST TRANSCRIPTION WITH SPEAKER DIARIZATION (Multilingual)\n")
                f.write("=" * 80 + "\n")
                f.write(f"Duration: {results['duration_seconds']:.2f}s\n\n")

                f.write("FULL TRANSCRIPT:\n")
                f.write("-" * 80 + "\n")
                for item in results["full_transcript"]:
                    loc = f" [{item['locale']}]" if item.get('locale') else ""
                    f.write(f"[{item['speaker']}] ({item['timestamp']}){loc}\n")
                    f.write(f"{item['text']}\n\n")

                f.write("\n" + "=" * 80 + "\n")
                f.write("SPEAKER STATISTICS:\n")
                f.write("-" * 80 + "\n")
                for speaker_id, stats in results["statistics"].items():
                    f.write(f"\n{speaker_id}:\n")
                    f.write(f"  - Utterances: {stats['total_utterances']}\n")
                    f.write(f"  - Duration: {stats['total_duration_seconds']:.2f}s\n")
                    f.write(f"  - Words: {stats['total_words']}\n")
                    f.write(f"  - Languages: {', '.join(stats['languages_detected'])}\n")
            print(f"\nResults saved to: {output_file}")


def main():
    AUDIO_FILE = os.getenv("AUDIO_FILE")
    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = ROOT / "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON = str(OUTPUT_DIR / f"fast_transcription_{TIMESTAMP}.json")
    OUTPUT_TXT = str(OUTPUT_DIR / f"fast_transcription_{TIMESTAMP}.txt")

    if not AUDIO_FILE:
        print("Error: AUDIO_FILE is not set in .env")
        return
    if not os.path.exists(AUDIO_FILE):
        print(f"Error: Audio file not found: {AUDIO_FILE}")
        return

    try:
        transcriber = FastTranscriber()
        results = transcriber.transcribe(audio_file_path=AUDIO_FILE, output_file=OUTPUT_JSON)
        transcriber._save_results(results, OUTPUT_TXT)

        print("\n" + "=" * 80)
        print("TRANSCRIPTION SUMMARY")
        print("=" * 80)
        print(f"Audio duration: {results['duration_seconds']:.2f}s")
        print(f"Total speakers detected: {len(results['by_speaker'])}")
        print(f"Total utterances: {len(results['full_transcript'])}")

        for speaker_id, stats in results["statistics"].items():
            print(f"\n{speaker_id}:")
            print(f"  - Utterances: {stats['total_utterances']}")
            print(f"  - Duration: {stats['total_duration_seconds']:.2f}s")
            print(f"  - Words: {stats['total_words']}")
            print(f"  - Languages: {', '.join(stats['languages_detected'])}")

        print("\nPREVIEW (first 5 utterances):")
        print("-" * 80)
        for item in results["full_transcript"][:5]:
            loc = f" [{item['locale']}]" if item.get('locale') else ""
            print(f"[{item['speaker']}] ({item['timestamp']}){loc} {item['text']}")

    except Exception as e:
        print(f"Error: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure ENDPOINT is set in .env")
        print("2. Run 'az login' or set SPEECH_KEY in .env")
        print("3. Check audio file exists and is < 2 hours / 250 MB")


if __name__ == "__main__":
    main()
