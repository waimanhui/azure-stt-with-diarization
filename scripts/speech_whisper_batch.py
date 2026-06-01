"""
speech_whisper_batch.py
-----------------------
Batch Speech-to-Text using the Whisper model hosted in Azure AI Speech.

Adds diarization + word timestamps on top of Whisper recognition without
needing Azure OpenAI access. Audio is fetched by URL (set AUDIO_URL in .env,
or provide AZURE_STORAGE_* for auto-upload).

Env:
  ENDPOINT or SPEECH_WHISPER_ENDPOINT   — Speech resource
  SPEECH_WHISPER_MODEL_URL              — optional; empty → default neural model
  SPEECH_WHISPER_LOCALE                 — BCP-47 (default en-US)

Docs: https://learn.microsoft.com/azure/ai-services/speech-service/whisper-overview
"""

import os
import json
import time
import requests
from pathlib import Path
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API_VERSION = "2024-11-15"
POLL_INTERVAL = 10   # seconds between status checks
MAX_WAIT_SEC = 3600  # 1 hour timeout


class WhisperBatchTranscriber:
    def __init__(self):
        # Whisper may live in a different region than the default Speech
        # resource — allow SPEECH_WHISPER_ENDPOINT to override ENDPOINT.
        self.endpoint = (
            os.getenv("SPEECH_WHISPER_ENDPOINT")
            or os.getenv("ENDPOINT", "")
        ).rstrip("/")
        self.speech_key = os.getenv("SPEECH_KEY") or os.getenv("AZURE_SPEECH_KEY")
        self.whisper_model_url = os.getenv("SPEECH_WHISPER_MODEL_URL")  # optional
        self.storage_account = os.getenv("AZURE_STORAGE_ACCOUNT")
        self.storage_container = os.getenv("AZURE_STORAGE_CONTAINER", "speech-audio")

        if not self.endpoint:
            raise ValueError("ENDPOINT (or SPEECH_WHISPER_ENDPOINT) not set in .env")

        if not self.speech_key:
            print("Using Azure DefaultAzureCredential for authentication...")
            self._credential = DefaultAzureCredential()
            token = self._credential.get_token("https://cognitiveservices.azure.com/.default")
            self.auth_header = {"Authorization": f"Bearer {token.token}"}
        else:
            self._credential = None
            self.auth_header = {"Ocp-Apim-Subscription-Key": self.speech_key}

        if self.whisper_model_url:
            print(f"✓ Whisper model : {self.whisper_model_url}")
        else:
            print("⚠ SPEECH_WHISPER_MODEL_URL not set — using default neural model.")
            print("  Set this to a Whisper model URL from Speech Studio for Whisper-quality output.")

    # ------------------------------------------------------------------
    # Audio upload helpers (reused from speech_batch_transcription.py)
    # ------------------------------------------------------------------

    def _upload_to_blob(self, local_path):
        """Upload a local file to Azure Blob Storage and return a SAS URL."""
        from azure.storage.blob import (
            BlobServiceClient, BlobSasPermissions, generate_blob_sas
        )

        storage_key = os.getenv("AZURE_STORAGE_KEY")
        blob_name = Path(local_path).name

        if self._credential and not storage_key:
            blob_service = BlobServiceClient(
                account_url=f"https://{self.storage_account}.blob.core.windows.net",
                credential=self._credential
            )
        else:
            blob_service = BlobServiceClient(
                account_url=f"https://{self.storage_account}.blob.core.windows.net",
                credential=storage_key
            )

        container = blob_service.get_container_client(self.storage_container)
        try:
            container.create_container()
        except Exception:
            pass  # already exists

        blob_client = blob_service.get_blob_client(container=self.storage_container, blob=blob_name)
        print(f"Uploading {blob_name} to Azure Blob Storage...")
        with open(local_path, "rb") as data:
            blob_client.upload_blob(data, overwrite=True)
        print("Upload complete.")

        # Generate SAS URL valid for 2 hours
        sas_token = generate_blob_sas(
            account_name=self.storage_account,
            container_name=self.storage_container,
            blob_name=blob_name,
            account_key=storage_key,
            permission=BlobSasPermissions(read=True),
            expiry=datetime.now(timezone.utc) + timedelta(hours=2)
        )
        return f"https://{self.storage_account}.blob.core.windows.net/{self.storage_container}/{blob_name}?{sas_token}"

    def _resolve_audio_url(self, audio_file_path):
        """Return a URL for the audio. Uses AUDIO_URL or auto-uploads."""
        AUDIO_URL = os.getenv("AUDIO_URL")
        if AUDIO_URL:
            print(f"Using AUDIO_URL from .env")
            return AUDIO_URL
        if self.storage_account:
            return self._upload_to_blob(audio_file_path)
        raise ValueError(
            "No audio URL available. Set AUDIO_URL or "
            "AZURE_STORAGE_ACCOUNT + AZURE_STORAGE_CONTAINER + AZURE_STORAGE_KEY in .env"
        )

    # ------------------------------------------------------------------
    # Transcription
    # ------------------------------------------------------------------

    def transcribe(self, audio_file_path, output_file=None):
        """
        Submit a Whisper batch transcription job and wait for results.

        Args:
            audio_file_path: Local path to the audio file (will be uploaded if needed)
            output_file: Optional output path (.json or .txt)

        Returns:
            Organized transcription results dict
        """
        audio_url = self._resolve_audio_url(audio_file_path)
        job_url = self._submit_job(audio_url)
        phrases, duration_ms = self._poll_until_done(job_url)
        results = self._organize_results(phrases, duration_ms)

        if output_file:
            self._save_results(results, phrases, output_file)

        return results

    def _submit_job(self, audio_url):
        """Submit the batch transcription job and return the job URL."""
        api_url = f"{self.endpoint}/speechtotext/transcriptions:submit?api-version={API_VERSION}"
        headers = {**self.auth_header, "Content-Type": "application/json"}

        display_name = f"whisper_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        body = {
            "contentUrls": [audio_url],
            "locale": os.getenv("SPEECH_WHISPER_LOCALE", "en-US"),
            "displayName": display_name,
            "properties": {
                # 2024-11-15 schema: flat `diarization` object (NOT the older
                # nested `speakers.minCount/maxCount` shape, which the server
                # silently drops).
                "diarization": {
                    "enabled": True,
                    "maxSpeakers": 2
                },
                # NOTE: Do NOT set `channels` here. In the Batch API, listing
                # `channels: [0, 1]` means transcribe each channel as a separate
                # stream, which disables diarization. Omitting it lets the
                # service merge stereo channels into a single diarized stream.
                "wordLevelTimestampsEnabled": True,
                "punctuationMode": "DictatedAndAutomatic",
                "profanityFilterMode": "None",
                "timeToLiveHours": 48
            }
        }

        # Attach Whisper model URL if configured
        if self.whisper_model_url:
            body["model"] = {"self": self.whisper_model_url}
            print(f"Using Whisper model: {self.whisper_model_url}")

        resp = requests.post(api_url, headers=headers, json=body)
        if resp.status_code not in (200, 201):
            raise RuntimeError(f"Job submission failed: {resp.status_code} — {resp.text}")

        # Prefer `self` from JSON body. The `Location` header for the
        # `:submit` action returns a URL like `.../transcriptions:submit/<id>`
        # which 404s on GET; `self` is the correct resource URL.
        job_url = resp.json().get("self") or resp.headers.get("Location")
        print(f"✓ Job submitted: {job_url}")
        return job_url

    def _poll_until_done(self, job_url):
        """Poll the job URL until status is Succeeded or Failed."""
        headers = {**self.auth_header, "Content-Type": "application/json"}
        waited = 0
        print(f"\nPolling for results (every {POLL_INTERVAL}s)...")

        while waited < MAX_WAIT_SEC:
            resp = requests.get(job_url, headers=headers)
            resp.raise_for_status()
            job = resp.json()
            status = job.get("status", "")
            print(f"  [{waited:>4}s] Status: {status}")

            if status == "Succeeded":
                files_url = job.get("links", {}).get("files") or f"{job_url}/files"
                return self._fetch_results(files_url, headers)
            elif status == "Failed":
                raise RuntimeError(f"Transcription job failed: {job}")

            time.sleep(POLL_INTERVAL)
            waited += POLL_INTERVAL

        raise TimeoutError(f"Job did not complete within {MAX_WAIT_SEC}s")

    def _fetch_results(self, files_url, headers):
        """Download phrase results from the completed job."""
        resp = requests.get(files_url, headers=headers)
        resp.raise_for_status()
        files = resp.json().get("values", [])

        phrases = []
        duration_ms = 0

        for f in files:
            if f.get("kind") == "Transcription":
                result_url = f.get("links", {}).get("contentUrl")
                if not result_url:
                    continue
                result_resp = requests.get(result_url)
                result_resp.raise_for_status()
                data = result_resp.json()

                # `duration` is ISO 8601 (e.g. "PT6M54.04S"); prefer
                # `durationMilliseconds` when present, otherwise leave 0.
                dur = data.get("durationMilliseconds")
                if isinstance(dur, (int, float)):
                    duration_ms = int(dur)
                for channel in data.get("recognizedPhrases", []):
                    phrases.append(channel)

        print(f"✓ Retrieved {len(phrases)} phrases from transcription result")
        return phrases, duration_ms

    def _organize_results(self, phrases, duration_ms=0):
        """Organize batch phrases into structured results."""
        organized = {
            "full_transcript": [],
            "by_speaker": {},
            "statistics": {},
            "duration_seconds": duration_ms / 1000 if duration_ms else 0
        }

        for phrase in phrases:
            speaker_id = f"Speaker_{phrase.get('speaker', 0)}"
            offset_ms = phrase.get("offsetInTicks", 0) // 10000
            duration_ms_p = phrase.get("durationInTicks", 0) // 10000
            # Phrases only carry a `locale` field when Language Identification
            # is enabled. Otherwise leave it as None (not displayed).
            locale = phrase.get("locale")
            nbest = phrase.get("nBest", [{}])
            text = nbest[0].get("display", "") if nbest else ""
            confidence = nbest[0].get("confidence", 0) if nbest else 0
            timestamp = str(timedelta(milliseconds=offset_ms))

            entry = {
                "speaker": speaker_id,
                "timestamp": timestamp,
                "offset_ms": offset_ms,
                "duration_ms": duration_ms_p,
                "text": text,
                "locale": locale,
                "confidence": round(confidence, 4)
            }
            organized["full_transcript"].append(entry)
            organized["by_speaker"].setdefault(speaker_id, []).append(entry)

        organized["full_transcript"].sort(key=lambda x: x["offset_ms"])

        for sid, utterances in organized["by_speaker"].items():
            total_ms = sum(u["duration_ms"] for u in utterances)
            total_words = sum(len(u["text"].split()) for u in utterances)
            locales = sorted({u["locale"] for u in utterances if u["locale"]})
            organized["statistics"][sid] = {
                "total_utterances": len(utterances),
                "total_duration_seconds": round(total_ms / 1000, 2),
                "total_words": total_words,
                "languages_detected": locales
            }

        return organized

    def _save_results(self, results, phrases, output_file):
        """Save results to .json or .txt."""
        ext = os.path.splitext(output_file)[1].lower()

        if ext == ".json":
            payload = {"organized": results, "raw_phrases": phrases}
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to: {output_file}")

        elif ext == ".txt":
            with open(output_file, "w", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write("WHISPER BATCH TRANSCRIPTION WITH SPEAKER DIARIZATION\n")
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
                for sid, stats in results["statistics"].items():
                    f.write(f"\n{sid}:\n")
                    f.write(f"  - Utterances : {stats['total_utterances']}\n")
                    f.write(f"  - Duration   : {stats['total_duration_seconds']:.2f}s\n")
                    f.write(f"  - Words      : {stats['total_words']}\n")
                    f.write(f"  - Languages  : {', '.join(stats['languages_detected'])}\n")
            print(f"\nResults saved to: {output_file}")

        else:
            print(f"Unsupported format: {ext}. Use .json or .txt")


def main():
    AUDIO_FILE = os.getenv("AUDIO_FILE")
    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = ROOT / "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON = str(OUTPUT_DIR / f"whisper_batch_{TIMESTAMP}.json")
    OUTPUT_TXT = str(OUTPUT_DIR / f"whisper_batch_{TIMESTAMP}.txt")

    if not AUDIO_FILE:
        print("Error: AUDIO_FILE is not set in .env")
        return
    if not os.path.exists(AUDIO_FILE):
        print(f"Error: Audio file not found: {AUDIO_FILE}")
        return

    try:
        transcriber = WhisperBatchTranscriber()
        results = transcriber.transcribe(audio_file_path=AUDIO_FILE, output_file=OUTPUT_JSON)
        transcriber._save_results(results, [], OUTPUT_TXT)

        print("\n" + "=" * 80)
        print("TRANSCRIPTION SUMMARY")
        print("=" * 80)
        print(f"Audio duration    : {results['duration_seconds']:.2f}s")
        print(f"Speakers detected : {len(results['by_speaker'])}")
        print(f"Total utterances  : {len(results['full_transcript'])}")
        for sid, stats in results["statistics"].items():
            print(f"\n  [{sid}]")
            print(f"    Utterances : {stats['total_utterances']}")
            print(f"    Duration   : {stats['total_duration_seconds']:.2f}s")
            print(f"    Words      : {stats['total_words']}")
            print(f"    Languages  : {', '.join(stats['languages_detected'])}")

        print("\nPREVIEW (first 5 utterances):")
        print("-" * 80)
        for item in results["full_transcript"][:5]:
            loc = f" [{item['locale']}]" if item.get('locale') else ""
            print(f"[{item['speaker']}] ({item['timestamp']}){loc} {item['text']}")

    except Exception as e:
        print(f"Error: {e}")
        print("\nTroubleshooting:")
        print("1. Run 'az login' or set SPEECH_KEY in .env")
        print("2. Set AUDIO_URL or AZURE_STORAGE_ACCOUNT + container + key in .env")
        print("3. (Optional) Set SPEECH_WHISPER_MODEL_URL for Whisper-model quality")
        print("4. Verify ENDPOINT in .env points to your Speech Service resource")


if __name__ == "__main__":
    main()
