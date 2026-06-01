"""
Speech-to-Text using Batch Transcription API with Diarization
Asynchronous REST API - for large files or bulk processing.
Supports multilingual audio (English, Cantonese, Mandarin) via language identification.

Requirements:
  - Audio must be accessible via a URL (Azure Blob Storage SAS URL or public URL)
  - Set AZURE_STORAGE_ACCOUNT + AZURE_STORAGE_CONTAINER in .env for auto-upload
  - OR set AUDIO_URL in .env if you have a pre-existing SAS URL

API: POST {endpoint}/speechtotext/transcriptions:submit?api-version=2024-11-15
Docs: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/batch-transcription-create
"""

import os
import json
import time
import requests
from pathlib import Path
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

# Project root (one level above scripts/)
ROOT = Path(__file__).resolve().parent.parent
from azure.identity import DefaultAzureCredential
from azure.storage.blob import (
    BlobServiceClient,
    BlobSasPermissions,
    generate_blob_sas
)

load_dotenv(ROOT / ".env")

API_VERSION   = "2024-11-15"
POLL_INTERVAL = 10   # seconds between status checks

class BatchTranscriber:
    def __init__(self):
        self.endpoint = os.getenv('ENDPOINT', '').rstrip('/')
        if not self.endpoint:
            raise ValueError("ENDPOINT not set in .env")
        self.speech_key = os.getenv('SPEECH_KEY') or os.getenv('AZURE_SPEECH_KEY')
        self.storage_account = os.getenv('AZURE_STORAGE_ACCOUNT')
        self.storage_container = os.getenv('AZURE_STORAGE_CONTAINER', 'speech-audio')

        # Auth for Speech Service
        if not self.speech_key:
            print("Using Azure DefaultAzureCredential for authentication...")
            self.credential = DefaultAzureCredential()
            token = self.credential.get_token("https://cognitiveservices.azure.com/.default")
            self.auth_header = {"Authorization": f"Bearer {token.token}"}
        else:
            self.credential = None
            self.auth_header = {"Ocp-Apim-Subscription-Key": self.speech_key}

    def _upload_to_blob(self, audio_file_path):
        """
        Upload local audio file to Azure Blob Storage and return a SAS URL.
        Uses DefaultAzureCredential for storage authentication.
        """
        if not self.storage_account:
            raise ValueError(
                "AZURE_STORAGE_ACCOUNT not set in .env. "
                "Batch transcription requires the audio to be accessible via a URL. "
                "Set AZURE_STORAGE_ACCOUNT and AZURE_STORAGE_CONTAINER, or set AUDIO_URL directly."
            )

        print(f"Uploading {audio_file_path} to Azure Blob Storage...")
        account_url = f"https://{self.storage_account}.blob.core.windows.net"

        # Use DefaultAzureCredential for storage
        blob_service = BlobServiceClient(account_url=account_url, credential=DefaultAzureCredential())

        # Ensure container exists
        container_client = blob_service.get_container_client(self.storage_container)
        try:
            container_client.create_container()
            print(f"Created container: {self.storage_container}")
        except Exception:
            pass  # Already exists

        # Upload file
        blob_name = f"batch-input/{os.path.basename(audio_file_path)}"
        blob_client = blob_service.get_blob_client(container=self.storage_container, blob=blob_name)

        with open(audio_file_path, 'rb') as f:
            blob_client.upload_blob(f, overwrite=True)

        print(f"Uploaded to: {self.storage_container}/{blob_name}")

        # Generate SAS URL valid for 2 hours (enough for transcription)
        from azure.storage.blob import generate_blob_sas, BlobSasPermissions
        from datetime import timezone

        # Need storage account key for SAS — fall back to account key from env
        storage_key = os.getenv('AZURE_STORAGE_KEY')
        if storage_key:
            sas_token = generate_blob_sas(
                account_name=self.storage_account,
                container_name=self.storage_container,
                blob_name=blob_name,
                account_key=storage_key,
                permission=BlobSasPermissions(read=True),
                expiry=datetime.now(timezone.utc) + timedelta(hours=2)
            )
            sas_url = f"{account_url}/{self.storage_container}/{blob_name}?{sas_token}"
        else:
            # Use blob URL directly (works if storage is configured with trusted Azure services)
            sas_url = f"{account_url}/{self.storage_container}/{blob_name}"

        print(f"Audio URL: {sas_url[:80]}...")
        return sas_url

    def _submit_job(self, audio_url):
        """Submit a batch transcription job"""
        api_url = f"{self.endpoint}/speechtotext/transcriptions:submit?api-version={API_VERSION}"

        headers = {**self.auth_header, "Content-Type": "application/json"}
        display_name = f"Batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        body = {
            "contentUrls": [audio_url],
            "locale": os.getenv("SPEECH_BATCH_LOCALE", "en-US"),  # BCP-47 (required)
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

        response = requests.post(api_url, headers=headers, json=body)
        if response.status_code not in (200, 201):
            raise RuntimeError(f"Submit failed: {response.status_code} - {response.text}")

        job = response.json()
        job_url = job.get("self")
        print(f"Batch job submitted: {job_url}")
        return job_url

    def _poll_until_done(self, job_url):
        """Poll the batch job until it completes"""
        print("Polling for completion", end="", flush=True)
        while True:
            response = requests.get(job_url, headers=self.auth_header)
            response.raise_for_status()
            job = response.json()
            status = job.get("status", "")

            if status == "Succeeded":
                print(" Done!")
                return job
            elif status == "Failed":
                raise RuntimeError(f"Batch transcription failed: {job}")
            else:
                print(".", end="", flush=True)
                time.sleep(POLL_INTERVAL)

    def _fetch_results(self, job):
        """Fetch and return transcription result phrases from the completed job"""
        files_url = job.get("links", {}).get("files")
        if not files_url:
            raise RuntimeError("No files link in completed job response")

        files_response = requests.get(files_url, headers=self.auth_header)
        files_response.raise_for_status()
        files = files_response.json().get("values", [])

        all_phrases = []
        for file_info in files:
            if file_info.get("kind") == "Transcription":
                content_url = file_info.get("links", {}).get("contentUrl")
                if content_url:
                    result_response = requests.get(content_url)
                    result_response.raise_for_status()
                    result_json = result_response.json()
                    phrases = result_json.get("recognizedPhrases", [])
                    all_phrases.extend(phrases)

        return all_phrases

    def _organize_results(self, phrases, duration_ms=0):
        """Organize batch transcription phrases into structured results"""
        organized = {
            "full_transcript": [],
            "by_speaker": {},
            "statistics": {},
            "duration_seconds": duration_ms / 1000
        }

        for phrase in phrases:
            speaker_id = f"Speaker_{phrase.get('speaker', 0)}"
            offset_ms = phrase.get("offsetInTicks", 0) // 10000  # ticks to ms
            duration_ms_p = phrase.get("durationInTicks", 0) // 10000
            # Phrases only carry a `locale` field when Language Identification
            # is enabled. Otherwise leave it as None (not displayed).
            locale = phrase.get("locale")
            # Use NBest[0] for best result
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

            if speaker_id not in organized["by_speaker"]:
                organized["by_speaker"][speaker_id] = []
            organized["by_speaker"][speaker_id].append(entry)

        # Sort by timestamp
        organized["full_transcript"].sort(key=lambda x: x["offset_ms"])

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

    def _save_results(self, results, phrases, output_file):
        """Save results to JSON or TXT"""
        file_ext = os.path.splitext(output_file)[1].lower()

        if file_ext == ".json":
            payload = {"organized": results, "raw_phrases": phrases}
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to: {output_file}")

        elif file_ext == ".txt":
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("BATCH TRANSCRIPTION WITH SPEAKER DIARIZATION (Multilingual)\n")
                f.write("=" * 80 + "\n\n")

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

    def transcribe(self, audio_file_path, output_file=None):
        """
        Full batch transcription workflow:
        1. Upload audio to blob storage
        2. Submit batch job
        3. Poll until done
        4. Fetch and organize results
        """
        print(f"Processing: {audio_file_path}")
        print(f"API: Batch Transcription (asynchronous REST)")
        print(f"Locale: {os.getenv('SPEECH_BATCH_LOCALE', 'en-US')}")

        # Step 1: Get audio URL (use pre-existing SAS URL or upload)
        audio_url = os.getenv('AUDIO_URL')
        if audio_url:
            print(f"Using pre-configured AUDIO_URL from .env")
        else:
            audio_url = self._upload_to_blob(audio_file_path)

        # Step 2: Submit job
        job_url = self._submit_job(audio_url)

        # Step 3: Poll until done
        print("\nWaiting for batch job to complete (this may take several minutes)...")
        start_time = time.time()
        job = self._poll_until_done(job_url)
        elapsed = time.time() - start_time
        print(f"Job completed in {elapsed:.0f}s")

        # Step 4: Fetch results
        phrases = self._fetch_results(job)
        results = self._organize_results(phrases)

        if output_file:
            self._save_results(results, phrases, output_file)

        return results


def main():
    AUDIO_FILE = os.getenv("AUDIO_FILE")
    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = ROOT / "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON = str(OUTPUT_DIR / f"batch_transcription_{TIMESTAMP}.json")
    OUTPUT_TXT = str(OUTPUT_DIR / f"batch_transcription_{TIMESTAMP}.txt")

    if not AUDIO_FILE:
        print("Error: AUDIO_FILE is not set in .env")
        return
    if not os.path.exists(AUDIO_FILE):
        print(f"Error: Audio file not found: {AUDIO_FILE}")
        return

    try:
        transcriber = BatchTranscriber()
        results = transcriber.transcribe(audio_file_path=AUDIO_FILE, output_file=OUTPUT_JSON)
        transcriber._save_results(results, [], OUTPUT_TXT)

        print("\n" + "=" * 80)
        print("TRANSCRIPTION SUMMARY")
        print("=" * 80)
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
        print("3. For local files, set AZURE_STORAGE_ACCOUNT + AZURE_STORAGE_CONTAINER in .env")
        print("   OR set AUDIO_URL in .env with a pre-existing blob SAS URL")
        print("4. Install: pip install azure-storage-blob")


if __name__ == "__main__":
    main()
