
"""foundry_gpt4o_transcribe_diarize.py
Speech-to-Text with Diarization using GPT-4o via Azure AI Foundry
This script transcribes audio files with speaker diarization using GPT-4o audio model.
Uses Azure OpenAI Python SDK with Entra ID (DefaultAzureCredential) authentication.
Ref: https://github.com/Arturo-Quiroga-MSFT/GPT-4o-Transcribe-Diarize
"""

import os
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any
from openai import AzureOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv

# Project root (one level above scripts/)
ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env file
load_dotenv(ROOT / ".env")

class FoundryGPT4oTranscriber:
    def __init__(self, endpoint=None, api_key=None):
        """
        Init via Azure OpenAI SDK. Falls back to DefaultAzureCredential when no API key.

        Env vars: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_VERSION, AZURE_OPENAI_DEPLOYMENT.
        """
        self.endpoint = (
            endpoint
            or os.getenv('AZURE_OPENAI_ENDPOINT')
            or os.getenv('FOUNDRY_ENDPOINT')
        )
        self.api_key = api_key or os.getenv('FOUNDRY_API_KEY')
        self.api_version = os.getenv('AZURE_OPENAI_API_VERSION', '2025-04-01-preview')
        self.deployment = os.getenv('AZURE_OPENAI_DEPLOYMENT', 'gpt-4o-transcribe-diarize')

        if not self.endpoint:
            raise ValueError(
                "Endpoint not set. Add AZURE_OPENAI_ENDPOINT to .env "
                "(e.g. https://<resource>.openai.azure.com/)"
            )

        if not self.api_key:
            # Use Entra ID token provider — matches reference implementation
            print("Using Azure DefaultAzureCredential (Entra ID) for authentication...")
            self._credential = DefaultAzureCredential()
            token_provider = get_bearer_token_provider(
                self._credential,
                "https://cognitiveservices.azure.com/.default"
            )
            self.client = AzureOpenAI(
                azure_ad_token_provider=token_provider,
                api_version=self.api_version,
                azure_endpoint=self.endpoint
            )
        else:
            self._credential = None
            print("Using API key for authentication...")
            self.client = AzureOpenAI(
                api_key=self.api_key,
                api_version=self.api_version,
                azure_endpoint=self.endpoint
            )

        print(f"✓ Azure OpenAI client configured: {self.endpoint}")

    def transcribe(
        self,
        audio_file_path: str,
        model: str = None,
        temperature: float = 0.0,
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transcribe with diarization. Language is always auto-detected by the API."""
        if not Path(audio_file_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_file_path}")

        if model is None:
            model = self.deployment

        print(f"Processing: {audio_file_path}")
        print(f"Model: {model}")
        print(f"API Version: {self.api_version}")
        print("\nCalling Azure OpenAI API...")

        start_time = datetime.now()

        with open(audio_file_path, 'rb') as audio_file:
            audio_bytes = audio_file.read()

        # Use requests directly to send multipart form with chunking_strategy
        # (openai SDK v2.x strips unknown multipart fields like chunking_strategy)
        import requests as _requests
        import json as _json

        url = f"{self.endpoint.rstrip('/')}/openai/deployments/{model}/audio/transcriptions?api-version={self.api_version}"

        # Rebuild auth via credential directly
        if self._credential:
            _token = self._credential.get_token("https://cognitiveservices.azure.com/.default")
            auth_headers = {"Authorization": f"Bearer {_token.token}"}
        else:
            auth_headers = {"api-key": self.api_key}

        # Detect MIME type from file extension
        ext = os.path.splitext(audio_file_path)[1].lower()
        mime_map = {'.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.m4a': 'audio/mp4', '.ogg': 'audio/ogg'}
        mime_type = mime_map.get(ext, 'audio/mpeg')

        files = {
            "file": (os.path.basename(audio_file_path), audio_bytes, mime_type),
        }
        data = {
            "model": model,
            "temperature": str(temperature),
            "response_format": "diarized_json",   # required for per-speaker segments
            "chunking_strategy": _json.dumps({"type": "server_vad"}),
            "diarization": _json.dumps({"min_speakers": 1}),
        }
        # Note: gpt-4o-transcribe-diarize auto-detects language; we deliberately
        # do NOT include `language` in the multipart body. The `language` argument
        # accepted by transcribe() is logged only — it's not forwarded to the API.

        resp = None
        for attempt in range(1, 4):
            resp = _requests.post(url, headers=auth_headers, files=files, data=data)
            if resp.status_code == 200:
                break
            elif resp.status_code == 500:
                # Surface the server's error body so we can see WHY it 500'd
                snippet = (resp.text or "")[:500].replace("\n", " ")
                print(f"  Attempt {attempt}/3 — HTTP 500: {snippet}")
                if attempt < 3:
                    print("  retrying in 10s...")
                    import time as _time
                    _time.sleep(10)
            else:
                break

        if resp.status_code != 200:
            raise RuntimeError(f"API request failed: {resp.status_code} - {resp.text}")

        raw = resp.json()
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"\n✓ Transcription completed in {elapsed:.2f}s")

        results = self._process_results(raw)
        results['_meta'] = {
            'duration_seconds': elapsed,
            'model': model,
            'api_version': self.api_version,
            'timestamp': start_time.isoformat()
        }

        if output_file:
            self._save_results(results, output_file)

        return results
    
    def _process_results(self, result):
        """Process and organize transcription results.

        With response_format='diarized_json' the API returns 'segments' each
        carrying a 'speaker' field. Falls back gracefully to flat text if the
        segments array is absent (e.g. older API versions or model variants).
        """
        full_text = result.get('text', '')
        segments = result.get('segments', [])

        organized = {
            'text': full_text,
            'language': result.get('language', 'auto-detected'),
            'duration': result.get('duration', 0),
            'segments': [],
            'by_speaker': {},
            'full_transcript': [],
            'statistics': {}
        }

        if segments:
            # Segments with speaker info available (future API versions)
            for segment in segments:
                speaker_id = segment.get('speaker', 'SPEAKER_1')
                text = segment.get('text', '').strip()
                start_time = segment.get('start', 0)
                end_time = segment.get('end', 0)
                timestamp = str(timedelta(seconds=start_time))

                segment_data = {
                    'speaker': speaker_id,
                    'text': text,
                    'start': start_time,
                    'end': end_time,
                    'timestamp': timestamp,
                    'duration': end_time - start_time
                }
                organized['segments'].append(segment_data)
                organized['full_transcript'].append({'speaker': speaker_id, 'timestamp': timestamp, 'text': text})

                if speaker_id not in organized['by_speaker']:
                    organized['by_speaker'][speaker_id] = []
                organized['by_speaker'][speaker_id].append({'timestamp': timestamp, 'text': text, 'duration': end_time - start_time})

            for speaker_id, utterances in organized['by_speaker'].items():
                total_duration = sum(u['duration'] for u in utterances)
                total_words = sum(len(u['text'].split()) for u in utterances)
                organized['statistics'][speaker_id] = {
                    'total_utterances': len(utterances),
                    'total_duration_seconds': round(total_duration, 2),
                    'total_words': total_words,
                    'total_characters': sum(len(u['text']) for u in utterances),
                    'average_utterance_duration': round(total_duration / len(utterances), 2) if utterances else 0
                }
        else:
            # Flat text fallback — should not occur with response_format='diarized_json'
            print("\n⚠ Note: no speaker segments in response (expected diarized_json).")
            print("  Saving as flat transcript. Check API version and model deployment.")
            organized['full_transcript'] = [{'speaker': 'TRANSCRIPT', 'timestamp': '0:00:00', 'text': full_text}]
            organized['by_speaker'] = {'TRANSCRIPT': [{'timestamp': '0:00:00', 'text': full_text, 'duration': 0}]}
            organized['statistics'] = {'TRANSCRIPT': {
                'total_utterances': 1,
                'total_duration_seconds': 0,
                'total_words': len(full_text.split()),
                'total_characters': len(full_text),
                'average_utterance_duration': 0
            }}

        return organized
    
    def _save_results(self, results, output_file):
        """Save transcription results to file"""
        file_ext = os.path.splitext(output_file)[1].lower()
        
        if file_ext == '.json':
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to: {output_file}")
        
        elif file_ext == '.txt':
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("GPT-4o SPEECH TRANSCRIPTION WITH SPEAKER DIARIZATION\n")
                f.write("=" * 80 + "\n\n")
                
                # Write metadata
                f.write(f"Language: {results['language']}\n")
                f.write(f"Duration: {results['duration']:.2f} seconds\n")
                f.write(f"Total Speakers: {len(results['by_speaker'])}\n")
                f.write("\n")
                
                # Write full transcript
                f.write("FULL TRANSCRIPT:\n")
                f.write("-" * 80 + "\n")
                for item in results['full_transcript']:
                    f.write(f"[Speaker {item['speaker']}] ({item['timestamp']})\n")
                    f.write(f"{item['text']}\n\n")
                
                # Write speaker statistics
                f.write("\n" + "=" * 80 + "\n")
                f.write("SPEAKER STATISTICS:\n")
                f.write("-" * 80 + "\n")
                for speaker_id, stats in results['statistics'].items():
                    f.write(f"\nSpeaker {speaker_id}:\n")
                    f.write(f"  - Utterances: {stats['total_utterances']}\n")
                    f.write(f"  - Duration: {stats['total_duration_seconds']:.2f} seconds\n")
                    f.write(f"  - Words: {stats['total_words']}\n")
                    f.write(f"  - Characters: {stats['total_characters']}\n")
                    f.write(f"  - Avg Utterance Duration: {stats['average_utterance_duration']:.2f} seconds\n")
                
                # Write full text
                f.write("\n" + "=" * 80 + "\n")
                f.write("FULL TEXT (NO SPEAKER LABELS):\n")
                f.write("-" * 80 + "\n")
                f.write(results['text'])
            
            print(f"\nResults saved to: {output_file}")
        
        else:
            print(f"Unsupported output format: {file_ext}. Use .json or .txt")


def main():
    """Main function to run the transcription"""

    # GPT-4o transcribe-diarize always auto-detects language — no locale knob.
    AUDIO_FILE = os.getenv("AUDIO_FILE")
    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = ROOT / "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON = str(OUTPUT_DIR / f"transcription_gpt4o_result_{TIMESTAMP}.json")
    OUTPUT_TXT = str(OUTPUT_DIR / f"transcription_gpt4o_result_{TIMESTAMP}.txt")

    # Check if audio file exists
    if not AUDIO_FILE:
        print("Error: AUDIO_FILE is not set in .env")
        return
    if not os.path.exists(AUDIO_FILE):
        print(f"Error: Audio file not found: {AUDIO_FILE}")
        return

    try:
        # Initialize transcriber — endpoint resolved from AZURE_OPENAI_ENDPOINT in .env
        transcriber = FoundryGPT4oTranscriber()

        # Perform transcription with diarization
        results = transcriber.transcribe(
            audio_file_path=AUDIO_FILE,
            output_file=OUTPUT_JSON
        )
        
        # Also save as text
        transcriber._save_results(results, OUTPUT_TXT)
        
        # Print summary
        print("\n" + "=" * 80)
        print("TRANSCRIPTION SUMMARY")
        print("=" * 80)
        print(f"Model: {transcriber.deployment}")
        print(f"Language: {results['language']}")
        print(f"Duration: {results['duration']:.2f} seconds")
        print(f"Total speakers detected: {len(results['by_speaker'])}")
        print(f"Total utterances: {len(results['full_transcript'])}")
        
        for speaker_id, stats in results['statistics'].items():
            print(f"\nSpeaker {speaker_id}:")
            print(f"  - Utterances: {stats['total_utterances']}")
            print(f"  - Duration: {stats['total_duration_seconds']:.2f} seconds")
            print(f"  - Words: {stats['total_words']}")
            print(f"  - Avg Utterance Duration: {stats['average_utterance_duration']:.2f} seconds")
        
        print("\n" + "=" * 80)
        print("PREVIEW:")
        print("-" * 80)
        for item in results['full_transcript'][:5]:  # Show first 5 utterances
            print(f"[Speaker {item['speaker']}] {item['text']}")
        if len(results['full_transcript']) > 5:
            print(f"\n... and {len(results['full_transcript']) - 5} more utterances")
        
    except Exception as e:
        print(f"Error during transcription: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure FOUNDRY_API_KEY environment variable is set")
        print("2. Verify the Foundry endpoint URL is correct")
        print("3. Check that the audio file format is supported")
        print("4. Ensure your Foundry project has GPT-4o audio model deployed")
        print("5. Verify API key has permissions to access the project")


if __name__ == "__main__":
    main()
