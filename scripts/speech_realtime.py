"""
speech_realtime.py
------------------
Speech-to-Text with Diarization and Speaker Identification
Transcribes audio files with speaker diarization using Azure Cognitive Services Speech SDK.
Audio conversion is handled by audio_utils.py.
"""

import os
import sys
import json
import time
from pathlib import Path
import azure.cognitiveservices.speech as speechsdk
from datetime import datetime, timedelta
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential

# Project root (one level above scripts/)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audio_utils import convert_to_wav

# Load environment variables from .env file
load_dotenv(ROOT / ".env")

class SpeechTranscriber:
    def __init__(self, subscription_key=None, region=None):
        """Init Speech config. Empty subscription_key → DefaultAzureCredential."""
        # Support both SPEECH_KEY (new) and AZURE_SPEECH_KEY (legacy)
        self.subscription_key = subscription_key or os.getenv('SPEECH_KEY') or os.getenv('AZURE_SPEECH_KEY')
        self.endpoint = os.getenv('ENDPOINT')
        self.region = region or os.getenv('AZURE_SPEECH_REGION', 'eastus2')

        # Use DefaultAzureCredential if no subscription key provided
        if not self.subscription_key:
            print("Using Azure DefaultAzureCredential for authentication...")
            credential = DefaultAzureCredential()
            # Get authorization token
            token = credential.get_token("https://cognitiveservices.azure.com/.default")
            
            # Create speech config with authorization token + endpoint (per MS Foundry docs)
            # Note: auth_token cannot be passed with endpoint at construction; set it after
            if self.endpoint:
                self.speech_config = speechsdk.SpeechConfig(endpoint=self.endpoint)
                self.speech_config.authorization_token = token.token
            else:
                self.speech_config = speechsdk.SpeechConfig(
                    auth_token=token.token,
                    region=self.region
                )
        else:
            # Use subscription key + endpoint (per MS Foundry docs)
            if self.endpoint:
                self.speech_config = speechsdk.SpeechConfig(
                    subscription=self.subscription_key,
                    endpoint=self.endpoint
                )
            else:
                self.speech_config = speechsdk.SpeechConfig(
                    subscription=self.subscription_key,
                    region=self.region
                )
    
    def transcribe(self, audio_file_path, language='en-US', output_file=None):
        """
        Transcribe audio file with speaker diarization.

        Args:
            audio_file_path: Path to the audio file
            language: BCP-47 locale (default: 'en-US')
            output_file: Optional output file path for results

        Returns:
            Dictionary containing transcription results with speaker information
        """
        print(f"Processing: {audio_file_path}")
        print(f"Language: {language}")
        
        # Convert to WAV if needed for better compatibility
        wav_file_path = convert_to_wav(audio_file_path)
        
        # Configure speech recognition
        self.speech_config.speech_recognition_language = language
        
        # Enable diarization (speaker separation)
        self.speech_config.set_property(
            property_id=speechsdk.PropertyId.SpeechServiceConnection_EnableAudioLogging,
            value='true'
        )
        
        # Request conversation transcription with speaker diarization
        self.speech_config.set_property(
            speechsdk.PropertyId.SpeechServiceResponse_DiarizeIntermediateResults,
            "true"
        )
        
        # Set output format to detailed
        self.speech_config.output_format = speechsdk.OutputFormat.Detailed
        
        # Create audio configuration with converted WAV file
        audio_config = speechsdk.audio.AudioConfig(filename=wav_file_path)
        
        # Create conversation transcriber
        conversation_transcriber = speechsdk.transcription.ConversationTranscriber(
            speech_config=self.speech_config,
            audio_config=audio_config
        )
        
        # Storage for results
        results = []
        all_results = []
        done = False
        
        def handle_final_result(evt):
            """Handle transcribed results with speaker information"""
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                result_data = {
                    'speaker_id': evt.result.speaker_id,
                    'text': evt.result.text,
                    'offset': evt.result.offset,
                    'duration': evt.result.duration,
                    'timestamp': str(timedelta(microseconds=evt.result.offset/10))
                }
                results.append(result_data)
                all_results.append(result_data)
                print(f"[Speaker {evt.result.speaker_id}] ({result_data['timestamp']}): {evt.result.text}")
        
        def handle_canceled(evt):
            """Handle cancellation"""
            print(f"Transcription canceled: {evt}")
            nonlocal done
            done = True
        
        def stop_cb(evt):
            """Callback that signals to stop continuous recognition"""
            print('Transcription completed')
            nonlocal done
            done = True
        
        # Connect callbacks
        conversation_transcriber.transcribed.connect(handle_final_result)
        conversation_transcriber.canceled.connect(handle_canceled)
        conversation_transcriber.session_stopped.connect(stop_cb)
        
        # Start transcription
        print("\nStarting transcription with diarization...")
        conversation_transcriber.start_transcribing_async().get()
        
        # Wait for completion
        while not done:
            time.sleep(0.5)
        
        conversation_transcriber.stop_transcribing_async().get()
        
        # Organize results by speaker
        transcription_results = self._organize_results(all_results)
        
        # Save to file if specified
        if output_file:
            self._save_results(transcription_results, output_file)
        
        return transcription_results
    
    def _organize_results(self, results):
        """Organize transcription results by speaker"""
        organized = {
            'full_transcript': [],
            'by_speaker': {},
            'statistics': {}
        }
        
        for result in results:
            speaker_id = result['speaker_id']
            
            # Add to full transcript
            organized['full_transcript'].append({
                'speaker': speaker_id,
                'timestamp': result['timestamp'],
                'text': result['text']
            })
            
            # Group by speaker
            if speaker_id not in organized['by_speaker']:
                organized['by_speaker'][speaker_id] = []
            
            organized['by_speaker'][speaker_id].append({
                'timestamp': result['timestamp'],
                'text': result['text'],
                'duration': result['duration']
            })
        
        # Calculate statistics
        for speaker_id, utterances in organized['by_speaker'].items():
            total_duration = sum(u['duration'] for u in utterances)
            total_words = sum(len(u['text'].split()) for u in utterances)
            
            organized['statistics'][speaker_id] = {
                'total_utterances': len(utterances),
                'total_duration_seconds': total_duration / 10000000,  # Convert to seconds
                'total_words': total_words
            }
        
        return organized
    
    def _save_results(self, results, output_file):
        """Save transcription results to file"""
        # Determine format based on file extension
        file_ext = os.path.splitext(output_file)[1].lower()
        
        if file_ext == '.json':
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to: {output_file}")
        
        elif file_ext == '.txt':
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("SPEECH TRANSCRIPTION WITH SPEAKER DIARIZATION\n")
                f.write("=" * 80 + "\n\n")
                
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
            
            print(f"\nResults saved to: {output_file}")
        
        else:
            print(f"Unsupported output format: {file_ext}. Use .json or .txt")


def main():
    """Main function to run the transcription"""
    
    # Configuration
    AUDIO_FILE = os.getenv("AUDIO_FILE")
    LANGUAGE = os.getenv("SPEECH_REALTIME_LOCALE", "en-US")  # BCP-47, e.g. en-US, zh-HK, zh-CN
    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = ROOT / "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON = str(OUTPUT_DIR / f"transcription_result_{TIMESTAMP}.json")
    OUTPUT_TXT = str(OUTPUT_DIR / f"transcription_result_{TIMESTAMP}.txt")
    
    # Check if audio file exists
    if not AUDIO_FILE:
        print("Error: AUDIO_FILE is not set in .env")
        return
    if not os.path.exists(AUDIO_FILE):
        print(f"Error: Audio file not found: {AUDIO_FILE}")
        return
    
    try:
        # Initialize transcriber
        transcriber = SpeechTranscriber()
        
        # Perform transcription with diarization
        results = transcriber.transcribe(
            audio_file_path=AUDIO_FILE,
            language=LANGUAGE,
            output_file=OUTPUT_JSON
        )
        
        # Also save as text
        transcriber._save_results(results, OUTPUT_TXT)
        
        # Print summary
        print("\n" + "=" * 80)
        print("TRANSCRIPTION SUMMARY")
        print("=" * 80)
        print(f"Total speakers detected: {len(results['by_speaker'])}")
        print(f"Total utterances: {len(results['full_transcript'])}")
        
        for speaker_id, stats in results['statistics'].items():
            print(f"\nSpeaker {speaker_id}:")
            print(f"  - Utterances: {stats['total_utterances']}")
            print(f"  - Duration: {stats['total_duration_seconds']:.2f} seconds")
            print(f"  - Words: {stats['total_words']}")
        
    except Exception as e:
        print(f"Error during transcription: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure AZURE_SPEECH_KEY environment variable is set")
        print("2. Ensure AZURE_SPEECH_REGION is correct (default: eastasia)")
        print("3. Check that the audio file format is supported (WAV, MP3, etc.)")
        print("4. Verify your Azure subscription has Speech Service enabled")


if __name__ == "__main__":
    main()
