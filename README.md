# Azure Speech-to-Text with Diarization

A collection of Python scripts that transcribe audio with **speaker diarization** using every Azure STT option currently available — Azure Speech Service (SDK + REST) and Azure OpenAI (GPT-4o / Realtime Whisper). All scripts use **DefaultAzureCredential** (keyless), read configuration from a single `.env`, and write timestamped JSON + TXT results to `output/`.

---

## 1. Quick Start (5 minutes)

```powershell
# 1) Clone & enter the repo
git clone <this-repo-url>
cd azure-stt-with-diarization

# 2) Install Python deps (Python 3.10+ recommended)
pip install -r requirements.txt

# 3) Install ffmpeg (needed by pydub for MP3/M4A/FLAC decoding)
#    Windows : winget install Gyan.FFmpeg
#    macOS   : brew install ffmpeg
#    Linux   : sudo apt install ffmpeg

# 4) Sign in with Azure CLI (keyless auth via DefaultAzureCredential)
az login

# 5) Copy the env template and fill in your Azure resource endpoints
cp .env.example .env
#  → edit .env: paste your ENDPOINT / AZURE_OPENAI_ENDPOINT / etc.

# 6) Run any script — the audio file is taken from AUDIO_FILE in .env
python scripts/speech_fast_transcription.py
```

The sample audio shipped in `sample/katiesteve.wav` (Microsoft public demo) is set as the default `AUDIO_FILE`, so step 6 works immediately after step 5.

---

## 2. Available Scripts

All 7 known options across **Azure Speech Service** and **Azure OpenAI**, ordered from lowest to highest latency.

| # | Option | Script | Mode | Latency | Speaker Labels | Best For |
|---|--------|--------|------|---------|----------------|----------|
| 1 | Speech SDK — `ConversationTranscriber` | [`speech_realtime.py`](scripts/speech_realtime.py) | Real-time streaming | Lowest | `Guest-1…N` | Live meetings, Teams-like scenarios |
| 2 | Speech REST — Fast Transcription | [`speech_fast_transcription.py`](scripts/speech_fast_transcription.py) | Sync (file-based) | Seconds | `Speaker_0…N` | Quick meeting notes, pre-recorded files ≤ 200 MB |
| 3 | Azure OpenAI — `gpt-4o-transcribe-diarize` | [`foundry_gpt4o_transcribe_diarize.py`](scripts/foundry_gpt4o_transcribe_diarize.py) | Sync (file-based) | Seconds | `Speaker N` | High-accuracy mixed-language audio (Cantonese/Mandarin/English) |
| 4 | Azure OpenAI — Realtime Whisper | [`foundry_gpt_realtime_whisper.py`](scripts/foundry_gpt_realtime_whisper.py) | WebSocket streaming | Near real-time | ❌ **None** — utterance segments only (no speaker identity) | Streaming Whisper transcription only; **not** for "who said what" |
| 5 | Speech REST — Batch Transcription | [`speech_batch_transcription.py`](scripts/speech_batch_transcription.py) | Async (URL-based) | Minutes | `Speaker_1…N` | Long files, bulk processing |
| 6 | Speech REST — Batch + Whisper model | [`speech_whisper_batch.py`](scripts/speech_whisper_batch.py) | Async (URL-based) | Minutes | `Speaker_1…N` | Whisper accuracy + diarization + word-timestamps at scale |
| 7 | Speech Service — LLM Speech *(preview)* | [`speech_llm_batch.py`](scripts/speech_llm_batch.py) | Async (URL-based) | Minutes | `Speaker_1…N` | Call analytics, GPT-based semantic quality |

> **Quick mental model**
> - Real-time vs file-based: option 1 streams live audio; options 2–7 process pre-recorded files
> - Neural vs Whisper: options 1–3, 5 use Microsoft Neural; options 4, 6 use Whisper (better on noisy / accented / mixed-language audio)
> - Azure Speech vs Azure OpenAI: Speech Service offers richer diarization controls; OpenAI models offer higher accuracy for mixed languages
> - **True diarization** (named speaker labels): options 1, 2, 3, 5, 6, 7 ✅ — option 4 ❌ (utterance segments only, no speaker identity)

---

## 3. Configuration (`.env`)

`.env.example` is the source of truth. Copy it to `.env` and fill in the values for the scripts you intend to run — **you only need keys for the scripts you actually use**.

### Required for every script

| Variable | Example | Notes |
|----------|---------|-------|
| `AUDIO_FILE` | `sample/katiesteve.wav` | Input audio. Relative or absolute path. `sample/d2.wav` is a Cantonese sample from https://github.com/fcbond/hkcancor. |
| `SPEECH_KEY` | *(leave blank)* | Empty = use `DefaultAzureCredential` (recommended). |

### Per-script endpoints

| Script | Required `.env` keys |
|--------|---------------------|
| `speech_realtime.py` | `ENDPOINT` |
| `speech_fast_transcription.py` | `ENDPOINT` |
| `speech_batch_transcription.py` | `ENDPOINT`, plus `AUDIO_URL` **OR** (`AZURE_STORAGE_ACCOUNT` + `AZURE_STORAGE_CONTAINER` + `AZURE_STORAGE_KEY`) |
| `speech_whisper_batch.py` | `SPEECH_WHISPER_ENDPOINT` (optional override), `SPEECH_WHISPER_MODEL_URL` (optional — falls back to default Neural) |
| `speech_llm_batch.py` | `SPEECH_LLM_ENDPOINT` (optional — inherits `ENDPOINT`), `SPEECH_LLM_PROMPT` (optional pipe-separated style hints). No model URL needed; the service auto-selects the multimodal LLM. |
| `foundry_gpt4o_transcribe_diarize.py` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` |
| `foundry_gpt_realtime_whisper.py` | `AZURE_REALTIME_ENDPOINT`, `AZURE_REALTIME_DEPLOYMENT` |

### Per-script language / locale

Each script reads its own locale variable from `.env` so you can configure them independently. Defaults shown below.

```dotenv
SPEECH_REALTIME_LOCALE=en-US      # BCP-47, single locale
SPEECH_FAST_LOCALES=en-US         # BCP-47 list, comma-separated; >1 enables Language ID
SPEECH_BATCH_LOCALE=en-US         # BCP-47, single primary locale
SPEECH_WHISPER_LOCALE=en-US       # BCP-47, single locale
# speech_llm_batch.py does NOT accept a locale (LLM Speech auto-detects).
# Use SPEECH_LLM_PROMPT to steer language/style instead, e.g.:
#   SPEECH_LLM_PROMPT=Output must be in lexical format.
# foundry_gpt4o_transcribe_diarize.py always auto-detects — no locale knob.
GPT_REALTIME_LANGUAGE=en          # Whisper code (en, zh, yue=Cantonese, ja, ...); empty = auto-detect
```

> Only `speech_fast_transcription.py` accepts **multiple** locales (Language Identification across candidates). The other Speech REST scripts use a single primary locale because Azure's Language ID disables diarization.

### Example: Cantonese setup

Uncomment / change in `.env`:

```dotenv
SPEECH_REALTIME_LOCALE=zh-HK
SPEECH_FAST_LOCALES=zh-HK
SPEECH_BATCH_LOCALE=zh-HK
SPEECH_WHISPER_LOCALE=zh-HK
SPEECH_LLM_PROMPT=Transcribe Hong Kong Cantonese conversation.
GPT_REALTIME_LANGUAGE=yue
```

---

## 4. Authentication

All scripts use **`DefaultAzureCredential`** — leave `SPEECH_KEY` blank.

| Method | When it's used |
|--------|----------------|
| Azure CLI (`az login`) | Local development |
| Managed Identity | Azure VMs, App Service, Container Apps |
| VS Code Azure extension | VS Code |
| Service Principal env vars | CI/CD pipelines |

**Required RBAC roles** (assign on the target resource or Foundry project, then wait ~1–2 min for propagation):

| Script(s) | Resource type | Token scope | Role to assign |
|-----------|---------------|-------------|----------------|
| `speech_*.py` (1, 2, 5, 6, 7) | Azure AI Speech (`*.cognitiveservices.azure.com`) | `https://cognitiveservices.azure.com/.default` | **Cognitive Services Speech User** |
| `foundry_gpt4o_transcribe_diarize.py` (3) | Azure OpenAI / Azure AI multi-service (`*.cognitiveservices.azure.com`) | `https://cognitiveservices.azure.com/.default` | **Cognitive Services OpenAI User** |
| `foundry_gpt_realtime_whisper.py` (4) | Microsoft Foundry project (`*.services.ai.azure.com`) | `https://ai.azure.com/.default` | **Azure AI User** on the Foundry project (project-level RBAC, *not* the underlying AOAI resource) |

> Assign via Azure portal → *Access control (IAM)* → *Add role assignment* on the resource (or Foundry project) itself.

---

## 5. Outputs

All scripts write to `output/` with timestamped filenames in both JSON and TXT formats:

| Script | Output file pattern |
|--------|--------------------|
| `speech_realtime.py` | `transcription_result_<TS>.{json,txt}` |
| `speech_fast_transcription.py` | `fast_transcription_<TS>.{json,txt}` |
| `speech_batch_transcription.py` | `batch_transcription_<TS>.{json,txt}` |
| `speech_whisper_batch.py` | `whisper_batch_<TS>.{json,txt}` |
| `speech_llm_batch.py` | `llm_speech_batch_<TS>.{json,txt}` |
| `foundry_gpt4o_transcribe_diarize.py` | `transcription_gpt4o_result_<TS>.{json,txt}` |
| `foundry_gpt_realtime_whisper.py` | `realtime_whisper_<TS>.{json,txt}` |

`<TS>` = `YYYYMMDD_HHMMSS`.

---

## 6. Project Structure

```
azure-stt-with-diarization/
├── scripts/
│   ├── audio_utils.py                      # Shared audio conversion (WAV 16kHz, PCM16 24kHz)
│   ├── speech_realtime.py                  # 1. Speech SDK — ConversationTranscriber
│   ├── speech_fast_transcription.py        # 2. Speech REST — Fast Transcription
│   ├── foundry_gpt4o_transcribe_diarize.py # 3. Azure OpenAI — gpt-4o-transcribe-diarize
│   ├── foundry_gpt_realtime_whisper.py     # 4. Azure OpenAI — Realtime Whisper
│   ├── speech_batch_transcription.py       # 5. Speech REST — Batch Transcription
│   ├── speech_whisper_batch.py             # 6. Speech REST — Batch + Whisper model
│   └── speech_llm_batch.py                 # 7. Speech REST — Batch + LLM (Foundry multimodal)
├── sample/                                 # Reference audio + transcripts
│   ├── katiesteve.wav                      # Microsoft public sample (2-speaker English)
│   ├── katiesteve.reference.txt            # Transcript for katiesteve.wav
│   ├── d2.wav                              # Cantonese sample (from hkcancor)
│   └── d2.reference.txt                    # Transcript for d2.wav
├── evaluate/                               # CER / cpCER / turn-similarity scoring + AI analyst brief
│   ├── evaluate.py                         # CLI: --md-out (plain) | --ai-report (Azure OpenAI)
│   ├── .env.example                        # AOAI config for --ai-report (Foundry v1)
│   └── README.md                           # Metrics + usage + reference-format guide
├── output/                                 # Timestamped JSON + TXT from each script
├── .env.example                            # Template — copy to .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 7. Evaluate accuracy across scripts

The `evaluate/` folder ships a self-contained tool that scores any `output/*.txt` against a hand-written reference and produces three artifact types:

| Flag | Output | Needs AOAI? | Use case |
|---|---|---|---|
| `--out report.json` | Machine-readable metrics | ❌ | CI / dashboards |
| `--md-out report.md` | Deterministic Markdown (executive summary + ranked table + per-file detail) | ❌ | PR reviews, regression diffs |
| `--ai-report --ai-report-out ai_report.md` | LLM-generated analyst brief (TL;DR, evidence-based interpretation, scenario picks, caveats) | ✅ | Choosing which script to ship |

**Metrics:** CER, **cpCER** (concatenated minimum-Permutation CER — the standard no-timestamp diarization metric), and **turn similarity** (Levenshtein on speaker-turn order after the best `{ref→hyp}` label mapping is found).

Quick run — score all 7 scripts at once against the shipped reference:

```powershell
# 1) Run every script in scripts/ to populate output/
python scripts/speech_realtime.py
python scripts/speech_fast_transcription.py
python scripts/speech_batch_transcription.py
python scripts/speech_whisper_batch.py
python scripts/speech_llm_batch.py
python scripts/foundry_gpt4o_transcribe_diarize.py
python scripts/foundry_gpt_realtime_whisper.py

# 2) Score everything
python evaluate/evaluate.py `
    --ref sample/<reference transcript>.txt `
    --hyp output/ `
    --md-out evaluate/report.md `
    --ai-report --ai-report-out evaluate/ai_report.md
```

The AI report uses a **Foundry v1** chat-completions endpoint configured separately in `evaluate/.env` (NOT the root `.env`) so the evaluation tool stays self-contained. See [`evaluate/README.md`](evaluate/README.md) for setup, metric definitions, reference-file format, and RBAC.

---

## 8. Supported Audio Formats

MP3, WAV, M4A, FLAC, OGG, WebM — anything `ffmpeg` can decode.

- `speech_realtime.py` & Speech REST scripts auto-convert to **16 kHz mono WAV**
- `foundry_gpt_realtime_whisper.py` auto-converts to **PCM16 24 kHz mono**

---

## 9. Troubleshooting

| Error | Likely cause | Fix |
|-------|--------------|-----|
| `401 Unauthorized` | Not logged in / wrong token scope | `az login`; verify RBAC role on the resource |
| `404 Not Found` | Wrong endpoint or deployment name | Verify `ENDPOINT` / `AZURE_OPENAI_ENDPOINT` / deployment name in `.env` |
| `500 Server Error` (GPT-4o) | Transient Azure OpenAI worker failure (`type: server_error`, `param: null`) — *not* a bad request | Script retries 3× with 10 s backoff; usually succeeds on attempt 2. Increase retries if you see this often. |
| `input_audio_buffer_commit_empty` (Realtime) | Manual commit after server VAD already flushed | Already fixed — server VAD auto-commits |
| `ModuleNotFoundError` | Missing dependency | `pip install -r requirements.txt` |
| `ffmpeg not found` | pydub can't decode MP3 | Install ffmpeg and add to `PATH` |
| WebSocket connection refused | Wrong WSS URL or firewall | Verify `AZURE_REALTIME_ENDPOINT`; ensure port 443 is open |
| Batch job stays "Running" | URL not reachable by Azure | Use a SAS URL or public URL; private blobs need read-permission SAS |

---

## 10. Diarization Gotchas

Three non-obvious behaviours that silently break diarization on the Azure Speech REST APIs — worth knowing if you customize or extend these scripts:

1. **Stereo audio + Fast vs Batch API have *opposite* semantics for `channels`.**
   - **Fast API**: setting `channels: [0, 1]` *merges* both channels into a single diarized stream.
   - **Batch API**: setting `channels: [0, 1]` *splits* the audio into two tracks and **disables** diarization. Omit the field entirely for diarization to work.
2. **Language Identification (LID) disables diarization.** Passing `languageIdentification: { candidateLocales: [...] }` makes the API ignore `diarizationEnabled`. Use a single fixed locale if you need named speakers.
3. **Diarization schema:** the older `diarization: { speakers: { minCount, maxCount } }` shape is silently dropped by the 2024-11-15 service. Use the flat shape: `diarization: { enabled: true, maxSpeakers: N }`.

---

## 11. Resources

- [Azure Speech Service docs](https://learn.microsoft.com/azure/ai-services/speech-service/)
- [Fast Transcription API](https://learn.microsoft.com/azure/ai-services/speech-service/fast-transcription-create)
- [Batch Transcription API](https://learn.microsoft.com/azure/ai-services/speech-service/batch-transcription-create)
- [Azure OpenAI `gpt-4o-transcribe`](https://devblogs.microsoft.com/foundry/get-started-azure-openai-advanced-audio-models/)
- [Azure OpenAI Realtime API](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/realtime-audio)
- [Azure Speech Whisper model](https://learn.microsoft.com/azure/ai-services/speech-service/whisper-overview)
