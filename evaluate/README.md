# Evaluation — STT + Diarization Accuracy

Compares the `.txt` output from any of the 7 STT scripts in `../scripts/` against a hand-written **reference transcript** and produces accuracy metrics — optionally with an **AI-generated natural-language report** via Azure OpenAI.

No audio timestamps required. Works on English, Cantonese, Mandarin, and mixed-language transcripts.

---

## 1. Metrics

| Metric | What it measures | Lower / Higher is better |
|---|---|---|
| **CER** | Character Error Rate of the full transcript (insertions + deletions + substitutions) | Lower |
| **cpCER** | Concatenated minimum-Permutation CER — finds the best speaker-label mapping and computes weighted per-speaker CER. The standard no-timestamp diarization metric. | Lower |
| **Turn similarity** | Levenshtein ratio of speaker-turn order after the best mapping is applied. | Higher |
| **Speaker stats** | Reference vs hypothesis speaker count, turn count, best-found `{ref_label → hyp_label}` mapping. | — |

> **CER vs WER:** Character Error Rate is used because the same script needs to score Chinese (no word boundaries) and English transcripts consistently.

---

## 2. Setup

`jiwer` and `python-dotenv` are already pulled in by the root `requirements.txt`, so if you ran `pip install -r requirements.txt` at the project root you're ready — just add the two extras for the AI report:

```powershell
pip install jiwer python-dotenv          # required (metrics + env loading)
pip install openai azure-identity        # only needed for --ai-report
```

`jiwer` and `python-dotenv` are the only hard dependencies. `openai` + `azure-identity` are needed solely for `--ai-report`.

---

## 3. Create a reference transcript

The reference file is the **only** thing you write by hand. Convention: save it next to its `.wav` in `sample/` as `<audio-name>.reference.txt`.

This repo already ships two:

| Audio | Reference | Language | Speakers |
|---|---|---|---|
| `sample/katiesteve.wav` | `sample/katiesteve.reference.txt` | English | 2 |
| `sample/d2.wav` | `sample/d2.reference.txt` | Cantonese | 3 _(draft — verify by listening)_ |

**Format** (`[Speaker <id>]` tags only — the parser ignores everything else):

```text
[Speaker 1]
Good morning Steve.

[Speaker 2]
Good morning Katie.

[Speaker 1]
Have you tried the latest real-time diarization in Microsoft Speech Service?

[Speaker 2]
Not yet, I've been using the batch transcription with diarization.
```

- `<id>` can be any token — `1`, `A`, `Katie`. cpCER will figure out the best mapping to whatever labels each script produced (`Guest-1`, `Speaker_0`, etc.).
- Punctuation and whitespace are stripped before scoring, so transcribe naturally.
- For Chinese/Cantonese audio, write in Chinese characters.

---

## 4. Run

### Single hypothesis file
```powershell
python evaluate/evaluate.py `
    --ref sample/katiesteve.reference.txt `
    --hyp output/fast_transcription_20260531_175842.txt
```

### Batch — every `.txt` in `output/`
Best for shootouts: run all 7 scripts, then evaluate everything at once.
```powershell
python evaluate/evaluate.py `
    --ref sample/katiesteve.reference.txt `
    --hyp output/
```

### Save the JSON report
```powershell
python evaluate/evaluate.py `
    --ref sample/katiesteve.reference.txt `
    --hyp output/ `
    --out evaluate/report.json
```

### Plain Markdown report (no AOAI needed)
Deterministic Markdown export — opens with an **Executive Summary** (winner, key findings, recommendation) followed by the ranked table and per-file detail.
```powershell
python evaluate/evaluate.py `
    --ref sample/katiesteve.reference.txt `
    --hyp output/ `
    --md-out evaluate/report.md
```

### AI natural-language report ✨
Uses Azure OpenAI to write a narrative ranking, interpret the numbers, and recommend a script. Requires `evaluate/.env` (see §5).

```powershell
python evaluate/evaluate.py `
    --ref sample/katiesteve.reference.txt `
    --hyp output/ `
    --out evaluate/report.json `
    --md-out evaluate/report.md `
    --ai-report --ai-report-out evaluate/ai_report.md
```

`--ai-report` alone prints to stdout; `--ai-report-out <path>` also saves.

> ⚠️ Use **different filenames** for `--md-out` and `--ai-report-out` (e.g. `report.md` vs `ai_report.md`). They'll otherwise overwrite each other.

---

## 5. AI-report configuration

The AI report uses **Azure OpenAI chat completions** with `DefaultAzureCredential`.

Configuration lives in **`evaluate/.env`** (NOT the project-root `.env`) so the evaluation tool stays self-contained:

```powershell
cp evaluate/.env.example evaluate/.env
# then edit evaluate/.env and fill in your AOAI endpoint + chat deployment
```

Contents of `evaluate/.env`:
```dotenv
AZURE_OPENAI_ENDPOINT=https://<your-resource>.services.ai.azure.com/openai/v1/
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-5.4-mini       # any chat deployment name
# AZURE_OPENAI_API_KEY=                         # leave empty to use Entra ID
```

| Variable | Required | Notes |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT` | ✅ | Foundry v1 URL — must end with `/openai/v1/` (appended automatically if missing). |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | ✅ | **Deployment name** from Foundry — `gpt-5.4-mini`, `gpt-5.2-chat`, `gpt-4o-mini`, `o3-mini`, etc. **Not** `gpt-4o-transcribe-diarize` / `whisper-1`. |
| `AZURE_OPENAI_API_KEY` | optional | Empty → `DefaultAzureCredential` (recommended). |

**RBAC**: `Cognitive Services OpenAI User` on the Foundry resource.

**Reasoning models** (`o3-mini`, `o4-mini`, anything whose deployment name starts with `o` or contains `reasoning`) automatically skip the `temperature` parameter.

> `evaluate/.env` is already covered by the root `.gitignore` (which ignores `.env` at any depth) so your secrets won't be committed.

---

## 6. Reading the output

### Executive summary (top of every `--md-out` / `--ai-report-out` file)
```markdown
## Executive Summary

**Winner:** batch_transcription_20260601_112906.txt — cpCER **0.6%**, CER **0.6%**, turn similarity **100%** _(latency: async, minutes)_

### Key findings
- CER ranges from **0.6%** to **17.4%** across 7 transcripts
- 6 / 7 scripts correctly detected 2 speakers
- realtime_whisper_*.txt produced no diarization (CER-only)
- Quality gap winner→runner-up: **0.0 pts** CER

### Recommendation
Use `speech_batch_transcription.py` for highest accuracy when latency tolerates async jobs ...
```
Latency class is inferred from the filename prefix (`realtime_*` / `speech_realtime_*` → streaming; `fast_*` / `gpt4o_*` → sync seconds; `batch_*` / `whisper_batch_*` / `llm_speech_*` → async minutes).

### Per-file block
```
────────────────────────────────────────────────────────────
  File : fast_transcription_20260531_175842.txt
────────────────────────────────────────────────────────────
  CER             : 4.20%   (full transcript, no speaker split)
  cpCER           : 6.80%   (per-speaker, best label mapping)
  Turn similarity : 92.30%  (speaker-change sequence)

  Speakers — ref: 2  |  hyp: 2
  Turns    — ref: 12 |  hyp: 13
  Label mapping   : ref 1 → Speaker_0  |  ref 2 → Speaker_1
```

### Summary table (when comparing many files)
```
| Rank | File                                       |   CER |  cpCER |  Turn | Latency          |
|------|--------------------------------------------|-------|--------|-------|------------------|
|   1  | batch_transcription_20260601_112906.txt    |  0.6% |   0.6% | 100%  | async, minutes   |
|   2  | whisper_batch_20260601_000442.txt          |  0.6% |   N/A  |  N/A  | async, minutes   |
|   3  | fast_transcription_20260531_175842.txt     |  1.7% |   2.4% |  95%  | sync, seconds    |
|   …  | realtime_whisper_20260531_175611.txt       | 17.4% |   N/A  |  N/A  | streaming (live) |
```

Rows are sorted by **cpCER** (falling back to CER when cpCER is N/A). Pick the top row whose latency class matches your scenario.

### AI report (example)
```markdown
## Ranking
1. **batch_transcription_20260531_235725.txt** — best overall (cpCER 5.1%, 2/2 speakers).
2. **fast_transcription_20260531_175842.txt** — close second (cpCER 6.8%), but
   detected 1 extra turn likely due to a brief overlap...

## Recommendation
For this 2-speaker English audio, **`speech_batch_transcription.py`** wins on
accuracy. If sub-second latency matters, fall back to the Fast option — the
~2-point cpCER gap is acceptable for live-meeting scenarios.
```

---

## 7. Notes & limitations

- **Single-speaker hypotheses** (e.g. `gpt-4o-transcribe-diarize` when it returns a single `TRANSCRIPT` block, or `realtime_whisper` which has no diarization) are scored on CER only; cpCER degrades by design — that's expected.
- Reference files **must** use `[Speaker <id>]` tags exactly. Any other block at the bottom (e.g. a `Speaker 1: Katie` legend) is auto-skipped.
- The label-mapping search is `O(n!)` in speaker count — fine up to ~8 speakers, slow beyond.
- AI-report uses `temperature=0.2` for deterministic output.

---

## 8. Files in this folder

```
evaluate/
├── evaluate.py       # the script
├── .env.example      # template for AI-report config (copy to .env)
├── report.json       # auto-generated, latest --out
├── report.md         # auto-generated, latest --md-out (plain Markdown)
├── ai_report.md      # auto-generated, latest --ai-report-out (AI narrative)
└── README.md         # this file
```
