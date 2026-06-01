"""
evaluate.py — score STT + diarization output against a reference transcript.

Metrics:
  - CER             : character error rate over the full transcript
  - cpCER           : per-speaker CER under the best label mapping
                      (standard no-timestamp diarization metric)
  - turn_similarity : Levenshtein ratio on speaker-turn order

Usage:
    python evaluate/evaluate.py --ref sample/katiesteve.reference.txt --hyp output/
    python evaluate/evaluate.py --ref <ref> --hyp <file_or_dir> [--out report.json] \
        [--md-out report.md] [--ai-report --ai-report-out ai_report.md]

See evaluate/README.md for reference-file format and AI-report config.
Requires: jiwer (always), openai + azure-identity (only for --ai-report).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import permutations
from pathlib import Path
from typing import Any

try:
    from jiwer import cer as jiwer_cer
except ImportError:
    print("ERROR: jiwer is required.  Run:  pip install jiwer", file=sys.stderr)
    sys.exit(1)

# Load evaluate/.env (sibling of this file) for --ai-report config.
# Kept separate from the project-root .env so this tool is self-contained.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

# Punctuation / whitespace that should not affect scoring
_STRIP_RE = re.compile(r"[，。？！、：；\u201c\u201d\u2018\u2019【】「」『』（）《》〈〉…—\-\s]")


def _clean(text: str) -> str:
    """Remove punctuation and whitespace; keep Chinese chars + ASCII."""
    return _STRIP_RE.sub("", text)


# ---------------------------------------------------------------------------
# Parsers — handle the reference format and every script's output format
# ---------------------------------------------------------------------------

# Reference:        "[Speaker 1]\ntext"
_REF_TAG_RE = re.compile(r"^\[Speaker\s+(\w+)\]$")

# Script output:    "[Speaker Guest-1] (0:00:01.020)\ntext"  or  "[Speaker_0] ..."
_HYP_TAG_RE = re.compile(r"^\[Speaker[_ ]([^\]]+)\]")

# Realtime Whisper: "[segment N] text" — no diarization; bucket as 1 speaker.
_SEGMENT_TAG_RE = re.compile(r"^\[segment\s+\d+\]\s*(.*)$", re.IGNORECASE)

# Header separator lines
_SEP_RE = re.compile(r"^={10,}|^-{10,}")

# Footer markers — everything after these is stats, not transcript.
_FOOTER_RE = re.compile(
    r"^(SPEAKER\s+STATISTICS|SPEAKER\s+STATS|TRANSCRIPTION\s+SUMMARY|"
    r"DIARIZATION\s+SUMMARY)\s*:?\s*$",
    re.IGNORECASE,
)

# Per-line noise that can appear before the footer
_META_RE = re.compile(
    r"^("
    r"FULL\s+TRANSCRIPT|"
    r"Duration|Language|Locale|Audio duration|Total speakers|Total utterances|"
    r"Speaker[_ ]?\w+\s*:|"
    r"-\s*(Utterances|Duration|Words|Characters|Languages|Avg)|"
    r"PREVIEW|File name|Task|Prompt"
    r")",
    re.IGNORECASE,
)


def _parse_file(path: Path) -> dict[str, str]:
    """Return {speaker_label: concatenated_clean_text}. Stops at footer markers."""
    speakers: dict[str, list[str]] = defaultdict(list)
    current: str | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()

        if _FOOTER_RE.match(line):
            break
        if not line or _SEP_RE.match(line):
            continue

        # Reference tag: "[Speaker 1]"
        m = _REF_TAG_RE.match(line)
        if m:
            current = m.group(1)
            continue

        # Hypothesis tag: "[Speaker Guest-1] (timestamp) [locale] text"
        m = _HYP_TAG_RE.match(line)
        if m:
            current = m.group(1).strip()
            after_tag = _HYP_TAG_RE.sub("", line).strip()
            after_tag = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", after_tag).strip()
            if after_tag:
                speakers[current].append(_clean(after_tag))
            continue

        # Realtime Whisper: collapse all segments into a single speaker bucket
        m = _SEGMENT_TAG_RE.match(line)
        if m:
            current = "TRANSCRIPT"
            after_tag = m.group(1).strip()
            if after_tag:
                speakers[current].append(_clean(after_tag))
            continue

        if _META_RE.match(line):
            continue

        if current is not None and line:
            speakers[current].append(_clean(line))

    return {k: "".join(v) for k, v in speakers.items() if "".join(v)}


def _full_text(speaker_map: dict[str, str]) -> str:
    return "".join(speaker_map.values())


def _turn_sequence(path: Path) -> list[str]:
    """Return the ordered list of speaker labels as they appear (turn order)."""
    turns: list[str] = []
    current: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if _FOOTER_RE.match(line):
            break
        if not line:
            continue
        m = _REF_TAG_RE.match(line) or _HYP_TAG_RE.match(line)
        if m:
            label = m.group(1).strip()
            if label != current:
                turns.append(label)
                current = label
            continue
        # Realtime Whisper segments → single TRANSCRIPT bucket
        if _SEGMENT_TAG_RE.match(line):
            if current != "TRANSCRIPT":
                turns.append("TRANSCRIPT")
                current = "TRANSCRIPT"
    return turns


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _cer(ref: str, hyp: str) -> float:
    """Character error rate; returns 1.0 when both strings are empty."""
    if not ref and not hyp:
        return 0.0
    if not ref:
        return 1.0
    return float(jiwer_cer(ref, hyp))


def _full_cer(ref_map: dict[str, str], hyp_map: dict[str, str]) -> float:
    ref_text = _full_text(ref_map)
    hyp_text = _full_text(hyp_map)
    return _cer(ref_text, hyp_text)


def _cp_cer(
    ref_map: dict[str, str], hyp_map: dict[str, str]
) -> tuple[float, dict[str, str]]:
    """
    Concatenated minimum-Permutation CER: try every {ref→hyp} label assignment,
    return the one with the lowest weighted CER plus the mapping it used.
    Single-speaker hypotheses (no diarization) map every ref speaker to it.
    """
    ref_labels = sorted(ref_map)
    hyp_labels = sorted(hyp_map)
    total_ref_chars = sum(len(v) for v in ref_map.values()) or 1

    # No diarization: map every reference speaker to the single hyp bucket.
    if len(hyp_labels) == 1:
        sole = hyp_labels[0]
        hyp_full = hyp_map[sole]
        weighted = sum(
            _cer(ref_map[r], hyp_full) * len(ref_map[r]) for r in ref_labels
        ) / total_ref_chars
        return weighted, {r: sole for r in ref_labels}

    best_cer = float("inf")
    best_mapping: dict[str, str] = {}
    # Pad with "" so we can still permute when hyp has fewer speakers than ref.
    hyp_pool = hyp_labels + [""] * max(0, len(ref_labels) - len(hyp_labels))

    for perm in permutations(hyp_pool, len(ref_labels)):
        mapping = dict(zip(ref_labels, perm))
        weighted = sum(
            _cer(ref_map[r], hyp_map.get(mapping[r], "")) * len(ref_map[r])
            for r in ref_labels
        ) / total_ref_chars
        if weighted < best_cer:
            best_cer = weighted
            best_mapping = mapping

    return best_cer, best_mapping


def _turn_similarity(ref_turns: list[str], hyp_turns: list[str],
                     mapping: dict[str, str]) -> float:
    """Map hyp labels back via the cpCER mapping, then return sequence similarity."""
    inv = {v: k for k, v in mapping.items()}
    mapped = [inv.get(t, t) for t in hyp_turns]
    return SequenceMatcher(None, ref_turns, mapped).ratio()


# ---------------------------------------------------------------------------
# Per-file evaluation
# ---------------------------------------------------------------------------

def evaluate_file(ref_path: Path, hyp_path: Path) -> dict[str, Any]:
    ref_map = _parse_file(ref_path)
    hyp_map = _parse_file(hyp_path)

    full_cer = _full_cer(ref_map, hyp_map)
    cp_cer_score, best_mapping = _cp_cer(ref_map, hyp_map)

    ref_turns = _turn_sequence(ref_path)
    hyp_turns = _turn_sequence(hyp_path)
    turn_sim = _turn_similarity(ref_turns, hyp_turns, best_mapping)

    return {
        "hypothesis_file": hyp_path.name,
        "metrics": {
            "CER":             round(full_cer, 4),
            "cpCER":           round(cp_cer_score, 4),
            "turn_similarity": round(turn_sim, 4),
        },
        "speaker_info": {
            "ref_speaker_count":  len(ref_map),
            "hyp_speaker_count":  len(hyp_map),
            "ref_turn_count":     len(ref_turns),
            "hyp_turn_count":     len(hyp_turns),
            "best_label_mapping": best_mapping,   # {ref_label: hyp_label}
        },
    }


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def _print_result(result: dict[str, Any]) -> None:
    m = result["metrics"]
    s = result["speaker_info"]
    print(f"\n{'─' * 60}")
    print(f"  File : {result['hypothesis_file']}")
    print(f"{'─' * 60}")
    print(f"  CER             : {m['CER']:.2%}   (full transcript, no speaker split)")
    print(f"  cpCER           : {m['cpCER']:.2%}   (per-speaker, best label mapping)")
    print(f"  Turn similarity : {m['turn_similarity']:.2%}  (speaker-change sequence)")
    print()
    print(f"  Speakers — ref: {s['ref_speaker_count']}  |  hyp: {s['hyp_speaker_count']}")
    print(f"  Turns    — ref: {s['ref_turn_count']}  |  hyp: {s['hyp_turn_count']}")
    mapping_str = "  |  ".join(
        f"ref {r} → {h or '(missing)'}"
        for r, h in sorted(s["best_label_mapping"].items())
    )
    print(f"  Label mapping   : {mapping_str}")


# ---------------------------------------------------------------------------
# AI-generated natural-language report (optional)
# ---------------------------------------------------------------------------

_AI_SYSTEM_PROMPT = """You are a senior speech-to-text evaluation analyst writing
a decision-oriented brief for an engineering team that must pick one STT
option to ship. The user already has a plain metrics report; YOUR job is to
deliver the things a number-crunching report cannot: WHY some files lose,
WHAT the trade-offs cost, and WHICH option to pick for each realistic
scenario.

You will receive JSON with: aggregate metrics, per-file metrics + latency_class,
a short `transcript_excerpt` per file, and a `reference_excerpt`. USE all of them.

Do NOT restate the metrics table — the user already has it. Do NOT produce a
per-file block for every file. Be selective.

Produce Markdown with EXACTLY these sections, in order:

# STT Evaluation — Analyst Brief

- **Reference:** `<ref_path>`
- **Files evaluated:** <N>  |  **Reference speakers:** <K>  |  **Generated:** <ISO>

## TL;DR
One short paragraph (≤ 60 words). Name the winner, name the budget pick,
name the live-streaming pick, and the gap between them.

## What the numbers actually mean
One short bullet **per hypothesis file** (so N bullets total). Translate that
file's metric profile into an engineering implication (UX impact, downstream
risk, when it's still acceptable). Reference the filename in backticks at the
start of each bullet. Group tied files into a single bullet only if their
metrics are within 0.2 percentage points across the board.

## Where each option breaks (transcript evidence)
For the **2–3 most interesting files** (typically: winner, biggest loser,
and one mid-tier with a notable quirk), quote a short excerpt from the
`transcript_excerpt` and compare it to the `reference_excerpt`. Point at
concrete error patterns: dropped punctuation, mis-spelled proper nouns,
repeated tokens, hallucinated phrases, casing habits, code-switching
failures. Format each as:

  - **`<file>`** — _(observed pattern in 1 sentence)_
      > <excerpt fragment showing the issue>

Skip files whose excerpt is essentially identical to the reference.

## Recommendation by scenario
A decision matrix. The scenarios MUST be:

| Scenario | Pick | Why (≤ 12 words) |
|---|---|---|
| Highest accuracy, no time limit | `<file>` | … |
| Best balance of accuracy & latency | `<file>` | … |
| Sub-second / live captioning | `<file>` | … |
| Compliance / archival batch | `<file>` | … |

If no file fits a scenario (e.g. no usable streaming output), say so
explicitly: "None — `realtime_whisper_*` collapses to 1 speaker; consider
<x> with a streaming wrapper instead."

## Caveats
2–3 bullets. Sample size, language mix, single-domain audio, scoring
limitations (CER vs WER on Chinese, cpCER unfair to single-speaker output),
or anything where the ranking might flip on a different audio file.

RULES:
- Output Markdown only. Total length ≤ 700 words excluding tables.
- Cite filenames in backticks. Cite percentages with 1 decimal.
- **Every hypothesis file MUST appear at least once in the brief.** The
  "What the numbers actually mean" section is your coverage guarantee — it
  must contain one bullet per file (group only when metrics are within
  0.2pp on all three signals). The evidence and scenario sections remain
  selective.
- NEVER fabricate numbers — if a value isn't in the JSON, omit the bullet.
- The plain metrics report already exists; your value is interpretation,
  evidence, and scenario-based picks. If you find yourself paraphrasing the
  JSON, delete that sentence."""


def _generate_ai_report(results: list[dict[str, Any]], ref_path: Path,
                         hyp_paths: list[Path]) -> str:
    """
    Call Azure OpenAI (Foundry v1 chat completions) to produce an analyst brief.

    Reads from evaluate/.env:
      AZURE_OPENAI_ENDPOINT       — Foundry v1 URL ("/openai/v1/" auto-appended)
      AZURE_OPENAI_CHAT_DEPLOYMENT — chat deployment name (e.g. gpt-5.4-mini)
      AZURE_OPENAI_API_KEY        — optional; empty → DefaultAzureCredential

    Reasoning models (name starts with 'o' or contains 'reasoning') skip temperature.
    """
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT") or os.getenv("AZURE_OPENAI_DEPLOYMENT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")

    if not endpoint:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT not set in evaluate/.env")
    if not deployment:
        raise RuntimeError(
            "AZURE_OPENAI_CHAT_DEPLOYMENT not set in evaluate/.env "
            "(chat deployment name, e.g. gpt-5.4-mini — NOT gpt-4o-transcribe-diarize)"
        )

    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError(
            "AI report needs the `openai` package. "
            "Run: pip install openai azure-identity python-dotenv"
        ) from e

    # Normalise endpoint → must end with /openai/v1/
    base_url = endpoint
    if not (base_url.endswith("/openai/v1") or base_url.endswith("/openai/v1/")):
        base_url = base_url + "/openai/v1/"
    if not base_url.endswith("/"):
        base_url += "/"

    if api_key:
        print(f"  [AI] Foundry v1 + API key  →  {base_url}")
        client = OpenAI(base_url=base_url, api_key=api_key)
    else:
        try:
            from azure.identity import DefaultAzureCredential
        except ImportError as e:
            raise RuntimeError(
                "Install azure-identity for keyless auth: pip install azure-identity"
            ) from e
        print(f"  [AI] Foundry v1 + Entra ID  →  {base_url}")
        token = DefaultAzureCredential().get_token(
            "https://cognitiveservices.azure.com/.default"
        ).token
        client = OpenAI(base_url=base_url, api_key=token)

    is_reasoning_model = (
        deployment.lower().startswith("o") or "reasoning" in deployment.lower()
    )

    # Build the LLM payload: per-file metrics + latency class + transcript excerpts.
    path_by_name = {p.name: p for p in hyp_paths}

    def _excerpt(path: Path, max_chars: int = 600) -> str:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            return ""
        # Drop the stats footer before excerpting, then compress blank lines.
        cut = re.split(r"(?im)^\s*(?:speaker statistics|transcription summary|diarization summary)", text, maxsplit=1)[0]
        compact = re.sub(r"\n{2,}", "\n", cut).strip()
        return compact[:max_chars] + ("…" if len(compact) > max_chars else "")

    enriched = []
    for r in results:
        e = dict(r)
        e["latency_class"] = _infer_latency_class(r["hypothesis_file"])
        hyp_path = path_by_name.get(r["hypothesis_file"])
        if hyp_path is not None:
            e["transcript_excerpt"] = _excerpt(hyp_path)
        enriched.append(e)

    try:
        ref_text = ref_path.read_text(encoding="utf-8")
        ref_compact = re.sub(r"\n{2,}", "\n", ref_text).strip()
        reference_excerpt = ref_compact[:600] + ("…" if len(ref_compact) > 600 else "")
    except Exception:
        reference_excerpt = ""

    from datetime import datetime as _dt
    cers = [r["metrics"]["CER"] for r in results if r["metrics"].get("CER") is not None]
    cpcers = [r["metrics"]["cpCER"] for r in results if r["metrics"].get("cpCER") is not None]
    ref_speakers = results[0]["speaker_info"]["ref_speaker_count"] if results else 0

    payload = {
        "reference": str(ref_path).replace("\\", "/"),
        "reference_excerpt": reference_excerpt,
        "reference_speaker_count": ref_speakers,
        "files_evaluated": len(enriched),
        "generated_at": _dt.now().isoformat(timespec="seconds"),
        "aggregate": {
            "cer_min":   min(cers) if cers else None,
            "cer_max":   max(cers) if cers else None,
            "cpcer_min": min(cpcers) if cpcers else None,
            "cpcer_max": max(cpcers) if cpcers else None,
        },
        "results": enriched,
    }

    kwargs: dict[str, Any] = {
        "model": deployment,
        "messages": [
            {"role": "system", "content": _AI_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Evaluation results:\n\n```json\n"
                           + json.dumps(payload, ensure_ascii=False, indent=2)
                           + "\n```",
            },
        ],
    }
    if not is_reasoning_model:
        kwargs["temperature"] = 0.2

    print(f"  [AI] Model deployment: {deployment}"
          + ("  (reasoning model — temperature omitted)" if is_reasoning_model else ""))

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or "(no content returned)"


# ---------------------------------------------------------------------------
# Markdown export (no AI required)
# ---------------------------------------------------------------------------

def _infer_latency_class(filename: str) -> str:
    """Coarse latency bucket guessed from the script's filename prefix."""
    f = filename.lower()
    if f.startswith("realtime_") or "realtime" in f:
        return "streaming (live)"
    if f.startswith("fast_"):
        return "sync, seconds"
    if f.startswith("transcription_gpt4o") or f.startswith("transcription_result"):
        return "sync, seconds"
    if f.startswith("llm_speech_"):
        return "sync, seconds"
    if f.startswith("batch_") or f.startswith("whisper_batch"):
        return "async, minutes"
    return "—"


def _build_executive_summary(results: list[dict[str, Any]]) -> list[str]:
    """Rule-based executive summary (no LLM): winner + key findings + recommendation."""
    lines: list[str] = []
    lines.append("## Executive Summary")
    lines.append("")

    if not results:
        lines.append("_No successful evaluations to summarise._")
        lines.append("")
        return lines

    ranked = sorted(results, key=lambda r: r["metrics"]["cpCER"])
    best = ranked[0]
    worst = ranked[-1]
    n = len(ranked)

    cers = [r["metrics"]["CER"] for r in ranked]
    cp_cers = [r["metrics"]["cpCER"] for r in ranked]
    turns = [r["metrics"]["turn_similarity"] for r in ranked]
    avg_cer = sum(cers) / n
    avg_cp = sum(cp_cers) / n

    ref_spk = ranked[0]["speaker_info"]["ref_speaker_count"]
    diarization_misses = [
        r for r in ranked if r["speaker_info"]["hyp_speaker_count"] != ref_spk
    ]
    single_speaker_hyps = [
        r for r in ranked if r["speaker_info"]["hyp_speaker_count"] <= 1
    ]

    # Headline
    lines.append(
        f"**Winner:** `{best['hypothesis_file']}` "
        f"— cpCER **{best['metrics']['cpCER']:.1%}**, "
        f"CER **{best['metrics']['CER']:.1%}**, "
        f"turn similarity **{best['metrics']['turn_similarity']:.0%}** "
        f"_(latency: {_infer_latency_class(best['hypothesis_file'])})_."
    )
    lines.append("")

    lines.append("**Key findings:**")
    lines.append("")
    lines.append(
        f"- Evaluated **{n}** hypothesis file(s); CER range "
        f"**{min(cers):.1%} – {max(cers):.1%}** (avg {avg_cer:.1%}), "
        f"cpCER range **{min(cp_cers):.1%} – {max(cp_cers):.1%}** (avg {avg_cp:.1%})."
    )
    lines.append(
        f"- Reference has **{ref_spk}** speaker(s). "
        + (
            f"All {n} hypotheses matched the speaker count. ✅"
            if not diarization_misses
            else f"**{len(diarization_misses)}/{n}** hypotheses had a mismatched "
                 f"speaker count: "
                 + ", ".join(
                     f"`{r['hypothesis_file']}` ({r['speaker_info']['hyp_speaker_count']})"
                     for r in diarization_misses[:3]
                 )
                 + ("…" if len(diarization_misses) > 3 else "")
                 + "."
        )
    )
    if single_speaker_hyps:
        names = ", ".join(f"`{r['hypothesis_file']}`" for r in single_speaker_hyps)
        lines.append(
            f"- ⚠️  No-diarization output detected ({len(single_speaker_hyps)}): "
            f"{names}. cpCER & turn similarity are not meaningful for these — "
            "use the CER column."
        )
    high_turn = sum(1 for t in turns if t >= 0.9)
    lines.append(
        f"- **{high_turn}/{n}** hypotheses preserved speaker-turn order "
        f"with ≥ 90% similarity."
    )
    if n > 1:
        gap = worst["metrics"]["cpCER"] - best["metrics"]["cpCER"]
        lines.append(
            f"- Quality gap between best and worst option: "
            f"**{gap:.1%}** cpCER points "
            f"(`{best['hypothesis_file']}` vs `{worst['hypothesis_file']}`)."
        )
    lines.append("")

    lines.append("**Recommendation:**")
    lines.append("")
    lines.append(
        f"For this audio, use **`{best['hypothesis_file']}`** "
        f"({_infer_latency_class(best['hypothesis_file'])}) as the default. "
        "If latency matters more than the last accuracy point, scan the Summary "
        "table for a `fast_*` / `realtime_*` row with similar cpCER."
    )
    lines.append("")
    return lines


def _format_markdown_report(results: list[dict[str, Any]], ref_path: Path) -> str:
    """Render evaluation results as Markdown: header, exec summary, table, per-file."""
    from datetime import datetime as _dt

    lines: list[str] = []
    lines.append(f"# STT Evaluation Report")
    lines.append("")
    lines.append(f"- **Reference:** `{ref_path.as_posix()}`")
    lines.append(f"- **Files evaluated:** {len(results)}")
    lines.append(f"- **Generated:** {_dt.now().isoformat(timespec='seconds')}")
    lines.append("")

    lines.extend(_build_executive_summary(results))

    # Summary table (ranked by cpCER)
    lines.append("## Summary")
    lines.append("")
    lines.append("| Rank | File | Latency | CER ↓ | cpCER ↓ | Turn ↑ | Speakers (ref / hyp) |")
    lines.append("|-----:|------|---------|------:|--------:|-------:|---------------------:|")
    ranked = sorted(results, key=lambda r: r["metrics"]["cpCER"])
    for i, r in enumerate(ranked, 1):
        m = r["metrics"]
        s = r["speaker_info"]
        lines.append(
            f"| {i} "
            f"| `{r['hypothesis_file']}` "
            f"| {_infer_latency_class(r['hypothesis_file'])} "
            f"| {m['CER']:.1%} "
            f"| {m['cpCER']:.1%} "
            f"| {m['turn_similarity']:.1%} "
            f"| {s['ref_speaker_count']} / {s['hyp_speaker_count']} |"
        )
    lines.append("")

    # Per-file detail
    lines.append("## Per-file detail")
    lines.append("")
    for r in ranked:
        m = r["metrics"]
        s = r["speaker_info"]
        mapping_str = ", ".join(
            f"`{rl}` → `{hl or '(missing)'}`"
            for rl, hl in sorted(s["best_label_mapping"].items())
        )
        lines.append(f"### `{r['hypothesis_file']}`")
        lines.append("")
        lines.append(f"- **Latency class:** {_infer_latency_class(r['hypothesis_file'])}")
        lines.append(f"- **CER:** {m['CER']:.2%}  (full transcript)")
        lines.append(f"- **cpCER:** {m['cpCER']:.2%}  (per-speaker, best label mapping)")
        lines.append(f"- **Turn similarity:** {m['turn_similarity']:.2%}")
        lines.append(f"- **Speakers — ref / hyp:** {s['ref_speaker_count']} / {s['hyp_speaker_count']}")
        lines.append(f"- **Turns — ref / hyp:** {s['ref_turn_count']} / {s['hyp_turn_count']}")
        lines.append(f"- **Label mapping:** {mapping_str}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("_Lower CER / cpCER is better. Higher turn similarity is better._")
    lines.append("_Files in the Summary table are sorted by cpCER (best first)._")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate STT transcription & diarization against a reference file."
    )
    p.add_argument(
        "--ref", required=True,
        help="Reference transcription .txt (e.g. sample/reference_transcription.txt)"
    )
    p.add_argument(
        "--hyp", required=True,
        help="Hypothesis .txt file OR a folder — every *.txt in the folder is evaluated"
    )
    p.add_argument(
        "--out", default=None,
        help="Optional path to write a JSON report (e.g. evaluate/report.json)"
    )
    p.add_argument(
        "--md-out", default=None, dest="md_out",
        help="Optional path to write a Markdown metrics report "
             "(e.g. evaluate/report.md). Does NOT require Azure OpenAI."
    )
    p.add_argument(
        "--ai-report", action="store_true",
        help="Generate a natural-language summary via Azure OpenAI "
             "(needs AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_CHAT_DEPLOYMENT in evaluate/.env)"
    )
    p.add_argument(
        "--ai-report-out", default=None,
        help="Optional path to save the AI report (Markdown, e.g. evaluate/ai_report.md). "
             "If omitted with --ai-report, the report is printed to stdout only."
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    ref_path = Path(args.ref)
    if not ref_path.is_file():
        print(f"ERROR: reference file not found: {ref_path}", file=sys.stderr)
        sys.exit(1)

    hyp_input = Path(args.hyp)
    if hyp_input.is_dir():
        hyp_files = sorted(hyp_input.glob("*.txt"))
        if not hyp_files:
            print(f"ERROR: no .txt files found in {hyp_input}", file=sys.stderr)
            sys.exit(1)
    elif hyp_input.is_file():
        hyp_files = [hyp_input]
    else:
        print(f"ERROR: hypothesis path not found: {hyp_input}", file=sys.stderr)
        sys.exit(1)

    print(f"\nReference : {ref_path}")
    print(f"Evaluating {len(hyp_files)} file(s) …")

    results: list[dict[str, Any]] = []
    for hyp_path in hyp_files:
        try:
            result = evaluate_file(ref_path, hyp_path)
            results.append(result)
            _print_result(result)
        except Exception as exc:
            print(f"\n  [SKIP] {hyp_path.name}: {exc}")

    # Summary table when multiple files
    if len(results) > 1:
        print(f"\n{'═' * 60}")
        print(f"  {'File':<45} {'CER':>6}  {'cpCER':>6}  {'Turn':>6}")
        print(f"{'─' * 60}")
        for r in results:
            m = r["metrics"]
            print(
                f"  {r['hypothesis_file']:<45} "
                f"{m['CER']:>5.1%}  "
                f"{m['cpCER']:>5.1%}  "
                f"{m['turn_similarity']:>5.1%}"
            )
        print(f"{'═' * 60}")

    # Optional JSON output
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nReport saved → {out_path}")

    # Optional Markdown metrics export (no AI required)
    if args.md_out:
        if not results:
            print("\n[Markdown] Skipped — no successful evaluations to export.")
        else:
            md_path = Path(args.md_out)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(
                _format_markdown_report(results, ref_path), encoding="utf-8"
            )
            print(f"\nMarkdown report saved → {md_path}")

    # Optional AI-generated natural-language report
    if args.ai_report:
        if not results:
            print("\n[AI-report] Skipped — no successful evaluations to summarise.")
            return
        print(f"\n{'═' * 60}")
        print("  AI-generated report (Azure OpenAI)")
        print(f"{'═' * 60}")
        try:
            report_md = _generate_ai_report(results, ref_path, hyp_files)
        except Exception as exc:
            print(f"[AI-report] FAILED: {exc}", file=sys.stderr)
            return
        print(report_md)
        if args.ai_report_out:
            md_path = Path(args.ai_report_out)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(report_md, encoding="utf-8")
            print(f"\nAI report saved → {md_path}")


if __name__ == "__main__":
    main()
