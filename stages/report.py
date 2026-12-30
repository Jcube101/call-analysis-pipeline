"""
Stage 5 — Analysis Report (Gemini / Claude API)

Sends the transcript to an LLM and writes a context-aware Markdown report.
Supports both Google Gemini (gemini-* models) and Anthropic Claude (claude-* models).

The prompt is loaded from prompts/<context>.md — edit those files to customise
the analysis focus for each conversation type.

For transcripts that exceed the context window the transcript is split into
overlapping chunks, each chunk is analysed independently, and a final synthesis
pass combines the partial reports.

A refused or empty result is never saved. It is retried once on the Claude
fallback model; if that fails too, run() raises ReportUnavailable and writes
nothing.

Output
------
  output/<name>_<timestamp>_report.md   — full Markdown report
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Callable, Optional

from models import DEFAULT_MODEL, FALLBACK_MODELS, provider_for

# Loaded lazily so the import doesn't fail when --report is not used
_genai = None

# Default model for report generation
_MODEL = DEFAULT_MODEL

# Max characters per chunk sent to Gemini (~1M token context, cap at 500k chars ~125k tokens)
_CHUNK_CHARS = 500_000

# Number of characters of overlap between adjacent chunks
_OVERLAP_CHARS = 2_000

# Default prompts used when the prompts/<context>.md file is missing
_DEFAULT_PROMPTS: dict[str, str] = {
    "friend": (
        "Analyse this conversation between friends. Cover: emotional tone, recurring "
        "themes, engagement level, any concerns worth following up on, and conversation "
        "balance. Write a concise Markdown report with clear section headings."
    ),
    "work": (
        "Analyse this work conversation. Cover: action items with owners, decisions made, "
        "open questions, key topics, risks or blockers, and overall meeting effectiveness. "
        "Write a concise Markdown report. Use bullet points for action items."
    ),
    "interview": (
        "Analyse this job interview transcript. Cover: candidate strengths, weaknesses/gaps, "
        "communication style, notable answers, cultural fit, suggested follow-up questions, "
        "and an overall recommendation (proceed / hold / pass). Write a concise Markdown "
        "report backed by specific examples."
    ),
    "work_interview": (
        "Analyse this job interview transcript. Cover: candidate strengths, weaknesses/gaps, "
        "communication style, notable answers, cultural fit, suggested follow-up questions, "
        "and an overall recommendation (proceed / hold / pass). Write a concise Markdown "
        "report backed by specific examples."
    ),
    "user_interview": (
        "Analyse this user interview transcript. Cover: the core problem the participant described, "
        "their current behaviour and workarounds, trigger moments for the pain, their definition of "
        "done, notable quotes, surprises or contradictions, and the 2–3 strongest product signals. "
        "Write a concise Markdown report backed by specific transcript references."
    ),
    "date": (
        "Analyse this conversation. Cover: compatibility signals, conversation balance, "
        "shared interests, moments of connection or awkwardness, communication style, "
        "and overall vibe. Write a concise Markdown report."
    ),
}


def _load_prompt(context: str, prompts_dir: str) -> str:
    """Return the instruction prompt for `context`, falling back to built-in defaults."""
    prompt_path = os.path.join(prompts_dir, f"{context}.md")
    if os.path.isfile(prompt_path):
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    # "interview" is a legacy alias for "work_interview"
    if context == "interview":
        context = "work_interview"
    return _DEFAULT_PROMPTS.get(context, _DEFAULT_PROMPTS["friend"])


def _build_transcript_text(segments: list[dict]) -> str:
    """Render segments as plain text for inclusion in the prompt."""
    lines = []
    for seg in segments:
        total = int(seg["start"])
        h = total // 3600
        m = (total % 3600) // 60
        s = total % 60
        ts = f"{h:02d}:{m:02d}:{s:02d}"
        lines.append(f"[{ts}] {seg['speaker']}: {seg['text']}")
    return "\n".join(lines)


def _build_metadata_block(
    source_file: str,
    context: str,
    num_speakers: int,
    audio_duration: Optional[float],
    speaker_counts: dict[str, int],
    warnings: Optional[list[str]] = None,
) -> str:
    """Build a human-readable metadata header for the prompt."""
    lines = [
        f"Source file:  {os.path.basename(source_file)}",
        f"Context:      {context}",
        f"Speakers:     {num_speakers}",
    ]
    if audio_duration is not None:
        total = int(audio_duration)
        h = total // 3600
        m = (total % 3600) // 60
        s = total % 60
        duration_str = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
        lines.append(f"Duration:     {duration_str}")
    for spk, cnt in sorted(speaker_counts.items()):
        lines.append(f"  {spk}: {cnt} segment(s)")
    for warning in warnings or []:
        lines.append(f"Warning:      {warning}")
    return "\n".join(lines)


GEMINI_FALLBACK_MODEL = FALLBACK_MODELS["google"]
CLAUDE_FALLBACK_MODEL = FALLBACK_MODELS["anthropic"]

# Output budget per Claude request. Thinking tokens count against it too, so
# this is well above report length; kept under the SDK non-streaming ceiling.
_CLAUDE_MAX_TOKENS = 16_000

# Gemini finish reasons that mean the answer was withheld or cut off by policy.
# Any partial text that comes with them is discarded.
_GEMINI_DECLINED_FINISH = frozenset({
    "SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST", "PROHIBITED_CONTENT",
    "SPII", "OTHER",
})

# The prompt files list their sections as "## Name" headings after this phrase.
_SECTION_LIST_MARKER = "following sections"


class ReportDeclined(RuntimeError):
    """A model refused, or returned nothing usable. run() retries it once."""

    def __init__(self, model: str, reason: str):
        super().__init__(f"{model} declined or returned nothing ({reason})")
        self.model = model
        self.reason = reason


class ReportUnavailable(RuntimeError):
    """No report: a model declined and the retry did not produce one either.

    The message is shown to the client, so it holds model IDs and stop reasons,
    never an SDK error message.
    """


class _Truncated(RuntimeError):
    """The model hit its output limit part-way through a report."""


def _describe_failure(error: Exception) -> str:
    """Why a model call failed, in words that are safe to show the client."""
    if isinstance(error, ReportDeclined):
        return error.reason
    if isinstance(error, _Truncated):
        return "output cut off at the token limit"
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return f"{type(error).__name__} {status}" if status else type(error).__name__


def _enum_name(value) -> str:
    """'SAFETY' from an SDK enum or from its string form."""
    return "none" if value is None else str(value).rsplit(".", 1)[-1]


def _heading_words(line: str) -> str:
    """Lower-case words only: '## 2. **Overall Vibe**:' -> '2 overall vibe'."""
    return " ".join(re.findall(r"[^\W_]+", line.lower()))


def _expected_sections(prompt: str) -> list[str]:
    """Section names the prompt asks for; empty if it has no section list."""
    _, marker, listing = prompt.partition(_SECTION_LIST_MARKER)
    if not marker:
        return []
    names = re.findall(r"^#{2,4}[ \t]+(.+)$", listing, re.MULTILINE)
    return [words for words in map(_heading_words, names) if words]


def _has_expected_section(text: str, sections: list[str]) -> bool:
    """True if any expected section is a heading in text, or none are expected."""
    if not sections:
        return True
    lines = [line.strip() for line in text.splitlines()]
    for i, line in enumerate(lines):
        words = _heading_words(line)
        if "speaker identification confidence" in words:
            continue  # every prompt asks for this line; it is not a section
        underlined = i + 1 < len(lines) and re.fullmatch(r"-{3,}|={3,}", lines[i + 1])
        heading = line.startswith(("#", "**", "__")) or re.match(r"\d+[.)]\s", line) or underlined
        if words in sections or (heading and any(name in words for name in sections)):
            return True
    return False


def _call_gemini_model(client, system_prompt: str, user_message: str, model: str) -> str:
    """Send one request to Gemini and return the response text.

    Raises ReportDeclined for a blocked or empty response.
    """
    full_prompt = f"{system_prompt}\n\n{user_message}"
    response = client.models.generate_content(
        model=model,
        contents=full_prompt,
    )
    candidate = response.candidates[0] if response.candidates else None
    finish = _enum_name(getattr(candidate, "finish_reason", None))
    if finish in _GEMINI_DECLINED_FINISH:
        raise ReportDeclined(model, f"finish_reason {finish}")
    text = response.text
    if not (text or "").strip():
        if candidate is not None:
            reason = f"empty response, finish_reason {finish}"
        else:
            blocked = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            reason = (f"prompt blocked: {_enum_name(blocked)}" if blocked
                      else "empty response, no candidates")
        raise ReportDeclined(model, reason)
    if finish == "MAX_TOKENS":
        raise _Truncated(f"{model} hit its output token limit; report would be truncated")
    return text


def _call_gemini(
    client, system_prompt: str, user_message: str, model: str,
    on_fallback: Optional[Callable[[str, Exception, str], None]] = None,
) -> tuple[str, str]:
    """Call Gemini, falling back to GEMINI_FALLBACK_MODEL on 503. Returns (response_text, actual_model).

    `on_fallback(model, error, fallback)` is called before the fallback is tried.
    """
    try:
        return _call_gemini_model(client, system_prompt, user_message, model), model
    except ReportDeclined:
        raise  # run() handles it, so that the client is told
    except Exception as e:
        if "503" in str(e) and model != GEMINI_FALLBACK_MODEL:
            print(f"[Stage 5] {model} unavailable, falling back to {GEMINI_FALLBACK_MODEL}...")
            if on_fallback is not None:
                on_fallback(model, e, GEMINI_FALLBACK_MODEL)
            return _call_gemini_model(client, system_prompt, user_message, GEMINI_FALLBACK_MODEL), GEMINI_FALLBACK_MODEL
        raise


def _call_claude_model(api_key: str, system_prompt: str, user_message: str, model: str) -> str:
    """Send one request to Claude and return the response text.

    Raises ReportDeclined for a refusal or a response with no text.
    """
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=_CLAUDE_MAX_TOKENS,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    # A refusal can carry partial text, which is not a report.
    if message.stop_reason == "refusal":
        category = getattr(getattr(message, "stop_details", None), "category", None)
        reason = f"refusal, category {category}" if isinstance(category, str) else "refusal"
        raise ReportDeclined(model, reason)
    # Newer models may return thinking blocks ahead of the text, so take
    # every text block rather than assuming content[0] is text.
    text = "".join(b.text for b in message.content if b.type == "text")
    if not text.strip():
        raise ReportDeclined(model, f"empty response, stop_reason {message.stop_reason}")
    if message.stop_reason == "max_tokens":
        raise _Truncated(f"{model} hit max_tokens={_CLAUDE_MAX_TOKENS}; report would be truncated")
    return text


def _call_claude(
    api_key: str, system_prompt: str, user_message: str, model: str,
    on_fallback: Optional[Callable[[str, Exception, str], None]] = None,
) -> tuple[str, str]:
    """Call Claude, falling back to Haiku on failure. Returns (response_text, actual_model).

    `on_fallback(model, error, fallback)` is called before the fallback is tried.
    """
    try:
        return _call_claude_model(api_key, system_prompt, user_message, model), model
    except ReportDeclined:
        raise  # run() handles it, so that the client is told
    except Exception as e:
        if model != CLAUDE_FALLBACK_MODEL:
            print(f"[Stage 5] {model} failed ({e}), falling back to {CLAUDE_FALLBACK_MODEL}...")
            if on_fallback is not None:
                on_fallback(model, e, CLAUDE_FALLBACK_MODEL)
            return _call_claude_model(api_key, system_prompt, user_message, CLAUDE_FALLBACK_MODEL), CLAUDE_FALLBACK_MODEL
        raise


def _split_transcript(transcript_text: str) -> list[str]:
    """Split a long transcript into overlapping chunks by line boundaries."""
    if len(transcript_text) <= _CHUNK_CHARS:
        return [transcript_text]

    chunks: list[str] = []
    lines = transcript_text.splitlines(keepends=True)
    current: list[str] = []
    current_len = 0

    for line in lines:
        current.append(line)
        current_len += len(line)

        if current_len >= _CHUNK_CHARS:
            chunks.append("".join(current))
            # Keep the last few lines as overlap for the next chunk
            overlap_chars = 0
            overlap_lines: list[str] = []
            for ol in reversed(current):
                overlap_chars += len(ol)
                overlap_lines.insert(0, ol)
                if overlap_chars >= _OVERLAP_CHARS:
                    break
            current = overlap_lines
            current_len = sum(len(l) for l in current)

    if current:
        chunks.append("".join(current))

    return chunks


def run(
    segments: list[dict],
    source_file: str,
    output_dir: str,
    context: str,
    num_speakers: int,
    audio_duration: Optional[float],
    speaker_counts: dict[str, int],
    api_key: str = "",
    prompts_dir: str = "prompts",
    analysis_model: str = _MODEL,
    gemini_api_key: Optional[str] = None,
    anthropic_api_key: Optional[str] = None,
    context_hints: str = "",
    warnings: Optional[list[str]] = None,
    on_warning: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Run Stage 5.

    Routes to Claude or Gemini based on the analysis_model's provider.
    For backwards compatibility, `api_key` is still accepted and used
    as the Gemini key when `gemini_api_key` is not provided.

    `warnings` (e.g. degraded speaker labels from Stage 2, or a re-uploaded
    transcript's metadata.warnings) are added to the conversation metadata the
    model sees and to the report header. With none, both are exactly as before.

    A refused or empty result (see ReportDeclined), or one with none of the
    prompt's sections, is retried once on CLAUDE_FALLBACK_MODEL. Each chunk
    and the synthesis pass are checked the same way. When a report is written
    after that retry, or after a fallback on an API error, `on_warning` gets
    one line per distinct fallback, also added to the report header.

    Returns:
        Path to the written report file.

    Raises:
        ReportUnavailable: the retry failed too. No file is written.
    """
    use_claude = provider_for(analysis_model) == "anthropic"

    if use_claude:
        _api_key = anthropic_api_key or ""
    else:
        _api_key = gemini_api_key or api_key or ""
        global _genai
        if _genai is None:
            from google import genai as _genai_module
            _genai = _genai_module

    print(f"\n[Stage 5] Generating analysis report (context: {context}, model: {analysis_model})...")

    instruction_prompt = _load_prompt(context, prompts_dir)
    # Read before the hints are added: those are free text.
    sections = _expected_sections(instruction_prompt)
    if context_hints.strip():
        instruction_prompt = (
            "CONTEXT HINTS (authoritative facts from the user — treat them "
            "as true, including who is who, over the speaker labels and "
            "your own inference; use them for the correct spelling of "
            "names, places, companies, and technical terms):\n"
            f"{context_hints.strip()}\n\n"
            + instruction_prompt
        )
    warnings = list(warnings or [])
    metadata_block = _build_metadata_block(
        source_file, context, num_speakers, audio_duration, speaker_counts, warnings
    )
    transcript_text = _build_transcript_text(segments)

    chunks = _split_transcript(transcript_text)
    n_chunks = len(chunks)

    fallback_notes: list[str] = []

    def _note(note: str) -> None:
        if note not in fallback_notes:  # chunks often fall back the same way
            fallback_notes.append(note)

    def _api_fallback(model: str, error: Exception, fallback: str) -> None:
        _note(f"Report model {model} failed ({_describe_failure(error)}); fell back to {fallback}.")

    def _checked(result: tuple[str, str]) -> tuple[str, str]:
        text, model = result
        if not (text or "").strip():
            raise ReportDeclined(model, "empty response")
        if not _has_expected_section(text, sections):
            raise ReportDeclined(model, "none of the expected report sections")
        return result

    def _retry(declined: ReportDeclined, system_prompt: str, user_msg: str) -> tuple[str, str]:
        fallback = CLAUDE_FALLBACK_MODEL
        what = f"{declined.model} declined or returned nothing ({declined.reason})"
        if declined.model == fallback and analysis_model != fallback:
            # _call_claude had already moved to the fallback after an API error.
            raise ReportUnavailable(f"No report: {what} after {analysis_model} failed.")
        if not anthropic_api_key:
            raise ReportUnavailable(
                f"No report: {what}, and there is no ANTHROPIC_API_KEY for the retry on {fallback}."
            )
        print(f"[Stage 5] {what}; retrying once on {fallback}...")
        try:
            result = _checked(_call_claude(anthropic_api_key, system_prompt, user_msg, fallback))
        except Exception as e:
            raise ReportUnavailable(
                f"No report: {what}, and the retry on {fallback} failed ({_describe_failure(e)})."
            ) from e
        verb = "retried on" if declined.model == fallback else "fell back to"
        _note(f"Report model {what}; {verb} {fallback}.")
        return result

    def _call(system_prompt: str, user_msg: str) -> tuple[str, str]:
        try:
            if use_claude:
                return _checked(_call_claude(
                    _api_key, system_prompt, user_msg, analysis_model, on_fallback=_api_fallback
                ))
            client = _genai.Client(api_key=_api_key)
            return _checked(_call_gemini(
                client, system_prompt, user_msg, analysis_model, on_fallback=_api_fallback
            ))
        except ReportDeclined as declined:
            return _retry(declined, system_prompt, user_msg)

    actual_model = analysis_model
    provider = "Claude" if use_claude else "Gemini"

    if n_chunks == 1:
        print(f"[Stage 5] Sending transcript to {provider} ({len(transcript_text):,} chars)...")
        user_message = (
            f"## Conversation metadata\n\n{metadata_block}\n\n"
            f"## Transcript\n\n{transcript_text}"
        )
        report_body, actual_model = _call(instruction_prompt, user_message)
    else:
        print(f"[Stage 5] Transcript is large — splitting into {n_chunks} chunks...")
        partial_reports: list[str] = []

        for i, chunk in enumerate(chunks, start=1):
            print(f"[Stage 5] Analysing chunk {i}/{n_chunks} ({len(chunk):,} chars)...")
            user_message = (
                f"## Conversation metadata\n\n{metadata_block}\n\n"
                f"## Transcript (part {i} of {n_chunks})\n\n{chunk}"
            )
            partial, actual_model = _call(instruction_prompt, user_message)
            partial_reports.append(f"### Part {i} of {n_chunks}\n\n{partial}")

        print(f"[Stage 5] Synthesising {n_chunks} partial reports...")
        synthesis_prompt = (
            "You have received partial analysis reports for different sections of the same "
            "conversation. Combine them into one coherent, de-duplicated final report. "
            "Use clear Markdown section headings. Remove any repeated observations. "
            "Keep the section headings the partial reports use. "
            "Maintain the analytical focus from the original instruction."
        )
        combined_partials = "\n\n---\n\n".join(partial_reports)
        report_body, actual_model = _call(synthesis_prompt, combined_partials)

    print(f"[Stage 5] Report generated using {actual_model}")

    # Build the full report with a header
    processed_at = datetime.now().isoformat(timespec="seconds")
    report_lines = [
        "# Call Analysis Report",
        "",
        f"**Source:** {os.path.basename(source_file)}  ",
        f"**Context:** {context}  ",
        f"**Speakers:** {num_speakers}  ",
        f"**Model:** {actual_model}  ",
        f"**Generated:** {processed_at}  ",
        *(f"**Warning:** {warning}  " for warning in warnings + fallback_notes),
        "",
        "---",
        "",
        report_body,
    ]
    report_content = "\n".join(report_lines)

    # Write to file
    source_stem = os.path.splitext(os.path.basename(source_file))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(output_dir, f"{source_stem}_{timestamp}_report.md")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"[Stage 5] Report saved: {report_path}")
    if on_warning is not None:
        for note in fallback_notes:
            on_warning(note)
    return report_path
