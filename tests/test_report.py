"""Tests for stages/report.py — prompt loading, chunking, fallback, and file output."""

import os
from unittest.mock import MagicMock, patch, call

import pytest

from stages import report
from stages.report import (
    GEMINI_FALLBACK_MODEL,
    CLAUDE_FALLBACK_MODEL,
    _DEFAULT_PROMPTS,
    _call_gemini,
    _call_gemini_model,
    _call_claude,
    _call_claude_model,
    _load_prompt,
    _split_transcript,
    _CHUNK_CHARS,
)


# ---------------------------------------------------------------------------
# _load_prompt
# ---------------------------------------------------------------------------

def test_prompt_loads_from_file(tmp_path):
    """Prompt is loaded from prompts/{context}.md when the file exists."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "friend.md").write_text("Custom friend prompt", encoding="utf-8")

    result = _load_prompt("friend", str(prompts_dir))
    assert result == "Custom friend prompt"


def test_prompt_falls_back_to_default_if_missing(tmp_path):
    """Built-in default prompt used when prompts/{context}.md is missing."""
    empty_dir = tmp_path / "prompts"
    empty_dir.mkdir()

    result = _load_prompt("friend", str(empty_dir))
    assert result == _DEFAULT_PROMPTS["friend"]


def test_prompt_falls_back_for_unknown_context(tmp_path):
    """Unknown context falls back to the 'friend' default prompt."""
    empty_dir = tmp_path / "prompts"
    empty_dir.mkdir()

    result = _load_prompt("unknown_context", str(empty_dir))
    assert result == _DEFAULT_PROMPTS["friend"]


def test_prompt_whitespace_stripped(tmp_path):
    """Prompt loaded from file has leading/trailing whitespace stripped."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "work.md").write_text("  Work prompt  \n\n", encoding="utf-8")

    result = _load_prompt("work", str(prompts_dir))
    assert result == "Work prompt"


def test_all_default_contexts_have_prompts():
    """Every valid context has a built-in default prompt."""
    for context in ("friend", "work", "interview", "date"):
        assert context in _DEFAULT_PROMPTS
        assert len(_DEFAULT_PROMPTS[context]) > 20


# ---------------------------------------------------------------------------
# _split_transcript
# ---------------------------------------------------------------------------

def test_transcript_chunking_short():
    """Short transcripts (< 500k chars) are returned as a single chunk."""
    text = "line\n" * 100
    chunks = _split_transcript(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_transcript_chunking_long():
    """Long transcripts (> _CHUNK_CHARS) are split into at least 2 chunks."""
    line = "a" * 1000 + "\n"
    # Build a transcript slightly over the threshold so we get at least 2 chunks
    text = line * (_CHUNK_CHARS // len(line) + 2)
    chunks = _split_transcript(text)
    assert len(chunks) >= 2


def test_transcript_chunking_preserves_all_content():
    """Content is not lost when chunking (overlap may duplicate some lines)."""
    line = "word " * 200 + "\n"
    text = line * (_CHUNK_CHARS // len(line) + 2)
    chunks = _split_transcript(text)
    # Every line in the original must appear in at least one chunk
    total_combined = "".join(chunks)
    for original_line in text.splitlines():
        assert original_line in total_combined


def test_transcript_chunking_exact_size():
    """A transcript exactly at _CHUNK_CHARS is returned as one chunk."""
    text = "x" * _CHUNK_CHARS
    chunks = _split_transcript(text)
    # Exactly at limit is not split
    assert len(chunks) == 1


# ---------------------------------------------------------------------------
# _call_gemini — 503 fallback
# ---------------------------------------------------------------------------

def test_model_fallback_on_503():
    """Falls back to GEMINI_FALLBACK_MODEL when the requested model returns a 503."""
    mock_client = MagicMock()
    fallback_response = MagicMock()
    fallback_response.text = "Fallback report content"

    # First call raises 503, second call (fallback) succeeds
    with patch("stages.report._call_gemini_model") as mock_call:
        mock_call.side_effect = [
            Exception("503 UNAVAILABLE: service overloaded"),
            fallback_response.text,
        ]
        text, actual_model = _call_gemini(
            mock_client, "system", "user", "gemini-4-carbon"
        )

    assert actual_model == GEMINI_FALLBACK_MODEL
    assert text == "Fallback report content"
    assert mock_call.call_count == 2
    # Second call used the fallback model
    assert mock_call.call_args_list[1][0][3] == GEMINI_FALLBACK_MODEL


def test_model_fallback_not_triggered_on_other_errors():
    """Non-503 errors are not caught by fallback logic and propagate."""
    mock_client = MagicMock()

    with patch("stages.report._call_gemini_model") as mock_call:
        mock_call.side_effect = Exception("400 BAD REQUEST: invalid api key")
        with pytest.raises(Exception, match="400 BAD REQUEST"):
            _call_gemini(mock_client, "system", "user", "gemini-4-carbon")

    assert mock_call.call_count == 1


def test_model_fallback_not_triggered_when_already_on_fallback():
    """503 on the fallback model itself is not retried (would infinite-loop)."""
    mock_client = MagicMock()

    with patch("stages.report._call_gemini_model") as mock_call:
        mock_call.side_effect = Exception("503 UNAVAILABLE")
        with pytest.raises(Exception, match="503"):
            _call_gemini(mock_client, "system", "user", GEMINI_FALLBACK_MODEL)

    assert mock_call.call_count == 1


def test_successful_call_returns_text_and_model():
    """Successful _call_gemini returns (response_text, requested_model)."""
    mock_client = MagicMock()

    with patch("stages.report._call_gemini_model", return_value="Great report"):
        text, actual_model = _call_gemini(
            mock_client, "system", "user", "gemini-helium"
        )

    assert text == "Great report"
    assert actual_model == "gemini-helium"


# ---------------------------------------------------------------------------
# Response shapes and truncation guards
# ---------------------------------------------------------------------------

def _claude_message(blocks, stop_reason="end_turn"):
    message = MagicMock()
    message.content = blocks
    message.stop_reason = stop_reason
    return message


def _block(kind, text=""):
    b = MagicMock()
    b.type = kind
    b.text = text
    return b


def test_claude_skips_thinking_blocks():
    """Claude 5.5 can return a thinking block before the text; only text is kept."""
    msg = _claude_message([_block("thinking"), _block("text", "Report "), _block("text", "body")])
    with patch("anthropic.Anthropic") as mock_cls:
        mock_cls.return_value.messages.create.return_value = msg
        text = _call_claude_model("key", "system", "user", "claude-haiku-5-5")
    assert text == "Report body"


def test_claude_max_tokens_stop_raises():
    """A report cut off at max_tokens raises instead of being saved truncated."""
    msg = _claude_message([_block("text", "Half a rep")], stop_reason="max_tokens")
    with patch("anthropic.Anthropic") as mock_cls:
        mock_cls.return_value.messages.create.return_value = msg
        with pytest.raises(RuntimeError, match="truncated"):
            _call_claude_model("key", "system", "user", "claude-sonnet-5-6")


def test_gemini_max_tokens_finish_raises():
    """A Gemini response that stopped on its output limit raises."""
    response = MagicMock()
    response.text = "Half a rep"
    response.candidates = [MagicMock(finish_reason="FinishReason.MAX_TOKENS")]
    client = MagicMock()
    client.models.generate_content.return_value = response
    with pytest.raises(RuntimeError, match="truncated"):
        _call_gemini_model(client, "system", "user", "gemini-4-carbon")


def test_gemini_normal_finish_returns_text():
    response = MagicMock()
    response.text = "Full report"
    response.candidates = [MagicMock(finish_reason="FinishReason.STOP")]
    client = MagicMock()
    client.models.generate_content.return_value = response
    assert _call_gemini_model(client, "system", "user", "gemini-helium") == "Full report"


# ---------------------------------------------------------------------------
# run() — integration with mocked Gemini
# ---------------------------------------------------------------------------

def test_report_saved_to_correct_path(tmp_path, sample_segments):
    """Report file is saved to output_dir with _report.md suffix."""
    with patch("stages.report._call_gemini", return_value=("# Report content", "gemini-helium")):
        with patch("stages.report._genai") as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            from stages import report as report_module
            report_module._genai = mock_genai

            out_path = report_module.run(
                segments=sample_segments,
                source_file="test_call.mp3",
                output_dir=str(tmp_path),
                context="friend",
                num_speakers=2,
                audio_duration=15.8,
                speaker_counts={"Speaker A": 2, "Speaker B": 1},
                prompts_dir=str(tmp_path / "prompts"),
                analysis_model="gemini-helium",
                gemini_api_key="fake-key",
            )

    assert os.path.isfile(out_path)
    assert out_path.endswith("_report.md")
    assert "test_call" in os.path.basename(out_path)


def test_report_saved_to_correct_path_claude(tmp_path, sample_segments):
    """Report file is saved correctly when using a Claude model."""
    with patch("stages.report._call_claude", return_value=("# Claude report", "claude-haiku-5-5")):
        out_path = report.run(
            segments=sample_segments,
            source_file="test_call.mp3",
            output_dir=str(tmp_path),
            context="friend",
            num_speakers=2,
            audio_duration=15.8,
            speaker_counts={"Speaker A": 2, "Speaker B": 1},
            prompts_dir=str(tmp_path / "prompts"),
            analysis_model="claude-haiku-5-5",
            anthropic_api_key="fake-key",
        )

    assert os.path.isfile(out_path)
    assert out_path.endswith("_report.md")


def test_report_file_contains_report_body(tmp_path, sample_segments):
    """Report file contains the text returned by _call_gemini."""
    with patch("stages.report._call_gemini", return_value=("Unique report body text", "gemini-helium")):
        with patch("stages.report._genai") as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            from stages import report as report_module
            report_module._genai = mock_genai

            out_path = report_module.run(
                segments=sample_segments,
                source_file="call.mp3",
                output_dir=str(tmp_path),
                context="friend",
                num_speakers=2,
                audio_duration=None,
                speaker_counts={"Speaker A": 2, "Speaker B": 1},
                prompts_dir=str(tmp_path / "prompts"),
                analysis_model="gemini-helium",
                gemini_api_key="fake-key",
            )

    content = open(out_path, encoding="utf-8").read()
    assert "Unique report body text" in content


def test_run_requires_gemini_api_key(tmp_path, sample_segments):
    """validate_for_report() raises EnvironmentError when gemini key is missing for gemini model."""
    from config import Settings
    s = Settings()
    s.gemini_api_key = ""
    with pytest.raises(EnvironmentError, match="GEMINI_API_KEY"):
        s.validate_for_report("gemini-helium")


def test_run_requires_anthropic_api_key(tmp_path, sample_segments):
    """validate_for_report() raises EnvironmentError when anthropic key is missing for claude model."""
    from config import Settings
    s = Settings()
    s.anthropic_api_key = ""
    with pytest.raises(EnvironmentError, match="ANTHROPIC_API_KEY"):
        s.validate_for_report("claude-haiku-5-5")


# ---------------------------------------------------------------------------
# API key leak prevention — report output files
# ---------------------------------------------------------------------------

def test_report_output_does_not_contain_api_key(tmp_path, sample_segments):
    """Report file content must not contain any API key values."""
    fake_gemini_key = "FAKE-GEMINI-KEY-SHOULD-NOT-APPEAR"
    fake_anthropic_key = "FAKE-ANTHROPIC-KEY-SHOULD-NOT-APPEAR"

    with patch("stages.report._call_gemini", return_value=("Report body", "gemini-helium")):
        with patch("stages.report._genai") as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            from stages import report as report_module
            report_module._genai = mock_genai

            out_path = report_module.run(
                segments=sample_segments,
                source_file="call.mp3",
                output_dir=str(tmp_path),
                context="friend",
                num_speakers=2,
                audio_duration=None,
                speaker_counts={"Speaker A": 2, "Speaker B": 1},
                prompts_dir=str(tmp_path / "prompts"),
                analysis_model="gemini-helium",
                gemini_api_key=fake_gemini_key,
                anthropic_api_key=fake_anthropic_key,
            )

    content = open(out_path, encoding="utf-8").read()
    assert fake_gemini_key not in content, "Gemini API key leaked into report file"
    assert fake_anthropic_key not in content, "Anthropic API key leaked into report file"


# ---------------------------------------------------------------------------
# warnings= -- header and prompt metadata
# ---------------------------------------------------------------------------

_WARNING = "Speaker re-identification failed for 80 of 102 segments; labels may be less accurate."


def _run_with_warnings(tmp_path, sample_segments, warnings):
    with patch("stages.report._call_claude", return_value=("# Body", "claude-haiku-5-5")) as mock:
        out_path = report.run(
            segments=sample_segments,
            source_file="test_call.mp3",
            output_dir=str(tmp_path),
            context="friend",
            num_speakers=2,
            audio_duration=15.8,
            speaker_counts={"Speaker A": 2, "Speaker B": 1},
            prompts_dir=str(tmp_path / "prompts"),
            analysis_model="claude-haiku-5-5",
            anthropic_api_key="fake-key",
            warnings=warnings,
        )
    with open(out_path, encoding="utf-8") as f:
        content = f.read()
    user_message = mock.call_args.args[2]
    return content, user_message


@pytest.mark.parametrize("warnings", [None, []])
def test_report_without_warnings_has_the_original_header(tmp_path, sample_segments, warnings):
    content, user_message = _run_with_warnings(tmp_path, sample_segments, warnings)
    lines = content.splitlines()
    assert lines[0] == "# Call Analysis Report"
    assert lines[2:7] == [
        "**Source:** test_call.mp3  ",
        "**Context:** friend  ",
        "**Speakers:** 2  ",
        "**Model:** claude-haiku-5-5  ",
        lines[6],
    ]
    assert lines[6].startswith("**Generated:** ")
    assert lines[7:10] == ["", "---", ""]
    assert "Warning" not in content
    assert "Warning" not in user_message


def test_metadata_block_unchanged_without_warnings():
    args = ("call.mp3", "friend", 2, 15.8, {"Speaker A": 2})
    assert report._build_metadata_block(*args) == report._build_metadata_block(*args, None)
    assert report._build_metadata_block(*args) == report._build_metadata_block(*args, [])
    assert report._build_metadata_block(*args) == (
        "Source file:  call.mp3\nContext:      friend\nSpeakers:     2\n"
        "Duration:     0:15\n  Speaker A: 2 segment(s)"
    )


def test_report_header_and_prompt_show_warnings(tmp_path, sample_segments):
    second = "Only 1 speaker found but 2 were requested; one speaker may have absorbed the other."
    content, user_message = _run_with_warnings(tmp_path, sample_segments, [_WARNING, second])
    lines = content.splitlines()
    assert lines[6].startswith("**Generated:** ")
    assert lines[7:9] == [f"**Warning:** {_WARNING}  ", f"**Warning:** {second}  "]
    assert lines[9:12] == ["", "---", ""]
    assert f"Warning:      {_WARNING}" in user_message
    assert f"Warning:      {second}" in user_message


# ---------------------------------------------------------------------------
# Speaker identification -- CONTEXT HINTS header and the shared prompt block
# ---------------------------------------------------------------------------

_PROMPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")
_PROMPT_CONTEXTS = ("friend", "work", "work_interview", "user_interview", "public_interview", "date")


def _system_prompt_for(tmp_path, sample_segments, context_hints):
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "friend.md").write_text("Friend instructions", encoding="utf-8")
    with patch("stages.report._call_claude", return_value=("# Body", "claude-haiku-5-5")) as mock:
        report.run(
            segments=sample_segments,
            source_file="test_call.mp3",
            output_dir=str(tmp_path),
            context="friend",
            num_speakers=2,
            audio_duration=15.8,
            speaker_counts={"Speaker A": 2, "Speaker B": 1},
            prompts_dir=str(prompts_dir),
            analysis_model="claude-haiku-5-5",
            anthropic_api_key="fake-key",
            context_hints=context_hints,
        )
    return mock.call_args.args[1]


def test_context_hints_header_says_hints_are_authoritative(tmp_path, sample_segments):
    system_prompt = _system_prompt_for(
        tmp_path, sample_segments, "  Sarah works at Acme; Job asks the questions.  \n"
    )
    assert system_prompt == (
        "CONTEXT HINTS (authoritative facts from the user — treat them as true, "
        "including who is who, over the speaker labels and your own inference; "
        "use them for the correct spelling of names, places, companies, and "
        "technical terms):\n"
        "Sarah works at Acme; Job asks the questions.\n\n"
        "Friend instructions"
    )


@pytest.mark.parametrize("hints", ["", "   \n"])
def test_no_context_hints_leaves_system_prompt_unchanged(tmp_path, sample_segments, hints):
    assert _system_prompt_for(tmp_path, sample_segments, hints) == "Friend instructions"


def _speaker_block(prompt):
    start = prompt.index("**Identifying speakers:**")
    return prompt[start:prompt.index("\n\n---", start)]


@pytest.mark.parametrize("context", _PROMPT_CONTEXTS)
def test_prompt_file_has_identifying_speakers_block(context):
    prompt = _load_prompt(context, _PROMPTS_DIR)
    assert prompt != _DEFAULT_PROMPTS.get(context), "prompt file missing; got the built-in default"
    assert prompt.count("**Identifying speakers:**") == 1
    assert "speaker label reliability" not in prompt
    block = _speaker_block(prompt)
    for phrase in (
        "CONTEXT HINTS say who is who, treat that as ground truth",
        "first-person statements",
        "addressed by name",
        'attribute it to "one of them"',
        "no quantitative claims about who talked more or less",
        "qualitatively",
        "**Speaker identification confidence:** High / Medium / Low",
    ):
        assert phrase in block, f"{context}: missing {phrase!r}"


def test_identifying_speakers_block_is_identical_in_every_prompt():
    on_disk = sorted(f[:-3] for f in os.listdir(_PROMPTS_DIR) if f.endswith(".md"))
    assert on_disk == sorted(_PROMPT_CONTEXTS)
    blocks = {c: _speaker_block(_load_prompt(c, _PROMPTS_DIR)) for c in _PROMPT_CONTEXTS}
    assert len(set(blocks.values())) == 1, "Identifying speakers block differs between prompt files"


# ---------------------------------------------------------------------------
# Refused or empty results -- mocked at the SDK, so the real detection runs
# ---------------------------------------------------------------------------

_SECTION_PROMPT = (
    "Instructions.\n\n"
    "Produce a structured Markdown report with the following sections, in this order:\n\n"
    "## Overall Vibe\nThe feel of it.\n\n"
    "## Conversation Balance\nWho talked.\n"
)
_GOOD = "## Overall Vibe\nWarm.\n\n## Conversation Balance\nEven."
_HAIKU = "claude-haiku-5-5"
_SONNET = "claude-sonnet-5-6"


def _claude_text(text, stop_reason="end_turn"):
    return _claude_message([_block("text", text)], stop_reason=stop_reason)


def _refusal(partial=""):
    blocks = [_block("text", partial)] if partial else []
    return _claude_message(blocks, stop_reason="refusal")


def _fake_claude(monkeypatch, *responses):
    """messages.create returns (or raises) these in order. Returns the request log."""
    queue, requests = list(responses), []

    def create(**kwargs):
        requests.append(kwargs)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    client = MagicMock()
    client.messages.create.side_effect = create
    monkeypatch.setattr("anthropic.Anthropic", lambda **kwargs: client)
    return requests


def _fake_gemini(monkeypatch, *responses):
    """generate_content returns (or raises) these in order. Returns the models asked."""
    queue, models = list(responses), []

    def generate_content(**kwargs):
        models.append(kwargs["model"])
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    genai = MagicMock()
    genai.Client.return_value.models.generate_content.side_effect = generate_content
    monkeypatch.setattr(report, "_genai", genai)
    return models


def _gemini(text=None, finish="STOP", block_reason=None):
    """A real SDK response object. text=None gives a candidate with no content."""
    from google.genai import types

    if block_reason:
        return types.GenerateContentResponse(
            candidates=[],
            prompt_feedback=types.GenerateContentResponsePromptFeedback(
                block_reason=block_reason
            ),
        )
    content = None if text is None else types.Content(parts=[types.Part(text=text)])
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=finish)]
    )


def _run_checked(tmp_path, segments, model=_SONNET, notes=None, **overrides):
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "friend.md").write_text(_SECTION_PROMPT, encoding="utf-8")
    kwargs = dict(
        segments=segments, source_file="call.mp3", output_dir=str(tmp_path),
        context="friend", num_speakers=2, audio_duration=15.8,
        speaker_counts={"Speaker A": 2, "Speaker B": 1},
        prompts_dir=str(prompts_dir), analysis_model=model,
        anthropic_api_key="fake-key", gemini_api_key="fake-key",
        on_warning=notes.append if notes is not None else None,
    )
    kwargs.update(overrides)
    return report.run(**kwargs)


def _saved_reports(tmp_path):
    return [f for f in os.listdir(tmp_path) if f.endswith("_report.md")]


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _fell_back(model, reason):
    return (f"Report model {model} declined or returned nothing ({reason}); "
            f"fell back to {_HAIKU}.")


def test_claude_refusal_falls_back_to_haiku(tmp_path, sample_segments, monkeypatch):
    requests = _fake_claude(
        monkeypatch, _refusal("PARTIAL ## Overall Vibe"), _claude_text(_GOOD)
    )
    notes = []
    content = _read(_run_checked(tmp_path, sample_segments, notes=notes))

    assert [r["model"] for r in requests] == [_SONNET, _HAIKU]
    expected = _fell_back(_SONNET, "refusal")
    assert notes == [expected]
    assert f"**Model:** {_HAIKU}  " in content
    assert f"**Warning:** {expected}  " in content
    assert _GOOD in content
    assert "PARTIAL" not in content
    # The retry gets the same request: the warning is not fed back to the model.
    assert requests[1]["messages"] == requests[0]["messages"]
    assert requests[1]["system"] == requests[0]["system"]


def test_claude_refusal_reason_names_the_category(tmp_path, sample_segments, monkeypatch):
    refused = _refusal()
    refused.stop_details.category = "general_harms"
    _fake_claude(monkeypatch, refused, _claude_text(_GOOD))
    notes = []
    _run_checked(tmp_path, sample_segments, notes=notes)
    assert notes == [_fell_back(_SONNET, "refusal, category general_harms")]


@pytest.mark.parametrize("blocks,stop_reason", [
    ([], "end_turn"),
    ([_block("thinking")], "end_turn"),
    ([_block("text", "  \n\t")], "end_turn"),
    ([_block("thinking")], "max_tokens"),
])
def test_claude_empty_text_falls_back(tmp_path, sample_segments, monkeypatch, blocks, stop_reason):
    _fake_claude(monkeypatch, _claude_message(blocks, stop_reason), _claude_text(_GOOD))
    notes = []
    content = _read(_run_checked(tmp_path, sample_segments, notes=notes))
    assert notes == [_fell_back(_SONNET, f"empty response, stop_reason {stop_reason}")]
    assert _GOOD in content


def test_report_with_no_expected_section_falls_back(tmp_path, sample_segments, monkeypatch):
    """A refusal written as ordinary text ends normally; the sections give it away."""
    text = (
        "**Speaker identification confidence:** Low\n\n"
        "I can't help with analysing the overall vibe of this one."
    )
    _fake_claude(monkeypatch, _claude_text(text), _claude_text(_GOOD))
    notes = []
    _run_checked(tmp_path, sample_segments, notes=notes)
    assert notes == [_fell_back(_SONNET, "none of the expected report sections")]


@pytest.mark.parametrize("text", [
    "## Overall Vibe\nOnly one of them.",
    "### 2. Conversation balance:\nNumbered, lower case, colon.",
    "**Overall Vibe**\nBold instead of a heading.",
    "Conversation Balance\n---\nUnderlined heading.",
])
def test_one_expected_section_in_any_heading_style_is_enough(tmp_path, sample_segments, monkeypatch, text):
    requests = _fake_claude(monkeypatch, _claude_text(text))
    notes = []
    _run_checked(tmp_path, sample_segments, notes=notes)
    assert len(requests) == 1 and notes == []


@pytest.mark.parametrize("prompt", [
    "Just describe the call.",
    "## Rules\nBe brief.\n\n## Tone\nBe kind.",
])
def test_prompt_without_a_section_list_skips_the_section_check(tmp_path, sample_segments, monkeypatch, prompt):
    """A user-edited prompt must not get every report thrown away."""
    requests = _fake_claude(monkeypatch, _claude_text("It was a short, friendly call."))
    prompts_dir = tmp_path / "custom"
    prompts_dir.mkdir()
    (prompts_dir / "friend.md").write_text(prompt, encoding="utf-8")
    _run_checked(tmp_path, sample_segments, prompts_dir=str(prompts_dir))
    assert len(requests) == 1


@pytest.mark.parametrize("context", _PROMPT_CONTEXTS)
def test_every_prompt_file_lists_sections_to_check(context):
    sections = report._expected_sections(_load_prompt(context, _PROMPTS_DIR))
    assert len(sections) >= 5, f"{context}: {sections}"


@pytest.mark.parametrize("response,reason", [
    (_gemini(), "empty response, finish_reason STOP"),
    (_gemini("   \n"), "empty response, finish_reason STOP"),
    (_gemini(block_reason="PROHIBITED_CONTENT"), "prompt blocked: PROHIBITED_CONTENT"),
    (_gemini("Half of a ## Overall Vibe", finish="SAFETY"), "finish_reason SAFETY"),
    (_gemini(finish="RECITATION"), "finish_reason RECITATION"),
], ids=["empty-candidate", "whitespace", "no-candidates", "safety-partial", "recitation"])
def test_gemini_declined_or_empty_falls_back_to_haiku(tmp_path, sample_segments, monkeypatch, response, reason):
    models = _fake_gemini(monkeypatch, response)
    requests = _fake_claude(monkeypatch, _claude_text(_GOOD))
    notes = []
    content = _read(_run_checked(tmp_path, sample_segments, model="gemini-helium", notes=notes))

    assert models == ["gemini-helium"]
    assert [r["model"] for r in requests] == [_HAIKU]
    assert notes == [_fell_back("gemini-helium", reason)]
    assert f"**Model:** {_HAIKU}  " in content
    assert "Half of a" not in content


def test_gemini_decline_without_an_anthropic_key(tmp_path, sample_segments, monkeypatch):
    _fake_gemini(monkeypatch, _gemini())
    requests = _fake_claude(monkeypatch)
    with pytest.raises(report.ReportUnavailable) as exc:
        _run_checked(tmp_path, sample_segments, model="gemini-helium", anthropic_api_key="")
    assert str(exc.value) == (
        "No report: gemini-helium declined or returned nothing (empty response, "
        f"finish_reason STOP), and there is no ANTHROPIC_API_KEY for the retry on {_HAIKU}."
    )
    assert requests == []
    assert _saved_reports(tmp_path) == []


def test_fallback_failure_saves_no_report(tmp_path, sample_segments, monkeypatch):
    requests = _fake_claude(monkeypatch, _refusal(), _claude_message([]))
    notes = []
    with pytest.raises(report.ReportUnavailable) as exc:
        _run_checked(tmp_path, sample_segments, notes=notes)
    assert str(exc.value) == (
        f"No report: {_SONNET} declined or returned nothing (refusal), and the retry "
        f"on {_HAIKU} failed (empty response, stop_reason end_turn)."
    )
    assert [r["model"] for r in requests] == [_SONNET, _HAIKU]
    assert notes == []
    assert _saved_reports(tmp_path) == []


def test_fallback_api_error_is_named_without_its_message(tmp_path, sample_segments, monkeypatch):
    class OverloadedError(Exception):
        status_code = 529

    _fake_claude(monkeypatch, _refusal(), OverloadedError("request id req_123 secret-detail"))
    with pytest.raises(report.ReportUnavailable) as exc:
        _run_checked(tmp_path, sample_segments)
    assert str(exc.value).endswith(f"the retry on {_HAIKU} failed (OverloadedError 529).")
    assert "secret-detail" not in str(exc.value)


def test_selected_haiku_is_retried_once(tmp_path, sample_segments, monkeypatch):
    requests = _fake_claude(monkeypatch, _refusal(), _claude_text(_GOOD))
    notes = []
    _run_checked(tmp_path, sample_segments, model=_HAIKU, notes=notes)
    assert [r["model"] for r in requests] == [_HAIKU, _HAIKU]
    assert notes == [
        f"Report model {_HAIKU} declined or returned nothing (refusal); retried on {_HAIKU}."
    ]


def test_haiku_is_not_asked_twice_after_an_api_error_fallback(tmp_path, sample_segments, monkeypatch):
    requests = _fake_claude(monkeypatch, RuntimeError("boom"), _refusal())
    notes = []
    with pytest.raises(report.ReportUnavailable) as exc:
        _run_checked(tmp_path, sample_segments, notes=notes)
    assert notes == []
    assert str(exc.value) == (
        f"No report: {_HAIKU} declined or returned nothing (refusal) after {_SONNET} failed."
    )
    assert [r["model"] for r in requests] == [_SONNET, _HAIKU]
    assert _saved_reports(tmp_path) == []


# -- chunked transcripts (over _CHUNK_CHARS) ---------------------------------

@pytest.fixture
def long_segments():
    """About 600k characters of transcript: two chunks."""
    return [
        {"start": float(i), "end": i + 1.0, "speaker": "Speaker A", "text": "word " * 200}
        for i in range(600)
    ]


def test_long_segments_really_are_chunked(long_segments):
    text = report._build_transcript_text(long_segments)
    assert len(text) > 500_000
    assert len(_split_transcript(text)) == 2


def test_chunk_refusal_falls_back_for_that_chunk(tmp_path, long_segments, monkeypatch):
    requests = _fake_claude(
        monkeypatch, _refusal(), _claude_text(_GOOD), _claude_text(_GOOD), _claude_text(_GOOD)
    )
    notes = []
    content = _read(_run_checked(tmp_path, long_segments, notes=notes))

    assert [r["model"] for r in requests] == [_SONNET, _HAIKU, _SONNET, _SONNET]
    assert notes == [_fell_back(_SONNET, "refusal")]
    assert f"**Warning:** {notes[0]}  " in content


def test_repeated_chunk_fallbacks_warn_once(tmp_path, long_segments, monkeypatch):
    _fake_claude(
        monkeypatch,
        _refusal(), _claude_text(_GOOD), _refusal(), _claude_text(_GOOD), _claude_text(_GOOD),
    )
    notes = []
    _run_checked(tmp_path, long_segments, notes=notes)
    assert notes == [_fell_back(_SONNET, "refusal")]


def test_chunk_that_fails_twice_stops_the_report(tmp_path, long_segments, monkeypatch):
    """No synthesis around a missing part, and no further chunks are paid for."""
    requests = _fake_claude(monkeypatch, _refusal(), _refusal())
    with pytest.raises(report.ReportUnavailable):
        _run_checked(tmp_path, long_segments)
    assert len(requests) == 2
    assert _saved_reports(tmp_path) == []


def test_empty_synthesis_falls_back(tmp_path, long_segments, monkeypatch):
    requests = _fake_claude(
        monkeypatch,
        _claude_text(_GOOD), _claude_text(_GOOD), _claude_message([]), _claude_text(_GOOD),
    )
    notes = []
    _run_checked(tmp_path, long_segments, notes=notes)
    assert [r["model"] for r in requests] == [_SONNET, _SONNET, _SONNET, _HAIKU]
    assert notes == [_fell_back(_SONNET, "empty response, stop_reason end_turn")]


def test_synthesis_without_sections_falls_back(tmp_path, long_segments, monkeypatch):
    requests = _fake_claude(
        monkeypatch,
        _claude_text(_GOOD), _claude_text(_GOOD),
        _claude_text("I am unable to combine these."), _claude_text(_GOOD),
    )
    _run_checked(tmp_path, long_segments, notes=[])
    assert [r["model"] for r in requests][-1] == _HAIKU
    assert "Keep the section headings" in requests[2]["system"]


# ---------------------------------------------------------------------------
# A fallback after an API error is reported to the client
# ---------------------------------------------------------------------------

_SECRET = "req_123 secret-detail"


def _claude_api_error(status=529):
    import anthropic

    return anthropic.InternalServerError(
        _SECRET, response=MagicMock(status_code=status), body=None
    )


def _gemini_503():
    from google.genai import errors

    return errors.ServerError(
        503, {"error": {"code": 503, "message": _SECRET, "status": "UNAVAILABLE"}}
    )


def _failed(model, reason, fallback):
    return f"Report model {model} failed ({reason}); fell back to {fallback}."


_CLAUDE_FAILED = _failed(_SONNET, "InternalServerError 529", _HAIKU)
_GEMINI_FAILED = _failed("gemini-4-carbon", "ServerError 503", "gemini-helium")


def test_claude_api_error_fallback_is_reported(tmp_path, sample_segments, monkeypatch):
    requests = _fake_claude(monkeypatch, _claude_api_error(), _claude_text(_GOOD))
    notes = []
    content = _read(_run_checked(tmp_path, sample_segments, notes=notes))

    assert [r["model"] for r in requests] == [_SONNET, _HAIKU]
    assert notes == [_CLAUDE_FAILED]
    assert f"**Warning:** {_CLAUDE_FAILED}  " in content
    assert f"**Model:** {_HAIKU}  " in content
    assert "secret-detail" not in content


@pytest.mark.parametrize("first,reason", [
    (RuntimeError(_SECRET), "RuntimeError"),
    (_claude_message([_block("text", "Half a rep")], "max_tokens"),
     "output cut off at the token limit"),
], ids=["no-status", "truncated"])
def test_claude_fallback_reason_holds_no_error_text(tmp_path, sample_segments, monkeypatch, first, reason):
    _fake_claude(monkeypatch, first, _claude_text(_GOOD))
    notes = []
    _run_checked(tmp_path, sample_segments, notes=notes)
    assert notes == [_failed(_SONNET, reason, _HAIKU)]


def test_gemini_503_fallback_is_reported(tmp_path, sample_segments, monkeypatch):
    models = _fake_gemini(monkeypatch, _gemini_503(), _gemini(_GOOD))
    notes = []
    content = _read(
        _run_checked(tmp_path, sample_segments, model="gemini-4-carbon", notes=notes)
    )

    assert models == ["gemini-4-carbon", "gemini-helium"]
    assert notes == [_GEMINI_FAILED]
    assert f"**Warning:** {_GEMINI_FAILED}  " in content
    assert "**Model:** gemini-helium  " in content
    assert "secret-detail" not in content


def test_claude_chunked_fallbacks_are_reported_once(tmp_path, long_segments, monkeypatch):
    """Both chunks and the synthesis pass fail the same way."""
    requests = _fake_claude(
        monkeypatch,
        *(item for _ in range(3) for item in (_claude_api_error(), _claude_text(_GOOD))),
    )
    notes = []
    content = _read(_run_checked(tmp_path, long_segments, notes=notes))
    assert len(requests) == 6
    assert notes == [_CLAUDE_FAILED]
    assert content.count(_CLAUDE_FAILED) == 1


def test_gemini_chunked_fallbacks_are_reported_once(tmp_path, long_segments, monkeypatch):
    models = _fake_gemini(
        monkeypatch,
        *(item for _ in range(3) for item in (_gemini_503(), _gemini(_GOOD))),
    )
    notes = []
    content = _read(
        _run_checked(tmp_path, long_segments, model="gemini-4-carbon", notes=notes)
    )
    assert len(models) == 6
    assert notes == [_GEMINI_FAILED]
    assert content.count(_GEMINI_FAILED) == 1


@pytest.mark.parametrize("helium", [
    _gemini(), _gemini("I cannot help with that."),
], ids=["empty", "no-sections"])
def test_gemini_fallback_that_declines_reports_both_steps(tmp_path, sample_segments, monkeypatch, helium):
    _fake_gemini(monkeypatch, _gemini_503(), helium)
    _fake_claude(monkeypatch, _claude_text(_GOOD))
    notes = []
    _run_checked(tmp_path, sample_segments, model="gemini-4-carbon", notes=notes)
    assert len(notes) == 2
    assert notes[0] == _GEMINI_FAILED
    assert notes[1].startswith("Report model gemini-helium declined or returned nothing (")
    assert notes[1].endswith(f"; fell back to {_HAIKU}.")


@pytest.mark.parametrize("model", [_SONNET, "gemini-4-carbon"])
def test_fallback_that_also_errors_reports_nothing(tmp_path, sample_segments, monkeypatch, model):
    """The error propagates as before; there is no report to attach a note to."""
    _fake_claude(monkeypatch, _claude_api_error(), _claude_api_error())
    _fake_gemini(monkeypatch, _gemini_503(), _gemini_503())
    notes = []
    with pytest.raises(Exception, match="secret-detail"):
        _run_checked(tmp_path, sample_segments, model=model, notes=notes)
    assert notes == []
    assert _saved_reports(tmp_path) == []

