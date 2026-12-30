"""Tests for config.py — Settings dataclass and validation."""

import ast
from pathlib import Path

import pytest
from dotenv import dotenv_values

import config
from config import Settings, VALID_CONTEXTS


def test_default_values():
    """Settings have sensible defaults when env vars not set."""
    s = Settings()
    assert s.context in VALID_CONTEXTS
    assert s.whisper_model == "medium"
    assert s.transcription_mode in ("accurate", "fast")
    assert isinstance(s.speaker_names, list)
    assert isinstance(s.word_timestamps, bool)


def test_context_default_is_date(monkeypatch):
    """Default context is date when env var is not set."""
    monkeypatch.delenv("CONVERSATION_CONTEXT", raising=False)
    s = Settings()
    assert s.context == "date"


def test_env_example_context_is_the_code_default(monkeypatch):
    """A .env copied from the example must give the same context as no .env."""
    monkeypatch.delenv("CONVERSATION_CONTEXT", raising=False)
    example = dotenv_values(_REPO_ROOT / ".env.example", encoding="utf-8")
    assert example["CONVERSATION_CONTEXT"] == Settings().context == "date"


def test_num_speakers_default_is_none(monkeypatch):
    """Default num_speakers is None (auto-detect) when env var is not set."""
    monkeypatch.delenv("NUM_SPEAKERS", raising=False)
    s = Settings()
    assert s.num_speakers is None


def test_whisper_model_default_is_medium(monkeypatch):
    """Default whisper model is medium when env var is not set."""
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    s = Settings()
    assert s.whisper_model == "medium"


def test_transcription_mode_default_is_accurate(monkeypatch):
    """Default transcription mode is accurate when env var is not set."""
    monkeypatch.delenv("TRANSCRIPTION_MODE", raising=False)
    s = Settings()
    assert s.transcription_mode == "accurate"


def test_override_context():
    """settings.override(context='work') changes context."""
    s = Settings()
    s.override(context="work")
    assert s.context == "work"


def test_override_num_speakers():
    """settings.override(num_speakers=3) changes num_speakers."""
    s = Settings()
    s.override(num_speakers=3)
    assert s.num_speakers == 3


def test_override_speaker_names():
    """settings.override(speaker_names=['Alice', 'Bob']) sets names."""
    s = Settings()
    s.override(speaker_names=["Alice", "Bob"])
    assert s.speaker_names == ["Alice", "Bob"]


def test_override_invalid_context_raises():
    """override() raises ValueError for an invalid context."""
    s = Settings()
    with pytest.raises(ValueError, match="--context must be one of"):
        s.override(context="invalid_context")


def test_override_invalid_num_speakers_raises():
    """override() raises ValueError for num_speakers < 1."""
    s = Settings()
    with pytest.raises(ValueError, match="--num-speakers must be a positive integer"):
        s.override(num_speakers=0)


@pytest.mark.parametrize("env_var, attr", [
    ("HUGGINGFACE_TOKEN", "huggingface_token"),
    ("GEMINI_API_KEY", "gemini_api_key"),
    ("ANTHROPIC_API_KEY", "anthropic_api_key"),
])
def test_repr_contains_no_secret_values(monkeypatch, env_var, attr):
    """The repr ends up in error messages and test output, so it must not carry keys."""
    monkeypatch.setenv(env_var, "sentinel-secret-value")
    s = Settings()
    assert getattr(s, attr) == "sentinel-secret-value"
    assert "sentinel-secret-value" not in repr(s)


def test_validate_for_diarization_names_both_gated_models():
    """Stage 2 needs the license accepted on two models, so the error names both."""
    s = Settings()
    s.huggingface_token = ""
    with pytest.raises(EnvironmentError, match="HUGGINGFACE_TOKEN") as raised:
        s.validate_for_diarization()
    message = str(raised.value)
    assert "https://huggingface.co/pyannote/speaker-diarization-3.1" in message
    assert "https://huggingface.co/pyannote/segmentation-3.0" in message


def test_validate_for_report_raises_without_gemini_key(monkeypatch):
    """validate_for_report() raises EnvironmentError if GEMINI_API_KEY not set for gemini model."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s = Settings()
    s.gemini_api_key = ""
    with pytest.raises(EnvironmentError, match="GEMINI_API_KEY"):
        s.validate_for_report("gemini-helium")


def test_validate_for_report_passes_with_gemini_key(monkeypatch):
    """validate_for_report() passes when GEMINI_API_KEY is set for gemini model."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    s = Settings()
    s.validate_for_report("gemini-helium")  # should not raise


def test_validate_for_report_raises_without_anthropic_key(monkeypatch):
    """validate_for_report() raises EnvironmentError if ANTHROPIC_API_KEY not set for claude model."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = Settings()
    s.anthropic_api_key = ""
    with pytest.raises(EnvironmentError, match="ANTHROPIC_API_KEY"):
        s.validate_for_report("claude-haiku-5-5")


def test_validate_for_report_passes_with_anthropic_key(monkeypatch):
    """validate_for_report() passes when ANTHROPIC_API_KEY is set for claude model."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    s = Settings()
    s.anthropic_api_key = "test-key"
    s.validate_for_report("claude-haiku-5-5")  # should not raise


def test_invalid_context_env_var_defaults_to_date(monkeypatch):
    """Invalid CONVERSATION_CONTEXT env var falls back to 'date'."""
    monkeypatch.setenv("CONVERSATION_CONTEXT", "nonsense")
    s = Settings()
    assert s.context == "date"


def test_num_speakers_parsed_from_env(monkeypatch):
    """NUM_SPEAKERS env var is parsed as int."""
    monkeypatch.setenv("NUM_SPEAKERS", "3")
    s = Settings()
    assert s.num_speakers == 3


def test_speaker_names_parsed_from_env(monkeypatch):
    """SPEAKER_NAMES env var is parsed as a list."""
    monkeypatch.setenv("SPEAKER_NAMES", "Alice,Bob")
    s = Settings()
    assert s.speaker_names == ["Alice", "Bob"]


def test_word_timestamps_false_by_default(monkeypatch):
    """WORD_TIMESTAMPS is False when env var is not set."""
    monkeypatch.delenv("WORD_TIMESTAMPS", raising=False)
    s = Settings()
    assert s.word_timestamps is False


def test_word_timestamps_true_when_set(monkeypatch):
    """WORD_TIMESTAMPS is True when env var is 'true'."""
    monkeypatch.setenv("WORD_TIMESTAMPS", "true")
    s = Settings()
    assert s.word_timestamps is True


def test_release_whisper_after_job_on_by_default(monkeypatch):
    """RELEASE_WHISPER_AFTER_JOB unset or blank means release."""
    monkeypatch.delenv("RELEASE_WHISPER_AFTER_JOB", raising=False)
    assert Settings().release_whisper_after_job is True
    monkeypatch.setenv("RELEASE_WHISPER_AFTER_JOB", "")
    assert Settings().release_whisper_after_job is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", " OFF "])
def test_release_whisper_after_job_off_values(monkeypatch, value):
    """RELEASE_WHISPER_AFTER_JOB=0 (or false/no/off) keeps the model until exit."""
    monkeypatch.setenv("RELEASE_WHISPER_AFTER_JOB", value)
    assert Settings().release_whisper_after_job is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_release_whisper_after_job_on_values(monkeypatch, value):
    monkeypatch.setenv("RELEASE_WHISPER_AFTER_JOB", value)
    assert Settings().release_whisper_after_job is True


# ---------------------------------------------------------------------------
# DIARIZATION_BATCH_SIZE
# ---------------------------------------------------------------------------

def _batch_size_from(monkeypatch, capsys, value):
    """(batch size, lines printed) for one env value; None means unset."""
    if value is None:
        monkeypatch.delenv("DIARIZATION_BATCH_SIZE", raising=False)
    else:
        monkeypatch.setenv("DIARIZATION_BATCH_SIZE", value)
    monkeypatch.setattr(config, "_printed_once", set())
    capsys.readouterr()
    settings = Settings()
    lines = [l for l in capsys.readouterr().out.splitlines() if "DIARIZATION" in l]
    return settings.diarization_batch_size, lines


@pytest.mark.parametrize("value, expected", [("32", 32), ("16", 16), ("8", 8), ("1", 1),
                                             (" 4 ", 4), ("64", 64)])
def test_diarization_batch_size_is_parsed_silently(monkeypatch, capsys, value, expected):
    assert _batch_size_from(monkeypatch, capsys, value) == (expected, [])


@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_missing_diarization_batch_size_is_16_with_one_line(monkeypatch, capsys, value):
    assert _batch_size_from(monkeypatch, capsys, value) == (
        16, ["[config] DIARIZATION_BATCH_SIZE is not set; using 16."]
    )


@pytest.mark.parametrize("value", ["0", "-3", "abc", "8.5", "\u00b2"])
def test_invalid_diarization_batch_size_is_16_with_one_line(monkeypatch, capsys, value):
    assert _batch_size_from(monkeypatch, capsys, value) == (
        16,
        [f"[config] Warning: DIARIZATION_BATCH_SIZE {ascii(value)} is not a whole "
         "number of 1 or more; using 16."],
    )


def test_diarization_batch_size_line_is_printed_once_per_process(monkeypatch, capsys):
    """api.py builds Settings() at import and again when the server starts."""
    _batch_size_from(monkeypatch, capsys, "nonsense")

    assert Settings().diarization_batch_size == 16
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# PIPELINE_SEED
# ---------------------------------------------------------------------------

def _seed_from(monkeypatch, capsys, value):
    """(seed, lines printed) for one env value; None means unset."""
    if value is None:
        monkeypatch.delenv("PIPELINE_SEED", raising=False)
    else:
        monkeypatch.setenv("PIPELINE_SEED", value)
    monkeypatch.setattr(config, "_printed_once", set())
    capsys.readouterr()
    settings = Settings()
    lines = [l for l in capsys.readouterr().out.splitlines() if "PIPELINE_SEED" in l]
    return settings.pipeline_seed, lines


@pytest.mark.parametrize("value, expected", [(None, 0), ("", 0), ("   ", 0), ("0", 0),
                                             ("7", 7), (" 42 ", 42),
                                             ("4294967295", 4294967295)])
def test_pipeline_seed_is_parsed_silently(monkeypatch, capsys, value, expected):
    assert _seed_from(monkeypatch, capsys, value) == (expected, [])


# 2**32 and up: ctranslate2 takes a 32-bit seed and raises on anything larger,
# which would fail a job in Stage 3 after Stage 2 had finished.
@pytest.mark.parametrize("value", ["-1", "abc", "1.5", "4294967296"])
def test_invalid_pipeline_seed_is_0_with_one_line(monkeypatch, capsys, value):
    assert _seed_from(monkeypatch, capsys, value) == (
        0,
        [f"[config] Warning: PIPELINE_SEED {ascii(value)} is not a whole "
         "number from 0 to 4294967295; using 0."],
    )


# ---------------------------------------------------------------------------
# .env.example and config.py name the same settings. .env is never opened.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Listed in .env.example although config.py does not read it: PyTorch does, and
# without it Stage 2 crashes on torch 2.5.x. api.py has a fallback; the CLI
# relies on .env.
_READ_BY_LIBRARIES = {"CUDA_LAUNCH_BLOCKING"}


def _settings_config_reads() -> set:
    """Every environment variable name config.py reads.

    Parsed rather than searched for, so names inside error messages and
    comments do not count.
    """
    names = set()
    tree = ast.parse((_REPO_ROOT / "config.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) in (
            "os.getenv", "os.environ.get",
        ):
            key = node.args[0]
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ":
            key = node.slice
        else:
            continue
        assert isinstance(key, ast.Constant), (
            f"config.py line {node.lineno} reads a variable whose name is not a "
            "literal, so this check cannot see it"
        )
        names.add(key.value)
    return names


def _settings_in_env_example() -> set:
    return set(dotenv_values(_REPO_ROOT / ".env.example", encoding="utf-8"))


def test_env_example_lists_every_setting_config_reads():
    missing = _settings_config_reads() - _settings_in_env_example()
    assert not missing, f"read by config.py, not in .env.example: {sorted(missing)}"


def test_env_example_lists_nothing_config_does_not_read():
    extra = _settings_in_env_example() - _settings_config_reads() - _READ_BY_LIBRARIES
    assert not extra, f"in .env.example, not read by config.py: {sorted(extra)}"
