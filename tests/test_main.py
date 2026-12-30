"""CLI handling of a Stage 5 report that fell back or could not be produced."""

import json
import sys
import types

import pytest

# Same stubs as test_api.py: main.py imports the heavy stages at module level.
for _mod in ("stages.diarize", "stages.preprocess", "stages.transcribe"):
    if _mod not in sys.modules:
        sys.modules[_mod] = types.ModuleType(_mod)

import main as cli

_NOTE = ("Report model claude-sonnet-5-6 declined or returned nothing (refusal); "
         "fell back to claude-haiku-5-5.")
_NO_REPORT = "No report: claude-sonnet-5-6 declined or returned nothing (refusal)."
_SEGMENTS = [{"start": 0.0, "end": 2.0, "label": "SPEAKER_00", "speaker": "Speaker A", "text": "hi"}]


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """Run main() in tmp_path with every heavy stage faked."""
    monkeypatch.chdir(tmp_path)
    saved = dict(cli.settings.__dict__)
    monkeypatch.setattr(cli, "_check_ffmpeg", lambda: None)
    monkeypatch.setattr(cli, "_print_device_info", lambda: None)
    monkeypatch.setattr(cli.settings, "validate_for_report", lambda model: None)
    monkeypatch.setattr(cli.preprocess, "run", lambda **kw: "clean.wav", raising=False)
    monkeypatch.setattr(cli.diarize, "run", lambda **kw: [dict(s) for s in _SEGMENTS], raising=False)
    monkeypatch.setattr(cli.transcribe, "run", lambda **kw: [dict(s) for s in _SEGMENTS], raising=False)
    (tmp_path / "call.mp3").write_bytes(b"not really audio")
    (tmp_path / "t.json").write_text(
        json.dumps({"metadata": {}, "transcript": _SEGMENTS}), encoding="utf-8"
    )
    yield tmp_path
    cli.settings.__dict__.clear()
    cli.settings.__dict__.update(saved)


def _main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    cli.main()


def _fell_back(**kwargs):
    kwargs["on_warning"](_NOTE)
    with open("output/call_report.md", "w", encoding="utf-8") as f:
        f.write("# Call Analysis Report\n")
    return "output/call_report.md"


def _unavailable(**kwargs):
    raise cli.report.ReportUnavailable(_NO_REPORT)


def test_full_run_without_a_report_still_finishes(cli_env, monkeypatch, capsys):
    monkeypatch.setattr(cli.report, "run", _unavailable)
    _main(monkeypatch, "--input", "call.mp3", "--report")
    out = capsys.readouterr().out
    assert f"[error] Stage 5 (report): {_NO_REPORT}" in out
    summary = out[out.index("Pipeline complete!"):]
    assert "Transcript:" in summary and "JSON:" in summary
    assert "Report:  " not in summary
    assert f"Warning:      {_NO_REPORT}" in summary
    assert list((cli_env / "output").glob("*.json"))


def test_full_run_lists_the_fallback_warning(cli_env, monkeypatch, capsys):
    monkeypatch.setattr(cli.report, "run", _fell_back)
    _main(monkeypatch, "--input", "call.mp3", "--report")
    out = capsys.readouterr().out
    assert f"Warning:      {_NOTE}" in out[out.index("Pipeline complete!"):]


def test_from_json_lists_the_fallback_warning(cli_env, monkeypatch, capsys):
    monkeypatch.setattr(cli.report, "run", _fell_back)
    _main(monkeypatch, "--from-json", "t.json")
    out = capsys.readouterr().out
    assert f"Warning:  {_NOTE}" in out[out.index("Report complete!"):]


def test_from_json_without_a_report_exits_with_the_reason(cli_env, monkeypatch, capsys):
    """The report is the only thing this mode produces."""
    monkeypatch.setattr(cli.report, "run", _unavailable)
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, "--from-json", "t.json")
    assert exc.value.code == 1
    assert _NO_REPORT in capsys.readouterr().out
