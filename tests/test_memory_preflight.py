"""
Tests for Stage 2's memory preflight (stages/diarize.py).

A second exception to the rule against unit tests for stages/diarize.py: no
model, no GPU and no audio beyond a generated file of silence. The commit
numbers and the process list are mocked. The two Windows-only tests at the end
call the real queries, because a mock cannot catch a wrong ctypes struct.

The names of running programs go to the server terminal only: the error raised
here reaches the browser. tests/test_api.py checks that end to end.

Uses the private copy of diarize.py that tests/test_diarize_reid.py loads
without pyannote.
"""

import io
import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf

from tests.test_diarize_reid import diarize


@pytest.fixture
def two_minute_wav(tmp_path):
    """120 s of silence at a low sample rate: only its duration is read."""
    path = str(tmp_path / "clean.wav")
    sf.write(path, np.zeros(120_000, dtype=np.float32), 1000)
    return path


# Unsorted, and this process is the largest entry so that exclusion shows.
def _processes():
    return [
        ("zz-editor.exe", 22, 900.0),
        ("zz-browser.exe", 11, 3000.0),
        ("python.exe", os.getpid(), 9999.0),
        ("zz-small.exe", 77, 5.0),
        ("zz-antivirus.exe", 33, 700.0),
        ("zz-browser.exe", 44, 650.0),
        ("zz-chat.exe", 55, 600.0),
        ("Memory Compression", 88, 20.0),
        ("zz-tiny.exe", 66, 10.0),
    ]


def _mock_memory(monkeypatch, free_mb, limit_mb=16 * 1024, committed_mb=512.0,
                 processes=_processes):
    """Mock the commit numbers and process list; return the list of lister calls."""
    calls = []

    def fake_list():
        calls.append(1)
        return processes()

    status = None if free_mb is None else (free_mb, limit_mb)
    # Pinned: a .env with another DIARIZATION_BATCH_SIZE must not change these.
    monkeypatch.setattr(diarize.settings, "diarization_batch_size", 16)
    monkeypatch.setattr(diarize, "_commit_status_mb", lambda: status)
    monkeypatch.setattr(diarize, "_process_commit_mb", lambda: committed_mb)
    monkeypatch.setattr(diarize, "_process_commit_list", fake_list)
    return calls


# The whole error: estimate, commit numbers and generic advice.
_ERROR_LINES = [
    "not enough memory for Stage 2. This 2 minute recording needs roughly 3.5 GB "
    "more commit headroom and only 1.0 GB is available.",
    "  - close other applications and retry, or",
    "  - raise the Windows page file size, or",
    "  - split the recording into shorter files.",
    "Estimated peak 4.0 GB (a measured 4.0 GB base for torch, CUDA and the "
    "pyannote models at batch size 16, plus 100 MB per hour of audio), of which "
    "0.5 GB is already committed.",
    "System commit limit 16.0 GB, currently free 1.0 GB.",
    "The biggest memory users are listed in the server window.",
]

_HEADING = "[Stage 2] Not enough memory. Top apps by commit, excluding this process:"
_UNAVAILABLE = "[Stage 2] Top apps by commit: not available."


def _fail_preflight(wav):
    """Run the check expecting a shortfall; return the error's lines."""
    with pytest.raises(RuntimeError) as excinfo:
        diarize._check_memory_headroom(wav)
    return str(excinfo.value).split("\n")


def test_shortfall_error_carries_numbers_and_advice_only(monkeypatch, two_minute_wav):
    _mock_memory(monkeypatch, free_mb=1024.0)

    assert _fail_preflight(two_minute_wav) == _ERROR_LINES


def test_server_output_lists_the_top_five_apps(monkeypatch, two_minute_wav, capsys):
    _mock_memory(monkeypatch, free_mb=1024.0)

    _fail_preflight(two_minute_wav)

    assert capsys.readouterr().out.splitlines() == [
        _HEADING,
        "[Stage 2]   zz-browser: 3.6 GB (2 processes)",
        "[Stage 2]   zz-editor: 0.9 GB (1 process)",
        "[Stage 2]   zz-antivirus: 0.7 GB (1 process)",
        "[Stage 2]   zz-chat: 0.6 GB (1 process)",
        "[Stage 2]   Memory Compression: 0.0 GB (1 process)",
    ]


def test_many_small_processes_of_one_app_are_summed(monkeypatch, two_minute_wav, capsys):
    """No single one is large; together they outrank a 2000 MB process.

    The casing and ".exe" suffix vary, and this process shares the app's name so
    that it would be counted if exclusion went by group rather than by PID.
    """
    spellings = ["msedge.exe", "MSEdge.EXE", "msedge"]
    processes = [("zz-big.exe", 1, 2000.0), ("msedge.exe", os.getpid(), 9999.0)]
    processes += [(spellings[i % 3], 100 + i, 121.0) for i in range(22)]
    _mock_memory(monkeypatch, free_mb=1024.0, processes=lambda: processes)

    _fail_preflight(two_minute_wav)

    assert capsys.readouterr().out.splitlines() == [
        _HEADING,
        "[Stage 2]   msedge: 2.6 GB (22 processes)",
        "[Stage 2]   zz-big: 2.0 GB (1 process)",
    ]


def test_enough_memory_passes_silently_without_listing_processes(
    monkeypatch, two_minute_wav, capsys
):
    calls = _mock_memory(monkeypatch, free_mb=8000.0)

    assert diarize._check_memory_headroom(two_minute_wav) is None
    assert calls == []
    assert capsys.readouterr().out == ""


def test_unreadable_commit_numbers_skip_the_check(monkeypatch, two_minute_wav):
    calls = _mock_memory(monkeypatch, free_mb=None)

    assert diarize._check_memory_headroom(two_minute_wav) is None
    assert calls == []


def _raise():
    raise OSError("enumeration refused")


@pytest.mark.parametrize("processes", [_raise, lambda: []], ids=["raises", "empty"])
def test_shortfall_is_still_reported_when_processes_cannot_be_listed(
    monkeypatch, two_minute_wav, capsys, processes
):
    _mock_memory(monkeypatch, free_mb=1024.0, processes=processes)

    assert _fail_preflight(two_minute_wav) == _ERROR_LINES
    assert capsys.readouterr().out.splitlines() == [_UNAVAILABLE]


def test_app_name_the_terminal_cannot_encode_does_not_replace_the_error(
    monkeypatch, two_minute_wav
):
    """A piped cp1252 stdout cannot encode every name (KNOWN-ISSUES.md §3)."""
    _mock_memory(monkeypatch, free_mb=1024.0,
                 processes=lambda: [("zz-\u2265.exe", 11, 2048.0)])
    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)

    assert _fail_preflight(two_minute_wav) == _ERROR_LINES
    stdout.flush()
    assert "zz-?: 2.0 GB (1 process)" in raw.getvalue().decode("cp1252")


class _BrokenStdout:
    encoding = "utf-8"

    def write(self, text):
        raise OSError("pipe closed")

    def flush(self):
        pass


def test_broken_stdout_does_not_replace_the_error(monkeypatch, two_minute_wav):
    _mock_memory(monkeypatch, free_mb=1024.0)
    monkeypatch.setattr(sys, "stdout", _BrokenStdout())

    assert _fail_preflight(two_minute_wav) == _ERROR_LINES


# ---------------------------------------------------------------------------
# The estimate depends on the batch size
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "batch_size, base_mb",
    [
        (4, 2950), (8, 3250), (16, 4100), (32, 5700),       # measured sizes
        (1, 2950), (3, 2950), (5, 3250), (9, 4100),         # in between: next up
        (17, 5700), (31, 5700),
        (33, 5700), (64, 5700),                             # above 32: the 32 entry
    ],
)
def test_base_estimate_for_a_batch_size(batch_size, base_mb):
    assert diarize._stage2_base_mb(batch_size) == base_mb


def test_configured_batch_size_decides_whether_a_run_fits(monkeypatch, two_minute_wav):
    """4000 MB free is enough for batch 16 (3591 MB more) but not 32 (5191 MB)."""
    _mock_memory(monkeypatch, free_mb=4000.0)
    assert diarize._check_memory_headroom(two_minute_wav) is None

    monkeypatch.setattr(diarize.settings, "diarization_batch_size", 32)
    lines = _fail_preflight(two_minute_wav)

    assert "needs roughly 5.1 GB more" in lines[0]
    assert "a measured 5.6 GB base" in lines[4]
    assert "at batch size 32," in lines[4]


def test_estimate_note_for_the_job_start_line():
    assert diarize.stage2_estimate_note(8) == (
        "Stage 2 estimate 3.2 GB plus 100 MB per audio hour (batch size 8)"
    )


class _StubPipeline:
    """Shaped like pyannote's: the segmentation size is a property that writes
    to the inner inference object, the embedding size a plain attribute."""

    def __init__(self):
        self.inference = types.SimpleNamespace(batch_size=32)
        self.embedding_batch_size = 32

    @property
    def segmentation_batch_size(self):
        return self.inference.batch_size

    @segmentation_batch_size.setter
    def segmentation_batch_size(self, batch_size):
        self.inference.batch_size = batch_size


@pytest.mark.parametrize("batch_size", [4, 16, 32])
def test_batch_size_is_set_on_both_models(batch_size):
    pipeline = _StubPipeline()

    diarize._apply_batch_size(pipeline, batch_size)

    assert pipeline.inference.batch_size == batch_size
    assert pipeline.embedding_batch_size == batch_size


# ---------------------------------------------------------------------------
# The real Windows queries
# ---------------------------------------------------------------------------

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows memory APIs")


@windows_only
def test_real_commit_status_is_within_the_limit():
    free_mb, limit_mb = diarize._commit_status_mb()
    assert 0 < free_mb <= limit_mb


@windows_only
def test_real_process_list_agrees_with_this_processs_own_counter():
    """A wrong struct layout would give a missing PID or a nonsense size."""
    listed = {pid: (name, mb) for name, pid, mb in diarize._process_commit_list()}

    assert len(listed) > 10
    name, mb = listed[os.getpid()]
    assert name.lower().startswith("python")
    assert mb == pytest.approx(diarize._process_commit_mb(), rel=0.2)
