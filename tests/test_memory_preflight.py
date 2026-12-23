"""
Tests for Stage 2's memory preflight (stages/diarize.py).

A second exception to the rule against unit tests for stages/diarize.py: no
model, no GPU and no audio beyond a generated file of silence. The commit
numbers and the process list are mocked. The two Windows-only tests at the end
call the real queries, because a mock cannot catch a wrong ctypes struct.

Uses the private copy of diarize.py that tests/test_diarize_reid.py loads
without pyannote.
"""

import os
import sys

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
        ("Code.exe", 22, 900.0),
        ("chrome.exe", 11, 3000.0),
        ("python.exe", os.getpid(), 9999.0),
        ("small.exe", 77, 5.0),
        ("MsMpEng.exe", 33, 700.4),
        ("chrome.exe", 44, 650.0),
        ("Teams.exe", 55, 600.0),
        ("tiny.exe", 66, 10.0),
    ]


def _mock_memory(monkeypatch, free_mb, limit_mb=16 * 1024, committed_mb=512.0,
                 processes=_processes):
    """Mock the commit numbers and process list; return the list of lister calls."""
    calls = []

    def fake_list():
        calls.append(1)
        return processes()

    status = None if free_mb is None else (free_mb, limit_mb)
    monkeypatch.setattr(diarize, "_commit_status_mb", lambda: status)
    monkeypatch.setattr(diarize, "_process_commit_mb", lambda: committed_mb)
    monkeypatch.setattr(diarize, "_process_commit_list", fake_list)
    return calls


# The message as it was before the diagnostics were added.
_EXISTING_LINES = [
    "not enough memory for Stage 2. This 2 minute recording needs roughly 4.8 GB "
    "more commit headroom and only 1.0 GB is available.",
    "  - close other applications and retry, or",
    "  - raise the Windows page file size, or",
    "  - split the recording into shorter files.",
    "Estimated peak 5.3 GB (a measured 5.3 GB base for torch, CUDA and the "
    "pyannote models, plus 100 MB per hour of audio), of which 0.5 GB is already "
    "committed.",
]


def test_shortfall_message_adds_commit_numbers_and_top_five(monkeypatch, two_minute_wav):
    _mock_memory(monkeypatch, free_mb=1024.0)

    with pytest.raises(RuntimeError) as excinfo:
        diarize._check_memory_headroom(two_minute_wav)

    assert str(excinfo.value).split("\n") == _EXISTING_LINES + [
        "System commit limit 16.0 GB, currently free 1.0 GB.",
        "Top processes by commit, excluding this one:",
        "  chrome.exe (PID 11): 3000 MB",
        "  Code.exe (PID 22): 900 MB",
        "  MsMpEng.exe (PID 33): 700 MB",
        "  chrome.exe (PID 44): 650 MB",
        "  Teams.exe (PID 55): 600 MB",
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
    monkeypatch, two_minute_wav, processes
):
    _mock_memory(monkeypatch, free_mb=1024.0, processes=processes)

    with pytest.raises(RuntimeError) as excinfo:
        diarize._check_memory_headroom(two_minute_wav)

    assert str(excinfo.value).split("\n") == _EXISTING_LINES + [
        "System commit limit 16.0 GB, currently free 1.0 GB.",
        "Top processes by commit: not available.",
    ]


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
