"""
Tests that PIPELINE_SEED is applied where the two models load: pyannote's
clustering (stages/diarize.py) and Whisper (stages/transcribe.py).

Stage 2: above 1000 embeddings pyannote clusters a random subsample. The API server's
WebSocket keepalive pings draw from the global `random` generator while Stage 2
runs, so a seed on that generator does not repeat (KNOWN-ISSUES.md §5). These
run diarize.run() with the stubs from tests/test_diarize_reid.py and a pipeline
that shuffles the way pyannote's filter_embeddings() does.

Stage 3: Whisper samples when it retries a low-confidence segment at a higher
temperature, so ctranslate2 is seeded before each model load. transcribe.py is
loaded under a private name with faster_whisper and ctranslate2 stubbed.
"""

import importlib.metadata
import importlib.util
import os
import random
import sys
import types

import pytest

from tests.test_diarize_reid import (  # noqa: F401  (stubbed, wav are fixtures)
    REPO,
    _FakeCuda,
    _FakePipeline,
    _run,
    _tracks,
    diarize,
    stubbed,
    wav,
)


class _ShufflingPipeline(_FakePipeline):
    other_draws = 0  # taken from the global generator before the shuffle
    orders: list = []
    global_states: list = []

    def __call__(self, path, hook=None, **kwargs):
        from pyannote.audio.pipelines import clustering

        self.global_states.append(random.getstate())
        for _ in range(self.other_draws):
            random.getrandbits(32)  # what one keepalive ping takes
        order = list(range(200))
        clustering.random.shuffle(order)
        self.orders.append(order)
        return super().__call__(path, hook=hook, **kwargs)


@pytest.fixture
def shuffling(stubbed, monkeypatch):
    monkeypatch.setattr(diarize, "Pipeline", _ShufflingPipeline)
    monkeypatch.setattr(diarize.settings, "pipeline_seed", 0, raising=False)
    monkeypatch.setattr(_ShufflingPipeline, "other_draws", 0)
    monkeypatch.setattr(_ShufflingPipeline, "orders", [])
    monkeypatch.setattr(_ShufflingPipeline, "global_states", [])
    return _ShufflingPipeline


def _order(shuffling, wav):
    _run(shuffling, wav, _tracks())
    return shuffling.orders[-1]


def _shuffle_with(seed):
    order = list(range(200))
    random.Random(seed).shuffle(order)
    return order


def test_draws_from_the_global_generator_do_not_change_the_shuffle(shuffling, wav):
    quiet = _order(shuffling, wav)
    shuffling.other_draws = 7
    pinged = _order(shuffling, wav)

    # Seed 0 gives what seeding the global generator gave with no other draws.
    assert quiet == pinged == _shuffle_with(0)


def test_the_seed_setting_picks_the_shuffle(shuffling, wav, monkeypatch):
    monkeypatch.setattr(diarize.settings, "pipeline_seed", 5)

    assert _order(shuffling, wav) == _shuffle_with(5)
    assert _shuffle_with(5) != _shuffle_with(0)


def test_the_global_generator_is_not_reseeded(shuffling, wav):
    random.seed(12345)
    before = random.getstate()

    _run(shuffling, wav, _tracks())

    assert shuffling.global_states == [before]
    assert random.getstate() == before


def test_installed_pyannote_still_shuffles_with_the_random_module():
    """The seed works by replacing that module's `random`. If an upgrade stops
    using it, runs stop repeating and nothing else would say so."""
    try:
        dist = importlib.metadata.distribution("pyannote.audio")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("pyannote.audio is not installed")
    source = dist.locate_file("pyannote/audio/pipelines/clustering.py").read_text(encoding="utf-8")

    assert "\nimport random\n" in source
    assert "random.shuffle(" in source


# ---------------------------------------------------------------------------
# Stage 3: Whisper
# ---------------------------------------------------------------------------

@pytest.fixture
def transcribe(monkeypatch):
    """transcribe.py with a recording WhisperModel and ctranslate2."""
    calls = []

    class _Model:
        def __init__(self, *args, **kwargs):
            calls.append("load")

    faster_whisper = types.ModuleType("faster_whisper")
    faster_whisper.WhisperModel = _Model
    ctranslate2 = types.ModuleType("ctranslate2")
    ctranslate2.set_random_seed = lambda seed: calls.append(("seed", seed))
    torch = types.ModuleType("torch")
    torch.cuda = _FakeCuda()
    torch.Tensor = type("Tensor", (), {})
    for module in (faster_whisper, ctranslate2, torch):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    spec = importlib.util.spec_from_file_location(
        "_transcribe_under_test", os.path.join(REPO, "stages", "transcribe.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.calls = calls
    return module


def test_whisper_is_seeded_before_every_model_load(transcribe, wav, monkeypatch):
    monkeypatch.setattr(transcribe.settings, "pipeline_seed", 3, raising=False)

    transcribe.run(clean_wav_path=wav, segments=[])
    transcribe.run(clean_wav_path=wav, segments=[])

    assert transcribe.calls == [("seed", 3), "load"] * 2
