"""
Stage 3 — Whisper Transcription (faster-whisper)

Two modes, selectable via TRANSCRIPTION_MODE in .env or --transcription-mode CLI flag:

  accurate (default):
    One model.transcribe() call per diarization segment. Perfect speaker boundary
    accuracy. Each segment maps exactly to a diarization window.

  fast:
    Merges consecutive same-speaker diarization segments into "turns" (gap ≤ 1s),
    then makes one model.transcribe() call per turn. Produces one output line per
    speaker turn rather than per diarization segment — coarser than accurate but
    10-20x fewer Whisper calls on long recordings. Speaker accuracy is preserved
    because turns are built from diarization, not from Whisper's internal chunking.

Both modes attach a segment-level confidence score (derived from Whisper's
avg_logprob) to every output segment.  When word_timestamps=True is passed,
each segment also includes a "words" list with per-word start/end times and
probability scores.

The clean WAV is never loaded in full: _WavReader keeps it open on disk and
reads only the frames each segment or turn needs, so Stage 3's audio memory is
bounded by the longest single segment rather than by recording length.
"""

from __future__ import annotations

import gc
import math
import os
from typing import Optional

import ctranslate2
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from tqdm import tqdm

from config import settings
from stages.progress import PhaseProgress, ProgressCallback

# Module-level reference to the loaded model. In March 2026 (torch 2.1.0+cu121,
# ctranslate2 unrecorded) freeing the model mid-process silently ended the
# process, so this held it until exit. That could not be reproduced on
# ctranslate2 4.8.2 / faster-whisper 1.2.1 / torch 2.5.1+cu124 (KNOWN-ISSUES.md
# §2), so the API server now calls release_model() after each job. Never free
# it inside run() or mid-job; the CLI just lets process exit clean it up.
_active_model = None

# Whisper expects 16 kHz mono float32
_WHISPER_SR = 16_000


class _WavReader:
    """Random-access reader over the clean WAV, replacing a full AudioSegment load.

    `AudioSegment.from_wav()` held the entire PCM payload (plus a read copy)
    resident for the whole of Stage 3 — roughly 2x file size, or ~600 MB for a
    2h43m recording, on top of whatever Whisper has allocated. Here the file
    stays on disk and each diarization segment is read on demand, so Stage 3's
    audio memory is bounded by the longest single segment rather than by
    recording length.

    Slice arithmetic mirrors pydub's AudioSegment.__getitem__ exactly:
    millisecond bounds are clamped to the file duration, then truncated to whole
    frames via `int(ms * frame_rate / 1000.0)`, and a short tail read is padded
    with silence. Doing the obvious `int(seconds * rate)` instead would shift
    some boundaries by a frame, so this is deliberate — segment boundaries, and
    therefore transcription output, are unchanged.

    Samples come back as float32 divided by 2**15, which is what
    `sf.read(dtype="float32")` does for a PCM_16 file and what the old
    `_audio_segment_to_numpy()` did by hand — so the arrays handed to Whisper
    are bit-identical, not merely equivalent.
    """

    def __init__(self, path: str):
        self._fh = sf.SoundFile(path, mode="r")
        self.samplerate = self._fh.samplerate
        self.frames = self._fh.frames
        # pydub's __len__: the file's duration in whole milliseconds.
        self._duration_ms = round(1000 * (self.frames / self.samplerate))
        self._warned_resample = False

    def __enter__(self) -> "_WavReader":
        return self

    def __exit__(self, *exc) -> None:
        self._fh.close()

    def bounds(self, start_s: float, end_s: float) -> tuple[int, int, int]:
        """Frame range and millisecond length for a segment, as pydub computed them."""
        sr = self.samplerate
        start_ms = min(int(start_s * 1000), self._duration_ms)
        end_ms = min(int(end_s * 1000), self._duration_ms)
        start_frame = int(start_ms * (sr / 1000.0))
        end_frame = int(end_ms * (sr / 1000.0))
        n_frames = max(0, end_frame - start_frame)
        return start_frame, end_frame, round(1000 * (n_frames / sr))

    def read(self, start_frame: int, end_frame: int) -> np.ndarray:
        """Read one segment as a mono float32 array at _WHISPER_SR."""
        n = max(0, end_frame - start_frame)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        self._fh.seek(start_frame)
        data = self._fh.read(n, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)  # pydub's set_channels(1) averages channels
        if len(data) < n:
            # pydub pads a slice that runs past EOF with silence rather than
            # returning a short one; match that so lengths stay identical.
            data = np.concatenate([data, np.zeros(n - len(data), dtype=np.float32)])

        if self.samplerate != _WHISPER_SR:
            # Only reachable via --skip-preprocess with a WAV that did not come
            # from Stage 1. pydub used audioop.ratecv here; librosa is a better
            # resampler but not a bit-identical one, so output can differ
            # slightly on this path.
            import librosa

            if not self._warned_resample:
                print(f"[Stage 3] Input is {self.samplerate} Hz — resampling segments to {_WHISPER_SR} Hz.")
                self._warned_resample = True
            data = librosa.resample(data, orig_sr=self.samplerate, target_sr=_WHISPER_SR)

        return data.astype(np.float32, copy=False)


def _confidence_from_segments(fw_segs: list) -> float:
    """
    Compute a 0–1 confidence score from a list of faster-whisper segments.

    Uses duration-weighted average of exp(avg_logprob) across all segments.
    Clamped to [0, 1] and rounded to 3 decimal places.
    """
    if not fw_segs:
        return 0.0
    total_dur = sum(max(0.0, s.end - s.start) for s in fw_segs)
    if total_dur > 0:
        weighted = sum((s.end - s.start) * s.avg_logprob for s in fw_segs)
        raw = math.exp(weighted / total_dur)
    else:
        raw = math.exp(sum(s.avg_logprob for s in fw_segs) / len(fw_segs))
    return round(min(1.0, max(0.0, raw)), 3)


def _words_from_segments(fw_segs: list, time_offset: float = 0.0) -> list[dict]:
    """
    Extract per-word timestamps from a list of faster-whisper segments.

    Args:
        fw_segs:     faster-whisper Segment objects (must have been transcribed
                     with word_timestamps=True).
        time_offset: seconds to add to each word's start/end (used in accurate
                     mode where the audio chunk starts at seg["start"]).

    Returns:
        List of dicts: {word, start, end, probability}
    """
    words = []
    for s in fw_segs:
        if not s.words:
            continue
        for w in s.words:
            words.append({
                "word": w.word,
                "start": round(w.start + time_offset, 3),
                "end":   round(w.end   + time_offset, 3),
                "probability": round(w.probability, 3),
            })
    return words


def _merge_turns(segments: list[dict], gap_s: float = 1.0) -> list[dict]:
    """
    Merge consecutive same-speaker diarization segments into speaker turns.

    Two segments from the same speaker are merged into one turn when the gap
    between them is ≤ gap_s seconds.  The merged turn keeps the start of the
    first segment and the end of the last.

    Used by fast mode to reduce the number of Whisper calls from one-per-
    segment to one-per-turn while preserving speaker-accurate boundaries.
    """
    if not segments:
        return []
    turns = [dict(segments[0])]
    for seg in segments[1:]:
        last = turns[-1]
        if seg["speaker"] == last["speaker"] and seg["start"] - last["end"] <= gap_s:
            last["end"] = seg["end"]
        else:
            turns.append(dict(seg))
    return turns


def _transcribe_accurate(
    model: WhisperModel,
    audio: _WavReader,
    segments: list[dict],
    word_timestamps: bool = False,
    progress: Optional[PhaseProgress] = None,
) -> list[dict]:
    """
    One model.transcribe() call per diarization segment.
    Perfect speaker boundary accuracy; slower due to per-call GPU overhead.
    """
    transcribed: list[dict] = []

    for i, seg in enumerate(tqdm(segments, desc="Transcribing (accurate)", unit="seg")):
        if progress is not None:
            progress.update(i, len(segments), "segments")
        start_frame, end_frame, chunk_ms = audio.bounds(seg["start"], seg["end"])

        if chunk_ms < 500:
            continue

        audio_array = audio.read(start_frame, end_frame)
        fw_segs_gen, _ = model.transcribe(
            audio_array,
            language=settings.whisper_language,
            word_timestamps=word_timestamps,
        )
        fw_segs = list(fw_segs_gen)
        text = " ".join(s.text.strip() for s in fw_segs).strip()

        out: dict = {
            "start":      seg["start"],
            "end":        seg["end"],
            "speaker":    seg["speaker"],
            "label":      seg["label"],
            "text":       text,
            "confidence": _confidence_from_segments(fw_segs),
        }
        if word_timestamps:
            out["words"] = _words_from_segments(fw_segs, time_offset=seg["start"])

        transcribed.append(out)

    return transcribed


def _transcribe_fast(
    model: WhisperModel,
    audio: _WavReader,
    segments: list[dict],
    word_timestamps: bool = False,
    progress: Optional[PhaseProgress] = None,
) -> list[dict]:
    """
    Merge same-speaker diarization segments into turns, then transcribe
    one turn at a time.

    One Whisper call per speaker turn (≈ 10-20x fewer calls than accurate
    mode on long recordings) while preserving speaker-accurate boundaries.
    Output is one segment per speaker turn rather than per diarization segment.
    """
    turns = _merge_turns(segments, gap_s=1.0)
    transcribed: list[dict] = []

    for i, turn in enumerate(tqdm(turns, desc="Transcribing (fast)", unit="turn")):
        if progress is not None:
            progress.update(i, len(turns), "turns")
        start_frame, end_frame, chunk_ms = audio.bounds(turn["start"], turn["end"])

        if chunk_ms < 500:
            continue

        audio_array = audio.read(start_frame, end_frame)
        fw_segs_gen, _ = model.transcribe(
            audio_array,
            language=settings.whisper_language,
            word_timestamps=word_timestamps,
        )
        fw_segs = list(fw_segs_gen)
        text = " ".join(s.text.strip() for s in fw_segs).strip()

        out: dict = {
            "start":      turn["start"],
            "end":        turn["end"],
            "speaker":    turn["speaker"],
            "label":      turn["label"],
            "text":       text,
            "confidence": _confidence_from_segments(fw_segs),
        }
        if word_timestamps:
            out["words"] = _words_from_segments(fw_segs, time_offset=turn["start"])

        transcribed.append(out)

    return transcribed


def run(
    clean_wav_path: str,
    segments: list[dict],
    model_size: Optional[str] = None,
    mode: str = "accurate",
    word_timestamps: bool = False,
    progress: Optional[ProgressCallback] = None,
) -> list[dict]:
    """
    Run Stage 3.

    Args:
        clean_wav_path:  Path to the Stage-1 cleaned WAV.
        segments:        Diarization output from Stage 2.
        model_size:      Whisper model size override; falls back to settings.whisper_model.
        mode:            "accurate" (default) or "fast".
        word_timestamps: When True, include per-word timestamps in each segment.
        progress:        Optional callback(phase, percent_or_None, message). See
                         stages/progress.py. Phases: model load, transcription.
                         Percent counts segments (accurate) or turns (fast),
                         including ones skipped as too short. Errors in it are
                         ignored.

    Returns:
        The segment list with "text", "confidence", and optionally "words" added.
    """
    import torch

    model_name = model_size or settings.whisper_model
    tracker = PhaseProgress(progress, "[Stage 3]")
    tracker.begin("model load")

    if torch.cuda.is_available():
        device, compute_type = "cuda", "int8_float16"
    else:
        device, compute_type = "cpu", "int8"

    wt_note = " + word timestamps" if word_timestamps else ""
    print(f"\n[Stage 3] Loading faster-whisper '{model_name}' on {device} (downloads on first run)...")
    global _active_model
    # When a segment decodes badly, faster-whisper retries it at a higher
    # temperature, which samples at random. Seeded before each load: ctranslate2
    # creates its generator once per worker thread, and a new model has new ones.
    ctranslate2.set_random_seed(settings.pipeline_seed)
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    _active_model = model  # held until release_model() (API, after the job) or process exit
    print(f"[Stage 3] Model loaded. Running in '{mode}' mode{wt_note} on {len(segments)} segment(s)...")

    # The clean WAV stays on disk; segments are read from it on demand.
    tracker.begin("transcription", counted=True)
    with _WavReader(clean_wav_path) as audio:
        if mode == "accurate":
            transcribed = _transcribe_accurate(
                model, audio, segments, word_timestamps=word_timestamps, progress=tracker,
            )
        else:
            transcribed = _transcribe_fast(
                model, audio, segments, word_timestamps=word_timestamps, progress=tracker,
            )

    print(f"[Stage 3] Transcription complete. {len(transcribed)} segment(s) produced.")
    return transcribed


def model_loaded() -> bool:
    """True while a WhisperModel is held in _active_model."""
    return _active_model is not None


def release_model() -> Optional[tuple[int, int]]:
    """Drop the held model and return its VRAM to the driver.

    Call only between jobs, never while run() may be using the model.
    Returns (free, total) bytes from torch.cuda.mem_get_info() afterwards,
    or None without CUDA.
    """
    global _active_model
    _active_model = None
    gc.collect()
    import torch
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info()
