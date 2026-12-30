"""
api.py — FastAPI HTTP + WebSocket wrapper for the call analysis pipeline.

Endpoints
---------
  POST /analyse                   Upload audio file; runs Stages 1–4 (and 5 if report=true)
  POST /report-from-json          Upload existing transcript JSON; runs Stage 5 only
  GET  /health                    {"status": "ok"}
  GET  /status/{job_id}           Full job dict
  GET  /reconnect/{job_id}        Full job state for reconnect after a dropped connection
  GET  /download/{job_id}/{type}  Stream transcript / json / report file
  WS   /ws/{job_id}               Push progress / complete / error events

Job lifecycle
-------------
  queued → running → complete | error

WebSocket message shapes
------------------------
  {"type": "progress", "stage": 1, "stage_name": "Preprocess", "message": "..."}
  {"type": "complete", "transcript": [...], "report": "...|null", "report_error": "...|null",
   "metadata": {...}, "warnings": ["..."]}
  {"type": "error", "message": "..."}

All messages are appended to job["message_queue"] so reconnecting clients can
replay the full history via /reconnect or by connecting to /ws/{job_id}.

GPU constraint
--------------
  ThreadPoolExecutor(max_workers=1) serialises all pipeline jobs because only
  one pipeline can use the GPU at a time.
"""

from __future__ import annotations

import os
import re
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")  # fixes torch.vmap CUDA error on PyTorch 2.5.x (pyannote wespeaker fbank)
# Do not set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb here. It stops torch
# reusing freed blocks, which pushed Stage 2 past the 4 GB card into shared
# memory (12x slower embeddings) and caused CUDA OOM on long files. See
# KNOWN-ISSUES.md.

import asyncio
import gc
import glob as _glob
import json
import shutil
import sys
import threading
import time
import traceback
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from config import DEFAULT_CONTEXT, Settings, settings
from models import DEFAULT_MODEL, resolve_model

# Same cp1252 problem main.py has: the stage modules this server runs print
# characters cp1252 cannot encode (em dashes, tqdm's bar characters), and
# Windows only gives stdout a UTF-8 encoding when it is an
# interactive console. Running uvicorn with its output piped to a log file
# would otherwise kill the job thread mid-stage. Done before the stages are
# imported below. Guarded because a captured or replaced stream (pytest, some
# process managers) may not be a reconfigurable TextIOWrapper.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):
        pass

ALLOWED_CONTEXTS = [
    "friend",
    "work",
    "work_interview",
    "date",
    "public_interview",
    "user_interview",
]


async def _select_analysis_model(request: Request, analysis_model: Optional[str]) -> str:
    """
    Pick the Stage 5 model from the analysis_model form field.

    gemini_model was its alias until it was removed on 2026-10-14. A stale
    client that still sends it is not rejected: the value is ignored (the
    default applies unless analysis_model is also sent) and one log line is
    printed. Legacy IDs and unknown values are handled by resolve_model().
    """
    # FastAPI has already parsed the body; Starlette caches it, so this does not re-read.
    if "gemini_model" in await request.form():
        print("[models] Ignored removed field 'gemini_model'; send 'analysis_model'")
    if analysis_model:
        return resolve_model(analysis_model)
    return DEFAULT_MODEL


# Snapshot of .env defaults taken once at startup — reused on every job reset
# to avoid re-parsing environment variables per request.
_default_settings: dict = {}

from stages import diarize, export, preprocess, reid_outcome, report, transcribe


# ---------------------------------------------------------------------------
# Thread exception hook — keeps uvicorn alive if a pipeline thread crashes
# ---------------------------------------------------------------------------

def _handle_thread_exception(args: threading.ExceptHookArgs) -> None:
    print(f"[error] Unhandled thread exception: {args.exc_value}")
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_tb)

threading.excepthook = _handle_thread_exception


# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------

jobs: dict[str, dict] = {}
connections: dict[str, WebSocket] = {}
executor = ThreadPoolExecutor(max_workers=1)
# Sends Stage 1-3 sub-progress to the socket so a slow or dead client can never
# stall the pipeline thread. One worker keeps sends in order.
_progress_sender = ThreadPoolExecutor(max_workers=1, thread_name_prefix="progress-send")
_loop: Optional[asyncio.AbstractEventLoop] = None


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop, _default_settings
    _loop = asyncio.get_running_loop()
    _default_settings = Settings().__dict__.copy()
    os.makedirs("output/jobs", exist_ok=True)
    yield


app = FastAPI(title="Call Analysis Pipeline API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


class CORSFallbackMiddleware(BaseHTTPMiddleware):
    """Explicitly stamps CORS headers on every response as a belt-and-suspenders
    fallback for proxies (e.g. ngrok) that may strip or rewrite headers."""
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "*"
        # Without this a cross-origin client cannot read Retry-After off a 202
        # from /reconnect; CORSMiddleware already sets it, but this fallback
        # exists precisely for proxies that drop what that middleware wrote.
        response.headers["Access-Control-Expose-Headers"] = "*"
        return response


app.add_middleware(CORSFallbackMiddleware)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _apply_speaker_names(segments: list[dict], names: list[str]) -> list[dict]:
    """Replace generic Speaker A/B labels with real names in alphabetical label order."""
    unique_speakers = sorted(set(s["speaker"] for s in segments))
    name_map = {spk: names[i] for i, spk in enumerate(unique_speakers) if i < len(names)}
    if not name_map:
        return segments
    for seg in segments:
        if seg["speaker"] in name_map:
            seg["speaker"] = name_map[seg["speaker"]]
    return segments


def _configure_settings(params: dict) -> None:
    """
    Reset the settings singleton to .env defaults, then apply job-specific overrides.

    With max_workers=1 only one job runs at a time, so mutating the shared singleton
    is safe — no concurrent pipeline execution can race against us.
    """
    settings.__dict__.update(_default_settings)
    settings.override(
        context=params.get("context"),
        num_speakers=params.get("num_speakers"),
        transcription_mode=params.get("transcription_mode"),
        language=params.get("language"),
        speaker_names=params.get("speaker_names") or None,
        word_timestamps=params.get("word_timestamps"),
    )
    if params.get("whisper_model"):
        settings.whisper_model = params["whisper_model"]


# stages/report.py names reports <stem>_<YYYYMMDD_HHMMSS>_report.md (local time)
_REPORT_TS_RE = re.compile(r"_(\d{8}_\d{6})_report\.md$")


def _report_sort_key(path: str) -> tuple[float, float]:
    """(filename timestamp, mtime) as epoch seconds; mtime stands in for a name that doesn't match."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    m = _REPORT_TS_RE.search(os.path.basename(path))
    if m:
        try:
            return time.mktime(time.strptime(m.group(1), "%Y%m%d_%H%M%S")), mtime
        except ValueError:
            pass
    return mtime, mtime


def _latest_report(job_dir: str) -> Optional[str]:
    """
    Newest *_report.md in job_dir, or None.

    A job folder collects one report per Stage 5 run (report-from-json writes
    into the original job's folder), so "the report" means the latest one.
    Ordered by the timestamp in the filename, with mtime as the tie-break and
    as the fallback for names that don't match. Do not take glob()[0]: on
    Windows that is the alphabetically first file, i.e. the oldest report.
    """
    candidates = _glob.glob(os.path.join(job_dir, "*_report.md"))
    return max(candidates, key=_report_sort_key) if candidates else None


def get_or_recover_job(job_id: str) -> Optional[dict]:
    """
    Return the in-memory job dict, or reconstruct it from disk if the server restarted.

    On recovery the entry is re-inserted into the global jobs dict so subsequent
    lookups are fast.
    """
    if job_id in jobs:
        return jobs[job_id]

    job_dir = f"output/jobs/{job_id}"
    if not os.path.isdir(job_dir):
        return None

    txt_files = _glob.glob(os.path.join(job_dir, "*.txt"))
    # Mirrors the /download json rule: transcript_named.json wins when present,
    # otherwise any job JSON except transcript.json (the raw report-from-json
    # upload). Do NOT exclude "input"-prefixed files — every Stage 4 JSON this
    # server writes is named input_<timestamp>.json, so excluding them left
    # recovered jobs with transcript=None even though the file was on disk.
    named_json = _glob.glob(os.path.join(job_dir, "transcript_named.json"))
    json_files = named_json or [
        f for f in _glob.glob(os.path.join(job_dir, "*.json"))
        if os.path.basename(f) != "transcript.json"
    ]
    latest_report = _latest_report(job_dir)

    files: dict = {}
    if txt_files:
        files["transcript"] = txt_files[0]
    if json_files:
        files["json"] = json_files[0]
    if latest_report:
        files["report"] = latest_report

    # Only claim the job finished if the folder actually holds a pipeline
    # output. The folder is created when the upload lands, so a server that
    # restarted mid-run leaves one holding nothing but input.<ext> — reporting
    # that as "complete" made the API assert a terminal state with no output,
    # which is exactly the shape a client reads as "the job produced nothing".
    # The JSON is what hydrates the transcript below; a report alone is enough
    # for a /report-from-json job that wrote no transcript of its own.
    has_output = bool(json_files or latest_report)

    recovered: dict = {
        "status": "complete" if has_output else "unknown",
        # The request that started this job died with the process, so the only
        # evidence of whether a report was asked for is whether one was
        # written. Claiming True when no file exists would make every
        # report-less run look like a failure after a restart.
        "generate_report": bool(latest_report),
        "output_dir": job_dir,
        "files": files,
        "message_queue": [],
        "current_stage": None,
        "stage_name": None,
        "progress_message": None,
        "transcript": None,
        "metadata": {},
        # Stage 2's outcome is not written to disk, only the warnings derived
        # from it (metadata.warnings in the transcript JSON).
        "reid": None,
        "warnings": [],
        "report_path": latest_report,
        "report": None,
        # Not written to disk, so unknown after a restart.
        "report_error": None,
        "error": None,
    }

    # Hydrate transcript and metadata from the pipeline JSON output
    json_path = files.get("json")
    if json_path and os.path.isfile(json_path):
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            recovered["metadata"] = data.get("metadata", {})
            recovered["transcript"] = data.get("transcript", [])
            recovered["warnings"] = export.clean_warnings(recovered["metadata"].get("warnings"))
        except Exception:
            pass

    # Hydrate report text
    if recovered["report_path"] and os.path.isfile(recovered["report_path"]):
        try:
            with open(recovered["report_path"], encoding="utf-8") as f:
                recovered["report"] = f.read()
        except Exception:
            pass

    jobs[job_id] = recovered
    return recovered


DOWNLOAD_TYPES = ("transcript", "json", "report", "wav")


def _resolve_download_path(job_dir: str, file_type: str) -> Optional[str]:
    """Path /download would serve for this type, or None if it isn't there yet.

    Single source of truth for both /download and /reconnect's "outputs" map --
    the map is only worth anything if it agrees exactly with what a subsequent
    download will actually find.
    """
    if file_type in ("txt", "transcript"):
        candidates = [f for f in _glob.glob(os.path.join(job_dir, "*.txt")) if "_report" not in f]
    elif file_type == "json":
        named = _glob.glob(os.path.join(job_dir, "transcript_named.json"))
        candidates = named or [
            f for f in _glob.glob(os.path.join(job_dir, "*.json"))
            if "named" not in os.path.basename(f)
        ]
    elif file_type == "report":
        return _latest_report(job_dir)
    elif file_type == "wav":
        candidates = _glob.glob(os.path.join(job_dir, "*_clean.wav"))
    else:
        return None
    return candidates[0] if candidates else None


def _available_outputs(job_dir: str) -> dict:
    """Which downloadable outputs exist on disk right now."""
    return {
        kind: _resolve_download_path(job_dir, kind) is not None
        for kind in DOWNLOAD_TYPES
    }


def _push_ws(job_id: str, payload: dict) -> None:
    """
    Append a message to the job's queue and attempt delivery via WebSocket (thread-safe).

    The message is stored regardless of WS availability so reconnecting clients
    can replay the full history via /reconnect/{job_id} or /ws/{job_id}.
    """
    job = jobs.get(job_id)
    if job is not None:
        job["message_queue"].append(payload)
    _send_ws(job_id, payload)


def _send_ws(job_id: str, payload: dict) -> None:
    """Deliver one message to the live WebSocket, if any. Blocks for up to 5 s."""
    ws = connections.get(job_id)
    if ws is None or _loop is None:
        return

    future = asyncio.run_coroutine_threadsafe(ws.send_json(payload), _loop)
    try:
        future.result(timeout=5)
    except Exception:
        pass  # message is safe in queue; client can replay via /reconnect


def _progress_payload(
    job_id: str, stage: int, stage_name: str, message: str,
    phase: Optional[str] = None, percent: Optional[int] = None, sub_progress: bool = False,
) -> dict:
    """Record progress on the job and build the message.

    Ordinary stage messages keep the original four-field shape. Stage 1-3
    sub-progress (sub_progress=True) adds "phase" and "percent"; percent is
    null for phases that report no counts.
    """
    job = jobs.get(job_id)
    if job is not None:
        job["current_stage"] = stage
        job["stage_name"] = stage_name
        job["progress_message"] = message
    payload = {"type": "progress", "stage": stage, "stage_name": stage_name, "message": message}
    if sub_progress:
        payload["phase"] = phase
        payload["percent"] = percent
    return payload


def _push_progress(job_id: str, stage: int, stage_name: str, message: str) -> None:
    _push_ws(job_id, _progress_payload(job_id, stage, stage_name, message))


def _send_if_latest(job_id: str, payload: dict) -> None:
    """Background send of a queued message, skipped once a newer one is queued.

    A send can block for up to 5 s, so sends can fall behind the pipeline. A
    message that has been superseded is not sent: a stale "segmentation 40%"
    must not reach the client after "Done". It stays in the message queue,
    in order, for replay.
    """
    try:
        job = jobs.get(job_id)
        if job is not None:
            queue = job["message_queue"]
            if queue and queue[-1] is not payload:
                return
        _send_ws(job_id, payload)
    except Exception:
        pass


def _stage_progress(job_id: str, stage: int, stage_name: str, label: str):
    """Callback for a stage's run(progress=...). Never blocks, never raises.

    Queueing is a list append on the pipeline thread; the socket send runs on
    _progress_sender. The stage's own throttle (5 % / 10 s) and its phase
    changes bound how often this is called.
    """
    def callback(phase: str, percent: Optional[int], message: str) -> None:
        try:
            payload = _progress_payload(
                job_id, stage, stage_name, f"{label} — {message}",
                phase=phase, percent=percent, sub_progress=True,
            )
            job = jobs.get(job_id)
            if job is not None:
                job["message_queue"].append(payload)
            _progress_sender.submit(_send_if_latest, job_id, payload)
        except Exception:
            pass
    return callback


def _push_complete(job_id: str) -> None:
    job = jobs[job_id]
    _push_ws(job_id, {
        "type": "complete",
        "transcript": job.get("transcript") or [],
        "report": job.get("report"),
        "report_error": job.get("report_error"),
        "metadata": job.get("metadata", {}),
        "warnings": job.get("warnings") or [],
    })


def _print_warnings(job_id: str, warnings: list[str]) -> None:
    """One terminal line per warning, after the completion summary."""
    for warning in warnings:
        print(f"[job {job_id}] Warning: {warning}")


def _push_error(job_id: str, message: str) -> None:
    _push_ws(job_id, {"type": "error", "message": message})


def _fmt_duration(seconds: float) -> str:
    """Format seconds as m:ss or h:mm:ss. Mirrors main.py's helper."""
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


# ---------------------------------------------------------------------------
# Pipeline threads
# ---------------------------------------------------------------------------

def _heartbeat_worker(job_id: str, stop: threading.Event, interval: float = 10.0) -> None:
    """Send periodic progress pings during Stage 5 to keep the WebSocket alive.

    Stage 5 (Gemini API) can take 30–60 s. Without pings the WebSocket proxy
    (ngrok, nginx) times out the idle connection before the report arrives.
    """
    while not stop.wait(interval):
        _push_progress(job_id, 5, "AI Report", "Stage 5: Generating analysis report...")

def _log_memory(job_id: str, when: str) -> None:
    """Print free VRAM and this process's commit at a job boundary.

    The server is long-lived, so anything a job leaves on the GPU or in RAM is
    still there when the next job's Stage 2 starts. Comparing one job's "end"
    line with the next job's "start" line shows whether memory is released.
    """
    try:
        vram = diarize.vram_status() or "no CUDA"
        commit = diarize._process_commit_mb()
        ram = f"{commit / 1024:.2f} GB" if commit is not None else "n/a"
        print(f"[job {job_id}] Memory at job {when}: VRAM {vram}; process commit {ram}", flush=True)
    except Exception as e:
        print(f"[job {job_id}] Memory at job {when}: unavailable ({e})", flush=True)


def _log_commit_headroom(job_id: str) -> None:
    """Print how much commit the system can still hand out as a job starts.

    Stage 2's preflight fails on this number, so the log shows where it stood
    even for jobs that pass.
    """
    try:
        free, limit = diarize._commit_status_mb()  # TypeError when None
        line = f"free {free / 1024:.1f} of {limit / 1024:.1f} GB"
    except Exception:
        line = "n/a"  # not Windows, or the query failed
    try:
        # .env only, not a per-job parameter, so it is current before the job's
        # settings are applied.
        line += f"; {diarize.stage2_estimate_note(settings.diarization_batch_size)}"
    except Exception:
        pass  # the estimate is extra; it must not cost the line or the job
    print(f"[job {job_id}] Commit headroom: {line}", flush=True)


def _release_whisper(job_id: str) -> None:
    """Free the Whisper model once a pipeline job has finished, complete or not.

    Runs on the single worker thread after the job's last message, so no job
    is mid-flight; a queued job starts only after this returns. Skipped when
    RELEASE_WHISPER_AFTER_JOB=0 or Stage 3 never loaded a model. Never raises:
    a failure (including SystemExit) is logged and the worker carries on.

    The two lines bracket the free. If the March 2026 ctranslate2 teardown bug
    returns, the server log ends on "Releasing Whisper model..." with no
    "released" line after it (KNOWN-ISSUES.md §2).
    """
    try:
        if not settings.release_whisper_after_job or not transcribe.model_loaded():
            return
        print(f"[job {job_id}] Releasing Whisper model...", flush=True)
        mem = transcribe.release_model()
        vram = f"{mem[0] / 2**30:.2f} of {mem[1] / 2**30:.2f} GB" if mem else "n/a (no CUDA)"
        print(f"[job {job_id}] Whisper model released; VRAM free {vram}", flush=True)
    except BaseException as e:
        print(f"[job {job_id}] Whisper model release failed (ignored): {e!r}", flush=True)


def _run_pipeline(job_id: str, input_path: str, params: dict) -> None:
    """Run the full pipeline (Stages 1–4, optionally 5). Executes in the thread pool."""
    job = jobs[job_id]
    job["status"] = "running"
    output_dir = f"output/jobs/{job_id}"
    started_at = time.time()
    _log_memory(job_id, "start")
    _log_commit_headroom(job_id)

    try:
        _configure_settings(params)

        # Stage 1 — Pre-processing
        _push_progress(job_id, 1, "Preprocess", "Noise reduction and normalisation…")
        if params.get("skip_preprocess"):
            clean_wav = input_path
        else:
            clean_wav = preprocess.run(
                input_path=input_path,
                output_dir=output_dir,
                progress=_stage_progress(job_id, 1, "Preprocess", "Preprocessing"),
            )
        _push_progress(job_id, 1, "Preprocess", f"Done → {os.path.basename(clean_wav)}")

        # Stage 2 — Diarization
        _push_progress(job_id, 2, "Diarize", "Speaker diarization…")
        reid_outcomes: list[dict] = []
        segments = diarize.run(
            clean_wav_path=clean_wav,
            output_dir=output_dir,
            num_speakers=settings.num_speakers,
            progress=_stage_progress(job_id, 2, "Diarize", "Speaker diarization"),
            on_reidentification=reid_outcomes.append,
        )
        # Known from here on, so /status and /reconnect show them mid-run too.
        job["reid"] = reid_outcomes[0] if reid_outcomes else None
        job["warnings"] = reid_outcome.warnings_for(job["reid"])
        if settings.speaker_names:
            segments = _apply_speaker_names(segments, settings.speaker_names)
        # Force VRAM to clear fully before Stage 3 loads Whisper.
        # diarize.run() does this internally, but a synchronize + double flush
        # ensures all CUDA ops have actually completed before the cache is freed.
        try:
            import torch
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        time.sleep(3)
        _push_progress(job_id, 2, "Diarize", f"Done — {len(segments)} segment(s)")

        # Stage 3 — Transcription
        _push_progress(job_id, 3, "Transcribe", f"Transcribing ({settings.transcription_mode} mode)…")
        transcribed_segments = transcribe.run(
            clean_wav_path=clean_wav,
            segments=segments,
            model_size=settings.whisper_model,
            mode=settings.transcription_mode,
            word_timestamps=settings.word_timestamps,
            progress=_stage_progress(job_id, 3, "Transcribe", "Transcription"),
        )
        _push_progress(job_id, 3, "Transcribe", f"Done — {len(transcribed_segments)} segment(s)")

        # Stage 4 — Export
        _push_progress(job_id, 4, "Export", "Writing transcript files…")
        txt_path, json_path = export.run(
            segments=transcribed_segments,
            source_file=input_path,
            output_dir=output_dir,
            context=settings.context,
            num_speakers=settings.num_speakers,
            speaker_names=settings.speaker_names or None,
            job_id=job_id,
            warnings=job["warnings"],
        )
        _push_progress(job_id, 4, "Export", "Done")

        # Store transcript and metadata in job for WS complete message and /reconnect
        job["transcript"] = transcribed_segments
        job["metadata"] = {
            "job_id": job_id,
            "source_file": os.path.basename(input_path),
            "context": settings.context,
            "num_speakers": settings.num_speakers,
        }
        if job["warnings"]:
            job["metadata"]["warnings"] = job["warnings"]

        files: dict = {"transcript": txt_path, "json": json_path, "clean_wav": clean_wav}

        # Stage 5 — Report (optional)
        # Read from job state (authoritative) with explicit bool cast so that
        # string values like "true"/"1" from form parsing are handled correctly.
        # _push_complete is called ONLY after this block so the "complete"
        # message always carries the finished report content.
        generate_report = bool(job.get("generate_report", False))
        if generate_report:
            analysis_model = job.get("analysis_model", DEFAULT_MODEL)
            settings.validate_for_report(analysis_model)
            _push_progress(job_id, 5, "AI Report", "Stage 5: Generating analysis report...")
            speaker_counts = Counter(s["speaker"] for s in transcribed_segments)
            try:
                import soundfile as _sf
                _info = _sf.info(clean_wav)
                audio_duration: Optional[float] = _info.frames / _info.samplerate
            except Exception:
                audio_duration = None

            # Heartbeat keeps the WebSocket alive during the Gemini API call
            _stop_hb = threading.Event()
            _hb = threading.Thread(
                target=_heartbeat_worker, args=(job_id, _stop_hb), daemon=True
            )
            _hb.start()
            report_notes: list[str] = []
            try:
                report_path = report.run(
                    segments=transcribed_segments,
                    source_file=input_path,
                    output_dir=output_dir,
                    context=settings.context,
                    num_speakers=len(speaker_counts),
                    audio_duration=audio_duration,
                    speaker_counts=dict(speaker_counts),
                    prompts_dir="prompts",
                    analysis_model=analysis_model,
                    gemini_api_key=settings.gemini_api_key,
                    anthropic_api_key=settings.anthropic_api_key,
                    context_hints=job.get("context_hints", ""),
                    warnings=job["warnings"],
                    on_warning=report_notes.append,
                )
            except report.ReportUnavailable as e:
                # The transcript is still delivered, with the reason and no report.
                report_path = None
                job["report_error"] = str(e)
                report_notes.append(str(e))
            finally:
                _stop_hb.set()
                _hb.join(timeout=1)

            if report_notes:
                # New list: the old one is what Stage 4 wrote into the JSON.
                job["warnings"] = job["warnings"] + report_notes
                job["metadata"]["warnings"] = job["warnings"]

            if report_path:
                job["report_path"] = report_path
                try:
                    with open(report_path, encoding="utf-8") as f:
                        job["report"] = f.read()
                except Exception as e:
                    print(f"[error] Could not read report file: {e}")
                files["report"] = report_path
                _push_progress(job_id, 5, "AI Report", "Done")
            else:
                _push_progress(job_id, 5, "AI Report", "No report generated")

        job["status"] = "complete"
        job["files"] = files
        _push_complete(job_id)

        # Terminal completion signal. Everything else printed during an API run
        # comes from inside the stage modules, so without this a successful job
        # goes silent after Stage 4's own output. Every line carries the job id
        # because this server is long-lived and jobs can interleave in the log.
        print(
            f"\n[job {job_id}] Pipeline complete in {_fmt_duration(time.time() - started_at)} "
            f"— {len(transcribed_segments)} segment(s)"
        )
        for kind in ("clean_wav", "transcript", "json", "report"):
            path = files.get(kind)
            if path:
                print(f"[job {job_id}]   {kind}: {path}")
        _print_warnings(job_id, job["warnings"])

    except BaseException as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        print(f"[error] Pipeline crashed: {traceback.format_exc()}")
        _push_error(job_id, str(exc))

    finally:
        # After _push_complete() / _push_error(), so the client has its result
        # before the free; before the "end" line, so that line shows the effect.
        _release_whisper(job_id)
        _log_memory(job_id, "end")


def _run_report_from_json(job_id: str, json_path: str, params: dict) -> None:
    """Run Stage 5 only against an existing transcript JSON. Executes in the thread pool."""
    job = jobs[job_id]
    job["status"] = "running"
    output_dir = f"output/jobs/{job_id}"
    started_at = time.time()

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        json_meta = data.get("metadata", {})
        transcribed_segments = data.get("transcript", [])
        if not transcribed_segments:
            raise ValueError("No transcript segments found in the uploaded JSON")
        # No Stage 2 runs here: the warnings are whatever the uploaded file
        # carries, so a re-upload keeps the original run's warnings.
        warnings = export.clean_warnings(json_meta.get("warnings"))

        json_context = json_meta.get("context")
        json_num_speakers = json_meta.get("num_speakers")
        json_source_file = json_meta.get("source_file", os.path.basename(json_path))

        _configure_settings(params)

        # Inherit context and num_speakers from the JSON when not explicitly overridden
        if params.get("context") is None and json_context in ALLOWED_CONTEXTS:
            settings.context = json_context
        if params.get("num_speakers") is None and json_num_speakers is not None:
            settings.num_speakers = json_num_speakers

        files: dict = {"json": json_path}

        if settings.speaker_names:
            transcribed_segments = _apply_speaker_names(transcribed_segments, settings.speaker_names)
            relabelled = export.write_relabelled(
                source_json_path=json_path,
                segments=transcribed_segments,
                original_metadata=json_meta,
                speaker_names=settings.speaker_names,
                output_dir=output_dir,
            )
            files["json"] = relabelled

        analysis_model = job.get("analysis_model", DEFAULT_MODEL)
        settings.validate_for_report(analysis_model)
        _push_progress(job_id, 5, "AI Report", "Stage 5: Generating analysis report...")
        speaker_counts = Counter(s["speaker"] for s in transcribed_segments)
        audio_duration = max((s["end"] for s in transcribed_segments), default=None)

        # Heartbeat keeps the WebSocket alive during the API call
        _stop_hb = threading.Event()
        _hb = threading.Thread(
            target=_heartbeat_worker, args=(job_id, _stop_hb), daemon=True
        )
        _hb.start()
        report_notes: list[str] = []
        report_error: Optional[str] = None
        try:
            report_path = report.run(
                segments=transcribed_segments,
                source_file=json_source_file,
                output_dir=output_dir,
                context=settings.context,
                num_speakers=len(speaker_counts),
                audio_duration=audio_duration,
                speaker_counts=dict(speaker_counts),
                prompts_dir="prompts",
                analysis_model=analysis_model,
                gemini_api_key=settings.gemini_api_key,
                anthropic_api_key=settings.anthropic_api_key,
                context_hints=job.get("context_hints", ""),
                warnings=warnings,
                on_warning=report_notes.append,
            )
        except report.ReportUnavailable as e:
            report_path, report_error = None, str(e)
            report_notes.append(report_error)
        finally:
            _stop_hb.set()
            _hb.join(timeout=1)

        # Read report content into job state before sending the complete message.
        # If this read fails the error is logged and report_text stays None —
        # the client will fall back to /reconnect which re-reads from disk.
        report_text = None
        if report_path:
            try:
                with open(report_path, encoding="utf-8") as f:
                    report_text = f.read()
            except Exception as e:
                print(f"[error] Could not read report file: {e}")

        if report_notes:
            warnings = warnings + report_notes
            json_meta = {**json_meta, "warnings": warnings}

        job["report"] = report_text
        job["report_path"] = report_path
        job["report_error"] = report_error
        job["transcript"] = transcribed_segments
        job["metadata"] = json_meta
        job["warnings"] = warnings
        job["current_stage"] = 5
        job["stage_name"] = "AI Report"
        job["progress_message"] = "Done" if report_path else "No report generated"
        if report_path:
            files["report"] = report_path
        job["status"] = "complete"
        job["files"] = files
        _push_complete(job_id)

        # Same terminal completion signal as _run_pipeline. This path runs
        # Stage 5 only, so the segment count comes from the uploaded JSON and
        # the only outputs are that JSON (relabelled, if speaker names were
        # given) and the report — there is no clean WAV or .txt transcript.
        outcome = "Report complete" if report_path else "Finished without a report"
        print(
            f"\n[job {job_id}] {outcome} in {_fmt_duration(time.time() - started_at)} "
            f"— {len(transcribed_segments)} segment(s) from transcript"
        )
        for kind in ("json", "report"):
            path = files.get(kind)
            if path:
                print(f"[job {job_id}]   {kind}: {path}")
        _print_warnings(job_id, warnings)

    except BaseException as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        print(f"[error] Report-from-JSON crashed: {traceback.format_exc()}")
        _push_error(job_id, str(exc))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.options("/{path:path}")
async def options_handler(path: str):
    return Response(
        status_code=200,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "*",
        },
    )


def _check_ffmpeg() -> None:
    """Fail fast if ffmpeg is missing.

    Stage 1 shells out to ffmpeg to decode the upload. Without this preflight a
    missing binary surfaces as a raw subprocess error partway through the job,
    after the file has been uploaded and the worker thread has started.
    """
    if shutil.which("ffmpeg") is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "ffmpeg is not installed or not on the server's PATH. "
                "Install it and restart the API "
                "(Windows: https://ffmpeg.org/download.html, "
                "macOS: brew install ffmpeg, Debian/Ubuntu: sudo apt install ffmpeg)."
            ),
        )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyse")
async def analyse(
    request: Request,
    file: UploadFile = File(...),
    context: Optional[str] = Form(None),
    num_speakers: Optional[int] = Form(None),
    transcription_mode: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    speaker_names: Optional[str] = Form(None),
    word_timestamps: Optional[bool] = Form(None),
    generate_report: bool = Form(False),
    skip_preprocess: bool = Form(False),
    whisper_model: Optional[str] = Form(None),
    analysis_model: Optional[str] = Form(None),
    context_hints: str = Form(""),
):
    # Preflight before anything is written to disk or queued, so a broken
    # install fails immediately with a clear 503 instead of mid-job.
    if not skip_preprocess:
        _check_ffmpeg()

    analysis_model = await _select_analysis_model(request, analysis_model)
    if context is not None and context not in ALLOWED_CONTEXTS:
        context = DEFAULT_CONTEXT

    job_id = str(uuid.uuid4())
    job_dir = f"output/jobs/{job_id}"
    os.makedirs(job_dir, exist_ok=True)

    ext = os.path.splitext(file.filename or "audio.mp3")[1] or ".mp3"
    input_path = os.path.join(job_dir, f"input{ext}")
    with open(input_path, "wb") as fh:
        shutil.copyfileobj(file.file, fh)

    parsed_names = (
        [n.strip() for n in speaker_names.split(",") if n.strip()]
        if speaker_names else []
    )

    params = {
        "context": context,
        "num_speakers": num_speakers,
        "transcription_mode": transcription_mode,
        "language": language,
        "speaker_names": parsed_names,
        "word_timestamps": word_timestamps,
        "generate_report": bool(generate_report),
        "skip_preprocess": skip_preprocess,
        "whisper_model": whisper_model,
        "analysis_model": analysis_model,
    }

    jobs[job_id] = {
        "status": "queued",
        "params": params,
        "generate_report": bool(generate_report),
        "analysis_model": analysis_model,
        "context_hints": context_hints.strip(),
        "message_queue": [],
        "current_stage": None,
        "stage_name": None,
        "progress_message": None,
        "transcript": None,
        "metadata": {},
        "reid": None,
        "warnings": [],
        "report_path": None,
        "report_error": None,
        "report": None,
        "error": None,
        "output_dir": job_dir,
    }
    executor.submit(_run_pipeline, job_id, input_path, params)

    return {"job_id": job_id, "ws_url": f"/ws/{job_id}"}


@app.post("/report-from-json")
async def report_from_json(
    request: Request,
    file: UploadFile = File(...),
    context: Optional[str] = Form(None),
    speaker_names: Optional[str] = Form(None),
    analysis_model: Optional[str] = Form(None),
    context_hints: str = Form(""),
):
    analysis_model = await _select_analysis_model(request, analysis_model)
    if context is not None and context not in ALLOWED_CONTEXTS:
        context = DEFAULT_CONTEXT

    # Read bytes first so we can inspect the metadata before choosing a folder
    content = await file.read()

    # If the JSON carries a job_id from a previous pipeline run, write the
    # report into that job's existing folder so all files stay together.
    existing_job_id: Optional[str] = None
    try:
        existing_job_id = json.loads(content).get("metadata", {}).get("job_id")
    except Exception:
        pass

    if existing_job_id and os.path.isdir(f"output/jobs/{existing_job_id}"):
        job_id = existing_job_id
        job_dir = f"output/jobs/{existing_job_id}"
        prior = get_or_recover_job(existing_job_id) or {}
    else:
        job_id = str(uuid.uuid4())
        job_dir = f"output/jobs/{job_id}"
        os.makedirs(job_dir, exist_ok=True)
        prior = {}

    json_path = os.path.join(job_dir, "transcript.json")
    with open(json_path, "wb") as fh:
        fh.write(content)

    parsed_names = (
        [n.strip() for n in speaker_names.split(",") if n.strip()]
        if speaker_names else []
    )

    params = {
        "context": context,
        "speaker_names": parsed_names,
        "analysis_model": analysis_model,
    }

    # Preserve files and transcript from the prior pipeline run if available
    jobs[job_id] = {
        "status": "queued",
        "params": params,
        # Stated explicitly rather than left absent: generating a report is the
        # entire purpose of this endpoint, so report=None here always means
        # something went wrong, never "not asked for". /reconnect reports this
        # as report_expected.
        "generate_report": True,
        "analysis_model": analysis_model,
        "context_hints": context_hints.strip(),
        # Always empty: the queue is replayed in full to every client that
        # connects to /ws, so inheriting the prior run's queue made a fresh job
        # start out holding that run's "complete" message and replay it before
        # this job had done anything.
        "message_queue": [],
        "current_stage": None,
        "stage_name": None,
        "progress_message": None,
        "transcript": prior.get("transcript"),
        "metadata": prior.get("metadata", {}),
        # Stage 2 does not run for this job. Warnings start as the prior
        # run's and are replaced by the uploaded file's once it is read.
        "reid": None,
        "warnings": prior.get("warnings", []),
        "report": None,
        "report_error": None,
        "error": None,
        "output_dir": job_dir,
        # The previous run's report is not this job's output; until Stage 5
        # writes a new one there is no report to point at.
        "files": {k: v for k, v in prior.get("files", {}).items() if k != "report"},
    }
    executor.submit(_run_report_from_json, job_id, json_path, params)

    return {"job_id": job_id, "ws_url": f"/ws/{job_id}"}


@app.get("/status/{job_id}")
async def status(job_id: str):
    job = get_or_recover_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/reconnect/{job_id}")
async def reconnect(job_id: str):
    """Return full job state for a client reconnecting after a dropped connection."""
    job = get_or_recover_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    # One unambiguous terminal flag alongside the status string. Every
    # non-terminal state returns transcript=None and report=None, which is
    # byte-identical to a failure, so a client that renders from the payload
    # rather than branching on status first cannot tell "not finished yet"
    # from "finished, produced nothing". "unknown" is deliberately not done:
    # a recovered folder with no outputs is not a job we can vouch for.
    #
    # Status is read BEFORE report. The worker thread sets job["report"] and
    # only then job["status"] = "complete", so a terminal status seen here
    # guarantees the worker's report is already on the job.
    status = job.get("status")
    done = status in ("complete", "error")

    # If report content isn't cached in memory, try to read it from disk.
    # This covers the case where the server restarted after Stage 5 completed,
    # or where the file read failed silently during the pipeline run.
    # Skipped while the job is queued or running: the folder can still hold a
    # previous run's report, and serving (or caching) that mid-run is how a
    # stale report reached a client and could overwrite the new one.
    report = job.get("report")
    # Set when this run produced no report. The folder can still hold an earlier
    # run's, which must not be served as this one's.
    report_error = job.get("report_error")
    if report is None and not report_error and status not in ("queued", "running"):
        report_path = job.get("report_path")
        if not report_path:
            job_dir = job.get("output_dir", f"output/jobs/{job_id}")
            report_path = _latest_report(job_dir)
        if report_path and os.path.isfile(report_path):
            try:
                with open(report_path, encoding="utf-8") as f:
                    report = f.read()
            except Exception:
                report = None
        # Cache only for a finished job, and never over a report the worker
        # stored in the meantime.
        if report is not None and done and job.get("report") is None:
            job["report"] = report
            job["report_path"] = report_path

    # report=None is otherwise overloaded: it means either "generate_report was
    # false" or "Stage 5 ran and the file read failed". outputs says what
    # /download can actually serve right now, so a client holding report=None
    # can still see the file landed on disk.
    report_expected = bool(job.get("generate_report", False))
    outputs = _available_outputs(job.get("output_dir") or f"output/jobs/{job_id}")
    if report_error:
        outputs["report"] = False

    body = {
        "status": status,
        "done": done,
        "report_expected": report_expected,
        "outputs": outputs,
        "current_stage": job.get("current_stage"),
        "stage_name": job.get("stage_name"),
        "progress_message": job.get("progress_message"),
        "message_queue": job.get("message_queue", []),
        "transcript": job.get("transcript"),
        "report": report,
        "report_error": report_error,
        "metadata": job.get("metadata", {}),
        "warnings": job.get("warnings") or [],
        "error": job.get("error"),
    }

    # 202 for a job still in flight, 200 once it is terminal, so the fact that
    # there is nothing to show yet is carried at the HTTP layer too and not
    # only in the body. NOTE: 202 is still a success code -- fetch's res.ok is
    # true for the whole 200-299 range -- so this cannot by itself stop a
    # client from treating a mid-flight snapshot as final. It is a third
    # independent signal next to status and done, not a guard.
    if done:
        return JSONResponse(body)
    return JSONResponse(body, status_code=202, headers={"Retry-After": "2"})


@app.get("/download/{job_id}/{file_type}")
async def download(job_id: str, file_type: str):
    job = get_or_recover_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    job_dir = f"output/jobs/{job_id}"

    media_types = {
        "txt": "text/plain",
        "transcript": "text/plain",
        "json": "application/json",
        "report": "text/markdown",
        "wav": "audio/wav",
    }
    if file_type not in media_types:
        raise HTTPException(status_code=400, detail="Unknown file type. Use: transcript, json, report, wav")
    media_type = media_types[file_type]
    file_path = None
    if file_type == "report":
        if job.get("report_error"):
            raise HTTPException(status_code=404, detail=job["report_error"])
        # The report this job actually produced, when known; the folder can
        # hold reports from earlier runs of the same call.
        known = job.get("report_path")
        if known and os.path.isfile(known):
            file_path = known
    if file_path is None:
        file_path = _resolve_download_path(job_dir, file_type)

    if not file_path or not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File not ready yet")
    return FileResponse(file_path, filename=os.path.basename(file_path), media_type=media_type)


@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    await websocket.accept()
    connections[job_id] = websocket
    try:
        # Flush any messages that arrived before the client connected (handles
        # race conditions and reconnects after ngrok/network drops).
        job = get_or_recover_job(job_id)
        if job:
            for msg in list(job.get("message_queue", [])):
                try:
                    await websocket.send_json(msg)
                except Exception:
                    break

        # Hold the connection open; pipeline pushes messages asynchronously.
        while True:
            try:
                await websocket.receive_text()
            except (WebSocketDisconnect, Exception):
                break
    except Exception:
        pass
    finally:
        # Only deregister if this socket is still the registered one. A client
        # that reconnects (common on ngrok) briefly has two sockets open for the
        # same job; when the stale one closes, an unconditional pop would remove
        # the live replacement and leave _push_complete with nowhere to send.
        if connections.get(job_id) is websocket:
            connections.pop(job_id, None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8010, reload=False)
