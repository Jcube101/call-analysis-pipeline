# Learnings — Call Analysis Pipeline

Lessons discovered during development and first real-world testing. Kept here so future sessions don't repeat the same debugging cycles.

---

## 1. pyannote 3.x changed its pipeline return type

**Problem:** `diarization.itertracks(yield_label=True)` raised `AttributeError: 'DiarizeOutput' object has no attribute 'itertracks'`.

**Root cause:** pyannote.audio 3.x no longer returns a `pyannote.core.Annotation` directly from `Pipeline.__call__`. It returns a `DiarizeOutput` dataclass. The actual annotation lives in the `exclusive_speaker_diarization` attribute.

**Fix:** Resolve the annotation object before iterating, with a fallback chain:

```python
if hasattr(diarization, "itertracks"):
    annotation = diarization                                     # old API
elif hasattr(diarization, "exclusive_speaker_diarization"):
    annotation = diarization.exclusive_speaker_diarization       # new API (3.x)
elif hasattr(diarization, "speaker_diarization"):
    annotation = diarization.speaker_diarization
```

**What `DiarizeOutput` actually contains:**
```
['exclusive_speaker_diarization', 'serialize', 'speaker_diarization', 'speaker_embeddings']
```

Use `exclusive_speaker_diarization` (not `speaker_diarization`) — it resolves overlapping speech so each time window maps to exactly one speaker, which is what transcription needs.

**Diagnostic pattern:** When you hit an unknown object type, add temporary debug prints:
```python
print(type(diarization))
print([a for a in dir(diarization) if not a.startswith('_')])
```

---

## 2. torchcodec warning is harmless — avoid installing it

**Problem:** pyannote emits a `UserWarning` on import:
```
torchcodec is not installed correctly so built-in audio decoding will fail.
```

**Root cause — corrected.** This entry used to say pyannote 3.x needs
`torchcodec` for file-based audio loading, and that the in-memory dict existed to
avoid that path. **That was wrong.** pyannote 3.4.0 loads audio through
`torchaudio`, which picks the **soundfile** backend on this machine:
`torchaudio.list_audio_backends()` returns `['soundfile']`, torchcodec is not
installed, and passing a file path works regardless.

The warning is emitted on import whatever input form you use, so the dict never
avoided anything. It was costing real memory for nothing: passing a path lets
`Audio.crop()` seek-and-read each window from disk, measured at **+5 MB** against
**+597 MB** for the dict across 300 ten-second crops of a 2h43m file, with
byte-identical output.

**Fix:** pass the file path.
```python
diarization = pipeline(clean_wav_path, ...)
```

Suppress the warning at import time since it's irrelevant:
```python
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="torchcodec is not installed", category=UserWarning)
    from pyannote.audio import Pipeline
```

**Do not install torchcodec** — it has strict torch version requirements and adds complexity.

---

## 3. pip dependency resolution installs incompatible numpy when given free rein

**Problem:** `pip install -r requirements.txt` pulled in `torch 2.10.0` + `numpy 2.4.2`, which broke `pyannote.audio` (numpy 2.x API incompatibility).

**Root cause:** When pip sees `torch` in requirements without a pin, it resolves to the latest version. `torch 2.10.0` declares `numpy>=2.0` as acceptable, so pip upgrades numpy. `pyannote.audio` then fails because it uses numpy 1.x APIs.

**Fix — install in this exact order:**
```bash
# Step 1: torch from the CPU wheel index (prevents PyPI from resolving torch 2.10+)
pip install torch==2.1.0+cpu torchaudio==2.1.0+cpu --index-url https://download.pytorch.org/whl/cpu

# Step 2: force numpy back before anything else can touch it
pip install "numpy<2.0" --force-reinstall

# Step 3: everything else will link against the already-installed torch/numpy
pip install -r requirements.txt
```

**Key insight:** The install order matters because pip doesn't re-evaluate already-satisfied constraints when processing later packages. If torch is installed first, subsequent packages won't upgrade it.

**Current pin:** the order still applies, but the torch build is now `2.5.1+cu124` from the cu124 index (see Learning #22).

---

## 4. soundfile is the right way to load audio for pyannote

**Problem:** Loading audio with pydub/librosa and converting to a tensor introduced channel dimension bugs.

**Fix:** Use `soundfile.read()` — it returns a clean numpy array with explicit shape documentation:

```python
import soundfile as sf
data, sample_rate = sf.read(clean_wav_path)
if data.ndim == 1:
    data = data[np.newaxis, :]   # mono: add channel dim → (1, samples)
else:
    data = data.T                 # stereo: (samples, channels) → (channels, samples)
waveform = torch.from_numpy(data).float()
```

pyannote expects waveform shape `(channels, time)` — this is the opposite of numpy's default `(time, channels)`.

**Superseded for pyannote input:** Stage 2 now passes the clean WAV's file path, not a waveform (see Learning #2). `soundfile` is still how the MFCC re-identification pass reads each segment from disk.

---

## 5. M4A files work fine — ffmpeg handles the format transparently

Both Stage 1's streaming ffmpeg decode (originally `pydub.AudioSegment.from_file()`) and the ffmpeg preflight check in `main.py` handle M4A without any special casing. The pipeline accepts any ffmpeg-supported format; the README and spec previously said "MP3" but this was misleading.

**Tested formats:** MP3, M4A (iPhone voice memos, WhatsApp audio).

---

## 6. Debugging unknown API objects: use `dir()` + `hasattr()`

When working with third-party libraries that change between versions, a reliable pattern is:

1. Add a temporary `print(type(obj))` and `print(dir(obj))` to identify what you're working with
2. Write `hasattr()`-guarded fallback chains rather than assuming a single API
3. Raise a descriptive `RuntimeError` as the last branch so future API changes produce a clear message rather than an `AttributeError`

This pattern was used to diagnose the `DiarizeOutput` issue and is now baked into `diarize.py` as a permanent defensive fallback.

---

## 7. CPU-only torch on Windows is a legitimate and stable setup

The `torch==2.1.0+cpu` build works reliably on Windows 11 for pyannote diarization and faster-whisper transcription. CUDA is not required for the pipeline to function — it just reduces transcription time from ~10x real-time to ~1x real-time. All core logic was developed and validated on CPU before GPU was added.

---

## 8. pyannote's SpeakerEmbedding pipeline calls `.to(device)` on the AudioFile dict

**Problem:** Attempting to extract per-segment voice embeddings by calling `pipeline._embedding({"waveform": tensor, "sample_rate": int})` raised `'dict' object has no attribute 'to'` for every segment. 185 segments processed in <0.002 s (all silently failed).

**Root cause:** `pipeline._embedding` is a `SpeakerEmbedding` pipeline (not a raw `Inference` object). Internally, it calls `file.to(device)` on the AudioFile argument — expecting a pyannote `ProtocolFile` object that has a `.to()` method. Plain Python dicts do not have `.to()`. Navigating to the inner `Inference` object (`pipeline._embedding._embedding`) did not resolve it — the `.to(dict)` call occurs at a different level of the stack.

**Fix:** Abandon pyannote's embedding API entirely for this use case. Use `librosa.feature.mfcc` + delta features (mean-pooled over time) per segment, then cluster with KMeans. MFCC features are sufficient to distinguish two speakers reliably on call recordings and have no dependency on pyannote internals or GPU placement.

**Lesson:** When a third-party internal API (prefixed with `_`) fails in an opaque way across multiple nesting levels, the right move is to replace it with a self-contained implementation rather than keep digging into private internals.

---

## 9. noisereduce STFT causes OOM on long recordings — use chunked processing

**Problem:** `noisereduce.reduce_noise()` on a 90+ minute audio array caused RAM spikes of 3–4 GB and risked OOM crashes.

**Root cause:** noisereduce internally computes a full STFT of the input. For 90 min at 16 kHz the STFT matrix alone is ~1.4 GB (1025 bins × 168k frames × 8 bytes complex64), and multiple temporary arrays coexist during processing.

**Fix:** Process in 60-second slices with a 0.5-second overlap on each side for boundary context. Each slice's STFT is ~57 MB. Only the core (non-overlap) portion of each reduced slice is written to the output array:
```python
for each chunk at pos:
    read_start = max(0, pos - overlap)
    read_end   = min(total, pos + chunk_size + overlap)
    reduced = nr.reduce_noise(y=samples[read_start:read_end], ...)
    offset = pos - read_start
    output[pos : pos + chunk_size] = reduced[offset : offset + chunk_size]
```
Peak RAM stays at ~350 MB regardless of recording length.

**Validated on:** 2h40m M4A file (163 chunks), Stage 1 completed in 2m53s with no OOM errors.

---

## 10. Dead code in Stage 2 was loading full audio for no reason

**Problem:** `diarize.py` called `_normalize_speaker_segments()` but immediately discarded the return value. For a 2h40m file this loaded ~350 MB of audio and created per-speaker audio chunks that were never used.

**Fix:** Removed the dead function call and the function itself. The speaker segment boundaries from pyannote are accurate regardless.

**Lesson:** "Informational" code that produces no side effects and whose return value is discarded should be deleted, not left in place — especially when it carries significant memory cost.

---

## 11. Pipeline scales linearly with recording length at ~1x real-time on GTX 1650

**Observation:** 2h40m recording processed in 2h43m total elapsed:
- Stage 1 (noise reduction): 2:53 (163 chunks × ~1s each)
- Stage 2 (diarization): 11:14 (3102 segments — pyannote batches internally)
- Stage 3 (transcription): 2:29 (3102 segments × 2.88s each)
- Stage 4 (export): <1s

**Conclusion:** Accurate mode scales linearly with segment count. Stage 2 is sublinear (pyannote processes audio in batches that amortise well). There is no hard ceiling for file length — the pipeline will complete in approximately real-time on a GTX 1650 for any length recording.

## 12. Windows-specific issues

A collection of issues that only manifest on Windows or in Windows-hosted GPU environments.

### Freeing the Whisper model mid-process — March 2026 crash, not reproducible now

**Problem (2026-03-26):** On the CLI, with torch 2.1.0+cu121 and an unrecorded ctranslate2 version, a `del model` at the end of `transcribe.run()` ended the process silently: a debug print right after the `del` never appeared. It was attributed to ctranslate2's `__del__` calling `exit()`, which was never confirmed, and no error text or exit code was recorded.

**Old fix:** keep the model in the module global `_active_model` until process exit. In the long-lived API server, that left ~1 GB of VRAM held between jobs, and the next job's Stage 2 embeddings ran 3× slower by job 2 and 8× slower by job 3 on the 2-minute file (KNOWN-ISSUES.md §2).

**2026-10-14:** the crash **could not be reproduced** on ctranslate2 4.8.2, faster-whisper 1.2.1 and torch 2.5.1+cu124 (driver 581.15, GTX 1650). Each of these was tried in an isolated process and none crashed: freeing mid-process from the main thread or a worker thread, while another thread was transcribing, three load/free cycles in one process, and holding until exit. `api.py` now frees the model after every pipeline job (`_release_whisper()` → `transcribe.release_model()`). It runs in `_run_pipeline`'s `finally`, after `_push_complete()` / `_push_error()`, on the single worker thread, and only when a model is loaded. `RELEASE_WHISPER_AFTER_JOB=0` brings back holding it until exit.

**Lessons:**
- Record the exit code and error text when a process dies silently. "It exited" left nothing to compare against seven months later.
- A workaround for a library bug is tied to the library version it was found on. Pin the library (`ctranslate2` and `faster-whisper` are now pinned) or re-check the workaround on upgrade, because it may be costing something long after the bug is gone.
- Log a line before and after any operation that once killed the process. If the log ends between the two, that is the diagnosis.

`BaseException` (not just `Exception`) is still caught in pipeline threads and in `_release_whisper()`, in case the crash comes back as `SystemExit`. `threading.excepthook` is also installed, so any uncaught thread crash prints a traceback without killing uvicorn. Neither catch helps with a native crash that kills the process outright; that is what the two log lines are for.

### CUDA memory not released between Stage 2 and Stage 3

**Problem:** pyannote and Whisper together exceed 4 GB VRAM. After `diarize.run()` finishes, enough VRAM remains allocated from pyannote that `WhisperModel` fails to initialise.

**Fix:** At the end of `diarize.run()`, move the pipeline off GPU and explicitly clear the cache:
```python
pipeline.to(torch.device("cpu"))
del pipeline, diarization, annotation
torch.cuda.empty_cache()
gc.collect()
```

In `api.py`, an additional cleanup step is performed in the pipeline thread after `diarize.run()` returns and before `transcribe.run()` is called:
```python
torch.cuda.synchronize()
torch.cuda.empty_cache()
gc.collect()
torch.cuda.empty_cache()
time.sleep(3)
```
The `sleep(3)` gives the CUDA driver time to process the deallocation before the new model is loaded.

**Correction (2026-10-14):** this block used to also set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, and `api.py` set the same value at import time "to reduce fragmentation". It did the opposite. Re-applying it after the cleanup was a no-op, since torch reads the variable once when the allocator initialises. The import-time copy stopped the allocator from reusing freed blocks over 128 MB. That pushed Stage 2 past the 4 GB card into shared memory: embeddings were 12x slower on the 2-minute file, and Stage 2 hit CUDA OOM on the 1.72 h file. Both were removed. The cleanup above is what actually frees VRAM for Whisper. See KNOWN-ISSUES.md for the measurements.

### torchaudio not needed — use soundfile instead

**Problem:** `torchaudio` was listed as a dependency for audio loading but caused version conflicts on Windows (requires a matching `torch` build; CPU wheel indices differ between torchaudio and torch).

**Fix:** Load audio with `soundfile.read()` instead of any torchaudio API. `soundfile` is pure Python / libsndfile and has no torch version coupling. See Learning #4.

**Correction:** the pipeline's own code does not call torchaudio, but pyannote 3.4.0 reads audio through it (soundfile backend), and `torchaudio==2.5.1+cu124` is installed alongside torch. Install the two from the same index.

### numpy 2.x breaks pyannote on Windows pip installs

See Learning #3. On Windows, `pip install -r requirements.txt` without pre-installing torch tends to resolve to the latest torch, which triggers a numpy 2.x upgrade that breaks pyannote. The explicit install order (torch first, then numpy pin, then requirements) is especially important on Windows where pip caching behaviour differs from Linux.

---

## 13. google-generativeai is deprecated — use google-genai instead

**Problem:** `import google.generativeai` emitted a `FutureWarning` stating that all support for the `google.generativeai` package has ended and it will no longer receive updates or bug fixes.

**Fix:** Switch to the `google-genai` package (`pip install google-genai`). The new client API:
```python
from google import genai

client = genai.Client(api_key=api_key)
response = client.models.generate_content(model="gemini-helium", contents=prompt)
return response.text
```

**Note:** `google-generativeai` and `google-genai` are separate packages with different import paths (`google.generativeai` vs `google.genai`) and different client patterns. Do not mix them.

---

## 14. FastAPI + threading gotchas

### Form booleans must be cast and stored explicitly

FastAPI's `bool = Form(False)` parses HTML form values correctly in most cases, but values routed through background threads can lose type information. Store flag values explicitly on the job dict with an explicit cast:

```python
jobs[job_id]["generate_report"] = bool(generate_report)
```

Then in the background thread, read from job state rather than function arguments:

```python
generate_report = bool(job.get("generate_report", False))
```

This also handles any string residue (`"true"`, `"1"`) that survives form parsing.

### Background thread crashes kill uvicorn unless excepthook is set

Python's default `threading.excepthook` re-raises uncaught exceptions, which terminates the entire process. Install a custom hook at module level to log crashes without killing the server:

```python
def _handle_thread_exception(args: threading.ExceptHookArgs) -> None:
    print(f"[error] Unhandled thread exception: {args.exc_value}")
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_tb)

threading.excepthook = _handle_thread_exception
```

### WebSocket messages from background threads require run_coroutine_threadsafe

Background CPU threads cannot call `await websocket.send_json()` directly. Use the event loop captured at startup:

```python
future = asyncio.run_coroutine_threadsafe(ws.send_json(payload), _loop)
future.result(timeout=5)  # confirm delivery or time out
```

### CUDA memory must be freed between pyannote and Whisper

See Learning #12 (Windows-specific issues). The pattern `synchronize() + empty_cache() + gc.collect() + empty_cache() + sleep(3)` between Stage 2 and Stage 3 is required in the API server's background thread, not just in `diarize.run()` itself. Do **not** add `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb` to it. That setting was removed on 2026-10-14 after it was measured making Stage 2 spill into shared GPU memory and run out of memory (see the correction under Learning #12 and KNOWN-ISSUES.md).

### Set all job state atomically before sending the complete message

**Problem:** In `_run_report_from_json`, a `_push_progress("Done")` was sent before the report file was read, and the report file read used a bare `except Exception: pass`. If the file read failed silently, `job["report"]` stayed `None`. Even when the read succeeded, a client calling `/reconnect` between the progress push and the file read would see `report: null`.

**Root cause:** Two compounding issues — premature "Done" progress notification, and silent error swallowing on the file read.

**Fix:** Read the report file first (logging errors with `except Exception as e: print(...)` — never swallow silently), then set all job state fields as a single block before calling `_push_complete()`:

```python
try:
    with open(report_path, encoding="utf-8") as f:
        report_text = f.read()
except Exception as e:
    print(f"[error] Could not read report file: {e}")
    report_text = None

job["report"] = report_text
job["report_path"] = report_path
job["current_stage"] = 5
job["stage_name"] = "AI Report"
job["progress_message"] = "Done"
job["status"] = "complete"
_push_complete(job_id)
```

Do not call `_push_progress("Done")` before the file read — the complete message itself delivers the "Done" state.

**`/reconnect` check:** Use `if report is None:` not `if not report:` when deciding whether to re-read from disk. An empty string report is valid and should not trigger a redundant disk read.

---

## 15. Windows file path gotchas in glob patterns

### Never filter on "input" in filenames — all output files start with "input_"

When `api.py` processes an uploaded file it saves it as `input.{ext}` and all output files are named with that stem:

```
input_clean.wav
input_20260331_014537.txt
input_20260331_014537.json
input_20260331_014548_report.md
```

Filtering glob results with `"input" not in filename` removes **every** output file. Filter by specific suffixes instead:
- Exclude `_report` from txt results (to avoid hypothetical `*_report.txt` files)
- Exclude `named` from json results (to separate `transcript_named.json` from timestamped JSON)

### Glob patterns must use os.path.join or forward slashes

On Windows, `glob.glob("output\\jobs\\{job_id}\\*.txt")` silently returns no results because the glob module expects forward slashes. Use `os.path.join()`:

```python
candidates = glob.glob(os.path.join("output", "jobs", job_id, "*.txt"))
```

### Content-Disposition header must be set for correct browser filename

`FileResponse(path)` without `filename=` lets the browser infer the filename from the URL path (e.g. `/download/{job_id}/report`), which it saves as `report` with no extension. Always pass `filename=os.path.basename(path)` so the browser saves with the correct extension (`.txt`, `.json`, `.md`, `.wav`).

---

## 16. Speaker diarization limitations on single-mic recordings

### Majority vote smoothing fails for asymmetric conversations

Majority vote smoothing (window=5) assumes speakers alternate roughly evenly. In an interview or boss/reportee dynamic where one speaker holds the floor for long stretches, the minority speaker's segments get outvoted into the majority speaker's label. The smoothing makes things worse, not better.

**Mitigation:** Only apply majority vote smoothing to recordings known to have roughly balanced speaker time. For interviews, skip it or use a very small window (2–3 segments).

### MFCC re-identification helps with label drift, not misattribution

The MFCC clustering step is designed to fix *label drift* — the same physical voice being assigned `SPEAKER_00` in one chunk and `SPEAKER_01` in another on long recordings. It cannot reliably fix *short-segment misattribution* where a segment genuinely contains overlapping speech or a very brief interjection at a conversation boundary.

### Single-mic vs stereo: a fundamental ceiling

On a single-microphone recording both voices share the same acoustic channel. The diarization model must separate them purely from spectral features. Stereo recordings (one speaker per channel) allow per-channel processing and near-perfect separation. For portfolio demos and personal use, single-mic is fine — but document the limitation honestly.

### Practical workflow for label flipping

1. Run the full pipeline to get the transcript.
2. Open the `.txt` file and identify which label belongs to which person.
3. Re-run with `--from-json output/<name>.json --speaker-names "Alice,Bob"` to write a corrected `_named.json` with real names.
4. Generate the report from the corrected JSON: `--from-json output/<name>_named.json --report`.

This two-pass approach is more reliable than trying to engineer perfect automatic diarization on single-mic audio.

---

## 17. LLM API reliability and model selection

### Claude API is the default provider

Stage 5 defaults to `claude-sonnet-5-6` via the Anthropic SDK (v1.0 used `claude-haiku-4-5-20251001`, v1.1 `claude-haiku-5-5`). Claude models fall back to Haiku on any failure. Gemini models are still supported and fall back to `gemini-helium` on 503.

### Gemini HttpOptions timeout was incorrectly configured

The `google-genai` SDK's `HttpOptions(timeout=...)` expects milliseconds, not seconds. `timeout=300` was interpreted as 300ms (effectively 1s after internal rounding), causing `INVALID_ARGUMENT: Manually set deadline 1s is too short` errors. The timeout config was removed entirely — the SDK's internal retry logic and the 503 fallback handle reliability without an explicit timeout.

### Gemini Pro times out on long transcripts under high demand

`gemini-3.1-pro-preview` returns 503 after 10+ minutes on transcripts of 26 000+ characters when the API is under load. The google-genai SDK uses `tenacity` internally and retries before raising, so the visible wait time is longer than the API's stated limit.

### Automatic fallback is essential for production reliability

Both providers implement a fallback pattern — if the primary model fails, the request is retried with a cheaper, more reliable model:

```python
# Claude fallback
try:
    return _call_claude_model(api_key, prompt, message, model), model
except Exception as e:
    if model != CLAUDE_FALLBACK_MODEL:
        return _call_claude_model(api_key, prompt, message, CLAUDE_FALLBACK_MODEL), CLAUDE_FALLBACK_MODEL
    raise

# Gemini fallback (503 only)
try:
    return _call_gemini_model(client, prompt, message, model), model
except Exception as e:
    if "503" in str(e) and model != GEMINI_FALLBACK_MODEL:
        return _call_gemini_model(client, prompt, message, GEMINI_FALLBACK_MODEL), GEMINI_FALLBACK_MODEL
    raise
```

Log which model actually ran so failures are diagnosable. The report markdown header now includes a `**Model:**` line showing the actual model used (including fallback), so users can see which model generated the report without checking server logs.

### Model tradeoffs in practice

Observed with the v1.0 models; the current IDs are their successors (see section 23).

- **Claude Haiku** (now `claude-haiku-5-5`) — the default until 2026-12-30; fast, cost-effective, reliable. Good for most conversations.
- **Claude Sonnet** (now `claude-sonnet-5-6`, the default) — deeper analysis, better for complex or high-stakes conversations.
- **Gemini Flash** (now `gemini-helium`) — Flash was reliable, handled transcripts of any length and completed in under 30 s. Helium has not yet been tested on long transcripts.
- **Gemini Pro** (was `gemini-3.1-pro-preview`, now `gemini-4-carbon`) — deeper analysis on short calls; the 3.1 Pro preview was unreliable on long transcripts and under high API demand. Carbon has not yet been tested on long transcripts.

---

## 18. Frontend state management

### Each pipeline run requires a completely fresh state

Reusing a `job_id` from a previous run causes the new run's WebSocket messages to overwrite the old job's data in the server's in-memory dict. The frontend must treat each "Start" as a brand-new session.

Fields that must be reset before every run: `jobId`, transcript, report, error, and the active WebSocket connection.

### runId pattern for discarding stale WebSocket messages

When a user starts a new run while a previous run's WebSocket is still delivering messages, the stale messages can overwrite the new run's state. A `runId` (e.g. `Date.now()` captured at run-start and stored in a closure or ref) lets the WebSocket handler discard messages that don't match the current run:

```js
const currentRunId = runId; // captured at run start
ws.onmessage = (event) => {
    if (runId !== currentRunId) return; // stale — discard
    // handle message
};
```

### Switching sub-modes must clear all result state

The "Analyse Audio" and "Report from Transcript" sub-modes share the same result area. Switching between them without clearing state shows the previous run's transcript or report alongside the new run's progress, confusing the user. Always clear all result state — including `jobId` — on sub-mode switch.

### Try Again must reset jobId, not just clear the display

If "Try Again" clears the display but keeps the old `jobId`, the next `POST /analyse` creates a new job but the frontend still opens a WebSocket to the old `job_id`. The new run's progress never appears. Always set `jobId = null` as part of the reset so the next run gets a fresh WebSocket URL from the POST response.

---

## 19. Testing strategy

### Unit-test the pure logic layers, not the ML stages

Unit tests for `config.py`, `stages/export.py`, `api.py` helpers, and `stages/report.py` utilities run in milliseconds with no model dependencies. These are worth maintaining.

Do **not** unit-test `stages/preprocess.py`, `stages/diarize.py`, or `stages/transcribe.py`. Mocking torch/pyannote/whisper is complex, fragile, and the tests would not reflect real behaviour. Manual integration testing on real audio files is more valuable for these stages.

**One exception (2026-10-14):** `tests/test_diarize_reid.py` tests only Stage 2's MFCC + KMeans re-identification pass and the outcome it reports. pyannote, torch and huggingface_hub are stubbed; librosa and scikit-learn run for real on a few seconds of generated tones. It exists because a silent re-identification failure degraded a real job's labels, and the fallback paths are only reachable by forcing them. Do not extend it to the pyannote pass.

### Stub heavy imports at the sys.modules level for api.py tests

`api.py` imports all pipeline stages at module level. In tests, stub only the heavy stages (`diarize`, `preprocess`, `transcribe`) before importing `api`:

```python
import sys, types
for mod in ("stages.diarize", "stages.preprocess", "stages.transcribe"):
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)

from api import get_or_recover_job, jobs
```

Leave `stages.export` and `stages.report` as real modules so that `test_export.py` and `test_report.py` can import them normally in the same pytest session.

### Use tmp_path for all file system tests

Never write to the real `output/` directory in tests. Use pytest's `tmp_path` fixture — it creates a unique temporary directory per test and cleans it up automatically.

### pytest-mock and unittest.mock are sufficient for API mocking

Patch `stages.report._call_gemini` / `stages.report._call_claude` or the `_model` variants rather than the SDK itself. This keeps tests stable against SDK version changes. When testing `report.run()`, pass `analysis_model="gemini-helium"` explicitly to test the Gemini path (default is now Claude).

### FastAPI TestClient for API tests

`from fastapi.testclient import TestClient` allows calling API endpoints without starting a real server. `tests/test_api.py` uses it for both POST endpoints, `/status`, `/reconnect` and OpenAPI. No torch/pyannote required as long as the pipeline stages are stubbed.

### API key leak prevention tests

Secrets can leak through several surfaces: API response bodies, WebSocket messages, error messages, output files, and git history. The test suite verifies all of them:

1. **Structural checks** — recursively scan job dict, `/reconnect` response, and WebSocket `complete` message for keys matching secret patterns (`api_key`, `token`, `secret`, `password`, `credential`).
2. **SDK exception checks** — verify that Anthropic SDK auth errors don't include the API key in `str(exc)` (important because `_push_error` sends `str(exc)` to clients via WebSocket).
3. **Validation error checks** — verify `validate_for_report()` error messages reference env var *names*, not *values*.
4. **Output file checks** — verify report `.md` and export `.json` files don't contain API key values passed to `report.run()`.
5. **Git check** — verify `.env` appears in `.gitignore`.

These tests catch regressions if someone adds an API key field to the job dict or includes key values in error messages.

---

## 21. Validate context at the API boundary with an explicit allowlist

### Rename context values cleanly — keep a legacy alias in the prompt loader

The original `"interview"` context was renamed to `"work_interview"` to distinguish it from `"user_interview"` and `"public_interview"`. The rename touched: the prompt file (`interview.md` → `work_interview.md`), `VALID_CONTEXTS` in `config.py`, `_DEFAULT_PROMPTS` in `stages/report.py`, and all docs.

To avoid breaking existing transcript JSONs that carry `"context": "interview"` in their metadata, a one-line alias was added in `_load_prompt()` rather than removing the old value from `VALID_CONTEXTS`:

```python
if context == "interview":
    context = "work_interview"
return _DEFAULT_PROMPTS.get(context, _DEFAULT_PROMPTS["friend"])
```

This keeps backward compatibility for the pipeline internals without exposing the legacy value through the API.

### Add an ALLOWED_CONTEXTS list in api.py — don't delegate validation to config

`config.py`'s `settings.override()` raises `ValueError` on invalid context. That exception propagates into the background pipeline thread and surfaces as a job error to the user. Better to validate at the API boundary and silently fall back to `DEFAULT_CONTEXT` (`"date"`) before the job is even queued:

```python
ALLOWED_CONTEXTS = [
    "friend",
    "work",
    "work_interview",
    "date",
    "public_interview",
    "user_interview",
]

# In each endpoint, right after model validation:
if context is not None and context not in ALLOWED_CONTEXTS:
    context = DEFAULT_CONTEXT
```

This mirrors the pattern used for the model allowlist (then `ALLOWED_GEMINI_MODELS`, now `ALLOWED_MODELS` in `models.py`). The list also replaces the `VALID_CONTEXTS` import from `config.py` in `api.py` — the API layer owns its own validation; `config.py` owns the pipeline-level set.

---

## 22. CUDA driver compatibility on Windows

- NVIDIA driver updates can silently break PyTorch CUDA loading with WinError 1455 (paging file too small) — misleading error
- Real cause: driver updated CUDA version (e.g. 12.1 → 13.0) but PyTorch was built for older CUDA
- Diagnosis: check `nvidia-smi` CUDA version vs torch version cu suffix
- Fix: reinstall torch with matching cu wheels:
  ```bash
  pip install torch==2.5.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
  ```
- cu124 wheels are forward compatible with CUDA 13.x drivers
- `torch.cuda.is_available()` returning `True` does NOT mean all CUDA DLLs load correctly — full import test needed

### PyTorch 2.5.x introduces a torch.vmap CUDA dispatch regression (Stage 2)

**Problem:** After upgrading from PyTorch 2.1.0+cu121 to 2.5.1+cu124, Stage 2 crashes with:
```
RuntimeError: CUDA error: unknown error
```
inside pyannote's wespeaker embedding model at `torch.vmap(self._fbank)(waveforms.to(fft_device))`.

**Root cause:** PyTorch 2.5.x fully merged the functorch vmap backend into core. The new CUDA kernel dispatch path for batched FFT/spectral operations (used by wespeaker's filterbank feature extractor) hits a device-state synchronization race, yielding `CUDA_ERROR_UNKNOWN` (error 999). This is not OOM — VRAM usage is only ~284 MiB before the crash. pyannote 3.4.0 formally supports `torch>=2.0.0` but was never tested against 2.5.x.

**Primary fix:** `CUDA_LAUNCH_BLOCKING=1` forces all CUDA kernel launches to be synchronous, eliminating the async dispatch race. Add to `.env` and set via `os.environ.setdefault` at the top of `api.py` before any torch import:
```python
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
```
- `setdefault` won't override if already set in the shell environment
- Adds ~10–15% latency to Stage 2 (pyannote); no effect on Stage 3 (Whisper loads in a separate process context)
- Safe to set on all PyTorch versions

**Fallback fix (if CUDA_LAUNCH_BLOCKING causes unacceptable slowdown):** Downgrade to torch 2.4.1+cu124. The vmap regression was introduced in 2.5.0; 2.4.x avoids it while retaining cu124 CUDA 13.x driver compatibility:
```bash
pip install torch==2.4.1+cu124 torchaudio==2.4.1+cu124 --index-url https://download.pytorch.org/whl/cu124
```

---

## 20. Context hints for proper noun accuracy

Whisper often misspells names, places, companies, and technical terms. The `context_hints` parameter (accepted by both `POST /analyse` and `POST /report-from-json`) lets the user provide free-text hints that are prepended to the system prompt. The LLM then uses the correct spelling in its report output.

The hints are prepended as a labelled block before the instruction prompt, so they apply to both Claude and Gemini paths without duplicating logic. They are stored on the job dict as `job["context_hints"]` and passed through to `report.run()`. This is a per-request parameter, not a config value — it doesn't belong in `.env`.

## 23. Migrating Stage 5 models (Claude 5.5, Gemini 3.8 Flash / 4 Argon)

For the current models see [§26](#26-refreshing-stage-5-models-2026-12-30) and `models.py`; some IDs below have since been replaced.

### Verify IDs against the API, not by pattern

The Gemini IDs were confirmed from `client.models.list()` with our key (`gemini-3.8-flash`, `gemini-4-argon`) and the Claude IDs with `anthropic.Anthropic().models.retrieve(...)`. Neither Gemini ID follows the old `-preview` naming, so guessing would have been wrong.

### Keep model IDs in one registry

`models.py` holds the IDs, labels, providers, default, per-provider fallbacks and `LEGACY_ALIASES`. Before it, the same strings lived in `api.py` (five places), `config.py`, `stages/report.py` and the tests. Saved frontend state (`localStorage["cap_gemini_model"]`, since migrated to `"cap_analysis_model"`) can still hold old IDs, so `resolve_model()` remaps them to their successor with a `[models]` log line instead of silently swapping in the default.

### Claude 5.5 can return thinking blocks

On the report prompt, `claude-haiku-5-5` returned `[thinking, text]`; a trivial prompt returned `[text]` only. `message.content[0].text` therefore crashed with `'ThinkingBlock' object has no attribute 'text'`. Join every block whose `type == "text"`. Thinking tokens count against `max_tokens`, so the budget was raised from 4096 to 16 000 (below the SDK's non-streaming ceiling), and `stop_reason == "max_tokens"` now raises rather than saving a truncated report. The Gemini path checks `finish_reason` for `MAX_TOKENS` the same way — Gemini 4 Argon's output cap is 32k tokens, half the others.

### The CLI never passed the Anthropic key

`main.py` called `report.run()` without the model (then `gemini_model`) or `anthropic_api_key`, so every CLI report defaulted to Claude with an empty key and failed with `Could not resolve authentication method`. `validate_for_report()` passed because the key was in `.env` — validation checked the settings, not what was handed to the call. Both are now passed through, plus a `--report-model` flag.

### Gemini may omit optional sections

`prompts/work.md` says "If none, omit this section" for Risks and Blockers. Gemini 3.8 Flash and 4 Argon omit it on a short call where Claude includes it. That is prompt compliance, not truncation — check the last section is present before suspecting a cut-off.

### Renaming a public field: alias, don't break (2026-10-14)

`gemini_model` carried Claude models too, so it was renamed `analysis_model`. At the time the deployed frontend still sent `gemini_model`, so for a transition period both form fields were declared as `Optional[str] = Form(None)` and resolved in `_select_analysis_model()`: the new field won, and the old one was read only when the new one was absent, with a deprecation line. Declaring the old field with a non-None default would have made "not sent" indistinguishable from "sent the default", and the precedence rule would break.

`GET /status` returns the raw job dict, so renaming the job key would have silently dropped `gemini_model` from that response. A deprecated mirror was added at response time rather than storing the value twice on the job. `/reconnect` and the WebSocket `complete` message build explicit payloads with no model field, so they were unaffected.

**The alias was removed later the same day**, once the frontend was confirmed to send `analysis_model`. `gemini_model` is no longer a declared field and the `/status` mirror is gone. `_select_analysis_model()` still looks for it in the parsed form, so a stale client is not rejected: its value is ignored (default model unless `analysis_model` is also sent) and one line is printed, `[models] Ignored removed field 'gemini_model'; send 'analysis_model'`.

---

## 24. Stage 2's peak commit follows the batch size (2026-12-24)

**Problem:** Stage 2 peaked at ~5.5 GB of process commit, most of what the memory preflight had to find.

**Cause:** the pretrained 3.1 config sets `segmentation_batch_size` and `embedding_batch_size` to 32 (the constructor default is 1). At 32 torch reserves 2.97 GB of GPU memory, and on Windows that counts against process commit. On the 2 and 10 minute files, peak commit minus peak torch reservation was 2.55–2.58 GB at every setting, so the batch size cannot take the peak below about 2.5 GB (2.88 GB on the 4h24m file, where length adds to it).

**Fix:** `DIARIZATION_BATCH_SIZE`, default 16. Both values are read at call time, so they can be set after the pipeline loads (`segmentation_batch_size` is a property writing to the inner `Inference`; `embedding_batch_size` is a plain attribute).

**Results** (standalone Stage 2, GTX 1650 4 GB, one process per run, times in seconds; "vs 32" compares total time with the mean of the 32 runs on the same file):

| File | Batch size | Peak commit MB | GPU reserved MB | Segmentation | Embeddings | Total | vs 32 |
|---|---|---|---|---|---|---|---|
| 2 min | 32 (2 runs) | 5530 / 5534 | 2972 | 2.0 / 2.4 | 9.0 / 9.4 | 21.2 / 22.9 | — |
| 2 min | 16 | 3976 | 1424 | 1.5 | 9.5 | 18.4 | -17% |
| 2 min | 16 + `empty_cache` | 3965 | 1408 | 1.1 | 8.5 | 18.7 | -15% |
| 2 min | 8 | 3156 | 606 | 1.3 | 9.2 | 17.2 | -22% |
| 2 min | 4 | 2884 | 320 | 1.7 | 9.6 | 19.7 | -11% |
| 2 min | 4 + `empty_cache` | 2863 | 294 | 1.4 | 10.0 | 20.7 | -6% |
| 10 min | 32 (3 runs) | 5531–5534 | 2972 | 2.7 / 5.7 / 2.7 | 37.6 / 40.8 / 36.3 | 50.5 / 56.5 / 46.6 | — |
| 10 min | 16 (2 runs) | 3972 / 3975 | 1422 | 3.0 / 3.1 | 37.3 / 37.8 | 49.5 / 50.4 | -3% / -2% |
| 10 min | 16 + `empty_cache` | 3964 | 1406 | 3.1 | 37.6 | 49.4 | -4% |
| 10 min | 8 (2 runs) | 3184 / 3186 | 604 | 4.3 / 3.5 | 47.0 / 46.8 | 65.2 / 59.6 | +27% / +16% |
| 10 min | 4 | 2884 | 320 | 4.2 | 47.5 | 62.3 | +22% |
| 10 min | 4 + `empty_cache` | 2862 | 294 | 5.3 | 62.2 | 80.7 | +58% |

Every run produced segments identical to the 32 run on the same file (2 speakers). With the speaker count on auto, 32 and 16 were also identical on the 10-minute file (394 segments, 3 speakers, both). A 4h24m recording at 16 peaked at 4305 MB and took 18:35.

**What to take from it:**
- **Batch 8 and 4 cost more time on 10 minutes: 16–27% at 8 (two runs), 22% at 4 (one run).** Batch 4 with an extra `empty_cache()` measured 58% more, also a single run.
- **The 2-minute file hides the cost.** Embedding time there is flat (8.5–10 s) at every size, so judge speed on 10 minutes or more.
- **`empty_cache()` between segmentation and embeddings saves 8–21 MB** and is not used.
- **Total time is noisy.** The three 10-minute runs at 32 spread over 10 s; embedding time separates settings better.

### Checked on a real recording (2026-12-30)

**Whole-job peak commit, through the API server at 16.** Stage 3 sets it, not Stage 2: 4.71 GB (4824 MB) on a 2-minute file with a Stage 5 report, 4.78 GB (4897 MB) on a 28-minute file without one. Stages 1–2 on the longer file peaked at 3.97 GB (4064 MB). The Stage 2 memory preflight does not cover Stage 3.

**Regression run.** A 28-minute recording first processed at 32 was run again at 16 (the 32 transcript has since been replaced as the baseline: §25). All 380 transcript segments had identical start, end and speaker (the old raw Stage 2 output was not saved). 375 were identical in text too; the other 5 are small wording changes in low-confidence clips (0.27–0.41 against a 0.51 average; four under 1 s, one of 3 s), with the same audio and segment times. The whole run was 30% slower (19:48 against 15:12) with medians of 56–101 MB of RAM available per stage, and Stage 1, which does not use the batch size, was 2.6x slower as well.

**A/B, Stage 2 alone on that WAV, one process per run, in this order:**

| Run | Batch size | Segmentation | Embeddings | Total | Peak commit | Available RAM at start / min / median | Segments |
|---|---|---|---|---|---|---|---|
| 1 | 32 | 6.9 s | 103.6 s | 126.7 s | 5555 MB | 783 / 707 / 862 MB | 528 |
| 2 | 16 | 8.0 s | 106.6 s | 129.2 s | 4017 MB | 1347 / 698 / 884 MB | 528 |
| 3 | 32 | 6.3 s | 104.8 s | 131.3 s | 5555 MB | 1510 / 621 / 794 MB | 528 |
| 4 | 16 | 7.5 s | 107.6 s | 129.1 s | 4018 MB | 1462 / 410 / 834 MB | 528 |

**Conclusion:** all four gave identical segments. 16 was about 4 s (3.7%) slower in segmentation plus embeddings and level in total (two runs each), and about 1.5 GB lower in peak commit. So the batch size explains about 4 s of the regression run's 276 s. That run's Stage 2 took 183 s against about 129 s here; low RAM is the likely cause, but it was not tested on its own.

---

## 25. A seed on the global `random` is not private in a server process (2026-12-30)

**Problem:** Stage 2 gave 528 segments standalone and 530 through the API server, on the same WAV with the same settings.

**Cause:** `diarize.py` called `random.seed()` and pyannote later called `random.shuffle()`. In between, uvicorn's WebSocket keepalive ping calls `random.getrandbits(32)` on the same generator, from another thread. Replaying the clustering with 0–10 extra draws gave 526–535 segments.

**Fix:** pyannote's clustering module gets its own `random.Random(PIPELINE_SEED)`, which the pings cannot reach. The same setting seeds ctranslate2 before Whisper loads: its temperature-fallback retries sample at random, and repeats still differed in one unclear clip until that was seeded too. The repeat checks are in KNOWN-ISSUES.md §5.

**Takeaway:** a seed gives repeatability only if nothing else in the process draws from that generator before it is used. Give a library its own generator rather than seeding the shared one, and test repeatability in the process that will serve requests, not only from the CLI.

### Why the 380-segment baseline was replaced

The 28-minute recording used for the regression run (§24) had a reference transcript of 380 segments, from its original batch-32 job. That job ran through the API server, and the WebSocket pings had shifted its clustering. Replaying the old code with 5, 7 or 8 pings' worth of draws reproduces the start and end of all 380 segments; with none, which is what the CLI gave and the fixed code gives, only 352. The old job's pings were never counted and its raw Stage 2 output was not saved, so this rests on the replay.

The new baseline has 386 segments. It was run twice, in separate server processes, with identical Stage 2 output and transcript; the test server pinged every 2 s instead of 20 to stress this, and 62 and 198 pings landed during Stage 2. Of the old 380 segments, 349 are unchanged, 28 have different boundaries (the ping shift) and 3 differ only in text, probably because Whisper's retries were unseeded then. More than 98% of words match, and speakers agree on 99.7% of the old transcript's speech time. Which transcript is more accurate was not checked. Both are kept locally in `output/` (gitignored), the new one with its raw Stage 2 output.

---

## 26. Refreshing Stage 5 models (2026-12-30)

### A call that succeeds may not be running the model you named

`gemini-4-argon` was still listed by `client.models.list()` and still accepted calls after it was retired, but `response.model_version` said `gemini-4-carbon`. Check the served model, not only that the call succeeded. The same applies to a report: `_call_claude` falls back to Haiku on any exception and the job still completes, so a test of a new Claude model has to read the `**Model:**` header.

### Removing a model means remapping it in two places

The frontend remapped old IDs only from the old `cap_gemini_model` key. A removed model saved under the current `cap_analysis_model` key would have silently become the default, moving a Gemini user to Claude. Both keys now go through the frontend's map, and `LEGACY_ALIASES` covers clients that send the ID anyway.

### A new default does not reach a returning browser

The page writes the selected model to `localStorage` on load, so a browser that has opened it has a saved model and keeps it while that model is listed. A saved Haiku is indistinguishable from a chosen one, so it was left alone.

### Gemini 4 Carbon has no free tier

Google's pricing page lists a free tier for Helium and none for Carbon.
