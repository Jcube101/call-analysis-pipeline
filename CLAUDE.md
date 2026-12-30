# CLAUDE.md — Project Context for Claude Code

This file gives Claude context about the call-analysis-pipeline project so it can assist effectively without re-exploring the codebase each session.

## What this project does

Takes an audio recording of a two-person conversation (MP3, M4A, WAV, or any ffmpeg-supported format) and outputs:
1. A noise-reduced WAV (`output/*_clean.wav`)
2. A speaker-diarized, timestamped transcript (`output/<name>_<timestamp>.txt`)
3. A structured JSON file ready for downstream analysis (`output/<name>_<timestamp>.json`)
4. An AI-generated analysis report (`output/<name>_<timestamp>_report.md`) — triggered with `--report`, uses Claude API (default) or Gemini API

## Status

v1.0 complete and fully operational. FastAPI wrapper with WebSocket progress, frontend deployed at job-joseph.com/projects/call-analysis. All pipeline stages, downloads, and report generation working end to end.

**Known limitations:**
- Speaker diarization on single-mic recordings has occasional label flipping — use `--from-json` with `--speaker-names` to correct after reviewing the transcript.
- WebSocket UI can get stuck on the last known stage after an ngrok reconnect — the pipeline completes correctly and files are saved; use Start Over and re-check the output folder as a workaround.
- ngrok free tier changes URL on every restart — paste the new URL into the Backend URL field on the site.

**Local environment note (Windows dev machine):** There is no `venv/` for this project — dependencies are installed into the **global Python 3.12** (`C:\Users\jobjo\AppData\Local\Programs\Python\Python312\python.exe`). A separate **Python 3.11** also exists on PATH and is not set up for this project. If `python api.py` / `uvicorn api:app` fails with `ModuleNotFoundError` (`uvicorn`, `dotenv`, `torch`, etc.), first check `where python` — 3.11 may be shadowing 3.12. If packages are genuinely missing, reinstall in order: `pip install torch==2.5.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124`, then `pip install "numpy<2.0" --force-reinstall`, then `pip install -r requirements.txt` (which includes `fastapi`, `uvicorn` and `python-multipart`).

## How to run

```bash
python main.py --input input/call.mp3
# Common overrides:
python main.py --input input/call.mp3 --context work --num-speakers 3
python main.py --input input/call.mp3 --transcription-mode fast
python main.py --input input/call.mp3 --speaker-names "Alice,Bob"
python main.py --input input/call.mp3 --language fr
# Generate analysis report (Claude by default; Gemini via --report-model):
python main.py --input input/call.mp3 --context work --report
# Utility flags:
python main.py --input input/call.mp3 --dry-run
python main.py --input output/call_clean.wav --skip-preprocess
# Generate a report from an existing JSON (skips Stages 1–4):
python main.py --from-json output/call_20260328_151811.json --context work
# Choose the Stage 5 model (default: claude-sonnet-5-6):
python main.py --from-json output/call_20260328_151811.json --report-model claude-haiku-5-5
```

All config (tokens, context, speaker count, transcription mode, language) lives in `.env`. See `.env.example`.

## Project layout

```
main.py          — entry point, orchestrates all stages (CLI)
api.py           — FastAPI HTTP + WebSocket wrapper (programmatic access)
start_server.ps1 — starts/stops the API on port 8010 with pre-checks (Windows PowerShell)
config.py        — Settings dataclass, loads .env via python-dotenv
models.py        — Stage 5 model registry (IDs, labels, providers, default, fallbacks, legacy aliases)
stages/
  preprocess.py  — Stage 1: noise reduction + normalization (ffmpeg, noisereduce, soundfile)
  diarize.py     — Stage 2: speaker diarization (pyannote/speaker-diarization-3.1)
  reid_outcome.py — Stage 2 re-identification outcome (ok/partial/failed) and its warning text; no torch
  transcribe.py  — Stage 3: faster-whisper transcription (runs locally, GPU-accelerated)
  export.py      — Stage 4: writes timestamped .txt and .json output
  report.py      — Stage 5: Claude/Gemini API analysis report (--report flag only)
  progress.py    — optional progress(phase, percent, message) reporting for Stages 1 and 3
prompts/
  friend.md           — analysis prompt for friend conversations (user-editable)
  work.md             — analysis prompt for work conversations (user-editable)
  work_interview.md   — analysis prompt for job interviews (user-editable)
  user_interview.md   — analysis prompt for user/PM interviews (user-editable)
  public_interview.md — analysis prompt for public/media interviews (user-editable)
  date.md             — analysis prompt for date conversations (user-editable)
tools/
  merge_transcripts.py — merge two transcript JSONs (part 1 + part 2); combines metadata.warnings as "Part N: ..."; supersedes the untracked output/merge_transcripts.py
  swap_speakers.py     — swap two speaker labels in a transcript JSON (speaker fields, matching label fields, speaker lists); never overwrites the input; errors on an unknown label or A == B
input/           — place source audio files here (gitignored, must exist locally)
output/          — pipeline outputs land here (gitignored, must exist locally)
```

## Key conventions

- **All secrets and config come from `.env`** — nothing hardcoded. Config is accessed via the `settings` singleton in `config.py`.
- **Each stage is a module** with a single `run()` function. `main.py` calls them in order and passes the output of one stage as input to the next.
- **Segment dicts** are the internal data structure passed between stages. Each is a dict with keys `start`, `end`, `speaker`, `label` (and `text`, `confidence`, optionally `words` after Stage 3).
- **Windows compatibility** — avoid Unix-only shell commands or hardcoded `/` paths; use `os.path` instead.
- **No chunking yet** — large file support is deferred, but don't architect it out. Keep it in mind when touching Stage 1 or 3.
- **Error handling** — each stage call in `main.py` is wrapped in try/except. Failures print `[error] Stage N (name) failed: <message>` and exit with code 1.
- **`generate_report` flag** must be stored explicitly on the job dict as `job["generate_report"] = bool(generate_report)` when the job is created — do not rely on function arguments alone as the value can be lost between threads.
- **Download endpoints use glob patterns** to find files by type — do not filter out files with `"input"` in the name as all timestamped output files start with `input_`. Filter by specific suffixes instead (`_report`, `_named`).
- **txt glob** excludes `"_report"` to avoid matching report files; **json glob** excludes `"named"` to avoid matching `transcript_named.json` as the fallback (named JSON takes priority over generic JSON).
- **Report lookups on disk go through `_latest_report(job_dir)`, never `glob(...)[0]`.** A job folder can hold one `*_report.md` per Stage 5 run, and glob order is alphabetical on Windows (so the oldest report wins) and arbitrary on Linux. `_latest_report()` picks the newest by the `YYYYMMDD_HHMMSS` timestamp in the filename, with mtime as tie-break and fallback. `/download/report` prefers `job["report_path"]` when the job is in memory.
- **Majority vote smoothing** should NOT be applied to interview-style recordings where one speaker dominates — it collapses minority-speaker segments into the majority speaker. MFCC re-identification helps with label drift on long recordings but cannot fix short-segment misattribution at conversation boundaries. Practical fix for label flipping: use `--from-json` with `--speaker-names` after reviewing the transcript.
- **Job state must be set atomically before `_push_complete()`** — read the report file first (catching and printing any errors with `except Exception as e: print(...)`), then set `job["report"]`, `job["report_path"]`, `job["status"]`, and all other fields as a single block, then call `_push_complete()`. Never send a progress "Done" message before the file read completes. A bare `except: pass` on a report file read silently leaves `job["report"] = None`, causing the frontend to receive `"report": null` in the complete message.
- **Both random steps are seeded with `PIPELINE_SEED`** (default 0), so repeat runs give identical segments and transcript. Above `MAX_CLUSTERING_EMBEDDINGS` (1000, roughly any file over 5–6 minutes) pyannote subsamples embeddings with `random.shuffle()`, so unseeded runs of the same 10-minute file gave 272, 272, 283 and 270 segments. `_apply_clustering_seed()` in `diarize.py` swaps the `random` reference inside `pyannote.audio.pipelines.clustering` for a private `random.Random(seed)` after each pipeline load; `tests/test_seeds.py` fails if a pyannote upgrade stops using it. **Do not go back to `random.seed()`:** uvicorn's WebSocket keepalive ping draws from the global generator while Stage 2 runs, so server results depended on timing. `transcribe.py` calls `ctranslate2.set_random_seed(seed)` before each model load, for Whisper's temperature-fallback sampling. Another seed can move segment boundaries on long files and reword unclear clips. KNOWN-ISSUES.md §5, LEARNINGS.md §25.
- **Stage 2's batch size is 16, not the 32 in pyannote's 3.1 config** (`DIARIZATION_BATCH_SIZE`; `_apply_batch_size()` in `diarize.py` sets the segmentation and embedding sizes after the pipeline loads). Measured 2026-12-24: peak commit 5.53 → 3.97 GB, same speed, identical output on the reference files (auto speaker count included, on the 10-minute file); a 4h24m recording peaked at 4.3 GB. Smaller saves more memory but costs time on anything longer than a couple of minutes (on the 10-minute file, +16–27% at 8 and +22% at 4; the 2-minute file does not show it). `32` restores the old Stage 2 exactly (the preflight asks 300 MB more than it did). The memory preflight's base follows the batch size (`_STAGE2_BASE_MB_BY_BATCH`, measured peak plus about 3%: 2950 / 3250 / 4100 / 5700 MB at 4 / 8 / 16 / 32); re-measure it if Stage 2's memory profile changes. Its per-hour term is too low at batch 4 on recordings of several hours (KNOWN-ISSUES.md §1). `empty_cache()` between segmentation and embeddings was measured and left out: it saves 8–21 MB. Full table: LEARNINGS.md §24.
- **PyTorch cu124 wheels** are forward compatible with CUDA 13.x drivers — use cu124 even if `nvidia-smi` reports CUDA 13.0.
- **`CUDA_LAUNCH_BLOCKING=1`** must be set in `.env` when running PyTorch 2.5.x with pyannote 3.4.0. Without it, `torch.vmap` in pyannote's wespeaker fbank crashes Stage 2 with `RuntimeError: CUDA error: unknown error`. Forces synchronous CUDA kernel launches; adds ~10–15% latency to Stage 2, no effect on Stage 3. Set via `os.environ.setdefault` at the top of `api.py` (before any torch import) as a safety net in case `.env` is not loaded first. If `CUDA_LAUNCH_BLOCKING` causes unacceptable slowdown, the alternative is downgrading to torch 2.4.1+cu124 (avoids the 2.5.x vmap regression while preserving CUDA 13.x driver compatibility).
- **WinError 1455 (paging file too small)** — if `api.py` fails with this error, the root cause is usually a NVIDIA driver update that broke compatibility with the installed PyTorch CUDA version. Reinstall torch with the matching cu wheels to fix.
- **Names of running programs never go anywhere the browser can see.** The Stage 2 memory preflight prints the top apps by commit to the server terminal (`_print_top_apps()`) and raises numbers and advice only, because `str(exc)` is what reaches `job["error"]`, the WebSocket, `/status` and `/reconnect`.
- **`/reconnect` report check**: use `if report is None:` (not `if not report:`) when deciding whether to re-read the report from disk — an empty string report is valid and should not trigger a redundant disk read.
- **Model registry (`models.py`)** — the only place Stage 5 model IDs live: `MODELS` (ID → label + provider), `DEFAULT_MODEL`, `FALLBACK_MODELS` per provider, and `LEGACY_ALIASES`. `api.py`, `config.py`, `main.py` and `stages/report.py` import from it — do not hardcode model strings elsewhere. Import `ALLOWED_MODELS` from `models.py`; the old `ALLOWED_GEMINI_MODELS` alias in `api.py` was removed on 2026-10-14 (nothing imported it but the tests).
- **`analysis_model` parameter** — accepted by `POST /analyse` and `POST /report-from-json`. The old `gemini_model` alias was removed on 2026-10-14 (after the frontend moved to `analysis_model`). It is no longer a declared form field, but `_select_analysis_model()` checks the parsed form for it: a request that still sends it is not rejected, its value is ignored (default model unless `analysis_model` is also sent, so its legacy IDs are not remapped either), and one line is printed: `[models] Ignored removed field 'gemini_model'; send 'analysis_model'`. Python-side names match: job dict key `job["analysis_model"]` (also `params["analysis_model"]`), `report.run(analysis_model=...)`, `settings.validate_for_report(analysis_model)`. `GET /status` returns the job dict as is (its `gemini_model` mirror was removed with the alias); `/reconnect` and the WebSocket `complete` message carry no model field. Allowed values: `claude-sonnet-5-6` (default), `claude-haiku-5-5`, `claude-opus-5-6`, `gemini-helium`, `gemini-4-carbon`. Values pass through `resolve_model()`: Retired or removed IDs (`claude-haiku-4-5-20251001`, `claude-sonnet-4-6`, `claude-sonnet-5-5`, `gemini-3-flash-preview`, `gemini-3.8-flash`, `gemini-3.1-pro-preview`, `gemini-4-argon`) are remapped to their successors with a `[models] Legacy model ID ...` terminal log line; any other unknown value falls back to the default with a log line. Stored on the job dict so background threads read it from job state rather than function arguments. Provider comes from the registry via `provider_for()`.
- **`context` parameter** — validated in `api.py` against `ALLOWED_CONTEXTS`: `friend`, `work`, `work_interview`, `date`, `public_interview`, `user_interview`. Invalid values are silently replaced with `DEFAULT_CONTEXT` (`"date"`, in `config.py`), which is also the default when `CONVERSATION_CONTEXT` is unset. `/report-from-json` and `--from-json` with no context use the transcript's `metadata.context`, then `CONVERSATION_CONTEXT`, then the default. The web UI always sends a context, and its own default is set in the `job-joseph` repo. The legacy `"interview"` value is no longer accepted; use `"work_interview"` instead.
- **Automatic fallback** — Claude models fall back to `claude-haiku-5-5` on failure; Gemini models fall back to `gemini-helium` on 503. A refused or empty result, from either provider, is retried once on `claude-haiku-5-5` (see Stage 5). When a report is written after an API-error fallback, `on_warning` and the report header get "Report model X failed (reason); fell back to Y.", once per distinct line; the reason comes from `_describe_failure`, never the SDK message. The job-joseph page picks these lines out by the prefix "Report model " and the text "; fell back to ", so keep that wording. The model that actually ran is logged at Stage 5 completion and shown in the report markdown header.
- **`context_hints`** — stored on the job dict as `job["context_hints"]` and passed to `report.run()`. Per-request free-text parameter, not a config value. When non-empty, prepended to the system prompt as a "CONTEXT HINTS" block before the instruction prompt. Its header calls the hints authoritative facts (who is who, spellings) to be trusted over the speaker labels and the model's own inference.
- **Report-from-JSON folder linking** — `POST /report-from-json` reads `metadata.job_id` from the uploaded JSON before choosing an output directory. If that job folder exists on disk the report is written there, keeping all files for a call together. Otherwise a new `job_id` and folder are created.
- **Speaker re-identification outcome and `warnings`** — `diarize.run(on_reidentification=...)` reports how Stage 2's MFCC re-identification went: `ok`, `partial` (one or more segments failed feature extraction; they take their nearest neighbour's label) or `failed` (labels are pyannote's: scikit-learn missing, an exception, or too few usable segments), with counts. Shape and warning text live in `stages/reid_outcome.py`, which has no torch import. A fixed `NUM_SPEAKERS` that comes back short also warns; auto-detect does not. `api.py` stores `job["reid"]` and `job["warnings"]` right after Stage 2, and sends `warnings` in the `complete` message and `/reconnect`. The terminal gets a `[job ...] Warning: ...` line after the completion summary. `export.run(warnings=...)` writes `metadata.warnings` and `# Warning:` lines in the .txt header **only when non-empty**, so a clean run's files are unchanged. `/report-from-json` and `--from-json` take the warnings from the uploaded file's `metadata.warnings` (cleaned by `export.clean_warnings()`; malformed values are dropped, not fatal), and recovery from disk reads them back the same way.
- **A job with no report because the model declined** ends `complete`, not `error`: transcript delivered, `report: null`, `report_error` set to the reason, and the reason in `warnings` and `metadata.warnings`. The fallback warning goes to the same two lists. Neither is written into the transcript JSON, so a re-upload does not carry it into the next prompt. While `report_error` is set, `/reconnect`, its `outputs` map and `/download/report` must not fall back to an earlier report in the folder. It is held in memory only (KNOWN-ISSUES.md §6). The CLI finishes a full run without a report; `--from-json` exits 1.
- **Each new pipeline run must generate a fresh `job_id`** — never reuse a previous `job_id`. The frontend must clear all state (jobId, transcript, report, error, WebSocket) before starting a new run. A `runId` (e.g. `Date.now()`) is useful to discard stale WebSocket messages from a previous run that arrive after the new run starts.

## Output file naming

Each run produces uniquely named files using the source filename + timestamp:
```
output/First_Test_File_20260327_143022.txt
output/First_Test_File_20260327_143022.json
output/First_Test_File_20260327_143022_report.md   (--report only)
output/First_Test_File_clean.wav
```
The clean WAV is overwritten each run (Stage 1 output). Transcripts and reports are never overwritten.

## GPU / transcription stack

Transcription uses **faster-whisper** (CTranslate2-based) instead of openai-whisper:
- On CUDA: `device="cuda", compute_type="int8_float16"` — fits in 4 GB VRAM (torch 2.5.1+cu124, upgraded from 2.1.0+cu121)
- On CPU: `device="cpu", compute_type="int8"`

**Whisper model lifetime (`_active_model`):** `transcribe.run()` stores the WhisperModel in the module global `_active_model`. In March 2026 (torch 2.1.0+cu121, ctranslate2 version unrecorded) a `del model` at the end of `run()` silently ended the process, so the global held the model until exit. On 2026-10-14 that crash **could not be reproduced** on ctranslate2 4.8.2, faster-whisper 1.2.1, torch 2.5.1+cu124 (freeing mid-process in the main thread or a worker thread, while another thread was transcribing, and at exit), and holding the model cost the next job's Stage 2 ~1 GB of VRAM. `api.py` now calls `_release_whisper()` in `_run_pipeline`'s `finally` — after `_push_complete()` / `_push_error()` and before the job-end memory line, on the single worker thread, only if a model is loaded — which calls `transcribe.release_model()` (drop the global, `gc.collect()`, `torch.cuda.synchronize()`, `empty_cache()`). It never raises: failures, `SystemExit` included, are logged as `Whisper model release failed (ignored)`. It prints `[job ...] Releasing Whisper model...` and then `[job ...] Whisper model released; VRAM free X of Y GB`; a log that ends on the first line is the March bug's signature. `RELEASE_WHISPER_AFTER_JOB=0` restores holding until exit. `ctranslate2` and `faster-whisper` are pinned in `requirements.txt` because the release was only verified on those versions. Never free the model inside `run()` or mid-job. The CLI does not release; the process exits. See KNOWN-ISSUES.md §2.

## Transcription modes

Two modes selectable via `TRANSCRIPTION_MODE` env var or `--transcription-mode` CLI flag:

- **accurate** (default): one `model.transcribe()` call per diarization segment. Produces fine-grained sentence-level output. ~1x real-time on GTX 1650.
- **fast**: merges consecutive same-speaker diarization segments into "turns" (gap ≤ 1s), then one `model.transcribe()` call per turn. Produces one output line per speaker turn — 10-20x fewer Whisper calls than accurate on long recordings while preserving speaker-accurate boundaries.

**Do not** pre-merge diarization segments before transcription **in accurate mode**. pyannote commonly outputs many same-speaker segments with tiny gaps (<100ms) between them — merging them collapses entire speaking turns into one line. Fast mode intentionally merges into turns as that is its design goal.

## Stage 5 — AI report (Claude / Gemini)

Stage 5 is optional and only runs when `--report` is passed. It sends the transcript to `claude-sonnet-5-6` via the `anthropic` SDK by default. Gemini models are also supported — the provider is looked up in `models.py`. The CLI picks the model with `--report-model`.

- **Claude responses can contain thinking blocks.** Haiku 5.5 returns `[thinking, text]` on report prompts, so `_call_claude_model` joins every `text` block — never read `content[0].text`. Thinking tokens count against `max_tokens` (`_CLAUDE_MAX_TOKENS = 16_000`, kept under the SDK's non-streaming ceiling).
- **Truncation is an error, not a report.** Claude `stop_reason == "max_tokens"` and Gemini `finish_reason == MAX_TOKENS` raise `RuntimeError` instead of saving a cut-off report. Gemini 4 Carbon's output cap is 32k tokens (Helium's is 65k).
- **A refused or empty result is never saved.** `_call_claude_model` / `_call_gemini_model` raise `ReportDeclined` for Claude `stop_reason == "refusal"` (partial text discarded), for a Gemini safety-type `finish_reason` (`_GEMINI_DECLINED_FINISH`; partial text discarded) and for no or whitespace-only text (Gemini: the reason comes from `prompt_feedback.block_reason` when there is no candidate). `run()` also raises it for a report with none of the prompt's sections, which is how a refusal written as ordinary text is caught. It retries once on `claude-haiku-5-5` (for Gemini models too, with `ANTHROPIC_API_KEY`); `_call_claude` / `_call_gemini` re-raise it so their own fallbacks cannot swallow it. Retry works: `on_warning` gets "Report model X declined or returned nothing (reason); fell back to claude-haiku-5-5.", also a `**Warning:**` header line. Retry fails: `ReportUnavailable`, no file written. A retry is per call, so each chunk and the synthesis pass are checked; one that fails twice ends the report. If Haiku itself declined after `_call_claude` moved to it on an API error, it is not asked again. There is no server-side `fallbacks` parameter.
- **Section check:** the expected names are the `##` headings after the words "following sections" in the prompt file, and one of them appearing as a heading is enough. A prompt without those words (the built-in defaults, a rewritten prompt) is not checked. Keep the phrase when editing `prompts/*.md`; `tests/test_report.py` fails if a file loses its list.

- Prompt loaded from `prompts/<context>.md` — user can edit these freely. Each prompt defines specific structured output sections and embeds the same "Identifying speakers" block (context hints are ground truth; otherwise identify from first-person statements and direct address, not labels; "one of them" when unsure; no talk-share numbers when labels are unreliable; one confidence line at the top). Keep the block identical across files — `tests/test_report.py` checks it.
- Falls back to built-in defaults if the prompt file is missing
- `context_hints` parameter prepended to the system prompt when non-empty — authoritative facts: who each speaker is (trusted over the labels) and correct spelling of names, places, companies, and technical terms
- Large transcripts (>500k chars) are chunked and partial reports synthesised
- Output: `output/<name>_<timestamp>_report.md` — header includes source, context, speakers, actual model used (including fallback), and timestamp
- `warnings=` (Stage 2 re-identification warnings, or a re-uploaded transcript's `metadata.warnings`) adds `Warning:` lines to the metadata block the model sees and `**Warning:**` lines to the report header after `**Generated:**`. With no warnings both are byte-identical to before.
- First 20 lines printed to terminal as a preview

**SDK note:** Use `google-genai` (not the deprecated `google-generativeai`). Import path is `from google import genai`. Client pattern: `client = genai.Client(api_key=...)`, then `client.models.generate_content(model=..., contents=...)`.

## pyannote API compatibility

pyannote.audio 3.x no longer returns a `pyannote.core.Annotation` directly — it returns a `DiarizeOutput` dataclass. `diarize.py` handles this with a fallback chain checking `itertracks` → `exclusive_speaker_diarization` → `speaker_diarization`.

## HuggingFace authentication

pyannote 3.4.0 + huggingface_hub 0.x: `Pipeline.from_pretrained()` no longer accepts `token=` or `use_auth_token=` as keyword arguments. Use `huggingface_hub.login(token=...)` before calling `from_pretrained()`:

```python
if hasattr(diarization, "itertracks"):          # old API
    annotation = diarization
elif hasattr(diarization, "exclusive_speaker_diarization"):  # new API (3.x)
    annotation = diarization.exclusive_speaker_diarization
elif hasattr(diarization, "speaker_diarization"):
    annotation = diarization.speaker_diarization
```

Do not revert this to a direct `.itertracks()` call on the pipeline output.

## Audio input to pyannote (important)

Audio is passed to the pyannote pipeline as a **file path**:

```python
diarization = pipeline(clean_wav_path, ...)
```

**This reverses earlier guidance.** The pipeline used to build an in-memory
`{"waveform": ..., "sample_rate": ...}` dict to avoid a `torchcodec` dependency.
That rationale was wrong for the installed versions: pyannote 3.4.0 reads audio
through **torchaudio**, not torchcodec, and torchaudio selects the **soundfile**
backend here — `torchaudio.list_audio_backends()` returns `['soundfile']` and
torchcodec is not installed. Path input works fine without it.

Passing a path lets `Audio.crop()` seek-and-read each window from disk instead of
slicing a resident copy of the whole recording. Measured on a 2h43m file, 300
ten-second crops: **+5 MB** via path against **+597 MB** via the dict. Output is
unchanged — byte-identical segments both ways on the 2-minute reference file.

The `UserWarning` about torchcodec is still suppressed at import; it is emitted
regardless of input form and is still irrelevant.

Do **not** revert this to the in-memory dict. Note also that it does not make
Stage 2 streaming: `Inference.__call__` still loads the whole signal once for the
segmentation pass, and only the embedding crops avoid residency.

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `HUGGINGFACE_TOKEN` | Yes | For pyannote diarization model download |
| `ANTHROPIC_API_KEY` | With claude-* models | For Stage 5 report generation via Claude API |
| `GEMINI_API_KEY` | With gemini-* models | For Stage 5 report generation via Gemini API |
| `CONVERSATION_CONTEXT` | No | `friend` / `work` / `work_interview` / `user_interview` / `public_interview` / `date` (default: `date`) |
| `NUM_SPEAKERS` | No | Integer or blank for auto-detect (default: auto) |
| `WHISPER_MODEL` | No | `tiny` / `base` / `small` / `medium` / `large` (default: `medium`) |
| `TRANSCRIPTION_MODE` | No | `accurate` / `fast` (default: `accurate`) |
| `WHISPER_LANGUAGE` | No | BCP-47 language code, e.g. `en`, `fr`, `es` (default: `en`) |
| `SPEAKER_NAMES` | No | Comma-separated real names, e.g. `Alice,Bob` (default: generic labels) |
| `WORD_TIMESTAMPS` | No | `true` / `1` to include per-word timestamps in JSON (~10–15% overhead) |
| `RELEASE_WHISPER_AFTER_JOB` | No | API server only. Default on: free the Whisper model after each job. `0` / `false` / `no` / `off` holds it until the server exits (pre-2026-10-14 behaviour). |
| `DIARIZATION_BATCH_SIZE` | No | Stage 2 batch size for both pyannote models, a whole number of 1 or more (default: `16`). Missing or invalid means 16, with one log line. `32` is pyannote's configured value (~1.5 GB more peak memory); 8 and 4 are slower. |
| `PIPELINE_SEED` | No | Seed for both random steps: the subsample Stage 2 clusters above 1000 embeddings (a private generator for pyannote's clustering) and Whisper's temperature-fallback sampling (`ctranslate2.set_random_seed`, before each model load). A whole number from 0 to 4294967295 (ctranslate2 raises above that; default: `0`). Invalid means 0, with one log line. |
| `CUDA_LAUNCH_BLOCKING` | No | Set to `1` when using PyTorch 2.5.x — fixes `torch.vmap` CUDA dispatch in pyannote wespeaker fbank (Stage 2). Adds ~10–15% latency to Stage 2, no effect on Stage 3. Without it, Stage 2 crashes with `RuntimeError: CUDA error: unknown error`. |

## Dependencies and install order

Key packages: `noisereduce`, `pyannote.audio`, `faster-whisper`, `torch`, `soundfile`, `librosa`, `python-dotenv`, `tqdm`, `google-genai`, `fastapi`, `uvicorn`, `python-multipart`.
System dependency: `ffmpeg` must be on PATH (`main.py` checks this on startup).

Key version constraints (all in `requirements.txt`):
- `torch==2.5.1+cu124` — compatible with NVIDIA driver 581.15 (CUDA 13.0) via cu124 wheels; newer torch requires numpy 2.x which breaks pyannote
- `numpy<2.0` — pyannote compiled against numpy 1.x
- `pyannote.audio<4.0` — 4.0.4 requires torch>=2.8.0 which doesn't exist yet
- `huggingface_hub<1.0.0` — 1.x removed `use_auth_token` used internally by pyannote 3.x
- `google-genai>=1.0.0` — replaces deprecated `google-generativeai`

## Install order matters (Windows / CPU-only)

Install torch **before** everything else so pip doesn't pull in a newer incompatible version later:

```bash
pip install torch==2.5.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install "numpy<2.0" --force-reinstall
pip install -r requirements.txt
```

## FastAPI wrapper (api.py)

`api.py` exposes the full pipeline over HTTP + WebSocket. Start it with:

```bash
uvicorn api:app --host 0.0.0.0 --port 8010
```

**Ports:** 8010 is this project's only port (registered in `dev-meta/PORTS.md`). Every other port in that registry belongs to another project. Never bind one of them for testing, even if it looks free locally. For tests, use FastAPI's in-process `TestClient` (as `tests/test_api.py` does), or start a throwaway server on an OS-assigned ephemeral port: `uvicorn api:app --host 127.0.0.1 --port 0`, then read the actual port from the `Uvicorn running on http://127.0.0.1:<port>` log line. Leave 8010 to the live server.

Requires `fastapi`, `uvicorn`, `python-multipart` (all in `requirements.txt`).

### Starting the server

Use `.\start_server.ps1` (repo root) rather than typing the command. It cds to the repo, sets `PYTHONIOENCODING=utf-8` (piped stdout on Windows defaults to cp1252, which cannot encode the em dashes and tqdm bar characters the stages print; `api.py` also reconfigures its streams to UTF-8 as a backstop) and runs `python -m uvicorn api:app --host 0.0.0.0 --port 8010` in the foreground. It uses the global Python 3.12 if present. Pre-checks: it refuses to start if port 8010 is held (printing PID, name and command line), and it warns when commit headroom is below 6 GB (`$MinFreeCommitGB`; that floor dates from batch size 32. Measured through the API at batch 16, a whole job peaks at 4.71 GB (4824 MB) of commit on a 2-minute file and 4.78 GB (4897 MB) on a 28-minute file, set by Stage 3; Stages 1–2 peaked at 3.97 GB (4064 MB) on the longer one. The memory preflight only covers Stage 2; see KNOWN-ISSUES.md §1). The warning checks commit rather than free physical RAM because this box runs jobs fine at ~1 GB available physical. Just before starting it prints an informational memory report (`Get-MemoryReport`: RAM, commit, the `Memory Compression` working set, and the top 8 apps by private memory with process counts and working set). A failure there prints one line and the server still starts. The function uses nothing else in the script, so it can be pulled out with the PowerShell parser and run alone. In an interactive window with under 2 GB of RAM available (`$MinAvailRamGB`) or commit headroom under the 6 GB floor, the script then waits for Enter. It does not wait when input is redirected, under `powershell -NonInteractive`, with `-NoPause`, after a failed report, or for `-Stop`. **Pass `-NoPause` for any unattended or scripted start:** a new console window counts as interactive and would hang. `-LogFile` also appends the output and the report to `output\server_8010.log` (UTF-8, no BOM, with session start/exit markers). In that mode it sets `PYTHONUNBUFFERED=1` so piped output stays live. `-Stop` kills the port-8010 listener only if its command line matches `uvicorn`, `api:app` and `--port 8010`. It refuses anything else, including `python api.py`. To test the script, run a copy with `$Port` replaced by an OS-assigned port. Never point it at another PORTS.md port, and do not `-Stop` the live server without asking.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/analyse` | Upload audio file, start pipeline job; returns `job_id` |
| POST | `/report-from-json` | Upload transcript JSON, run Stage 5 only; returns `job_id` |
| GET | `/status/{job_id}` | Poll current job status and stage |
| GET | `/reconnect/{job_id}` | Full job state recovery (transcript + report + metadata) |
| GET | `/download/{job_id}/transcript` | Download `.txt` transcript |
| GET | `/download/{job_id}/json` | Download transcript JSON (`transcript_named.json` if exists, else timestamped `.json`) |
| GET | `/download/{job_id}/report` | Download `*_report.md` file |
| GET | `/download/{job_id}/wav` | Download `*_clean.wav` file |
| WS | `/ws/{job_id}` | WebSocket — real-time progress, final `complete` message |

Download endpoints serve directly from disk with no job status check — files are returned as soon as they exist on disk regardless of in-memory job state. The `Content-Disposition` header carries the original filename so browsers save with the correct extension.

**POST `/analyse` form parameters** (all optional except `file`):
- `file`: audio upload (required)
- `context`, `num_speakers`, `transcription_mode`, `language`, `speaker_names`, `word_timestamps`, `generate_report`, `skip_preprocess`, `whisper_model` — as documented elsewhere
- `analysis_model: str` (default: `claude-sonnet-5-6`) — model used for Stage 5. Allowed values: `claude-haiku-5-5`, `claude-sonnet-5-6`, `claude-opus-5-6`, `gemini-helium`, `gemini-4-carbon`. Legacy IDs are remapped to their successors; other invalid values fall back to the default. Both cases print a `[models]` log line.
- `gemini_model` — **removed** 2026-10-14. If still sent it is ignored (default model applies unless `analysis_model` is sent) and `[models] Ignored removed field 'gemini_model'; send 'analysis_model'` is printed.
- `context_hints: str` (optional, default: `""`) — free-text hints for correct spelling of names, places, companies, and technical terms, and for who each speaker is (trusted over the speaker labels). Prepended to the system prompt when non-empty.

**POST `/report-from-json` form parameters**:
- `file`: transcript JSON upload (required)
- `context`, `speaker_names` — as documented elsewhere
- `analysis_model: str` (default: `claude-sonnet-5-6`) — same allowed values, remapping and fallback as above.
- `gemini_model` — removed, ignored with a log line, same as above.
- `context_hints: str` (optional, default: `""`) — same as above.

### Job folder file naming

All output files from `api.py` use the uploaded filename stem (`input`) plus a timestamp:
```
output/jobs/{job_id}/
├── input.{ext}                      — uploaded audio
├── input_clean.wav                  — Stage 1 output
├── input_{YYYYMMDD_HHMMSS}.txt      — Stage 4 transcript
├── input_{YYYYMMDD_HHMMSS}.json     — Stage 4 JSON
├── transcript_named.json            — relabelled JSON (report-from-json with speaker names)
└── input_{YYYYMMDD_HHMMSS}_report.md — Stage 5 report
```

### Job model

Each job is stored in an in-memory `jobs` dict and in `output/jobs/{job_id}/`. On server restart, `get_or_recover_job()` scans that directory and hydrates the job from disk (transcript JSON + report MD).

WebSocket messages are stored in `job["message_queue"]` so clients that disconnect mid-job can replay all messages on reconnect via the WS endpoint's flush-on-connect logic.

The `complete` WebSocket message shape:
```json
{"type": "complete", "transcript": [...], "report": "...", "report_error": null, "metadata": {...}, "warnings": [...]}
```

`warnings` is always a list of short human-readable strings, empty for a clean run. It holds Stage 2 warnings and, after Stage 5, a report fallback or the reason there is no report. `report_error` (also in `/reconnect` and `/status`) is that reason, otherwise `null`. The same list is the `warnings` field of `/reconnect` and of the `/status` job dict (which also carries `reid`, the raw Stage 2 outcome, or `null`).

`progress` messages have four fields: `{"type": "progress", "stage", "stage_name", "message"}`. Within Stages 1–3, sub-progress messages add `phase` (string) and `percent` (integer, or `null` for a phase that does not count its work). Phases: Stage 1 `decode`, `noise reduction` (counted), `normalization`; Stage 2 `model load`, `segmentation` (counted), `speaker counting`, `embeddings` (counted), `clustering`, `re-identification`; Stage 3 `model load`, `transcription` (counted). A counted phase starts at `0` and updates at most every 5% and every 10 s; `100` is never sent — a phase ends when the next message arrives. Stages 4–5 send only the four-field shape. The stage's `run(progress=None)` callback produces these; `api.py` queues each message on the pipeline thread and sends it from the single `_progress_sender` thread, skipping the live send once a newer message is queued, so a slow socket cannot stall a stage. `main.py` passes no callback. On the terminal, Stages 1–3 draw tqdm bars (Stage 1 noise-reduction chunks, Stage 2 segmentation, embeddings and MFCC features, Stage 3 segments or turns); Stage 2 also prints one plain line per phase and redraws its bar at most every 5 s when stdout is not a TTY, so a piped log stays readable.

### Threading model

All pipeline jobs run in a `ThreadPoolExecutor(max_workers=1)`. This serialises jobs since pyannote + Whisper together consume the full 4 GB VRAM budget. The `asyncio` event loop is captured at startup in `_loop`; background threads push WebSocket messages via `asyncio.run_coroutine_threadsafe(...).result(timeout=5)`.

`threading.excepthook` is installed at module level so crashes in pipeline threads print a traceback and exit gracefully without killing uvicorn.

### Settings per job

`settings` is a global singleton. Each job resets it via `settings.__dict__.update(_default_settings)` where `_default_settings` is a snapshot taken at startup. Job-specific overrides (context, num_speakers, etc.) are then applied on top.

### CUDA cleanup between stages

After Stage 2 (pyannote) and before Stage 3 (Whisper):
```python
torch.cuda.synchronize()
torch.cuda.empty_cache()
gc.collect()
torch.cuda.empty_cache()
time.sleep(3)
```
Without this, Whisper fails to allocate VRAM because pyannote has not fully released it. With it, torch's reservation drops from 2.90 GB at Stage 2 clustering (measured at batch size 32; about 1.4 GB at 16) to 0.02 GB, leaving ~3.17 GB free for Whisper (which takes ~0.87 GB).

**Do not set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb`.** On this card it stops torch's caching allocator from reusing freed blocks larger than the cap, so pyannote's embedding pass keeps taking fresh memory from the driver. Stage 2's reservation then grows past the 4 GB card and spills into shared GPU memory. Measured 2026-10-14: on the 2-minute file, `max_split_size_mb:128` took embeddings from 0:07 to 1:19 (reserved 5.49 GB vs 2.90 GB); on the 1.72 h file, Stage 2 crashed in embeddings 2 of 2 times with it (the second time with `CUDA error: out of memory`) and ran in 7:05 with no spill without it. Segments are byte-identical either way. `api.py` set it at import time until 2026-10-14; the copy that was re-applied after the cleanup did nothing, because torch reads the variable once when the allocator initialises. `expandable_segments` is unsupported on Windows, and `garbage_collection_threshold:0.8` measured no different from leaving the variable unset. See KNOWN-ISSUES.md.

### CORS

Three layers to handle ngrok headers:
1. `CORSMiddleware` — standard FastAPI CORS middleware with `allow_origins=["*"]`
2. `CORSFallbackMiddleware` (BaseHTTPMiddleware) — stamps CORS headers on every response
3. `@app.options("/{path:path}")` — explicit OPTIONS handler returning 200

### Heartbeat during Stage 5

The LLM API call (Claude or Gemini) takes 30–60 s. ngrok free tier drops idle WebSocket connections after ~30 s. A `_heartbeat_worker` daemon thread sends a progress ping every 10 s during Stage 5 to keep the connection alive.

### report-from-json folder linking

`POST /report-from-json` reads the uploaded JSON before choosing an output directory. If `metadata.job_id` in the JSON matches an existing `output/jobs/{job_id}/` folder, the report is written there (keeping all files for a call together). Otherwise a new `job_id` and folder are created.

### BaseException handling

Pipeline threads catch `BaseException` (not just `Exception`) because of the March 2026 ctranslate2 teardown crash (see "Whisper model lifetime" above), believed at the time to surface as `SystemExit`. `_release_whisper()` catches `BaseException` for the same reason.

## Tests

Unit tests live in `tests/`:
- `tests/test_config.py` — settings loading, overrides, env var parsing, `validate_for_report()` with per-provider API key checks, `RELEASE_WHISPER_AFTER_JOB` parsing, `DIARIZATION_BATCH_SIZE` parsing (default 16, invalid values, one log line), `PIPELINE_SEED` parsing (default 0, range 0 to 4294967295, one log line), no secret values in `repr(Settings())` (the three key fields are `repr=False`; `__dict__` still holds them, so never print it). `tests/conftest.py` sets dummy values for the three keys before `config` is imported, so tests never hold real ones. Also that `.env.example` and `config.py` name the same settings, both directions (names only; `.env` is never opened): add a new setting to both. `CUDA_LAUNCH_BLOCKING` is the one listed name `config.py` does not read. Also the default context (`date`) and that `.env.example` gives the same one
- `tests/test_export.py` — timestamp formatting, JSON schema, speaker name mapping, unique file naming, `write_relabelled()`, the default context, secret field leak checks, `metadata.warnings` / `# Warning:` lines only when non-empty
- `tests/test_api.py` — `get_or_recover_job()` in-memory and disk recovery, glob filter patterns, job state structure, `ALLOWED_MODELS`, the context a job gets with none or an invalid one sent (clear `CONVERSATION_CONTEXT` first: `config` loads `.env` into the environment), the `analysis_model` field via TestClient (legacy remap, unknown fallback), the removed `gemini_model` field being ignored with one log line on both POST endpoints (alone, both sent, legacy ID not remapped), its absence from OpenAPI and `/status`, a report fallback or unavailable report end to end (transcript still delivered, no older report served), re-identification warnings end to end through a stubbed `_run_pipeline` / `_run_report_from_json` (job state, `complete`, `/reconnect`, `/status`, terminal line, JSON, .txt; ok / partial / failed; malformed uploaded warnings), the Whisper release after each job (after `complete`, before the job-end memory line; on a Stage 3 error; skipped when never loaded or switched off; release errors including `SystemExit` logged, not raised), API key leak prevention (job dict, /reconnect, WebSocket, SDK exceptions, .gitignore)
- `tests/test_report.py` — prompt loading from file and fallback defaults, the "Identifying speakers" block present and identical in every `prompts/*.md`, the CONTEXT HINTS header wording (and no block without hints), `warnings=` in the header and prompt (and an unchanged header without them), transcript chunking, model fallback on 503, Claude thinking-block handling, max-token truncation guards, Claude/Gemini API key validation, report output leak checks, refused and empty results mocked at the SDK (Claude refusal and empty text, Gemini empty, blocked and safety-stopped responses, fallback success and failure, chunked transcripts over 500k characters, the section check), the warning after an API-error fallback for both providers
- `tests/test_progress.py` — the Stage 1/3 progress throttle (`stages/progress.py`): phase messages, 5% / 10 s throttling, rounding, swallowed callback errors
- `tests/test_merge_transcripts.py` — `tools/merge_transcripts.py` via its CLI: Part N warning prefixes, no key when clean, offsets and options unchanged
- `tests/test_main.py` — the CLI when a report fell back or could not be produced: a full run still finishes, `--from-json` exits 1, both list the warning
- `tests/test_swap_speakers.py` — `tools/swap_speakers.py` via its CLI: both directions, metadata speaker list, matching `label` only, unknown label and A == B errors, output == input refused, `--dry-run`, warnings and other fields unchanged, non-ASCII names
- `tests/test_models.py` — model registry shape, legacy ID remapping (with log line), unknown-value fallback, provider lookup
- `tests/test_diarize_reid.py` — Stage 2 speaker re-identification outcome: ok, partial, failed (scikit-learn missing, exception before extraction, unreadable WAV, too few usable segments, clustering exception), the all-or-nothing label write-back, the fewer-speakers warning, and the non-UTF-8 stdout regression
- `tests/test_memory_preflight.py` — the Stage 2 memory preflight: the error holds the estimate, commit limit, free commit and advice only; the top 5 apps by commit (grouped by name ignoring case and `.exe`, own process excluded) go to stdout; silent pass with no process listing; a failing lister, unencodable name or broken stdout never masking the error; the base estimate for each batch size; `_apply_batch_size()` with a stub pipeline; and two Windows-only checks of the real ctypes queries. `tests/test_api.py` covers the `Commit headroom` job-start line (with the Stage 2 estimate) and that app names reach no client-visible path
- `tests/test_seeds.py` — `PIPELINE_SEED` is applied to pyannote's clustering and before every Whisper model load (see the third exception below)

Run with: `pytest tests/ -v`

Do **not** add unit tests for `stages/preprocess.py`, `stages/diarize.py`, or `stages/transcribe.py` — these require real model downloads and audio files and are covered by manual integration testing instead.

**Exception: `tests/test_diarize_reid.py`** (added 2026-10-14, at the user's request). It tests only the MFCC + KMeans re-identification pass and the outcome it reports, which need no model download and no GPU: pyannote, torch and huggingface_hub are stubbed, the audio is a few seconds of generated tones, and librosa and scikit-learn run for real. Failures are forced by patching the feature step or the clustering step. It loads `diarize.py` under a private module name because `test_api.py` leaves an empty stub at `sys.modules["stages.diarize"]`. The reason for the exception: a silent re-identification failure degraded a real job's labels on 2026-10-14, and the fallback paths are only reachable by forcing them. Do not extend this to the pyannote pass itself.

**Second exception: `tests/test_memory_preflight.py`** (added 2026-12-23, at the user's request). The preflight needs no model or GPU: commit numbers and the process list are mocked, and it reuses the private copy of `diarize.py` loaded by `test_diarize_reid.py`. It also tests `_apply_batch_size()` with a stub pipeline (approved 2026-12-24 as a narrow exception for that helper only; its call inside `run()` has no unit test).

**Third exception: `tests/test_seeds.py`** (added 2026-12-30, at the user's request). It checks only that `PIPELINE_SEED` is applied where the two models load: that pyannote's clustering gets a private generator (draws on the global one do not change its shuffle, and the global one is not reseeded), that the installed pyannote still does `import random` and `random.shuffle()`, and that ctranslate2 is seeded before every Whisper load. No model or GPU: it reuses the stubs and private copy of `diarize.py` from `test_diarize_reid.py`, and loads `transcribe.py` under a private name with faster-whisper, ctranslate2 and torch stubbed.

Integration and API tests have been completed manually — see README.md for the full list of validated scenarios.

Heavy pipeline stages (`diarize`, `preprocess`, `transcribe`) are stubbed via `sys.modules` in `test_api.py` before `api` is imported, so torch/GPU dependencies are not required to run the unit test suite.

Future: automated integration tests using a short fixture audio file and FastAPI TestClient.

## Frontend (job-joseph.com)

A web frontend at job-joseph.com consumes the API. It connects to the ngrok-exposed URL, uploads audio via `POST /analyse`, then opens a WebSocket for real-time progress. On job completion the `complete` message delivers the transcript and report inline.

**ngrok reconnect flow:** If the WebSocket drops (ngrok free tier timeout), the client calls `GET /reconnect/{job_id}` to retrieve the full job state and resume display without re-processing.

**Sub-modes:** "Analyse Audio" (full pipeline) and "Report from Transcript" (Stage 5 only from uploaded JSON). Switching between sub-modes clears all result state.

**Model selector:** Available in advanced options. Selection is persisted to `localStorage` key `"cap_analysis_model"` (previously `"cap_gemini_model"`; the frontend migrates the old key on load). The selection is sent as the `analysis_model` form field. Offers Claude Sonnet 5.6 (default), Haiku 5.5 (cheapest), Opus 5.6 (premium), Gemini Helium and Gemini 4 Carbon; the list and default are set in the `job-joseph` repo and must match `models.py`. Saved values for removed models are remapped by both the frontend and the backend. The page saves the model on load, so a new default does not reach a browser that already has a saved, still-listed model.

**State reset between runs:** All state — `jobId`, transcript, report, error, and the active WebSocket — is fully cleared before each new run. A `runId` (set to `Date.now()` at run start) is compared on every incoming WebSocket message; messages from a previous run are discarded. "Try Again" and sub-mode switching both trigger a full reset.

## What NOT to commit

`.env`, `input/`, `output/`, `venv/`, `whisper_models/`, `*.mp3`, `*.wav`, `*.m4a`, `*.mpeg` — all covered by `.gitignore`.
