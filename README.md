# Call Analysis Pipeline

A Python pipeline that takes a recorded conversation and produces a clean, speaker-diarized, timestamped transcript and an AI-generated analysis report. Audio processing and transcription run locally with GPU acceleration; Stage 5 reports use the Claude API (default) or the Gemini API.

**Status: v1.0 — fully functional and tested end-to-end (GPU, Windows 11, GTX 1650). Validated on recordings up to 3h42m (one measured run on this hardware, not a guarantee; see [Integration tests](#integration-tests-manual-completed)). Includes speaker re-identification and speaker name mapping.**

> **Picking this up after a break?** This machine has **no `venv/`** for this project — all dependencies live in the **global Python 3.12** install (`C:\Users\jobjo\AppData\Local\Programs\Python\Python312\python.exe`). There's also a separate **Python 3.11** on PATH (`...\Python311\python.exe`) that is *not* set up for this project — if `python`/`pip` resolve to 3.11 instead of 3.12, you'll hit `ModuleNotFoundError` for everything (`uvicorn`, `dotenv`, `torch`, ...) even though it "should" be installed. Check with `where python` — the 3.12 one needs to come first, or invoke it explicitly (`C:\Users\jobjo\AppData\Local\Programs\Python\Python312\python.exe -m uvicorn api:app --host 0.0.0.0 --port 8010`). If you do see `ModuleNotFoundError`, just re-run the [install steps below](#clone-and-install) against the 3.12 interpreter — order matters (torch first, then pin numpy, then the rest).

## What it does

| Stage | Description |
|-------|-------------|
| 1 — Preprocess | Noise reduction + volume normalization via `noisereduce` and `soundfile`, decoded by a streaming `ffmpeg` pass |
| 2 — Diarize | Speaker separation using `pyannote/speaker-diarization-3.1`; global re-identification via voice embeddings + KMeans clustering to fix label flipping on long recordings |
| 3 — Transcribe | Transcription with faster-whisper (local, GPU-accelerated); two modes: `accurate` (default) and `fast` |
| 4 — Export | Structured `.txt` and `.json` output with metadata header, uniquely named per run |
| 5 — Report | AI-generated analysis report via Claude API (default) or Gemini API; triggered with `--report` |

## Output

Each run produces uniquely named files — no overwrites:
```
output/
├── First_Test_File_20260327_143022.txt          # Human-readable labeled transcript
├── First_Test_File_20260327_143022.json         # Structured JSON for downstream analysis
├── First_Test_File_20260327_143022_report.md    # AI analysis report (--report only)
└── First_Test_File_clean.wav                    # Noise-reduced audio (overwritten each run)
```

**transcript.txt** looks like:
```
# Call Transcript
# Source:  call.m4a
# Context: friend
# Speakers: 2
# Processed: 2026-03-27T14:30:22

[00:00:04] Speaker A: "Hey, how are you doing..."
[00:01:12] Speaker B: "I'm good, just got back from..."
```

**transcript.json** includes a metadata header and per-segment objects:
```json
{
  "metadata": {
    "source_file": "call.m4a",
    "context": "friend",
    "num_speakers": 2,
    "processed_at": "2026-03-27T14:30:22"
  },
  "transcript": [
    {
      "start": 4.2,
      "end": 9.8,
      "speaker": "Speaker A",
      "text": "Hey, how are you doing...",
      "confidence": 0.91,
      "words": [
        {"word": "Hey,", "start": 4.2, "end": 4.5, "probability": 0.99}
      ]
    }
  ]
}
```

`confidence` is always present (0–1 score). `words` is only included when `--word-timestamps` is passed.

If Stage 2's speaker re-identification only partly worked or failed, the JSON gets a `metadata.warnings` list and the `.txt` header gets one `# Warning: ...` line per warning (for example `# Warning: Speaker re-identification failed for 3 of 120 segments; labels may be less accurate.`). Clean runs have neither, so their files are unchanged. The same warnings appear in the Stage 5 report header.

## Two ways to use the pipeline

1. **Terminal** — `python main.py --input input/call.mp3`
2. **Web UI** — start the API with `.\start_server.ps1`, run `ngrok http 8010`, then open [job-joseph.com/projects/call-analysis](https://job-joseph.com/projects/call-analysis) and paste the ngrok URL into the Backend URL field

---

## Setup

### Prerequisites

- Python 3.9+ (the dev machine runs 3.12)
- PyTorch 2.5.1+cu124 (compatible with NVIDIA driver 581.15+)
- `ffmpeg` on your PATH
- [ngrok](https://ngrok.com/) (optional — only needed to expose the API server to a browser frontend)

**Install ffmpeg:**
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`
- Windows: Download from https://ffmpeg.org/download.html and add to PATH

### Clone and install

```bash
git clone <repo-url>
cd call-analysis-pipeline

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate       # macOS/Linux
venv\Scripts\activate          # Windows
```

**Install dependencies — order matters on Windows/CPU setups:**

```bash
# 1. PyTorch first (CUDA build; use +cpu suffix for CPU-only)
pip install torch==2.5.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124

# 2. Pin numpy before anything else can upgrade it
pip install "numpy<2.0" --force-reinstall

# 3. Remaining dependencies
pip install -r requirements.txt
```

> **Why the order?** If `pip install -r requirements.txt` runs first, PyPI resolves `torch` to the latest version which pulls in `numpy 2.x`, breaking `pyannote.audio`. Installing torch from the PyTorch wheel index first prevents this.

### Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in:

- `HUGGINGFACE_TOKEN` — required for speaker diarization. Get a token at https://huggingface.co/settings/tokens. Then, signed in to the same account, accept the license for **both** gated models: [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0). A missing acceptance and an invalid token both stop Stage 2, with different errors:
  - Invalid token: `Invalid user token.` The CLI shows it as `[error] Stage 2 (diarization) configuration error: Invalid user token.` Fix `HUGGINGFACE_TOKEN` in `.env`, even if the message goes on to suggest `hf auth login`.
  - `speaker-diarization-3.1` not accepted: `'NoneType' object has no attribute 'segmentation_batch_size'`
  - `segmentation-3.0` not accepted: `'NoneType' object has no attribute 'eval'`
  - For either license error, the CLI puts `[error] Stage 2 (diarization) failed:` in front, and the terminal or server window also prints `Could not download '<model>'` above it, naming the model to accept. The web UI shows only the `'NoneType'` line.
- `ANTHROPIC_API_KEY` — required for `--report` with Claude models (default). Get a key at https://console.anthropic.com/settings/keys
- `GEMINI_API_KEY` — required for `--report` with Gemini models. Get a key at https://aistudio.google.com/app/apikey. `gemini-helium` has a free tier; `gemini-4-carbon` needs a paid plan. On the free tier, Google may use your prompts (which include the transcript) and the responses to improve its products, and human reviewers may read them. For recordings with private or sensitive content, use a paid key (from a Google Cloud project with active billing) or a Claude model. See Google's [terms](https://aistudio.google.com/docs/terms).
- Supported models (selectable via the web UI, the `analysis_model` API parameter, or `--report-model` on the CLI): `claude-sonnet-5-6` (default), `claude-haiku-5-5` (cheapest), `claude-opus-5-6` (premium), `gemini-helium`, `gemini-4-carbon` (no free tier). The list lives in `models.py`. Old and removed IDs are remapped to their successors.
- **Removed (2026-10-14):** the old API field `gemini_model` (renamed `analysis_model`, since it carries Claude and Gemini models) is no longer read. A request that still sends it is not rejected: the value is ignored, the default model is used unless `analysis_model` is also sent, and the server prints `[models] Ignored removed field 'gemini_model'; send 'analysis_model'`.
- `CONVERSATION_CONTEXT` — `friend`, `work`, `work_interview`, `user_interview`, `public_interview`, or `date` (default: `date`)
- `NUM_SPEAKERS` — integer (e.g. `2`) or leave blank for auto-detection
- `TRANSCRIPTION_MODE` — `accurate` (default) or `fast`
- `WHISPER_LANGUAGE` — BCP-47 language code, e.g. `en`, `fr`, `es` (default: `en`)
- `SPEAKER_NAMES` — comma-separated real names, e.g. `Alice,Bob` (optional; replaces generic `Speaker A/B` labels)
- `WORD_TIMESTAMPS` — `true` to include per-word timestamps in JSON output (off by default; ~10-15% overhead)
- `RELEASE_WHISPER_AFTER_JOB` — API server only. On by default: the Whisper model is freed after each job. `0` keeps it loaded until the server exits
- `DIARIZATION_BATCH_SIZE` — Stage 2 batch size, a whole number of 1 or more (default: `16`). Missing or invalid values mean 16, with one log line. See below
- `PIPELINE_SEED` — seed for the pipeline's random steps (the subsample Stage 2 clusters on longer files, and Whisper's retries on unclear audio), a whole number from 0 to 4294967295 (default: `0`). Repeat runs with the same audio, settings and seed give the same transcript (tested in accurate mode); another value can move some segment boundaries or reword unclear clips. An invalid value means 0, with one log line

#### Stage 2 batch size

How many audio windows pyannote's two models process at once. It decides most of how much memory Stage 2 needs. pyannote's `speaker-diarization-3.1` config uses 32. Measured on a 10-minute recording with 2 speakers (GTX 1650, 4 GB):

| Batch size | Stage 2 peak process commit | Stage 2 time |
|---|---|---|
| 32 (pyannote's config) | 5,534 MB | 47–57 s |
| **16 (default)** | 3,975 MB | 50 s |
| 8 | 3,186 MB | 60–65 s |
| 4 | 2,884 MB | 62 s |

Every size produced identical segments. 16 saves about 1.5 GB at no cost in time. Below 16 the saving comes with slower embeddings. Sizes above 32 have not been measured, and the memory check then uses the figure for 32.

On recordings of several hours the smaller sizes need more than the memory check expects, because the segmentation pass grows with length. On a 4h24m recording, batch 4 went over the check's estimate (at least 3,536 MB against 3,391) and batch 8 came close to it (at least 3,650 MB against 3,691); both figures are from runs stopped early. 16 stayed within it.

### Create local directories

```bash
mkdir input output
```

## Running the pipeline

Supports MP3, M4A, WAV, and any other ffmpeg-supported audio format:

```bash
python main.py --input input/your_recording.m4a
```

Optional overrides:

```bash
# Override context and speaker count
python main.py --input input/call.mp3 --context work --num-speakers 3

# Generate an AI analysis report after transcription
python main.py --input input/call.mp3 --context work --report

# Choose the report model (default: claude-sonnet-5-6)
python main.py --input input/call.mp3 --report --report-model gemini-helium

# Use fast transcription mode (per-turn, 10-20x fewer Whisper calls than accurate)
python main.py --input input/call.mp3 --transcription-mode fast

# Replace generic speaker labels with real names
python main.py --input input/call.mp3 --speaker-names "Alice,Bob"

# Include per-word timestamps and probabilities in the JSON output
python main.py --input input/call.mp3 --word-timestamps

# Transcribe a non-English recording
python main.py --input input/call.mp3 --language fr

# Validate config and input without running the pipeline
python main.py --input input/call.mp3 --dry-run

# Skip noise reduction (re-run on an already-cleaned WAV)
python main.py --input output/call_clean.wav --skip-preprocess

# Generate a report from an existing transcript JSON (skips Stages 1–4 entirely)
python main.py --from-json output/call_20260327_143022.json
python main.py --from-json output/call_20260327_143022.json --context work --speaker-names "Alice,Bob"
```

The startup banner shows settings and device info:
```
============================================================
  Call Analysis Pipeline
  Input:    input/call.m4a
  Context:  work
  Speakers: 2
  Names:    Alice, Bob
  Whisper:  medium
  Tx Mode:  accurate
  Language: en
  Report:   ON (Stage 5 will run after transcription)
  CUDA:         available (NVIDIA GeForce GTX 1650)
  Diarization:  GPU (pyannote → CUDA)
  Transcription: GPU (faster-whisper int8_float16)
============================================================
```

The completion banner shows a full run summary:
```
============================================================
  Pipeline complete!
  Clean audio:  output/call_clean.wav
  Transcript:   output/call_20260327_143022.txt
  JSON:         output/call_20260327_143022.json
  Report:       output/call_20260327_143022_report.md
  Segments:     134  |  Speakers: 2  (Speaker A: 77  Speaker B: 57)
  Audio:        10:56  |  Elapsed: 11:32  (Stage 1: 7.5s  Stage 2: 56.3s  Stage 3: 623.8s  Stage 4: 0.0s  Stage 5: 4.1s)
============================================================
```

### Transcription modes

| Mode | How it works | Speed | Output quality |
|------|-------------|-------|----------------|
| `accurate` (default) | One Whisper call per diarization segment | ~1x real-time on GTX 1650 | Fine-grained, sentence-level lines |
| `fast` | Merges same-speaker segments into turns, one Whisper call per turn | 10-20x fewer calls than accurate | One line per speaker turn; speaker-accurate boundaries |

`accurate` is the right default for archival transcripts. `fast` is useful when you need a quick readable pass on a long recording — it still uses diarization for speaker attribution, just at turn granularity instead of segment granularity.

### Analysis report (Stage 5)

When `--report` is passed, Stage 5 sends the transcript to an LLM and writes a context-aware Markdown report. By default it uses `claude-sonnet-5-6` via the Anthropic API; Gemini models are also supported. Pick the model with `--report-model` (CLI) or the `analysis_model` parameter (API); the provider comes from the registry in `models.py`. The prompt is loaded from `prompts/<context>.md` — edit these files freely to customise the analysis focus. The report header includes the model that was actually used (including any fallback).

Each prompt defines structured output sections and includes the same "Identifying speakers" block (pyannote's diarisation can flip labels on long recordings). It tells the model to treat who-is-who facts in the context hints as ground truth, otherwise to identify speakers from what they say rather than from the labels, to write "one of them" when the evidence is weak, to avoid numbers about who talked more when the labels are unreliable, and to state its identification confidence once, as the report's first line.

| Context | Output sections |
|---------|----------------|
| `friend` | Summary, mood/energy, main topics, highlights, concerns, conversation dynamics, recurring themes |
| `work` | Executive summary, participants, decisions, action item table (what/owner/deadline), open questions, topics, risks, meeting effectiveness |
| `work_interview` | Speaker ID inference, candidate overview, strengths/concerns with evidence, comms style, cultural/motivational fit, candidate questions, suggested follow-ups, recommendation |
| `user_interview` | Speaker ID, participant profile, core problem, current behaviour and workarounds, trigger moments, goals, notable quotes, surprises/contradictions, open questions, signals summary |
| `public_interview` | Speaker ID, context and stakes, key messages pushed, tough question handling, evasion patterns, credibility/consistency, memorable quotes, journalist performance, overall assessment |
| `date` | Vibe, conversation balance, common ground, differences, highlights, awkward moments, self-revelations, green/red flags, overall assessment |

To generate a report on an already-processed transcript without re-running the pipeline:
```bash
python main.py --from-json output/call_20260327_143022.json --context work
```

### Merging a recording processed in two parts

`tools/merge_transcripts.py` joins two transcript JSONs from one recording (part 1 + part 2) into one file that `--from-json` or Report from Transcript can use:

```bash
python tools/merge_transcripts.py part1.json part2.json merged.json
python tools/merge_transcripts.py part1.json part2.json merged.json --gap 1.0 --swap-speakers "Speaker A" "Speaker B"
python tools/merge_transcripts.py part1.json part2.json merged.json --dry-run
```

Part 2's timestamps are offset to follow part 1 (plus `--gap` seconds, default 1.0). `--swap-speakers` swaps two labels in part 2 when its labels came out flipped. The output keeps part 1's metadata. `metadata.warnings` is replaced by both parts' warnings, each prefixed `Part 1: ` or `Part 2: `, and left out when neither part has any. This replaces the old untracked `output/merge_transcripts.py`.

### Swapping two speaker labels

`tools/swap_speakers.py` swaps two speaker labels throughout a transcript JSON and writes the result to a new file:

```bash
python tools/swap_speakers.py in.json out.json "Speaker A" "Speaker B" [--dry-run]
```

Use it when a single-mic recording came out with its labels flipped, as a quicker alternative to re-running `--from-json` or Report from Transcript with speaker names. It swaps every `speaker` field, a `label` field holding either name, and speaker lists such as `metadata.speaker_names`; everything else, `metadata.warnings` included, is unchanged. It prints how many segments changed each way, refuses to overwrite the input, and exits with an error if either label is not in the file or both are the same. `--dry-run` prints the summary and writes nothing.

### First-run note

The faster-whisper `medium` model (~1.5 GB) downloads automatically on first run. This is expected and only happens once.

### Known warnings

You may see this on startup:

```
UserWarning: torchcodec is not installed correctly so built-in audio decoding will fail.
```

**Harmless.** pyannote 3.4.0 reads audio through `torchaudio`, which uses the `soundfile` backend here, so `torchcodec` is never needed — the warning is emitted on import regardless and is suppressed in the code.

## Running the API server

`api.py` exposes the pipeline over HTTP + WebSocket. Its dependencies (`fastapi`, `uvicorn`, `python-multipart`) are in `requirements.txt`.

Start the full stack in two terminals:

**Terminal 1 — API server:**
```powershell
.\start_server.ps1
```

### Starting the server

`start_server.ps1` (repo root, Windows PowerShell) runs `uvicorn api:app --host 0.0.0.0 --port 8010` from the repo folder with `PYTHONIOENCODING=utf-8`, in the foreground so the output is live. Ctrl+C stops it.

Before starting it:
- refuses to start if anything already listens on port 8010, and prints that process's PID, name and command line
- prints free RAM and commit headroom (RAM + page file), and warns below 6 GB of commit. Windows fails allocations on commit, not on physical RAM (see KNOWN-ISSUES.md). The 6 GB floor dates from batch size 32. At the default 16 a whole job peaks at about 4.8 GB (4.71 GB on a 2-minute file, 4.78 GB on a 28-minute one), set by Stage 3; the memory check before Stage 2 covers Stage 2 only
- uses the global Python 3.12 if present, and checks that it can import `uvicorn` and `fastapi`
- prints a **memory report**: physical RAM (total and available), commit (limit and free), the size of Windows' `Memory Compression` process if there is one, and the 8 apps holding the most private memory (commit), grouped by name with their process count and RAM in use. Windows keeps compressed pages from other apps in `Memory Compression`, so closing apps frees it indirectly. The report is only information: if it fails, one line says so and the server still starts

**The pause.** In an interactive window with less than 2 GB of RAM available, or less than 6 GB of commit free, the script then prints `Close apps you don't need, then press Enter to start (Ctrl+C to cancel)` and waits. It does not wait when input is redirected, under `powershell -NonInteractive`, with `-NoPause`, or if the report failed. Pass `-NoPause` for any scripted or scheduled start that opens its own window: that window counts as interactive, so it would sit waiting. `-Stop` neither reports nor waits.

```powershell
.\start_server.ps1            # visible window, no log file
.\start_server.ps1 -LogFile   # also append output and the report to output\server_8010.log (UTF-8)
.\start_server.ps1 -NoPause   # never wait for Enter after the memory report
.\start_server.ps1 -Stop      # stop the server on 8010, only if it is this project's uvicorn
```

With `-LogFile` the report, app names included, is written to the log when the server starts. Cancelling at the pause writes nothing.

`-Stop` refuses any process whose command line does not show `uvicorn ... api:app --port 8010`, including a server started with `python api.py`. Stop that one with Ctrl+C in its window.

`PYTHONIOENCODING=utf-8` matters when output is piped (as with `-LogFile`): Windows gives piped stdout the cp1252 encoding, which cannot encode the em dashes and tqdm bar characters the stages print. `api.py` also switches its own streams to UTF-8 at startup. If you start uvicorn by hand with piped output, set the variable yourself.

After each job the server frees the Whisper model (`[job ...] Releasing Whisper model...` then `[job ...] Whisper model released; VRAM free X of Y GB`), so the next job starts with the full VRAM. Set `RELEASE_WHISPER_AFTER_JOB=0` to keep it loaded until the server exits. If a log ends on the first of those two lines, see KNOWN-ISSUES.md §2.

If scripts are blocked, run `powershell -ExecutionPolicy Bypass -File .\start_server.ps1`.

**Terminal 2 — ngrok tunnel:**
```bash
ngrok http 8010
```

Then paste the ngrok URL into the Backend URL field at **job-joseph.com/projects/call-analysis**.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/analyse` | Upload audio, start pipeline; returns `job_id` |
| POST | `/report-from-json` | Upload transcript JSON, run Stage 5 only; returns `job_id` |
| GET | `/status/{job_id}` | Poll job status |
| GET | `/reconnect/{job_id}` | Full job state recovery (transcript + report + metadata) |
| GET | `/download/{job_id}/transcript` | Download `.txt` transcript |
| GET | `/download/{job_id}/json` | Download transcript JSON |
| GET | `/download/{job_id}/report` | Download `.md` report |
| GET | `/download/{job_id}/wav` | Download clean audio |
| WS | `/ws/{job_id}` | WebSocket — real-time progress, `complete` message on finish |

Jobs run one at a time (GPU constraint). All outputs land in `output/jobs/{job_id}/`. Job state is persisted to disk so the server can recover it after a restart.

Both `POST /analyse` and `POST /report-from-json` accept an optional `context_hints` parameter (free text) for correct spelling of names, places, companies, and technical terms. When provided, the hints are prepended to the system prompt so the LLM uses them for proper nouns in the report.

**Speaker identification hints.** The model treats context hints as authoritative facts and trusts them over the speaker labels and its own guesses. To fix who is who, give two or three facts per person that come up in the conversation:

```text
Speakers:
- <Name 1>: <fact, e.g. works at Acme as a designer>; <fact, e.g. lives in Leeds>; <fact, e.g. asks most of the questions>
- <Name 2>: <fact>; <fact>; <fact>
Spellings: <names, places, companies, terms>
```

The model matches these facts against what each person says, so a fact that never comes up in the recording does not help.

### Progress and warnings

WebSocket `progress` messages carry `stage`, `stage_name` and `message`. During Stages 1–3 they also carry `phase` and `percent`:

| Stage | Phases (counted ones send a percent) |
|-------|--------------------------------------|
| 1 | `decode`, `noise reduction` (counted), `normalization` |
| 2 | `model load`, `segmentation` (counted), `speaker counting`, `embeddings` (counted), `clustering`, `re-identification` |
| 3 | `model load`, `transcription` (counted) |

A counted phase starts at `0` and updates at most every 5% and every 10 s. Other phases send `percent: null`. `100` is never sent: a phase ends when the next message arrives. Stage 5 sends only the heartbeat ping. The terminal shows the same stages as tqdm bars.

The `complete` message, `GET /reconnect/{job_id}` and `GET /status/{job_id}` all carry `warnings`, a list of short strings that is empty for a clean run. It is set when Stage 2's speaker re-identification is `partial` (one or more segments failed feature extraction and took their neighbour's label) or `failed` (labels are pyannote's own), or when a fixed `NUM_SPEAKERS` comes back short. Stage 5 adds a line when another model wrote the report, or part of it: the report model refused or returned nothing and `claude-haiku-5-5` took over, or an API error moved a Claude model to `claude-haiku-5-5` (a Gemini 503 moves to `gemini-helium`). If the retry after a refused or empty result fails too, the job still completes with the transcript, `report` is `null`, and the reason is in `warnings` and `report_error`. If the fallback model after an API error also errors, the job ends in `error`, as before. `/status` also carries `reid`, the raw outcome with its counts. The server prints each one as `[job ...] Warning: ...`.

## Download endpoints

Once a job completes, all output files are downloadable:

```
GET /download/{job_id}/transcript  →  .txt transcript
GET /download/{job_id}/json        →  .json transcript (named JSON takes priority if present)
GET /download/{job_id}/report      →  .md AI report
GET /download/{job_id}/wav         →  clean audio (.wav)
```

Files are served directly from disk — no status check required. The server can be restarted and downloads still work as long as `output/jobs/{job_id}/` exists.

## Testing

### Unit tests

Run the pytest unit test suite:

```bash
pytest tests/ -v
```

402 tests across 12 modules. Covers: the default conversation context (`date`) and what a job with no context or an invalid one gets, that `.env.example` and `config.py` name the same settings, that `PIPELINE_SEED` is applied where both models load, the Stage 2 memory preflight (message, estimate per batch size) and the commit-headroom log line, config loading including `DIARIZATION_BATCH_SIZE`, export formatting (including warning lines), API job recovery, the `analysis_model` field and the removed `gemini_model` field, re-identification warnings end to end, the Whisper release after each job, report prompt loading and warning headers, the context-hints header and the shared "Identifying speakers" prompt block, model fallback and the model registry, refused or empty reports (CLI and API), the progress throttle, the Stage 2 re-identification outcome, `tools/merge_transcripts.py`, `tools/swap_speakers.py`, and API key leak prevention across all output surfaces.

### Integration tests (manual, completed)

The following integration scenarios have been validated manually end-to-end:
- Full pipeline on real M4A files (2 min, 8 min, 30 min)
- Full pipeline on a 3h42m recording (job `b6d7567a`, 2026-10-17, untrimmed, 2 speakers, accurate mode; Windows 11, GTX 1650 4 GB, 7.4 GB RAM). One measured run on this hardware, not a guarantee of longer files:
  - Duration 13,356 s (3h42m36s). Total pipeline 2:11:20, about 0.6x real time.
  - Stage 1 noise reduction 2:23. Stage 2 diarization 15:27 (embeddings 13:38), 4,576 segments. Stage 3 transcription 1:52:51, 3,361 transcribed segments.
  - Stage 3 dominates the runtime, at roughly 1.5 s per diarization segment, so runtime grows with the amount of speech, not only the duration.
  - Stage 5 with `claude-haiku-5-5`: 227,838-character transcript, report in 0:38.
  - Whisper model released after the job: VRAM free 3.16 of 4.00 GB, process commit 3.10 GB at job end.
  - The commit-headroom preflight budgeted about 5.4 GB plus 100 MB per audio hour when this ran. At the default batch size 16 it is now about 4.0 GB plus the same per hour (see [KNOWN-ISSUES.md](KNOWN-ISSUES.md) §1). Stage 2 still loads the whole waveform for the segmentation pass, so memory still grows with length. Beyond 3h42m, only Stage 2 has been measured: a 4h24m recording at batch size 16 peaked at 4.3 GB of commit and took 18:35.
- Stage 1 noise reduction producing clean WAV
- Stage 2 diarization identifying 2 speakers
- Stage 3 transcription in accurate and fast modes
- Stage 4 export producing valid TXT and JSON with correct schema
- Stage 5 report generation with Claude and Gemini models
- Two-pass approach (pipeline → review → rename → report)
- Report from Transcript mode with speaker renaming

### API tests (manual, completed)

The following API endpoints have been validated manually:
- `GET /health` → 200 OK
- `POST /analyse` → immediate `job_id` response, pipeline runs in background
- `POST /report-from-json` → writes report to original job folder
- `GET /status/{job_id}` → correct job state
- `GET /reconnect/{job_id}` → full job state including report content
- `GET /download/{job_id}/transcript` → correct `.txt` file
- `GET /download/{job_id}/json` → named JSON takes priority
- `GET /download/{job_id}/report` → correct `.md` file
- `WebSocket /ws/{job_id}` → real-time stage progress messages
- Job disk recovery after server restart

## Troubleshooting

### Not enough memory for Stage 2

Before Stage 2 starts, the pipeline estimates the memory the run needs and stops with this if it will not fit:

```
not enough memory for Stage 2. This 162 minute recording needs roughly 2.0 GB more commit headroom and only 1.4 GB is available.
  - close other applications and retry, or
  - raise the Windows page file size, or
  - split the recording into shorter files.
Estimated peak 4.3 GB (a measured 4.0 GB base for torch, CUDA and the pyannote models at batch size 16, plus 100 MB per hour of audio), of which 2.3 GB is already committed.
System commit limit 30.4 GB, currently free 1.4 GB.
The biggest memory users are listed in the server window.
```

**The list of apps is in the server window, not in the browser.** The browser gets only the message above, with no app names, because anyone who has the server URL can see it. The window running the server (the terminal for `main.py`, and `output\server_8010.log` with `-LogFile`) also shows the five apps holding the most commit:

```
[Stage 2] Not enough memory. Top apps by commit, excluding this process:
[Stage 2]   msedge: 2.6 GB (22 processes)
[Stage 2]   <app>: <size> GB (<count> processes)
...
```

**It is about commit headroom, not RAM.** Commit is the memory Windows has promised to programs, backed by RAM or the page file. The commit limit is roughly RAM plus page file size, and Windows refuses allocations once it is reached, even while Task Manager still shows free RAM. A machine with 1 GB of RAM free can also have plenty of headroom. Task Manager → Performance → Memory → **Committed** shows used / limit. The API server logs `[job ...] Commit headroom: free X of Y GB; Stage 2 estimate ...` as each job starts.

**What to close.** Start with the apps in that list. Each line adds up all of an app's processes, so close the whole app, not just one window. To see more than five:

```powershell
Get-Process | Group-Object ProcessName | ForEach-Object { [pscustomobject]@{ App = $_.Name; CommitMB = [math]::Round(($_.Group | Measure-Object PrivateMemorySize64 -Sum).Sum / 1MB) } } | Sort-Object CommitMB -Descending | Select-Object -First 10
```

Then run the file again; the server does not need a restart. Some commit (drivers, GPU, shared memory) belongs to no process, so the list never adds up to the total. Splitting the recording helps little, since the estimate grows by only 100 MB per hour of audio. A smaller `DIARIZATION_BATCH_SIZE` does lower it (see "Stage 2 batch size"), at some cost in speed.

**Fixed page file.** With "Automatically manage paging file size" (the default) Windows grows the page file on demand, and the check reads the limit as it is now. A large fixed size raises the limit up front:

1. See how big the page file is now: `Get-CimInstance Win32_PageFileUsage | Select-Object Name, AllocatedBaseSize` (MB).
2. Run `SystemPropertiesAdvanced`, then Performance → Settings → Advanced → Virtual memory → Change.
3. Untick "Automatically manage paging file size for all drives", select the drive, choose **Custom size**, set Initial and Maximum to the same value, then Set.
4. Restart Windows.

Choose a value **above** the size from step 1, or the limit goes down, and make sure the drive has that much free space.

- **Low on RAM?** The commit limit is RAM plus page file, so a larger fixed page file adds headroom at the cost of disk space only. These commands set 40 GB (run in an **Administrator** PowerShell), then restart Windows. They need about 40 GB of free disk:

  ```powershell
  $cs = Get-CimInstance Win32_ComputerSystem
  Set-CimInstance -InputObject $cs -Property @{AutomaticManagedPagefile = $false}
  $pf = Get-CimInstance Win32_PageFileSetting -Filter "Name='C:\\pagefile.sys'"
  if ($pf) { Set-CimInstance -InputObject $pf -Property @{InitialSize=[uint32]40960; MaximumSize=[uint32]40960} } else { New-CimInstance -ClassName Win32_PageFileSetting -Property @{Name='C:\pagefile.sys'; InitialSize=[uint32]40960; MaximumSize=[uint32]40960} }
  ```

## Known limitations

- **Speaker diarization accuracy** depends on recording quality. Single-microphone recordings may have occasional speaker label flipping. Use `--from-json` with `--speaker-names` to correct labels after reviewing the transcript.
- **ngrok free tier** generates a new URL on every restart. Paste the new URL into the Backend URL field on the site.
- **WebSocket UI** may show a stale stage after an ngrok reconnect. The pipeline completes correctly — files are in `output/jobs/`.

## Exposing via ngrok

To make the API reachable from a browser (e.g. a deployed frontend):

```bash
ngrok http 8010
```

ngrok's free tier drops idle WebSocket connections after ~30 s. The API handles this with:
- A **heartbeat thread** during Stage 5 — sends a progress ping every 10 s to keep the WebSocket alive during the API call
- A **`/reconnect/{job_id}` endpoint** — returns the full job state so clients can recover without re-processing

## Project structure

```
call-analysis-pipeline/
├── main.py               # Entry point — runs the full pipeline (CLI)
├── api.py                # FastAPI HTTP + WebSocket wrapper
├── start_server.ps1      # Starts/stops the API on port 8010 with pre-checks (Windows)
├── config.py             # Loads .env, exposes typed settings
├── models.py             # Stage 5 model registry: IDs, labels, default, fallbacks, legacy aliases
├── stages/
│   ├── preprocess.py     # Stage 1: noise reduction + normalization
│   ├── diarize.py        # Stage 2: speaker diarization
│   ├── reid_outcome.py   # Stage 2 re-identification outcome (ok/partial/failed) and warning text
│   ├── transcribe.py     # Stage 3: faster-whisper transcription
│   ├── export.py         # Stage 4: output formatting
│   ├── report.py         # Stage 5: Claude/Gemini API analysis report
│   └── progress.py       # Phase/percent progress reporting for Stages 1 and 3
├── tools/
│   ├── merge_transcripts.py  # Merge part 1 + part 2 transcript JSONs
│   └── swap_speakers.py      # Swap two speaker labels in a transcript JSON
├── tests/                # pytest unit tests (402)
├── prompts/
│   ├── friend.md              # Analysis prompt for friend conversations
│   ├── work.md                # Analysis prompt for work conversations
│   ├── work_interview.md      # Analysis prompt for job interviews
│   ├── user_interview.md      # Analysis prompt for user/PM interviews
│   ├── public_interview.md    # Analysis prompt for public/media interviews
│   └── date.md                # Analysis prompt for date conversations
├── input/                # Place your audio files here (gitignored)
├── output/               # Pipeline outputs land here (gitignored)
├── .env.example          # Template — copy to .env and fill in values
├── requirements.txt
└── README.md
```
