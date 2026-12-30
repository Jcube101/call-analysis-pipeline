# Known Issues — Call Analysis Pipeline

Open problems that are understood but deliberately not fixed yet, plus fixed
ones whose original diagnosis was wrong and is worth not repeating. Each entry
records the root cause and the measurement behind it so a future session does
not have to re-diagnose from scratch.

For solved problems and the reasoning behind existing design choices, see
[LEARNINGS.md](LEARNINGS.md). For planned feature work, see [ROADMAP.md](ROADMAP.md).

---

## 1. Stage 2 ran out of host RAM on long recordings — FIXED

**Status:** fixed. The 2h43m reference recording now completes reliably. Kept
here rather than moved to Resolved because the diagnosis below was wrong for a
long time and the correction is the useful part.

### The real cause: an O(N²) clustering matrix, not the waveform

Stage 2 hands its speaker embeddings to `scipy.cluster.hierarchy.linkage`, which
builds a **full condensed pairwise distance matrix**. That is quadratic in the
number of embeddings, and the number of embeddings is linear in recording length
(one 10 s window per second, up to 3 speakers each).

Measured on the 2h43m file: **16,760 embeddings** reach `linkage` (of a 29,241
upper bound; `filter_embeddings` keeps ~57%), at dimension 256 — a **1.05 GB**
condensed matrix, and roughly **2.1 GB** once centroid linkage takes its working
copy. Isolated per-method runs at N=8000, predicted condensed size 244 MB:

| method | peak delta |
|---|---|
| centroid (what 3.1 uses) | 478 MB |
| average | 478 MB |
| ward | 478 MB |
| single | 263 MB |

Scaling, upper bound on embeddings:

| audio | embeddings | condensed matrix |
|---|---|---|
| 8 min | 1,413 | 0.01 GB |
| 60 min | 10,773 | 0.43 GB |
| 120 min | 21,573 | 1.73 GB |
| 162 min | 29,241 | 3.19 GB |
| 240 min | 43,173 | 6.94 GB |

**The earlier diagnosis pointed at the wrong line.** The failure was recorded at
`get_embeddings`, and the waveform was assumed to be the load. Re-running under
pressure put it in `clustering.py:365` → `hierarchy.py:1064` every time, three
times out of three. The 640 KB allocation quoted in the old write-up was the
straw, not the weight — by then the process was already at its ceiling.

### The fix: pyannote's own cap, which the 3.1 config disables

`BaseClustering.__init__` defaults `max_num_embeddings=1000` and subsamples in
`filter_embeddings()`, clustering that subset and labelling everything else
through `assign_embeddings()`. The pretrained `speaker-diarization-3.1` pipeline
instantiates with **`max_num_embeddings = inf`**, so the cap never fires.

`stages/diarize.py` now sets it to 1000. Above the cap pyannote picks the
subset with an unseeded `random.shuffle()`, which made Stage 2 vary run to run
(four runs of a 10-minute excerpt: 272, 272, 283, 270 segments), so pyannote's
clustering is given its own seeded generator (`PIPELINE_SEED`, §5). Measured on
the 2h43m file with `num_speakers=2`:

| cap | segments | speaker split | peak |
|---|---|---|---|
| `inf` | 3527 | **1278 s / 6213 s** | 7656 MB |
| 5000 | 3389 | 3630 s / 3861 s | 5689 MB |
| 1000 | 3386 | 3626 s / 3864 s | 5671 MB |

This buys output quality as well as memory: uncapped splits a two-person
conversation 17/83, which is the label-collapse failure. Caps of 1000 and 5000
agree on **99.96%** of frames (best label permutation, 0.1 s resolution), so the
smaller one costs nothing. In auto-detect mode (no `num_speakers`) uncapped found
**11 speakers** on the same two-person recording; capped found 3.

### Second fix: stop holding the audio in memory

pyannote now receives a **file path**, and the MFCC re-identification pass reads
each segment from the clean WAV instead of copying a resident waveform. Together
these removed ~900 MB on the 2h43m file. See CLAUDE.md, "Audio input to
pyannote" — the `torchcodec` rationale for the in-memory dict was mistaken.

### Result

Three runs before the audio change and three after, `num_speakers=2`:

| | peak | outcome |
|---|---|---|
| before any fix | — | MemoryError in `linkage`, 3 of 3 |
| clustering cap only | 6597 MB | completes, 3 of 3 |
| cap + path + no MFCC copy | **5670 MB** | completes, 3 of 3 |

One of those runs started at 0.81 GB `AvailPhys`, inside the range where it
previously failed. Output is equivalent, not merely similar: frame agreement
across the audio change is 99.88-99.94%, against 99.92-99.97% between repeat runs
of the *same* build — the residual is pyannote's own run-to-run nondeterminism.

### Third reduction: batch size 16 (2026-12-24)

The 3.1 config runs both models at batch size 32, which made torch reserve
2.97 GB of GPU memory, and on Windows that reservation counts against process
commit. `DIARIZATION_BATCH_SIZE` (default 16) took peak commit on the reference
files from 5.53 to 3.97 GB with identical segments and no loss of speed. The
figures above this section were all measured at 32. Full table: LEARNINGS.md §24.

### Remaining safety net: the memory preflight

`_check_memory_headroom()` runs before Stage 2 and fails immediately with a clear
message rather than letting a shortfall surface ten minutes into a run.

Two things about it are easy to get wrong, and both were, before measurement:

- **It checks `ullAvailPageFile`, not `ullAvailPhys`.** A `MemoryError` on
  Windows is a failed *commit*. This box routinely sits at ~1 GB `AvailPhys` with
  ~8 GB of commit headroom, and the three runs that succeeded started at 0.81,
  1.24 and 1.40 GB `AvailPhys`. Gating on `AvailPhys` rejects runs that work.
- **It subtracts what the process has already committed.** The budget is a peak
  *total*; by the time Stage 2 starts, torch, the CUDA context and Stage 1's
  leftovers are already committed. Comparing the whole peak against headroom
  rejected the 2h43m file that completes 3 out of 3.

The budget is a base that follows the batch size, **plus 100 MB per hour of
audio**. The base is the measured peak plus about 3%:

| batch size | measured peak | base used |
|---|---|---|
| 4 | 2884 MB | 2950 MB |
| 8 | 3186 MB | 3250 MB |
| 16 | 3976 MB | 4100 MB |
| 32 | 5534 MB | 5700 MB |

A size between two rows takes the next one up; above 32 it takes the 32 row,
which has not been measured there. The per-hour term was fitted at batch 32
(5404 MB at 2 minutes, 5670 MB at 2h43m; before the audio change the same fit
gave 443 MB/hour). It holds at batch 16: a 4h24m recording peaked at **4305 MB
against a budget of 4541 MB**, about 75-80 MB per hour above the short files.
Recalibrate these constants if Stage 2's memory profile changes again.

**It does not hold at batch 4.** Segmentation loads the whole recording, so its
own peak grows by about 250 MB per hour; at 16 and 32 the higher embedding peak
hides this. Runs on the 4h24m file stopped 60 batches into embeddings had
already reached **3536 MB at batch 4 (budget 3391 MB)**, so the preflight asks
for at least 145 MB too little there, and 3650 MB at batch 8 (budget 3691 MB,
full run not measured). Left as is: the default is unaffected, and the cost is
the old failure (a `MemoryError` mid-run) in a narrow band of free commit.

### Whole-job memory at batch 16

A whole job peaks higher than Stage 2, in Stage 3. Measured through the API
server:

| file | whole-job peak commit | set by |
|---|---|---|
| 2 minutes, with a Stage 5 report | 4.71 GB (4824 MB) | Stage 3 |
| 28 minutes, without one | 4.78 GB (4897 MB) | Stage 3 |

Stages 1–2 on the 28-minute file peaked at 3.97 GB (4064 MB). **The preflight
only covers Stage 2.** It asks for about 4.0 GB, so a job can pass it and still
run short in Stage 3. `start_server.ps1` says a job peaks at ~4.8 GB and still
warns below 6 GB of commit, a floor that dates from batch size 32. No whole job
longer than 28 minutes has been measured.

### Regression run on a real recording (2026-12-30)

A 28-minute recording, first processed at batch size 32, was run again through
the API server at 16. That batch-32 transcript has since been replaced as the
reference for this recording (§5).

- All 380 transcript segments had identical start, end and speaker. The raw
  Stage 2 output of the batch-32 run was not saved, so it could not be compared.
- 375 of the 380 were identical in text too. The other 5 are small wording
  changes in low-confidence clips (0.27–0.41 against a 0.51 average; four under
  1 s, one of 3 s). The clean WAV was byte-identical and the segment times were
  the same.
- The whole run took 19:48 against 15:12, **30% slower**, on a machine with very
  little free RAM (medians of 56–101 MB available per stage). Stage 1, which
  does not use the batch size, was 2.6x slower too (56 s against 21 s).

The A/B that followed: Stage 2 alone on the same WAV, one process per run, in
the order shown.

| run | batch | segmentation | embeddings | total | peak commit | available RAM at start / min / median | segments |
|---|---|---|---|---|---|---|---|
| 1 | 32 | 6.9 s | 103.6 s | 126.7 s | 5555 MB | 783 / 707 / 862 MB | 528 |
| 2 | 16 | 8.0 s | 106.6 s | 129.2 s | 4017 MB | 1347 / 698 / 884 MB | 528 |
| 3 | 32 | 6.3 s | 104.8 s | 131.3 s | 5555 MB | 1510 / 621 / 794 MB | 528 |
| 4 | 16 | 7.5 s | 107.6 s | 129.1 s | 4018 MB | 1462 / 410 / 834 MB | 528 |

**Conclusion:** the batch size is not what made the regression run slow.

- All four runs gave identical segments.
- Batch 16 was about 4 s (3.7%) slower in segmentation plus embeddings (medians
  114.9 s against 110.8 s). Totals were level (129.2 s against 129.0 s), because
  model load varied from 6 to 12 s. Two runs per size.
- The regression run lost 276 s overall, and its Stage 2 took 183 s against
  about 129 s here at the same batch size. Low RAM is the likely cause, but it
  was not tested on its own, and neither was the batch size under that pressure.
- Run 1 started with about half the available RAM of the others and was not
  slower; the medians during the runs were similar.

The 528 here against 530 raw segments in the server run is §5.

### When the preflight fails: "not enough memory for Stage 2"

The error carries numbers and advice only: the estimate, the system commit limit
and the free commit it compared against, then a line pointing to the server
window. It reaches the browser (the WebSocket `error` message, `/status`,
`/reconnect`), so it names no programs. The five apps
holding the most commit are printed to the **server window** (and the `-LogFile`
log) just before it, processes grouped by image name, this process excluded, as
in `msedge: 2.6 GB (22 processes)`. The API server also logs
`[job ...] Commit headroom: free X of Y GB; Stage 2 estimate ...` at the start
of every pipeline job.
What to close and how to set a fixed page file: README, "Troubleshooting".

- **Keep names out of the error.**
  `tests/test_api.py::test_preflight_app_names_stay_on_the_server` fails if one
  reaches the job dict, a WebSocket message, `/status`, `/reconnect` or the job
  folder.
- **The list comes from `NtQuerySystemInformation`**, not `OpenProcess` per PID,
  which is refused for services and protected processes without elevation. It
  matched `Get-Process`, the antivirus included (2026-12-23). psutil is not a
  dependency.
- **Grouped because single processes under-report.** On 2026-12-23 the largest
  VS Code process was 690 MB and Edge was not in the top five processes, while VS
  Code held 3.0 GB over 18 processes and Edge 2.6 GB over 22.
- **The apps do not add up to the total.** 20.9 GB of private bytes against
  27.1 GB committed; the rest belongs to no process.
- **A system-managed page file can already be large** (23.0 GB was allocated here
  before it was fixed at 40 GB), so a smaller fixed size would lower the limit.

### Still true, and still not fixed

Stage 2 is **not streaming**. `Inference.__call__` loads the whole signal once for
the segmentation pass regardless of input form; only the embedding crops avoid
residency. The ceiling is higher, not removed.

### Do not be misled by CUDA OOM errors here

The same failure sometimes surfaces as a CUDA error instead:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 158.00 MiB.
GPU 0 has a total capacity of 4.00 GiB of which 2.98 GiB is free.
Of the allocated memory 215.13 MiB is allocated by PyTorch, and 12.87 MiB
is reserved by PyTorch but unallocated.
```

**That is not a VRAM capacity or fragmentation problem** — 158 MiB requested
against 2.98 GiB free with only 215 MiB allocated. On Windows WDDM a CUDA
allocation must be backed by host memory, so host RAM pressure makes the driver
fail and PyTorch reports it as a CUDA OOM. Measured directly by allocating
128 MiB CUDA blocks in a loop until failure:

| Host condition | Allocated on GPU before failure | GPU still free | Result |
|---|---|---|---|
| no pressure (`AvailPhys` 1.02 GB) | **3.75 GiB** | 0 MiB | no error — hit the test's own cap |
| under a balloon (`AvailPhys` 0.22 GB) | 1.75 GiB | **1.47 GiB** | `CUDA out of memory` |

Every Stage 2 OOM observed so far happened while `AvailPhys` was 0.22-1.2 GB.
Same family as the `WinError 1455` note in CLAUDE.md.

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is **not an option here**:
torch 2.5.1 on Windows ignores it and warns `expandable_segments not supported
on this platform` (checked 2026-10-14). It would not have helped anyway — it
addresses fragmentation of reserved-but-unallocated blocks, and at 215 MiB
allocated there is nothing to defragment.

---

## 2. Whisper stays on the GPU between API jobs — FIXED

**Status:** fixed 2026-10-14. `api.py` frees the model after every pipeline job
(`_release_whisper()` → `transcribe.release_model()`), on by default and
switched off with `RELEASE_WHISPER_AFTER_JOB=0`. The history below is kept
because the reason the model was held is a crash that could not be reproduced,
and it may come back.

### If it goes wrong — the signature

Each release prints two lines:

```
[job <id>] Releasing Whisper model...
[job <id>] Whisper model released; VRAM free 3.16 of 4.00 GB
```

**If the server log ends on `Releasing Whisper model...` with no `released`
line (and no uvicorn shutdown lines) after it, the March 2026 teardown crash is
back.** That job's files are already written and its `complete` (or `error`)
message already sent, so its results are safe; the server process is gone.
Set `RELEASE_WHISPER_AFTER_JOB=0` in `.env` and restart — that restores holding
the model until exit — then check whether `ctranslate2` / `faster-whisper` /
torch / the NVIDIA driver changed. A Python-level failure is not this: it is
caught and logged as `Whisper model release failed (ignored): ...` and the
server carries on.

### Why the model used to be held

On 2026-03-26 (CLI, torch 2.1.0+cu121, ctranslate2 not pinned and its version
not recorded) a `del model` at the end of `transcribe.run()` — main thread,
mid-process, right after transcription — ended the process silently: a debug
print placed after the `del` never appeared (commits `abd327a`, `26a9095`). No
error text or exit code was recorded. The diagnosis at the time was that
ctranslate2's `__del__` calls `exit()`; that was never confirmed. The fix was
to keep the model in the module global `_active_model` until process exit.

### Could not reproduce on the current stack (2026-10-14)

Tested on **ctranslate2 4.8.2, faster-whisper 1.2.1, torch 2.5.1+cu124**,
NVIDIA driver 581.15, GTX 1650, Python 3.12, `medium` / `int8_float16`, with a
torch CUDA context live as Stage 2 leaves it, using the real `transcribe.run()`
on the 2-minute file. Each scenario in its own process; **none crashed** (exit 0
every time, no `Exception ignored` lines):

| Scenario | Result |
|---|---|
| Free mid-process, main thread (the March condition) | ~0.95 GB returned, torch still usable |
| Free mid-process, from the worker thread | same |
| Load, transcribe, free — three times in one process | 3.16–3.17 GB free after each |
| Drop the global while another thread is transcribing | freed when that thread finishes |
| `unload_model()` while another thread is transcribing | no error |
| Hold until interpreter exit (the old code) | clean exit |

The likely explanation is a fix in ctranslate2 or the change away from the
torch 2.1/cu121 libraries, but that is unproven — the old stack was not
reinstalled. That is why `ctranslate2==4.8.2` and `faster-whisper==1.2.1` are
now pinned in `requirements.txt`.

### Options compared (harness, 3 consecutive jobs on the 2-minute file)

| | Free VRAM at job start 1/2/3 | Embeddings jobs 2/3 | Stage 3 total | Commit at end |
|---|---|---|---|---|
| Hold until exit (old) | 3.22 / 2.23 / 1.63 GB | 23.2 s / 55.1 s | ~60 s | 4.48 GB |
| **A: free after the job completes (chosen)** | 3.22 / 3.16 / 3.16 GB | 6.9 s / 7.0 s | ~61 s | 2.95 GB |
| B: Stage 3 in a child process | 3.22 / 3.17 / 3.17 GB | 7.1 s / 6.9 s | ~69 s | 2.51 GB |
| C: free at the next job's Stage 2 | 3.22 / 2.23 / 2.22 GB (3.16 after the free) | 7.0 s / 7.0 s | ~61 s | 3.90 GB |

The model was already rebuilt every job (6–8 s), so A adds no reload cost; the
free takes ~0.3 s. B costs ~8 s a job for process start-up. C keeps ~1 GB of
VRAM and ~1 GB of commit held while the server is idle. Transcript text was
identical in every run.

### Verified through the real API (2026-10-14)

A throwaway `--port 0` server, five jobs back to back over HTTP
(`[job …] Memory at job start/end` lines):

| Job | File | Free VRAM start → end | Commit start → end | Embeddings |
|---|---|---|---|---|
| 1 | 2-minute | 3.22 → 3.16 GB | 1.68 → 2.95 GB | 0:07 |
| 2 | 2-minute | 3.16 → 3.16 GB | 2.95 → 2.97 GB | 0:07 |
| 3 | 10-minute excerpt | 3.16 → 3.15 GB | 2.97 → 2.98 GB | 0:35 |
| 4 | 2-minute, Stage 3 forced to raise after model load | 3.15 → 3.15 GB | 2.98 → 2.98 GB | 0:07 |
| 5 | 2-minute | 3.15 → 3.14 GB | 2.98 → 2.99 GB | 0:07 |

Job 3's 0:35 matches a fresh server's 0:36–0:37 on the same excerpt. Job 4
ended in `error`, still printed both release lines, and the server accepted
and completed job 5. The same file run twice on `main` (old code) gave
3.22 → 2.23 → 1.63 GB and embeddings 0:07 → 0:23. Transcripts from the new
code were identical to the old code's in text, timestamps and speakers; the
only difference, one `confidence` value off by 0.006, also appears between the
old code's own job 1 and job 2 (GPU run-to-run noise).

### Original measurement (before the fix)

Measured 2026-10-14 with two back-to-back jobs on the 2-minute file in one
server process (`[job …] Memory at job start/end` lines):

| | free VRAM | torch reserved | process commit |
|---|---|---|---|
| job 1 start | 3.22 GB | 0.00 GB | 1.68 GB |
| job 1 end = job 2 start | 2.23 GB | 0.02 GB | 3.90 GB |
| job 2 end | 1.63 GB | 0.02 GB | 4.51 GB |

- Job 2's Stage 2 starts with ~1 GB less VRAM. Torch's own cache is back to
  zero, so the difference is held outside torch — the resident Whisper model.
- Job 2 loses another ~0.6 GB. Its new WhisperModel is constructed while
  `_active_model` still holds job 1's, so both are briefly resident; reassigning
  the global then frees job 1's model mid-process — the case the global exists
  to avoid. It did not crash in this test. Why the 0.6 GB is not returned is
  unconfirmed (ctranslate2's own caching allocator is the likely holder).
- Process commit grew 2.2 GB over job 1 (mostly one-time CUDA/library
  initialisation) and 0.6 GB over job 2. A third job (harness, above) showed it
  levels off at ~4.5 GB: a plateau, not a per-job leak. With the release it
  levels off at ~2.95 GB.

## 3. Stage 2 silently skipped speaker re-identification under a non-UTF-8 stdout — FIXED

**Status:** fixed 2026-10-14 — the line now prints `>=`, which every
encoding can carry. Before that, `_reidentify_speakers()` in
[`stages/diarize.py`](stages/diarize.py) prints `≥` in its "Extracting MFCC
features" line. When stdout is piped or redirected without UTF-8, Python on this
machine encodes it as cp1252, the print raises `UnicodeEncodeError`, and
`run()` catches that as an ordinary re-identification failure:

```
[Stage 2] Speaker re-identification failed ('charmap' codec can't encode character '≥' ...) — using pyannote labels as-is
```

Speaker labels then come straight from pyannote, so **the output changes**
(verified 2026-10-14 on the 2-minute file: piped and UTF-8 runs produce
different segments). `api.py` and `main.py` reconfigure stdout/stderr to UTF-8
at startup and are not affected; any other runner that imports the stages with a
redirected stdout was. The UTF-8 reconfiguration stays in both entry points:
other output (em dashes, tqdm bars) still benefits from it. Any re-identification
failure that remains is now reported rather than silent — see the
`on_reidentification` callback in `stages/diarize.py`, the outcome and warning
text in `stages/reid_outcome.py`, and the `warnings` field in the API.

## 4. Stage 2 slow and out of memory because of `PYTORCH_CUDA_ALLOC_CONF` — FIXED

**Status:** fixed 2026-10-14 by removing the setting. On this box Stage 2 could
sit silent for 30+ minutes, with nvidia-smi showing the GPU at 3.8 of 4 GB and
Task Manager showing ~2.6 GB of shared GPU memory in use.

### Cause

`api.py` set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` at import time
(commit `660bb11`, 2026-05-09, "to reduce fragmentation"). That stops torch's
caching allocator from splitting cached blocks over 128 MB. A probe that frees a
512 MB block and then asks for 200 MB ends with 514 MB reserved when the
variable is unset, and 714 MB reserved with the setting. pyannote's embedding
pass repeats that pattern on every batch, so the reservation grew past the 4 GB
card and WDDM spilled the rest into shared system memory over PCIe.

A second copy, re-applied after the Stage 2 cleanup, was a no-op: torch reads
the variable once when the allocator initialises (`memory_stats()["max_split_size"]`
stays -1 when it is set later).

### Evidence

1.72 h file (`cfb1b759…` input), `num_speakers=2`, each setting in its own
process, 2026-10-14:

| Setting | Stage 2 phases | Reserved at clustering start | Peak shared GPU memory | Whisper load | Total (Stages 1-3) |
|---|---|---|---|---|---|
| **unset** | load 0:06, segmentation 0:21, embeddings 6:19, clustering 0:01, re-id 0:15 = **7:05** | 2.90 GB (0.29 GB free) | 82 MB (baseline, no spill) | OK, 10.4 s | **52:18** |
| `max_split_size_mb:128`, attempt 1 | crashed ~1 min into embeddings: `LibsndfileError … Format not recognised` | 1.80 GB at embeddings start | 1012 MB | not reached | — |
| `max_split_size_mb:128`, attempt 2 | crashed ~1 min into embeddings: `RuntimeError: CUDA error: out of memory` | 1.80 GB at embeddings start | 1334 MB | not reached | — |
| `max_split_size_mb:512` | 7:05 | 3.25 GB (0.00 GB free) | 82 MB | OK, 12.4 s | Stage 2 + load only |
| `garbage_collection_threshold:0.8` | 7:05 | 2.90 GB | 82 MB | OK, 9.7 s | Stage 2 + load only |

2-minute file (`output/01_Test_File_clean.wav`), Stage 2 only:

| Setting | Embeddings | Reserved at clustering start |
|---|---|---|
| unset | 0:07 | 2.90 GB |
| `max_split_size_mb:128` | 1:19 | 5.49 GB |
| `max_split_size_mb:512` | 0:08 | 3.25 GB |
| `garbage_collection_threshold:0.8` | 0:07 | 2.90 GB |

Segments are byte-identical under all four settings: the setting changed speed,
never output.

**The failure is intermittent; the slowdown is not.** The production job on
this same file (`cfb1b759…`, 2026-10-14) completed with the old setting, taking
about 2 hours from upload to transcript. The same stages took 52 minutes
without it. Under the setting, whether Stage 2 completes depends on how much
host RAM is free when it spills. The first attempt's file-read error is
probably the same pressure surfacing differently: a 20,000-open loop on that
WAV afterwards found nothing wrong with it. That link is inferred, not proven.

### Not options here

- `expandable_segments:True` is unsupported on Windows (see issue 1).
- `max_split_size_mb:512` buys nothing over unset and ends with 0.00 GB free.
- The cleanup between Stage 2 and Stage 3 (`synchronize` + `empty_cache` +
  `gc.collect` + `empty_cache` + `sleep(3)`) is what frees VRAM for Whisper: the
  reservation falls from 2.90 GB to 0.02 GB, leaving 3.17 GB free before the
  load. Keep it.

---

## 5. Stage 2 was not repeatable under the API server on longer files — FIXED

**Status:** fixed 2026-12-30, the day it was found.

`diarize.py` seeded `random` around the pyannote call so that the clustering
subsample (above 1000 embeddings) would be the same every run. That seeded the
process-wide generator, and uvicorn draws from the same one: each WebSocket
keepalive ping calls `random.getrandbits(32)`
(`websockets_sansio_impl.py`, every 20 s per open connection, uvicorn 0.53.0)
from the event-loop thread while Stage 2 runs in the worker thread. Pings that
landed between the seed and pyannote's `shuffle()` changed which embeddings were
clustered, and so the segments. How many landed depended on how long
segmentation and embeddings took and how many clients were connected. A test
server set to ping every 2 s, to stress this, got 283 segments from the old code
on a 10-minute file with 28 pings during Stage 2, then 272 with 66, in one
process. The CLI and files under the cap were not affected.

### The fix

- `diarize.py` replaces the `random` reference inside
  `pyannote.audio.pipelines.clustering` with a private
  `random.Random(PIPELINE_SEED)` after each pipeline load. The server's other
  threads cannot draw from it, and the global generator is no longer touched.
  `shuffle()` is the only thing that module uses from `random`;
  `tests/test_seeds.py` fails if a pyannote upgrade stops using it that way.
- Stage 3 had a second, smaller source: Whisper's temperature-fallback retries
  sample at random. `transcribe.py` now calls
  `ctranslate2.set_random_seed(PIPELINE_SEED)` before each model load. With
  Stage 2 fixed and without this, each repeat still differed in one
  low-confidence segment (confidence 0.34 and 0.38).

### Checked

Stages 2–3 from the same clean WAV, accurate mode, 2 speakers, through the API
server on one machine. The test server pinged every 2 s instead of the default
20, and repeats had different ping counts:

| file | Stage 2 segments | transcript segments | repeats |
|---|---|---|---|
| 2 minutes | 37 | 30 | identical, in the same server process and a fresh one |
| 10 minutes | 283 | 175 | identical, in the same server process and a fresh one |
| 28 minutes | 528 | 386 | identical, in two server processes, 62 and 198 pings |

Identical means every segment's start, end and speaker, and the transcript's
text and confidence. Stage 2 also matches what the old code gave standalone on
all three files, so CLI speaker segments do not change. Server results on files
over the cap change once and then stay the same. Not tested: fast mode, an
automatic speaker count, another GPU or other library versions.

### What the pings did to a real recording

Measured on the 28-minute recording, batch 16, 2 speakers, before the fix. Segmentation and
embeddings ran once; only the clustering was replayed, with extra
`random.getrandbits(32)` calls after the seed:

| extra draws | segments | of the 380 transcript segments from the batch-32 server run, start and end found |
|---|---|---|
| 0–1 | 528 | 352 |
| 2–4 | 535 | 369 |
| 5, 7, 8 | 530 | 380 |
| 6 | 533 | 372 |
| 9 | 526 | 354 |
| 10 | 532 | 353 |

Standalone runs gave 528 all four times. The batch-16 server run logged 530 and
matched all 380 segments of the batch-32 one, so both very likely landed on draw
counts that give the same result. That is inferred from the code and the replay;
the pings were not counted in either of those two runs.

---

## 6. A refused or empty Stage 5 result could be saved as a report — FIXED

Found by reading the code on 2026-12-30, not seen in a real job. `_call_claude_model` ignored
`stop_reason == "refusal"` and returned whatever text there was, so a refusal saved a report
with a header and an empty or partial body, and the job said it succeeded. Gemini returns
`response.text = None` when blocked, which became the literal text "None" inside a chunked
report's parts.

Now such a result is retried once on `claude-haiku-5-5`, and if that fails the job completes
with the transcript, no report and the reason in `warnings` (CLAUDE.md, Stage 5). Tested with
mocked SDK responses only: no real refusal has been triggered. The section check was run over
the 53 reports on disk and rejected none of them; none was a `work_interview` or
`user_interview` report.

An API error that moves Stage 5 to its fallback model is reported too (PR #63): when the fallback
writes the report, "Report model X failed (reason); fell back to Y." goes to `warnings` and the
report header. The web page (job-joseph PR #12) shows a "Report not generated" notice with the
server's reason, in both modes, and a separate notice when the report came from a fallback model
or a second attempt. Neither is filed under the speaker-label warning.

### What is still not covered

- **After a server restart the reason is gone.** `report_error` and the warning live in the
  job dict. A recovered job shows no warning, and a report-from-json job that reused a call's
  folder shows that call's earlier report.
- **The section check reads headings.** A report written entirely in another language, or a
  synthesis that renamed every heading, is treated as declined. A refusal that uses one of
  the section names as a heading passes. A prompt without the words "following sections" is
  not checked.
- **Other Stage 5 errors still fail the job.** An API error on both models, or truncation,
  sends `error` over the WebSocket without the transcript (it is on disk and downloadable).
  In a full run the web page then gets the transcript from `/reconnect` and shows it with the
  error as the reason.

---

## Tooling caveat — `squeeze.py` cannot pressure-test GPU stages

The memory balloon used for the Stage 1 measurements allocates and touches
128 MB blocks until `GlobalMemoryStatusEx().ullAvailPageFile` reaches a target,
then runs the pipeline as a subprocess under it.

**It constrains `AvailPageFile`, not `AvailPhys`.** Squeezing to 3.0 GB
AvailPageFile leaves only ~0.22 GB of AvailPhys on this machine. That is a valid
— indeed harsh — test for CPU-only work like Stage 1, which is why the Stage 1
numbers below are trustworthy.

**It is not valid for Stage 2 or Stage 3.** At that little physical RAM the CUDA
driver cannot get the host memory it needs to back device allocations, so GPU
stages fail on driver backing rather than on anything the pipeline controls.
A "Stage 2 fails at 3.0 GB" result from this tool says nothing about Stage 2.

Do not re-run that test expecting a meaningful answer. To pressure-test a GPU
stage, constrain `ullAvailPhys` directly and keep enough physical headroom for
the driver, or test on a machine with more RAM.

---

## Resolved

> **What the Stage 1 and Stage 3 entries below actually bought — corrected.**
> Each of them is accurate about its own stage, and each was worth doing: Stage 1
> genuinely could not process long files before, and Stage 3's `_WavReader`
> genuinely decides the run at 3.0 GB. But they were also read at the time as
> progress *towards* fixing Stage 2, on the assumption that audio residency was
> the thing starving it. It was not. Stage 2's ceiling was an O(N²) clustering
> matrix (see issue 1), which no amount of audio streaming would have touched —
> the float64 fix below moved the failure point later and was credited with more
> than it delivered. Treat "peak memory is now flat with respect to recording
> length" as a per-stage claim, never a whole-pipeline one.

### Stage 2 read the clean WAV as float64 (fixed)

[`stages/diarize.py`](stages/diarize.py) called `sf.read(clean_wav_path)` and
took `soundfile`'s float64 default on a 16-bit file. On the 2h43m reference
recording that was a 1.16 GiB array, and because the next line is
`torch.from_numpy(data).float()`, it also forced a second full-length copy just
to narrow back to float32. Together with `_reidentify_speakers()`'s own
`audio_np` copy, three full-length arrays were live at once — roughly 2.5 GB.
An end-to-end run at 2.1 GB free RAM cleared Stage 1 and then died here with
`numpy ... Unable to allocate 1.16 GiB for an array with shape (156094464,) and
data type float64`.

Fixed by passing `dtype="float32"`. Every sample in a 16-bit WAV is
`int16 / 2**15` and exactly representable in float32, so the values are
identical — this is a smaller copy of the same numbers, not a new rounding
step. Verified: the waveform tensor pyannote actually receives is bit-identical
(`torch.equal` true, max abs diff 0.0), and a full Stage 2 run before and after
produced byte-identical segment output (37 segments on `01_Test_File_clean.wav`).

The array halves from 1.16 GiB to 595 MB and one full-length copy disappears.
On the 2h43m file this moved Stage 2's failure point from `sf.read` at the very
start through to `get_embeddings` near the end — a real improvement, though not
enough to complete on a 7.42 GB machine (see issue 1, since fixed).

**Superseded.** This entry used to close by saying the waveform is handed to
pyannote in memory *on purpose*, to avoid a `torchcodec` dependency. Both halves
of that turned out to be wrong: pyannote 3.4.0 reads through torchaudio's
soundfile backend and never needed torchcodec, and the code now passes a file
path, with the MFCC pass reading segments from disk. The `float32` change below
still stands on its own — it is a smaller, bit-identical array either way — but
it did **not** move Stage 2's failure point for the reason claimed here. The
binding constraint was the clustering matrix (issue 1), which this never touched.

### `pydub` removed from the dependency list (fixed)

Nothing imported `pydub` any more: Stage 1 stopped using it when decoding moved
to a direct ffmpeg pass, and Stage 3 stopped when the clean WAV moved behind
`_WavReader`. It has been dropped from `requirements.txt`, and CLAUDE.md and
README.md no longer name it. The remaining mentions in `preprocess.py` and
`transcribe.py` are comments recording which pydub behaviour each replacement
reproduces — keep those.

### Stage 3 loaded the entire clean WAV into memory (fixed)

[`stages/transcribe.py`](stages/transcribe.py) used to do
`audio = AudioSegment.from_wav(clean_wav_path)` and slice that object per
diarization segment, holding the full PCM payload plus a read copy for the whole
stage. Replaced with `_WavReader`, which keeps the file open via
`soundfile.SoundFile` and reads only the frames each segment needs.

Measured on `output/03_Lunch_with_Rachita_clean.wav` (2h43m, 298 MB on disk,
2490 segments read):

| | before | after |
|---|---|---|
| audio buffer alone, peak private | +598 MB | **+25 MB** |
| audio buffer alone, peak working set | 597 MB | **57 MB** |
| whole stage with Whisper loaded, peak private | 3754 MB | **3455 MB** |
| whole stage with Whisper loaded, peak working set | 1553 MB | **1043 MB** |

The +598 MB matches the "roughly 2x file size" estimate this entry originally
carried. Stage 3's audio cost is now flat with respect to recording length
instead of growing at ~230 MB per hour of audio.

Under the memory balloon, that 300 MB decides the run at 3.0 GB free:

| Free RAM | before | after |
|---|---|---|
| 3.5 GB | completes, 309 s, peak 3757 MB | completes, 332 s, peak 3457 MB |
| **3.0 GB** | **fails** — `mkl_malloc: failed to allocate memory` | **completes, 330 s, peak 3457 MB** |
| 2.1 GB | fails at `WhisperModel()` load | fails at `WhisperModel()` load |

**2.1 GB is below Stage 3's floor in either version**, and always was: both fail
inside `ctranslate2.models.Whisper(...)` before any audio is read. The `medium`
model alone needs roughly 3 GB of host memory, so the audio buffer was never the
binding constraint at that level — it only became one between about 3.0 and
3.5 GB, and on recordings longer than this one it would bind sooner.

**Output is unchanged.** Slice arithmetic mirrors pydub's `__getitem__` exactly —
millisecond bounds clamped to the file duration, truncated to whole frames via
`int(ms * rate / 1000.0)`, short tail reads zero-padded — and `sf.read(dtype="float32")`
divides a PCM_16 sample by 2**15 just as `_audio_segment_to_numpy()` did. Verified
bit-identical (frame range, 500 ms gate decision, and sample values) across all
3102 windows of the 2h43m file plus 89 synthetic windows each on four other WAVs,
including zero-length, sub-500 ms, EOF-overrun and awkward-frame-count cases.

**Small wording diffs in low-confidence segments** were normal between runs
until 2026-12-30: three consecutive runs of the *unmodified* old code on the
same 1.4 s window produced three different texts ("Okay. I'm through." / "I'm
through." / "I'm through. I'm through. But.", confidence 0.27-0.36). That was
very likely Whisper's temperature-fallback sampling, now seeded (§5): repeat
runs of the same input matched in every check since. Still expect such diffs
when the code or the segments differ, and when comparing with a transcript made
before the seed.

**One deliberate behaviour difference**, confined to `--skip-preprocess` with a
WAV that did not come from Stage 1: if the input is not 16 kHz, `_WavReader`
resamples with `librosa` where pydub used `audioop.ratecv`. librosa's
band-limited sinc resampler is the better one but is not bit-identical, and
segment lengths can differ by a frame. Anything produced by Stage 1 is already
mono 16 kHz and never takes this path.

### Stage 1 peak memory (fixed — recorded for reference)

Stage 1 used to raise `MemoryError` on 1 hr+ recordings. Two rounds of work
removed every full-length allocation:

1. `AudioSegment.from_file()` buffered the entire decoded PCM stream and copied
   it several times *before* any downsampling. Replaced with a single streaming
   ffmpeg pass that decodes straight to mono/16 kHz/`pcm_s16le` on disk.
2. The peak then relocated to two full-length float32 arrays — the `sf.read()`
   input array and the `np.empty(total)` accumulator in the noise-reduction
   helper — plus `_from_numpy()`'s several full-length temporaries. Replaced by
   streaming chunk-by-chunk from an open `sf.SoundFile` reader to an open
   `sf.SoundFile` writer, with loudness normalization applied as a second
   block-wise pass over the output file.

Measured on `input/03_Lunch_with_Rachita.m4a` (2h43m, 48 kHz mono AAC):

| Free RAM | Original | Decode fix only | Fully streaming |
|---|---|---|---|
| 5.2 GB | completes, 386 s, peak 4077 MB | completes, 210 s, peak 3513 MB | completes, ~124 s, peak 1587 MB |
| 3.0 GB | not measured | `MemoryError` after 187 s | completes |
| 2.1 GB | `MemoryError` after 30 s | `MemoryError` | **completes, peak 1587 MB / 576 MB working set** |
| 1.2 GB | — | — | fails importing torch's CUDA DLLs (WinError 1455), not on audio |

Peak memory is now flat with respect to recording length and is dominated by
library imports (~1390 MB of numpy/scipy/torch/noisereduce) rather than by
audio. Output is unchanged to within 1 LSB of 32767 (≈ −90 dBFS), the residue
of `np.rint` rounding replacing audioop's truncation.

**Do not** reintroduce `pydub` into `stages/preprocess.py`. Stage 1 no longer
imports it; `normalize()` is reproduced in `_normalize_in_place()`, which
matches `pydub.effects.normalize`'s 0.1 dB headroom default exactly.

**Reproducing the pressure test:** allocate and touch 128 MB blocks until
`GlobalMemoryStatusEx().ullAvailPageFile` reaches the target, then run the
pipeline as a subprocess under that balloon.

The balloon touches every page to force residency, so it is harsher than natural
memory contention — which is what makes these Stage 1 numbers meaningful. See
"Tooling caveat" above before using the same approach on Stage 2 or Stage 3: it
does not work for GPU stages.
