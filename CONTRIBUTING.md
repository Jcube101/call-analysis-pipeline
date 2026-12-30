# Contributing to Call Analysis Pipeline

The pipeline handles recordings of real conversations and uses private API keys. Favor privacy and small changes that are easy to verify.

## Before you begin

| File | What it holds |
|------|---------------|
| [README.md](README.md) | Setup, running the CLI and API server, troubleshooting, known limitations |
| [CLAUDE.md](CLAUDE.md) | Code conventions and invariants. Read the relevant section before changing code |
| [SPEC.md](SPEC.md) | Technical specification |
| [ROADMAP.md](ROADMAP.md) | What is built and what is next |
| [LEARNINGS.md](LEARNINGS.md) | Lessons and the reasoning behind design choices |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | Open problems, and fixed ones with their root causes and measurements |

## Local setup

You need Python (3.12 is what the project is developed on) and `ffmpeg` on your PATH. See [README.md](README.md#setup) for the full instructions.

```bash
git clone https://github.com/Jcube101/call-analysis-pipeline.git
cd call-analysis-pipeline

python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS/Linux

# Order matters: torch first, then numpy, then the rest
pip install torch==2.5.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install "numpy<2.0" --force-reinstall
pip install -r requirements.txt

cp .env.example .env
```

Fill in `.env`. Running the pipeline needs `HUGGINGFACE_TOKEN`, and reports need `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`. The comments in [.env.example](.env.example) explain each setting. **Never commit `.env`.**

The token's account must have accepted the license for both [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0). A missing acceptance or an invalid token stops Stage 2; [README.md](README.md#configure-environment) lists the error for each.

On the Gemini free tier, Google may use prompts and responses to improve its products, and human reviewers may read them ([terms](https://aistudio.google.com/docs/terms)). For recordings with private or sensitive content, use a paid key or a Claude model.

The maintainer's Windows machine uses a global Python 3.12 instead of a venv (see [CLAUDE.md](CLAUDE.md)).

## Tests

```bash
pytest tests/ -v
```

The tests need the installed requirements, but no GPU, model downloads, API keys or running server. There is no CI, so run them before you open a pull request.

Add or update tests when behaviour changes. The model stages (preprocessing, diarization, transcription) are mostly checked by hand with real audio; [CLAUDE.md](CLAUDE.md#tests) lists the exceptions.

## Workflow

1. Check `git status`, then branch from `main`: `feat/<topic>`, `fix/<topic>`, `docs/<topic>` or `chore/<topic>`.
2. Make the change and keep the docs in step.
3. Run the tests and review `git diff`.
4. Commit with a prefixed message, for example `fix: never save an empty report`.
5. Open a pull request: `gh pr create --fill`.
6. The maintainer merges it:

```bash
gh pr merge --squash --delete-branch
git checkout main
git pull
```

## Rules every change must keep

**Secrets**

- All secrets and config come from `.env`. Nothing is hardcoded.
- Never commit `.env`, and never print its values. That includes `settings.__dict__`, which holds the API keys.
- API keys must not reach logs, API responses, job state or output files.

**Ports**

- 8010 is this project's only port, and the live server may be running on it. Never bind it in tests, and never stop that server without asking.
- Never bind another project's port, even if it looks free.
- Test with FastAPI's in-process `TestClient`, as `tests/test_api.py` does. If you need a real server, take a free port assigned by the OS and read it from the `Uvicorn running on` log line:

  ```bash
  uvicorn api:app --host 127.0.0.1 --port 0
  ```

**Private data**

- Never commit recordings, transcripts or reports. `input/` and `output/` are gitignored; keep it that way.
- Leave real conversations out of tests, issues and pull requests.
