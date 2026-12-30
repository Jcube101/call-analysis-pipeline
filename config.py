"""
config.py — loads .env and exposes typed pipeline settings.

All secrets and tuneable parameters live in .env (never hardcoded here).
Import `settings` anywhere in the pipeline to access them.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

from models import DEFAULT_MODEL, provider_for

load_dotenv()

VALID_CONTEXTS = {"friend", "work", "interview", "work_interview", "user_interview", "date", "public_interview"}
VALID_TRANSCRIPTION_MODES = {"fast", "accurate"}
# Used when nothing names a context, and in place of one that is not recognised.
DEFAULT_CONTEXT = "date"
DEFAULT_DIARIZATION_BATCH_SIZE = 16
DEFAULT_PIPELINE_SEED = 0
_MAX_PIPELINE_SEED = 2**32 - 1  # ctranslate2 takes a 32-bit seed and raises above it

# Lines already printed. api.py builds Settings() twice (at import and again when
# the server starts), and one problem should give one log line.
_printed_once: set = set()


def _print_once(line: str) -> None:
    if line not in _printed_once:
        _printed_once.add(line)
        print(line)


def _parse_diarization_batch_size(raw: str) -> int:
    """DIARIZATION_BATCH_SIZE as a whole number of 1 or more, else the default."""
    if not raw.strip():
        _print_once(
            f"[config] DIARIZATION_BATCH_SIZE is not set; using {DEFAULT_DIARIZATION_BATCH_SIZE}."
        )
        return DEFAULT_DIARIZATION_BATCH_SIZE
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        # ascii(): a piped cp1252 stdout cannot encode every character.
        _print_once(
            f"[config] Warning: DIARIZATION_BATCH_SIZE {ascii(raw)} is not a whole "
            f"number of 1 or more; using {DEFAULT_DIARIZATION_BATCH_SIZE}."
        )
        return DEFAULT_DIARIZATION_BATCH_SIZE
    return value


def _parse_pipeline_seed(raw: str) -> int:
    """PIPELINE_SEED as a whole number from 0 to 2**32 - 1, else the default."""
    if not raw.strip():
        return DEFAULT_PIPELINE_SEED
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if not 0 <= value <= _MAX_PIPELINE_SEED:
        _print_once(
            f"[config] Warning: PIPELINE_SEED {ascii(raw)} is not a whole "
            f"number from 0 to {_MAX_PIPELINE_SEED}; using {DEFAULT_PIPELINE_SEED}."
        )
        return DEFAULT_PIPELINE_SEED
    return value


@dataclass
class Settings:
    # Secrets. repr=False because the repr ends up in error messages and test
    # output. It does not cover __dict__, vars() or dataclasses.asdict().
    huggingface_token: str = field(
        default_factory=lambda: os.getenv("HUGGINGFACE_TOKEN", ""), repr=False
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", ""), repr=False
    )
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""), repr=False
    )

    # Conversation metadata
    context: str = field(default_factory=lambda: os.getenv("CONVERSATION_CONTEXT", DEFAULT_CONTEXT))

    # Speaker count — None means let pyannote auto-detect
    num_speakers: Optional[int] = field(default=None)

    # Stage 2 batch size, for both the segmentation and the embedding model.
    # Read from DIARIZATION_BATCH_SIZE; an int once __post_init__ has run.
    # pyannote's config says 32; 16 peaks about 1.5 GB lower at the same speed.
    diarization_batch_size: Optional[int] = field(default=None)

    # Seed for every random step: the subsample Stage 2 clusters on longer files
    # and Whisper's sampled retries. Read from PIPELINE_SEED; an int once
    # __post_init__ has run.
    pipeline_seed: Optional[int] = field(default=None)

    # Whisper model size — "tiny", "base", "small", "medium", "large"
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "medium"))

    # Transcription mode — "fast" (one pass, speaker alignment) or "accurate" (per-segment)
    transcription_mode: str = field(
        default_factory=lambda: os.getenv("TRANSCRIPTION_MODE", "accurate")
    )

    # Whisper language — BCP-47 code passed to faster-whisper (e.g. "en", "fr", "es")
    whisper_language: str = field(
        default_factory=lambda: os.getenv("WHISPER_LANGUAGE", "en")
    )

    # Speaker name mapping — replaces generic "Speaker A/B" labels with real names.
    # Populated from SPEAKER_NAMES env var (comma-separated, e.g. "Alice,Bob")
    # or via --speaker-names CLI flag.  Empty list = use generic labels.
    speaker_names: list = field(default_factory=list)

    # Word-level timestamps — when True, each JSON segment includes a "words"
    # list with per-word start/end times and probabilities.
    # Adds ~10-15% overhead to Whisper transcription calls.
    word_timestamps: bool = field(
        default_factory=lambda: os.getenv("WORD_TIMESTAMPS", "").strip().lower() in ("1", "true", "yes")
    )

    # API server only: free the Whisper model after each job so the next job's
    # Stage 2 gets the VRAM back. On unless set to 0 / false / no / off, which
    # restores holding the model until process exit. See KNOWN-ISSUES.md §2.
    release_whisper_after_job: bool = field(
        default_factory=lambda: os.getenv("RELEASE_WHISPER_AFTER_JOB", "").strip().lower()
        not in ("0", "false", "no", "off")
    )

    def __post_init__(self) -> None:
        # Parse NUM_SPEAKERS from env if not overridden programmatically
        if self.num_speakers is None:
            raw = os.getenv("NUM_SPEAKERS", "").strip()
            if raw.isdigit() and int(raw) > 0:
                self.num_speakers = int(raw)
            # else: leave as None for auto-detection

        if self.diarization_batch_size is None:
            self.diarization_batch_size = _parse_diarization_batch_size(
                os.getenv("DIARIZATION_BATCH_SIZE", "")
            )

        if self.pipeline_seed is None:
            self.pipeline_seed = _parse_pipeline_seed(os.getenv("PIPELINE_SEED", ""))

        # Normalise and validate context
        self.context = self.context.strip().lower()
        if self.context not in VALID_CONTEXTS:
            print(
                f"[config] Warning: CONVERSATION_CONTEXT '{self.context}' is not one of "
                f"{sorted(VALID_CONTEXTS)}. Defaulting to '{DEFAULT_CONTEXT}'."
            )
            self.context = DEFAULT_CONTEXT

        # Normalise and validate transcription_mode
        self.transcription_mode = self.transcription_mode.strip().lower()
        if self.transcription_mode not in VALID_TRANSCRIPTION_MODES:
            print(
                f"[config] Warning: TRANSCRIPTION_MODE '{self.transcription_mode}' is not one of "
                f"{sorted(VALID_TRANSCRIPTION_MODES)}. Defaulting to 'fast'."
            )
            self.transcription_mode = "fast"

        # Parse SPEAKER_NAMES from env if not already set programmatically
        if not self.speaker_names:
            raw_names = os.getenv("SPEAKER_NAMES", "").strip()
            if raw_names:
                self.speaker_names = [n.strip() for n in raw_names.split(",") if n.strip()]

    def override(
        self,
        context: Optional[str] = None,
        num_speakers: Optional[int] = None,
        transcription_mode: Optional[str] = None,
        language: Optional[str] = None,
        speaker_names: Optional[list] = None,
        word_timestamps: Optional[bool] = None,
    ) -> None:
        """Apply CLI overrides on top of .env values."""
        if context is not None:
            self.context = context.strip().lower()
            if self.context not in VALID_CONTEXTS:
                raise ValueError(
                    f"--context must be one of {sorted(VALID_CONTEXTS)}, got '{context}'"
                )
        if num_speakers is not None:
            if num_speakers < 1:
                raise ValueError("--num-speakers must be a positive integer")
            self.num_speakers = num_speakers
        if transcription_mode is not None:
            self.transcription_mode = transcription_mode.strip().lower()
            if self.transcription_mode not in VALID_TRANSCRIPTION_MODES:
                raise ValueError(
                    f"--transcription-mode must be one of "
                    f"{sorted(VALID_TRANSCRIPTION_MODES)}, got '{transcription_mode}'"
                )
        if language is not None:
            self.whisper_language = language.strip().lower()
        if speaker_names is not None:
            self.speaker_names = speaker_names
        if word_timestamps is not None:
            self.word_timestamps = word_timestamps

    def validate_for_diarization(self) -> None:
        """Raise if the HuggingFace token is missing (required for pyannote)."""
        if not self.huggingface_token:
            raise EnvironmentError(
                "HUGGINGFACE_TOKEN is not set in .env.\n"
                "1. Get a token at https://huggingface.co/settings/tokens\n"
                "2. With the same account, accept the model license for both:\n"
                "   https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                "   https://huggingface.co/pyannote/segmentation-3.0\n"
                "3. Add HUGGINGFACE_TOKEN=<your-token> to your .env file"
            )

    def validate_for_report(self, analysis_model: str = DEFAULT_MODEL) -> None:
        """Raise if the API key for the selected model is missing."""
        if provider_for(analysis_model) == "anthropic":
            if not self.anthropic_api_key:
                raise EnvironmentError(
                    "ANTHROPIC_API_KEY is not set in .env.\n"
                    "1. Get a key at https://console.anthropic.com/settings/keys\n"
                    "2. Add ANTHROPIC_API_KEY=<your-key> to your .env file"
                )
        else:
            if not self.gemini_api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY is not set in .env.\n"
                    "1. Get a key at https://aistudio.google.com/app/apikey\n"
                    "2. Add GEMINI_API_KEY=<your-key> to your .env file"
                )


# Singleton — import this object throughout the pipeline
settings = Settings()
