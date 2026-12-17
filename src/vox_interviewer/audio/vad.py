"""Streaming Voice Activity Detection (VAD), adaptive endpointing, barge-in, and PCM helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

TRAILING_INCOMPLETE_WORDS = {
    "and", "or", "but", "so", "because", "since", "while", "with", "without",
    "for", "from", "to", "into", "using", "via", "like", "such", "that",
    "which", "where", "when", "if", "then", "than", "of", "in", "on", "at",
    "by", "as", "um", "uh", "uhh", "umm", "er", "ah", "basically", "actually",
    "well", "maybe", "probably", "should", "would", "could", "will", "can", "must", "might",
}
INCOMPLETE_PHRASE_TAILS = (
    "in front of", "such as", "for example", "let me think", "let's see",
    "i think", "we need to", "we can", "going to", "trying to", "want to",
)
SHORT_COMPLETE_UTTERANCES = {
    "yes", "no", "yeah", "yep", "nope", "okay", "ok", "sure", "correct",
    "right", "exactly", "sounds good", "go ahead", "got it", "understood",
}
WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


class VADEventType(StrEnum):
    """Events emitted frame-by-frame by StreamingVAD."""

    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEECH_ACTIVE = "speech_active"
    BARGE_IN = "barge_in"
    SOFT_ENDPOINT = "soft_endpoint"
    SPEECH_END = "speech_end"


@dataclass
class VADFrameResult:
    """Per-frame VAD classification and timing diagnostics."""

    event: VADEventType
    rms: float
    speech_prob: float
    utterance_pcm: bytes | None = None


def is_utterance_complete(transcript: str) -> tuple[bool, str]:
    """Heuristic syntactic/prosodic completeness check for adaptive endpointing."""
    cleaned = transcript.strip()
    if not cleaned:
        return False, "empty_transcript"

    # Explicit hesitation markers at end (e.g. "um...", "and--")
    lower = cleaned.lower()
    if lower.endswith(("...", "…", "--", ",")):
        return False, "trailing_hesitation_punctuation"

    words = WORD_TOKEN_RE.findall(lower)
    if not words:
        return False, "no_lexical_tokens"

    joined = " ".join(words)
    if joined in SHORT_COMPLETE_UTTERANCES:
        return True, "explicit_short_ack"

    last_word = words[-1]
    if last_word in TRAILING_INCOMPLETE_WORDS:
        return False, f"dangling_token:{last_word}"

    for phrase in INCOMPLETE_PHRASE_TAILS:
        if joined.endswith(phrase):
            return False, f"dangling_phrase:{phrase}"

    if len(words) <= 3 and not cleaned.endswith((".", "?", "!")):
        return False, "short_unterminated_fragment"

    return True, "complete_clause"


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute normalized [0, 1] RMS amplitude of 16-bit signed little-endian PCM audio."""
    if len(pcm_bytes) < 2:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(samples * samples)))


def zero_crossing_rate(pcm_bytes: bytes) -> float:
    """Compute zero-crossing rate [0, 1] to distinguish voiced speech from DC hum/clicks."""
    if len(pcm_bytes) < 4:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    crossings = np.sum(np.abs(np.diff(np.signbit(samples))))
    return float(crossings / max(1, len(samples) - 1))


def synthesize_pcm16_tone(
    duration_ms: int,
    sample_rate: int = 16000,
    freq_hz: float = 220.0,
    amplitude: float = 0.18,
) -> bytes:
    """Generate 16-bit PCM speech-band modulated audio for local playback & pipeline testing."""
    n_samples = int(sample_rate * duration_ms / 1000)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    envelope = 0.45 + 0.55 * np.abs(np.sin(2.0 * np.pi * 4.0 * t))
    wave = amplitude * envelope * (
        0.65 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.35 * np.sin(2.0 * np.pi * (freq_hz * 2.1) * t)
    )
    pcm = np.clip(wave * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def synthesize_pcm16_silence(duration_ms: int, sample_rate: int = 16000) -> bytes:
    """Generate 16-bit PCM silence buffer."""
    n_samples = int(sample_rate * duration_ms / 1000)
    return bytes(n_samples * 2)


class StreamingVAD:
    """Stateful 20ms-frame VAD supporting adaptive endpointing and barge-in hysteresis."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        rms_threshold: float = 0.018,
        barge_in_ms: int = 180,
        endpoint_silence_ms: int = 520,
        adaptive_endpointing: bool = False,
        soft_endpoint_ms: int = 480,
        hard_endpoint_ms: int = 1150,
        pre_roll_frames: int = 3,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.rms_threshold = rms_threshold
        self.barge_in_frames_required = max(1, barge_in_ms // frame_duration_ms)
        self.endpoint_silence_frames = max(2, endpoint_silence_ms // frame_duration_ms)
        self.adaptive_endpointing = adaptive_endpointing
        self.soft_endpoint_frames = max(2, soft_endpoint_ms // frame_duration_ms)
        self.hard_endpoint_frames = max(
            self.soft_endpoint_frames + 2, hard_endpoint_ms // frame_duration_ms
        )
        self.pre_roll_frames = pre_roll_frames

        self._ring: list[bytes] = []
        self._active_utterance: bytearray = bytearray()
        self._in_speech: bool = False
        self._consecutive_speech: int = 0
        self._consecutive_silence: int = 0
        self._barge_in_emitted_this_turn: bool = False
        self._soft_endpoint_checked: bool = False

    def reset(self) -> None:
        """Clear utterance and hysteresis buffers."""
        self._ring.clear()
        self._active_utterance.clear()
        self._in_speech = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0
        self._barge_in_emitted_this_turn = False
        self._soft_endpoint_checked = False

    def _is_speech_frame(self, frame_pcm: bytes) -> tuple[bool, float, float]:
        rms = pcm16_rms(frame_pcm)
        zcr = zero_crossing_rate(frame_pcm)
        is_speech = rms >= self.rms_threshold and zcr >= 0.01
        prob = min(1.0, rms / max(1e-6, self.rms_threshold * 2.5)) if is_speech else 0.05
        return is_speech, rms, round(prob, 4)

    def resolve_soft_endpoint(self, is_complete: bool) -> bytes | None:
        """Finalize or extend utterance after SOFT_ENDPOINT syntactic check."""
        if not is_complete:
            return None
        utterance = bytes(self._active_utterance)
        self.reset()
        return utterance

    def process_frame(self, frame_pcm: bytes, agent_speaking: bool = False) -> VADFrameResult:
        """Process a single PCM16 frame and emit turn-taking / barge-in transitions."""
        is_speech, rms, prob = self._is_speech_frame(frame_pcm)

        if not self._in_speech:
            self._ring.append(frame_pcm)
            if len(self._ring) > self.pre_roll_frames:
                self._ring.pop(0)

            if is_speech:
                self._consecutive_speech += 1
                min_trigger = self.barge_in_frames_required if agent_speaking else 2
                if self._consecutive_speech >= min_trigger:
                    self._in_speech = True
                    self._consecutive_silence = 0
                    self._soft_endpoint_checked = False
                    self._active_utterance = bytearray(b"".join(self._ring))
                    self._active_utterance.extend(frame_pcm)
                    if agent_speaking and not self._barge_in_emitted_this_turn:
                        self._barge_in_emitted_this_turn = True
                        return VADFrameResult(VADEventType.BARGE_IN, rms=rms, speech_prob=prob)
                    return VADFrameResult(VADEventType.SPEECH_START, rms=rms, speech_prob=prob)
            else:
                self._consecutive_speech = 0
            return VADFrameResult(VADEventType.SILENCE, rms=rms, speech_prob=prob)

        # Already inside an active speech segment
        self._active_utterance.extend(frame_pcm)
        if is_speech:
            self._consecutive_speech += 1
            self._consecutive_silence = 0
            self._soft_endpoint_checked = False
            if (
                agent_speaking
                and not self._barge_in_emitted_this_turn
                and self._consecutive_speech >= self.barge_in_frames_required
            ):
                self._barge_in_emitted_this_turn = True
                return VADFrameResult(VADEventType.BARGE_IN, rms=rms, speech_prob=prob)
            return VADFrameResult(VADEventType.SPEECH_ACTIVE, rms=rms, speech_prob=prob)

        self._consecutive_silence += 1
        if self.adaptive_endpointing:
            if not self._soft_endpoint_checked and self._consecutive_silence >= self.soft_endpoint_frames:
                self._soft_endpoint_checked = True
                return VADFrameResult(
                    VADEventType.SOFT_ENDPOINT,
                    rms=rms,
                    speech_prob=prob,
                    utterance_pcm=bytes(self._active_utterance),
                )
            if self._consecutive_silence >= self.hard_endpoint_frames:
                utterance = bytes(self._active_utterance)
                self.reset()
                return VADFrameResult(
                    VADEventType.SPEECH_END,
                    rms=rms,
                    speech_prob=prob,
                    utterance_pcm=utterance,
                )
            return VADFrameResult(VADEventType.SPEECH_ACTIVE, rms=rms, speech_prob=prob)

        if self._consecutive_silence >= self.endpoint_silence_frames:
            utterance = bytes(self._active_utterance)
            self.reset()
            return VADFrameResult(
                VADEventType.SPEECH_END,
                rms=rms,
                speech_prob=prob,
                utterance_pcm=utterance,
            )

        return VADFrameResult(VADEventType.SPEECH_ACTIVE, rms=rms, speech_prob=prob)
