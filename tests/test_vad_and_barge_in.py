"""Unit tests for StreamingVAD, noise rejection, endpointing, and barge-in hysteresis."""

from vox_interviewer.audio.vad import (
    StreamingVAD,
    VADEventType,
    synthesize_pcm16_silence,
    synthesize_pcm16_tone,
)


def test_vad_ignores_single_frame_click_and_detects_speech_endpoint() -> None:
    vad = StreamingVAD(
        sample_rate=16000,
        frame_duration_ms=20,
        rms_threshold=0.018,
        barge_in_ms=180,
        endpoint_silence_ms=200,
    )
    frame_bytes = 320 * 2  # 20ms @ 16kHz

    # Single 20ms click followed by silence should NOT start speech
    click = synthesize_pcm16_tone(20, amplitude=0.25)
    res_click = vad.process_frame(click, agent_speaking=False)
    assert res_click.event == VADEventType.SILENCE
    res_sil = vad.process_frame(synthesize_pcm16_silence(20), agent_speaking=False)
    assert res_sil.event == VADEventType.SILENCE

    # Sustained 160ms speech followed by 240ms silence should emit SPEECH_START and SPEECH_END
    stream = synthesize_pcm16_tone(160, amplitude=0.20) + synthesize_pcm16_silence(240)
    events: list[VADEventType] = []
    utterance: bytes | None = None
    for i in range(0, len(stream), frame_bytes):
        out = vad.process_frame(stream[i : i + frame_bytes], agent_speaking=False)
        events.append(out.event)
        if out.utterance_pcm:
            utterance = out.utterance_pcm

    assert VADEventType.SPEECH_START in events
    assert VADEventType.SPEECH_END in events
    assert utterance is not None and len(utterance) > 0


def test_vad_requires_barge_in_window_when_agent_is_speaking() -> None:
    vad = StreamingVAD(
        sample_rate=16000,
        frame_duration_ms=20,
        rms_threshold=0.018,
        barge_in_ms=160,
        endpoint_silence_ms=200,
    )
    frame_bytes = 320 * 2
    # 60ms blip should NOT trigger barge-in
    short_blip = synthesize_pcm16_tone(60, amplitude=0.25)
    for i in range(0, len(short_blip), frame_bytes):
        res = vad.process_frame(short_blip[i : i + frame_bytes], agent_speaking=True)
        assert res.event != VADEventType.BARGE_IN

    vad.reset()
    # 200ms sustained speech while agent speaking MUST trigger BARGE_IN
    barge_audio = synthesize_pcm16_tone(200, amplitude=0.25)
    barge_events = [
        vad.process_frame(barge_audio[i : i + frame_bytes], agent_speaking=True).event
        for i in range(0, len(barge_audio), frame_bytes)
    ]
    assert VADEventType.BARGE_IN in barge_events
