"""Unit tests for StreamingVAD, noise rejection, endpointing, and barge-in hysteresis."""

from vox_interviewer.audio.vad import (
    StreamingVAD,
    VADEventType,
    is_utterance_complete,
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


def test_adaptive_endpointing_extends_on_dangling_clause_and_finalizes_complete() -> None:
    complete, reason_ok = is_utterance_complete(
        "We need ten thousand QPS and sub three hundred millisecond latency."
    )
    assert complete is True
    assert reason_ok == "complete_clause"

    incomplete, reason_bad = is_utterance_complete("I would place a Redis semantic cache in front of")
    assert incomplete is False
    assert "dangling" in reason_bad

    vad = StreamingVAD(
        sample_rate=16000,
        frame_duration_ms=20,
        rms_threshold=0.018,
        adaptive_endpointing=True,
        soft_endpoint_ms=200,
        hard_endpoint_ms=800,
    )
    frame_bytes = 320 * 2
    # Speech -> 300ms pause (> soft 200ms, < hard 800ms) -> resumed speech -> 900ms silence
    stream = (
        synthesize_pcm16_tone(140, amplitude=0.20)
        + synthesize_pcm16_silence(300)
        + synthesize_pcm16_tone(140, amplitude=0.20)
        + synthesize_pcm16_silence(900)
    )
    soft_count = 0
    end_count = 0
    for i in range(0, len(stream), frame_bytes):
        res = vad.process_frame(stream[i : i + frame_bytes], agent_speaking=False)
        if res.event == VADEventType.SOFT_ENDPOINT:
            soft_count += 1
            # Simulate incomplete transcript on pause -> do NOT finalize
            vad.resolve_soft_endpoint(is_complete=False)
        elif res.event == VADEventType.SPEECH_END:
            end_count += 1

    assert soft_count >= 1
    assert end_count == 1

