from unittest.mock import patch

import numpy as np
import pytest

from api.src.inference.base import AudioChunk
from api.src.services.audio_effects import (
    PEAK_CEILING,
    apply_gain_db,
    apply_post_effects,
    apply_reverb,
    limit_peak,
    reverb_impulse_response,
)
from api.src.services.streaming_audio_writer import StreamingAudioWriter
from api.src.services.tts_service import TTSService


def test_gain_db_three_is_about_1_41x():
    audio = np.array([0.5, -0.25], dtype=np.float32)
    out = apply_gain_db(audio, 3.0)
    assert np.allclose(out, audio * 10 ** (3 / 20), rtol=1e-6)


def test_gain_zero_is_identity():
    audio = np.array([0.1, -0.2], dtype=np.float32)
    assert np.array_equal(apply_gain_db(audio, 0.0), audio)


def test_reverb_zero_mix_is_identity():
    audio = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    assert apply_reverb(audio, mix=0.0, decay_s=1.5) is audio


def test_reverb_extends_tail_and_keeps_dry_start():
    audio = np.zeros(1000, dtype=np.float32)
    audio[0] = 1.0
    out = apply_reverb(audio, mix=0.5, decay_s=0.5, sample_rate=24000)
    assert out.size > audio.size
    assert np.max(np.abs(out[500:])) > 0


def test_impulse_response_decays_and_is_deterministic():
    a = reverb_impulse_response(24000, 1.0)
    b = reverb_impulse_response(24000, 1.0)
    assert np.array_equal(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)
    head = np.sum(a[:4800] ** 2)
    tail = np.sum(a[-4800:] ** 2)
    assert tail < head


def test_early_reflections_change_ir_and_keep_unit_energy():
    tail_only = reverb_impulse_response(24000, 1.0)
    with_early = reverb_impulse_response(24000, 1.0, early=0.4)
    assert not np.allclose(tail_only, with_early)
    assert np.isclose(np.linalg.norm(with_early), 1.0)


def test_early_reflections_skip_taps_past_a_short_decay():
    ir = reverb_impulse_response(24000, 0.01, early=0.4)
    assert ir.size == 240
    assert np.isclose(np.linalg.norm(ir), 1.0)
    no_taps_fit = reverb_impulse_response(24000, 0.001, early=0.4)
    assert np.isclose(np.linalg.norm(no_taps_fit), 1.0)
    assert np.all(np.isfinite(no_taps_fit))


def test_impulse_response_rejects_non_positive_decay():
    with pytest.raises(ValueError):
        reverb_impulse_response(24000, 0.0)


def test_limit_peak_caps_hot_audio_and_leaves_quiet_audio():
    hot = np.array([1.5, -0.5], dtype=np.float32)
    limited = limit_peak(hot)
    assert np.isclose(np.max(np.abs(limited)), PEAK_CEILING)

    quiet = np.array([0.5, -0.2], dtype=np.float32)
    assert limit_peak(quiet) is quiet


def test_limit_peak_handles_empty_audio():
    empty = np.array([], dtype=np.float32)
    assert limit_peak(empty) is empty


def test_apply_post_effects_gain_only_matches_gain():
    audio = np.array([0.1, -0.1], dtype=np.float32)
    out = apply_post_effects(audio, gain_db=3.0, reverb_mix=0.0, reverb_decay_s=1.5)
    assert np.allclose(out, apply_gain_db(audio, 3.0))


@pytest.mark.asyncio
async def test_generate_effected_audio_applies_gain_and_encodes_once():
    tone = np.full(2400, 0.1, dtype=np.float32)

    async def fake_stream(*args, **kwargs):
        assert kwargs["output_format"] is None
        yield AudioChunk(audio=tone[:1200], word_timestamps=[])
        yield AudioChunk(audio=np.zeros(240, dtype=np.int16), word_timestamps=[])
        yield AudioChunk(audio=tone[1200:], word_timestamps=[])

    service = TTSService.__new__(TTSService)
    writer = StreamingAudioWriter("wav", sample_rate=24000)

    with (
        patch.object(TTSService, "generate_audio_stream", fake_stream),
        patch("api.src.services.tts_service.settings") as settings,
    ):
        settings.post_gain_db = 3.0
        settings.post_reverb_mix = 0.0
        settings.post_reverb_decay_s = 1.5
        output = await service.generate_effected_audio(
            "hello", "af_heart", writer, "wav"
        )

    assert output[:4] == b"RIFF"
    assert len(output) > 44


@pytest.mark.asyncio
async def test_generate_effected_audio_rejects_silent_input():
    async def empty_stream(*args, **kwargs):
        return
        yield

    service = TTSService.__new__(TTSService)
    writer = StreamingAudioWriter("wav", sample_rate=24000)
    with patch.object(TTSService, "generate_audio_stream", empty_stream):
        with pytest.raises(ValueError, match="no speakable text"):
            await service.generate_effected_audio("", "af_heart", writer, "wav")
