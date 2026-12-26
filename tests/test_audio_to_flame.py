"""Unit tests for universal Audio-to-FLAME 118D calibration, synthesis, and FastAPI endpoints."""

from __future__ import annotations

import base64
import io
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from p1_training.audio_to_flame import (
    DRIVE_EYES_OFFSET,
    DRIVE_JAW_OFFSET,
    DRIVE_NECK_OFFSET,
    DRIVE_ROT_OFFSET,
    DRIVE_TRANS_OFFSET,
    AudioDecodeAdapter,
    AudioToFlameEngineFactory,
    AudioToFlameStrategy,
    SpeechAssetLocations,
    SubjectFlameCalibration,
    assemble_calibrated_drv1_frames,
    build_subject_calibration,
    load_drv1_track,
)
from p1_training.enums import (
    FlameTopologyConst,
    SpeechDriverBackend,
    SpeechEmotionStyle,
    SpeechRuntimeConst,
)
from p1_training.paths import DEFAULT_WEB_FLAME_DIR
from p1_training.schemas import SpeechSynthesisOptions
from p1_training.speech_server import create_speech_fastapi_app


def _make_speech_wav_bytes(duration_sec: float = 2.4, sample_rate: int = 24_000) -> bytes:
    """Create an in-memory WAV clip with leading silence, voiced syllables, and trailing silence."""
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    envelope = np.zeros(n, dtype=np.float64)
    active = (t >= 0.35) & (t <= duration_sec - 0.35)
    envelope[active] = 0.25 + 0.75 * np.abs(np.sin(2.0 * np.pi * 2.6 * t[active]))
    carrier = 0.65 * np.sin(2.0 * np.pi * 210.0 * t) + 0.35 * np.sin(2.0 * np.pi * 620.0 * t)
    pcm16 = np.clip(envelope * carrier * 18_000.0, -32767, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class _DeterministicStubStrategy(AudioToFlameStrategy):
    """Fast deterministic AudioToFlameStrategy for testing calibration & HTTP endpoints."""

    @property
    def backend_id(self) -> SpeechDriverBackend:
        """Return ``SpeechDriverBackend.ARTALK``."""
        return SpeechDriverBackend.ARTALK

    @property
    def device_name(self) -> str:
        """Return ``cpu``."""
        return "cpu"

    def synthesize_frames(
        self,
        audio_16k: NDArray[np.float32],
        calibration: SubjectFlameCalibration,
        options: SpeechSynthesisOptions,
    ) -> tuple[NDArray[np.float32], int]:
        """Generate synthetic 25 Hz raw FLAME-2020 trajectories proportional to audio RMS."""
        fps_src = float(SpeechRuntimeConst.ARTALK_NATIVE_FPS)
        n_src = max(5, int(round(audio_16k.size / 16000.0 * fps_src)))
        t = np.arange(n_src, dtype=np.float32) / fps_src
        expr_20 = np.zeros((n_src, 100), dtype=np.float32)
        expr_20[:, 0] = 0.8 * np.sin(2.0 * np.pi * 2.5 * t)
        expr_20[:, 1] = 0.4 * np.cos(2.0 * np.pi * 1.8 * t)
        pose = np.zeros((n_src, 3), dtype=np.float32)
        pose[:, 0] = 0.04 * np.sin(2.0 * np.pi * 0.9 * t)
        pose[:, 1] = 0.05 * np.cos(2.0 * np.pi * 0.7 * t)
        jaw_x = (0.045 + 0.045 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.6 * t))).astype(np.float32)
        return assemble_calibrated_drv1_frames(
            raw_expr_2020=expr_20,
            raw_head_pose=pose,
            raw_jaw_x=jaw_x,
            source_fps=fps_src,
            audio_16k=audio_16k,
            calibration=calibration,
            options=options,
        )


def test_audio_decode_adapter_resamples_and_normalizes_quiet_wav() -> None:
    """Verify AudioDecodeAdapter decodes 24 kHz WAV into normalized 16 kHz float32 mono."""
    wav_bytes = _make_speech_wav_bytes(duration_sec=1.5, sample_rate=24_000)
    samples = AudioDecodeAdapter.decode_to_16k_mono(wav_bytes)
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert abs(samples.size - 24_000) <= 32
    assert float(np.max(np.abs(samples))) <= 1.0


def test_calibration_and_pause_rest_convergence_on_deployed_flame() -> None:
    """Verify leading/trailing silence converges identically to drive_neutral.bin."""
    calib = build_subject_calibration(DEFAULT_WEB_FLAME_DIR)
    assert calib.geometry.nexpr == int(FlameTopologyConst.NUM_EXPR_PARAMS)
    assert calib.has_exact_2020_bridge is True
    assert 0.070 <= calib.subject_p95_jaw_rad <= 0.115

    wav_bytes = _make_speech_wav_bytes(duration_sec=2.6)
    audio_16k = AudioDecodeAdapter.decode_to_16k_mono(wav_bytes)
    stub = _DeterministicStubStrategy()
    opts = SpeechSynthesisOptions(
        style=SpeechEmotionStyle.SUBJECT_WARM,
        emotion_intensity=1.0,
        enable_head_prosody=True,
        output_fps=30,
    )
    frames_118, blink_count = stub.synthesize_frames(audio_16k, calib, opts)
    assert frames_118.shape[1] == int(FlameTopologyConst.DRIVE_STRIDE)
    assert blink_count >= 0

    # Leading & trailing silent frames must match neutral_expr & zero jaw & stationary torso
    np.testing.assert_allclose(frames_118[0, :100], calib.neutral_expr, atol=1e-4)
    np.testing.assert_allclose(frames_118[-1, :100], calib.neutral_expr, atol=1e-4)
    assert float(frames_118[0, DRIVE_JAW_OFFSET]) == 0.0
    assert float(frames_118[-1, DRIVE_JAW_OFFSET]) == 0.0
    assert float(np.max(frames_118[:, DRIVE_JAW_OFFSET])) <= calib.subject_max_jaw_rad + 1e-5
    np.testing.assert_allclose(frames_118[:, DRIVE_ROT_OFFSET : DRIVE_ROT_OFFSET + 3], 0.0)
    np.testing.assert_allclose(
        frames_118[:, DRIVE_TRANS_OFFSET : DRIVE_TRANS_OFFSET + 3],
        np.repeat(calib.canonical_translation[None, :], frames_118.shape[0], axis=0),
    )
    # VOR stabilization: neck nod induces opposite eye pitch offset
    neck_p = frames_118[:, DRIVE_NECK_OFFSET]
    eye_p_delta = frames_118[:, DRIVE_EYES_OFFSET] - calib.frontal_eyes[0]
    if float(np.std(neck_p)) > 1e-5:
        corr = float(np.corrcoef(neck_p, eye_p_delta)[0, 1])
        assert corr < -0.95


def test_speech_fastapi_endpoints_return_valid_drv1(tmp_path: Path) -> None:
    """Verify /api/flame-speech/health and /api/flame-speech/synthesize end-to-end."""
    fake_artalk = tmp_path / "artalk_assets"
    fake_artalk.mkdir(parents=True)
    (fake_artalk / "ARTalk_wav2vec.pt").write_bytes(b"stub")
    (fake_artalk / "config.json").write_text("{}", encoding="utf-8")

    locs = SpeechAssetLocations(
        artalk_assets_dir=fake_artalk,
        lam_repo_dir=tmp_path / "missing_lam",
        lam_checkpoint_path=tmp_path / "missing.tar",
        lam_arkit_matrix_path=tmp_path / "missing.npy",
    )
    factory = AudioToFlameEngineFactory(
        web_flame_dir=DEFAULT_WEB_FLAME_DIR,
        asset_locations=locs,
    )
    factory._strategies[SpeechDriverBackend.ARTALK] = _DeterministicStubStrategy()
    app = create_speech_fastapi_app(factory)
    client = TestClient(app)

    h_resp = client.get("/api/flame-speech/health")
    assert h_resp.status_code == 200
    assert h_resp.headers.get("cross-origin-resource-policy") == "cross-origin"
    h_json = h_resp.json()
    assert h_json["status"] == "ok"
    assert "artalk" in h_json["available_backends"]

    wav_bytes = _make_speech_wav_bytes(duration_sec=2.0)
    s_resp = client.post(
        "/api/flame-speech/synthesize",
        files={"audio": ("greeting.wav", wav_bytes, "audio/wav")},
        data={
            "style": SpeechEmotionStyle.SUBJECT_WARM.value,
            "backend": SpeechDriverBackend.ARTALK.value,
            "emotion_intensity": "1.1",
            "enable_head_prosody": "true",
            "output_fps": "30",
        },
    )
    assert s_resp.status_code == 200
    body = s_resp.json()
    raw_drv = base64.b64decode(body["drv1_base64"])
    drv_path = tmp_path / "out.bin"
    drv_path.write_bytes(raw_drv)
    parsed = load_drv1_track(drv_path)
    assert parsed.shape == (body["frame_count"], int(FlameTopologyConst.DRIVE_STRIDE))
