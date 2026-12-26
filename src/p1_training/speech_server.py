"""Non-blocking FastAPI HTTP server & preset baker for real-time Audio-to-FLAME 118D driving."""

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from p1_training.audio_to_flame import (
    STYLE_DESCRIPTORS,
    AudioDecodeError,
    AudioToFlameEngineFactory,
)
from p1_training.enums import (
    SpeechDriverBackend,
    SpeechEmotionStyle,
    SpeechRuntimeConst,
)
from p1_training.paths import DEFAULT_WEB_FLAME_DIR
from p1_training.schemas import (
    FlameSpeechPresetItem,
    FlameSpeechPresetManifest,
    SpeechDriveSynthesisResponse,
    SpeechHealthStatus,
    SpeechSynthesisOptions,
)


class _PresetSpec:
    """Internal specification for prebaking unseen emotional speech presets."""

    def __init__(
        self,
        preset_id: str,
        wav_name: str,
        label: str,
        badge: str,
        style: SpeechEmotionStyle,
        description: str,
    ) -> None:
        self.preset_id = preset_id
        self.wav_name = wav_name
        self.label = label
        self.badge = badge
        self.style = style
        self.description = description


DEFAULT_UNSEEN_PRESET_SPECS: tuple[_PresetSpec, ...] = (
    _PresetSpec(
        preset_id="warm_joy",
        wav_name="warm_joy.wav",
        label="家常问候 · 温情笑意",
        badge="全新语音 · 温情",
        style=SpeechEmotionStyle.SUBJECT_WARM,
        description="训练集外全新 9.7s 问候语音 · ARTalk 100D FLAME + 本人温情笑意锚定",
    ),
    _PresetSpec(
        preset_id="gentle_care",
        wav_name="gentle_care.wav",
        label="温情叮嘱 · 亲切关切",
        badge="全新语音 · 关切",
        style=SpeechEmotionStyle.GENTLE_CARE,
        description="训练集外全新 9.6s 叮嘱语音 · ARTalk 100D FLAME + 柔和眉眼共情韵律",
    ),
    _PresetSpec(
        preset_id="excited_reminisce",
        wav_name="excited_reminisce.wav",
        label="往昔追忆 · 温暖喜悦",
        badge="全新语音 · 喜悦",
        style=SpeechEmotionStyle.LIVELY_JOY,
        description="训练集外全新 7.9s 追忆语音 · ARTalk 100D FLAME + 饱满开口与欢快韵律",
    ),
    _PresetSpec(
        preset_id="artalk_natural",
        wav_name="artalk_natural.wav",
        label="自然对白 · 本人原风",
        badge="全新语音 · 自然",
        style=SpeechEmotionStyle.SUBJECT_NATURAL,
        description="训练集外全新 3.0s 叙事短句 · ARTalk 100D FLAME + 本人实拍口型分布校准",
    ),
)


def create_speech_fastapi_app(
    factory: AudioToFlameEngineFactory,
) -> FastAPI:
    """Create a strongly-typed, COEP-safe, non-blocking Audio-to-FLAME FastAPI application."""
    app = FastAPI(
        title="MemoryHaven P1 Audio-to-FLAME Speech Driver",
        description="Real-time arbitrary speech -> calibrated FLAME-2023 118D DRV1 inference API",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_engine_factory() -> AudioToFlameEngineFactory:
        return factory

    @app.get("/api/flame-speech/health", response_model=SpeechHealthStatus)
    async def get_health(
        response: Response,
        eng: Annotated[AudioToFlameEngineFactory, Depends(get_engine_factory)],
    ) -> SpeechHealthStatus:
        """Report model readiness, accelerator device, styles, and avatar calibration."""
        response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
        backends = eng.available_backends()
        return SpeechHealthStatus(
            status="ok" if len(backends) > 0 else "degraded",
            device=eng.active_device_name(),
            default_backend=eng.default_backend(),
            available_backends=backends,
            styles=list(STYLE_DESCRIPTORS),
            calibration=eng.calibration.to_summary(),
        )

    @app.post("/api/flame-speech/synthesize", response_model=SpeechDriveSynthesisResponse)
    async def synthesize_speech_drive(
        response: Response,
        eng: Annotated[AudioToFlameEngineFactory, Depends(get_engine_factory)],
        audio: Annotated[UploadFile, File(description="Arbitrary WAV/MP3/M4A/WebM speech clip")],
        style: Annotated[str, Form()] = SpeechEmotionStyle.SUBJECT_NATURAL.value,
        backend: Annotated[str, Form()] = SpeechDriverBackend.ARTALK.value,
        emotion_intensity: Annotated[float, Form()] = 1.0,
        enable_head_prosody: Annotated[bool, Form()] = True,
        output_fps: Annotated[int, Form()] = int(SpeechRuntimeConst.DEFAULT_OUTPUT_FPS),
    ) -> SpeechDriveSynthesisResponse:
        """Synthesize a subject-calibrated FLAME-2023 ``DRV1`` 118D track off the event loop."""
        response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
        max_bytes = int(SpeechRuntimeConst.MAX_UPLOAD_BYTES)
        payload = await audio.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise HTTPException(status_code=400, detail="音频文件不能超过 25 MB")

        try:
            parsed_style = SpeechEmotionStyle(style)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=f"不支持的情绪风格: {style}") from err

        try:
            parsed_backend = SpeechDriverBackend(backend)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=f"不支持的推理引擎: {backend}") from err

        if not eng.available_backends():
            raise HTTPException(status_code=503, detail="本地未找到可用的 Audio-to-FLAME 模型权重")

        options = SpeechSynthesisOptions(
            backend=parsed_backend,
            style=parsed_style,
            emotion_intensity=float(max(0.0, min(1.8, emotion_intensity))),
            enable_head_prosody=bool(enable_head_prosody),
            output_fps=int(max(15, min(60, output_fps))),
        )
        try:
            _drv_bytes, synth_resp = await asyncio.to_thread(
                eng.synthesize_drv1,
                payload,
                options,
            )
        except AudioDecodeError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(status_code=503, detail=str(err)) from err
        return synth_resp

    return app


def prebake_unseen_speech_presets(
    factory: AudioToFlameEngineFactory,
    web_flame_dir: Path,
    speech_audio_dir: Path | None = None,
    backend: SpeechDriverBackend | None = None,
) -> FlameSpeechPresetManifest:
    """Synthesize instant-play ``DRV1`` tracks for unseen speech clips under ``public/speech``."""
    resolved_flame_dir = web_flame_dir.resolve()
    resolved_speech_dir = (
        speech_audio_dir.resolve()
        if speech_audio_dir is not None
        else (resolved_flame_dir.parent / "speech").resolve()
    )
    presets_out_dir = resolved_flame_dir / "presets"
    presets_out_dir.mkdir(parents=True, exist_ok=True)

    chosen_backend = backend or factory.default_backend()
    items: list[FlameSpeechPresetItem] = []
    for spec in DEFAULT_UNSEEN_PRESET_SPECS:
        wav_path = resolved_speech_dir / spec.wav_name
        if not wav_path.is_file():
            continue
        opts = SpeechSynthesisOptions(
            backend=chosen_backend,
            style=spec.style,
            emotion_intensity=1.0,
            enable_head_prosody=True,
            output_fps=int(SpeechRuntimeConst.DEFAULT_OUTPUT_FPS),
        )
        drv_bytes, meta = factory.synthesize_drv1(wav_path.read_bytes(), opts)
        drv_filename = f"drive_preset_{spec.preset_id}.bin"
        (presets_out_dir / drv_filename).write_bytes(drv_bytes)
        items.append(
            FlameSpeechPresetItem(
                preset_id=spec.preset_id,
                label=spec.label,
                badge=spec.badge,
                style=spec.style,
                backend=meta.backend_used,
                description=spec.description,
                audio_url=f"/speech/{spec.wav_name}",
                drv_url=f"/flame/presets/{drv_filename}",
                duration_sec=meta.duration_sec,
                frame_count=meta.frame_count,
                fps=meta.fps,
            )
        )
        print(
            f"[prebake] {spec.preset_id}: {meta.frame_count} frames @ {meta.fps}fps "
            f"(max_jaw={meta.max_jaw_rad:.4f} rad, p95_open={meta.p95_open_mm:.2f} mm, "
            f"blinks={meta.blink_count}, {meta.inference_ms:.0f} ms)"
        )

    manifest = FlameSpeechPresetManifest(presets=items)
    manifest_path = resolved_flame_dir / "speech_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def run_speech_server(
    *,
    web_flame_dir: Path = DEFAULT_WEB_FLAME_DIR,
    host: str = "127.0.0.1",
    port: int = int(SpeechRuntimeConst.DEFAULT_SERVER_PORT),
    warmup: bool = True,
    prebake_presets: bool = False,
) -> None:
    """Start the local FastAPI Audio-to-FLAME server with optional model warmup & prebaking."""
    import uvicorn

    factory = AudioToFlameEngineFactory(web_flame_dir=web_flame_dir)
    ready = factory.available_backends()
    if warmup and ready:
        primary = factory.default_backend()
        strat = factory.get_strategy(primary)
        print(
            f"[speech-server] Loaded {primary.value} on device={strat.device_name}; "
            f"calibration={factory.calibration.to_summary().model_dump_json()}"
        )
    if prebake_presets and ready:
        prebake_unseen_speech_presets(factory, web_flame_dir=web_flame_dir)

    app = create_speech_fastapi_app(factory)
    uvicorn.run(app, host=host, port=port, log_level="info")


def _parse_server_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for ``p1-speech-server``."""
    parser = argparse.ArgumentParser(
        prog="p1-speech-server",
        description="Run the local Audio-to-FLAME 118D real-time speech driving HTTP server.",
    )
    parser.add_argument(
        "--web-dir",
        type=Path,
        default=DEFAULT_WEB_FLAME_DIR,
        help="Path to avatar-360-web/public/flame containing flame_model.bin & drive_neutral.bin.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address.")
    parser.add_argument(
        "--port",
        type=int,
        default=int(SpeechRuntimeConst.DEFAULT_SERVER_PORT),
        help="Bind TCP port (default: 8788).",
    )
    parser.add_argument(
        "--prebake-only",
        action="store_true",
        help="Synthesize public/flame/presets/*.bin + speech_manifest.json and exit.",
    )
    parser.add_argument(
        "--prebake-on-start",
        action="store_true",
        help="Refresh prebaked unseen speech presets before listening for HTTP requests.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``uv run p1-speech-server``."""
    args = _parse_server_args(argv)
    if args.prebake_only:
        factory = AudioToFlameEngineFactory(web_flame_dir=args.web_dir)
        manifest = prebake_unseen_speech_presets(factory, web_flame_dir=args.web_dir)
        print(manifest.model_dump_json(indent=2))
        return
    run_speech_server(
        web_flame_dir=args.web_dir,
        host=str(args.host),
        port=int(args.port),
        warmup=True,
        prebake_presets=bool(args.prebake_on_start),
    )


if __name__ == "__main__":
    main()
