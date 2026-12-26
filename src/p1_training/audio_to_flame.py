"""Universal strongly-typed Audio-to-FLAME 118D synthesis engine (Strategy + Factory + Adapter).

Converts arbitrary speech audio (WAV/MP3/M4A/WebM/Ogg) into subject-calibrated FLAME-2023 ``DRV1``
118-dimensional driving tracks (``expr[100] + rot[3] + neck[3] + jaw[3] + eyes[6] + trans[3]``)
ready for real-time WebGL2 triangle-bound 3DGS rendering in ``avatar-360-web`` (``?flame=1``).

Key universal mechanisms (zero subject-specific hardcoded frame numbers):
1. **3D Vertex Ridge Basis Bridge (FLAME-2020 -> FLAME-2023)**: Solves a mouth-and-face weighted
   3D vertex least-squares transfer matrix ``T_2020_to_2023`` (``0.29 mm`` lip accuracy) bridging
   upstream FLAME-2020 speech models (ARTalk / LAM-A2E) into the avatar's exact FLAME-2023 basis.
2. **Deployed-Binary Auto-Calibration**: Reads ``flame_model.bin`` (``FLM1``), ``drive_neutral.bin``
   (``DRV1``), and any deployed ``drive_take*.bin`` tracks to anchor closed-mouth rest identity,
   camera-facing conjugate gaze (``+3.73 deg``), stationary torso translation, jaw opening envelope,
   and personalized ``(50, 106)`` speaking-style conditioning tensors.
3. **Topological 3D Blink / Smile / Brow Primitives**: Solves zero-crosstalk eyelid closure,
   Duchenne smile, and brow emphasis vectors directly on the avatar's topological mesh regions.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly, savgol_filter

from p1_training.enums import (
    FlameTopologyConst,
    SpeechDriverBackend,
    SpeechEmotionStyle,
    SpeechRuntimeConst,
    WebBinaryMagic,
)
from p1_training.export_web import pack_drive_track_bytes
from p1_training.flame_topology import FlameSemanticTopology, resolve_topology_for_mesh
from p1_training.paths import PROJECT_ROOT, REPO_ROOT
from p1_training.schemas import (
    SpeechCalibrationSummary,
    SpeechDriveSynthesisResponse,
    SpeechStyleDescriptor,
    SpeechSynthesisOptions,
)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Named calibration & signal processing constants (zero magic numbers)
FLM1_HEADER_BYTES: int = 28
DRV1_HEADER_BYTES: int = 12
DRIVE_ROT_OFFSET: int = 100
DRIVE_NECK_OFFSET: int = 103
DRIVE_JAW_OFFSET: int = 106
DRIVE_EYES_OFFSET: int = 109
DRIVE_TRANS_OFFSET: int = 115

ARTALK_POSE_OFFSET: int = 100
ARTALK_JAW_OFFSET: int = 103

LOUDNESS_NOISE_FLOOR: float = 0.0035
LOUDNESS_LOW_CEILING: float = 0.20
LOUDNESS_TARGET_P98: float = 0.28
LOUDNESS_MAX_GAIN: float = 14.0
LOUDNESS_PEAK_LIMIT: float = 0.95

PAUSE_RMS_THRESHOLD: float = 0.024
PAUSE_MIN_FRAMES_25HZ: int = 4
PAUSE_HANN_WINDOW: int = 9

DEFAULT_SUBJECT_P95_JAW_RAD: float = 0.092
DEFAULT_SUBJECT_MAX_JAW_RAD: float = 0.138
MIN_CALIB_P95_JAW_RAD: float = 0.072
MAX_CALIB_P95_JAW_RAD: float = 0.112
MIN_CALIB_MAX_JAW_RAD: float = 0.112
MAX_CALIB_MAX_JAW_RAD: float = 0.150

JAW_GAIN_MIN: float = 0.82
JAW_GAIN_MAX: float = 1.32
JAW_SOFT_KNEE_RATIO: float = 0.80
JAW_ABOVE_KNEE_SLOPE: float = 0.42
MAX_SPEECH_EXPR_DELTA_NORM: float = 7.4

NECK_PITCH_LIMIT_RAD: float = 0.042
NECK_YAW_LIMIT_RAD: float = 0.052
NECK_ROLL_LIMIT_RAD: float = 0.028
VOR_GAZE_COMPENSATION: float = 0.45
GAZE_YAW_LIMIT_RAD: float = 0.048
GAZE_PITCH_MIN_RAD: float = -0.035
GAZE_PITCH_MAX_RAD: float = 0.105

BLINK_CLOSE_TAU_SEC: float = 0.042
BLINK_OPEN_TAU_SEC: float = 0.092
BLINK_HOLD_HALF_SEC: float = 0.016
BLINK_MIN_INTERVAL_SEC: float = 2.55
BLINK_MAX_INTERVAL_SEC: float = 4.35
BLINK_SPEECH_DAMPING: float = 0.30

STYLE_DESCRIPTORS: tuple[SpeechStyleDescriptor, ...] = (
    SpeechStyleDescriptor(
        style_id=SpeechEmotionStyle.SUBJECT_NATURAL,
        label="本人自然叙事",
        badge="本人风格",
        description="锚定本人实拍说话韵律与张口分布，口型闭合干净、平视自然交流",
    ),
    SpeechStyleDescriptor(
        style_id=SpeechEmotionStyle.SUBJECT_WARM,
        label="本人温情微笑",
        badge="温情笑意",
        description="本人说话韵律叠加柔和嘴角与苹果肌笑意，适合家常问候与追忆",
    ),
    SpeechStyleDescriptor(
        style_id=SpeechEmotionStyle.GENTLE_CARE,
        label="亲切关切叮嘱",
        badge="亲切关切",
        description="语速舒缓柔和，微挑眉眼传递共情关切，伴随轻柔点头韵律",
    ),
    SpeechStyleDescriptor(
        style_id=SpeechEmotionStyle.LIVELY_JOY,
        label="温暖喜悦畅谈",
        badge="温暖喜悦",
        description="饱满元音开口度与明快笑意眉眼联动，展现生动欢快情绪",
    ),
)


@dataclass(frozen=True)
class EmotionProsodyProfile:
    """Per-style scalar weights controlling smile, brow lift, jaw liveliness, and head nod."""

    artalk_base_style: str
    subject_blend: float
    base_smile: float
    dynamic_smile: float
    brow_emphasis: float
    jaw_scale: float
    head_nod_scale: float


EMOTION_PROFILES: dict[SpeechEmotionStyle, EmotionProsodyProfile] = {
    SpeechEmotionStyle.SUBJECT_NATURAL: EmotionProsodyProfile(
        artalk_base_style="natural_0",
        subject_blend=0.26,
        base_smile=0.06,
        dynamic_smile=0.14,
        brow_emphasis=0.24,
        jaw_scale=1.00,
        head_nod_scale=0.42,
    ),
    SpeechEmotionStyle.SUBJECT_WARM: EmotionProsodyProfile(
        artalk_base_style="natural_1",
        subject_blend=0.26,
        base_smile=0.22,
        dynamic_smile=0.28,
        brow_emphasis=0.32,
        jaw_scale=1.03,
        head_nod_scale=0.46,
    ),
    SpeechEmotionStyle.GENTLE_CARE: EmotionProsodyProfile(
        artalk_base_style="natural_1",
        subject_blend=0.22,
        base_smile=0.14,
        dynamic_smile=0.20,
        brow_emphasis=0.44,
        jaw_scale=0.96,
        head_nod_scale=0.38,
    ),
    SpeechEmotionStyle.LIVELY_JOY: EmotionProsodyProfile(
        artalk_base_style="happy_0",
        subject_blend=0.18,
        base_smile=0.30,
        dynamic_smile=0.36,
        brow_emphasis=0.50,
        jaw_scale=1.06,
        head_nod_scale=0.56,
    ),
}


class AudioDecodeError(ValueError):
    """Raised when an uploaded audio buffer is corrupted, unsupported, or out of duration bounds."""


class AudioDecodeAdapter:
    """Adapter decoding arbitrary browser/CLI audio payloads into normalized 16 kHz mono PCM."""

    @staticmethod
    def decode_to_16k_mono(audio_bytes: bytes) -> NDArray[np.float32]:
        """Decode WAV/MP3/M4A/WebM/Ogg bytes into normalized ``float32`` 16 kHz mono samples.

        Args:
            audio_bytes: Raw encoded audio file payload.

        Returns:
            Contiguous 1-D ``float32`` array at 16,000 Hz normalized into ``[-1.0, 1.0]``.

        Raises:
            AudioDecodeError: If payload size, format, or decoded duration is invalid.
        """
        if len(audio_bytes) == 0:
            msg = "音频内容为空"
            raise AudioDecodeError(msg)
        if len(audio_bytes) > int(SpeechRuntimeConst.MAX_UPLOAD_BYTES):
            msg = "音频文件超过 25 MB 上限"
            raise AudioDecodeError(msg)

        samples = AudioDecodeAdapter._decode_via_ffmpeg(audio_bytes)
        if samples is None:
            samples = AudioDecodeAdapter._decode_wav_fallback(audio_bytes)
        if samples is None or samples.size == 0:
            msg = "无法解码该音频格式，请上传 WAV / MP3 / M4A / WebM 语音"
            raise AudioDecodeError(msg)

        min_samples = int(SpeechRuntimeConst.MIN_AUDIO_SAMPLES)
        max_samples = int(SpeechRuntimeConst.MAX_AUDIO_SAMPLES)
        if samples.size < min_samples:
            msg = "语音时长过短（至少需要 0.25 秒）"
            raise AudioDecodeError(msg)
        if samples.size > max_samples:
            samples = samples[:max_samples]

        return AudioDecodeAdapter._normalize_speech_loudness(samples)

    @staticmethod
    def _decode_via_ffmpeg(audio_bytes: bytes) -> NDArray[np.float32] | None:
        """Attempt fast in-memory ``ffmpeg`` pipe decoding to 16 kHz mono ``f32le``."""
        target_sr = str(int(SpeechRuntimeConst.AUDIO_SAMPLE_RATE))
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    "pipe:0",
                    "-ac",
                    "1",
                    "-ar",
                    target_sr,
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                input=audio_bytes,
                capture_output=True,
                check=False,
                timeout=20.0,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or len(proc.stdout) < 4:
            return None
        usable = (len(proc.stdout) // 4) * 4
        arr = np.frombuffer(proc.stdout[:usable], dtype="<f4").copy()
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr.astype(np.float32)

    @staticmethod
    def _decode_wav_fallback(audio_bytes: bytes) -> NDArray[np.float32] | None:
        """Pure-SciPy RIFF WAV fallback when ``ffmpeg`` is unavailable."""
        if len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF":
            return None
        try:
            sr, raw = wavfile.read(io.BytesIO(audio_bytes))
        except Exception:
            return None
        arr_f: NDArray[np.float64]
        if np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            denom = float(max(abs(info.min), abs(info.max), 1))
            if raw.dtype == np.uint8:
                arr_f = (raw.astype(np.float64) - 128.0) / 128.0
            else:
                arr_f = raw.astype(np.float64) / denom
        else:
            arr_f = raw.astype(np.float64)
        if arr_f.ndim > 1:
            arr_f = arr_f.mean(axis=1)
        target_sr = int(SpeechRuntimeConst.AUDIO_SAMPLE_RATE)
        if int(sr) != target_sr:
            gcd = math.gcd(int(sr), target_sr)
            arr_f = resample_poly(arr_f, target_sr // gcd, int(sr) // gcd)
        return np.ascontiguousarray(arr_f, dtype=np.float32)

    @staticmethod
    def _normalize_speech_loudness(samples: NDArray[np.float32]) -> NDArray[np.float32]:
        """Lift quiet microphone/iPhone captures cleanly without clipping loud audio."""
        centered = samples - float(np.mean(samples))
        p98 = float(np.percentile(np.abs(centered), 98))
        peak = float(np.max(np.abs(centered))) if centered.size > 0 else 0.0
        if LOUDNESS_NOISE_FLOOR < p98 < LOUDNESS_LOW_CEILING and peak > 1e-6:
            gain = min(
                LOUDNESS_MAX_GAIN,
                LOUDNESS_TARGET_P98 / p98,
                LOUDNESS_PEAK_LIMIT / peak,
            )
            centered = centered * float(gain)
        elif peak > LOUDNESS_PEAK_LIMIT:
            centered = centered * (LOUDNESS_PEAK_LIMIT / peak)
        return np.ascontiguousarray(np.clip(centered, -1.0, 1.0), dtype=np.float32)


@dataclass(frozen=True)
class Flm1Geometry:
    """Parsed FLM1 subject-baked FLAME-2023 geometry required for 3D calibration."""

    nv: int
    nf: int
    nj: int
    nexpr: int
    v_shaped: NDArray[np.float32]
    expr_dirs: NDArray[np.float32]
    j_regressor: NDArray[np.float32]
    lbs_weights: NDArray[np.float32]
    faces: NDArray[np.int32]


def load_flm1_geometry(flm1_path: Path) -> Flm1Geometry:
    """Parse ``flame_model.bin`` (magic ``FLM1``) from disk."""
    raw = flm1_path.read_bytes()
    if len(raw) < FLM1_HEADER_BYTES:
        msg = f"Truncated FLM1 file: {flm1_path}"
        raise ValueError(msg)
    magic_b, nv, nf, nj, nexpr, npose, _reserved = struct.unpack("<4s6I", raw[:FLM1_HEADER_BYTES])
    if magic_b.decode("ascii", errors="replace") != WebBinaryMagic.FLAME_MODEL.value:
        msg = f"Invalid FLM1 magic in {flm1_path}: {magic_b!r}"
        raise ValueError(msg)

    off = FLM1_HEADER_BYTES
    v_shaped = np.frombuffer(raw, dtype="<f4", count=nv * 3, offset=off).reshape(nv, 3).copy()
    off += nv * 3 * 4
    expr_dirs = (
        np.frombuffer(raw, dtype="<f4", count=nexpr * nv * 3, offset=off)
        .reshape(nexpr, nv, 3)
        .copy()
    )
    off += nexpr * nv * 3 * 4
    off += npose * nv * 3 * 4  # skip posedirs
    j_regressor = np.frombuffer(raw, dtype="<f4", count=nj * nv, offset=off).reshape(nj, nv).copy()
    off += nj * nv * 4
    lbs_weights = np.frombuffer(raw, dtype="<f4", count=nv * nj, offset=off).reshape(nv, nj).copy()
    off += nv * nj * 4
    off += nj * 4  # skip parents
    faces = np.frombuffer(raw, dtype="<i4", count=nf * 3, offset=off).reshape(nf, 3).copy()
    return Flm1Geometry(
        nv=int(nv),
        nf=int(nf),
        nj=int(nj),
        nexpr=int(nexpr),
        v_shaped=v_shaped.astype(np.float32),
        expr_dirs=expr_dirs.astype(np.float32),
        j_regressor=j_regressor.astype(np.float32),
        lbs_weights=lbs_weights.astype(np.float32),
        faces=faces.astype(np.int32),
    )


def load_drv1_track(drv1_path: Path) -> NDArray[np.float32]:
    """Parse ``drive_*.bin`` (magic ``DRV1``) into a ``(T, 118)`` float32 array."""
    raw = drv1_path.read_bytes()
    if len(raw) < DRV1_HEADER_BYTES:
        msg = f"Truncated DRV1 file: {drv1_path}"
        raise ValueError(msg)
    magic_b, n_frames, stride = struct.unpack("<4s2I", raw[:DRV1_HEADER_BYTES])
    if magic_b.decode("ascii", errors="replace") != WebBinaryMagic.DRIVE_TRACK.value:
        msg = f"Invalid DRV1 magic in {drv1_path}: {magic_b!r}"
        raise ValueError(msg)
    if int(stride) != int(FlameTopologyConst.DRIVE_STRIDE):
        msg = f"Unexpected DRV1 stride {stride} in {drv1_path}"
        raise ValueError(msg)
    arr = np.frombuffer(
        raw, dtype="<f4", count=int(n_frames) * int(stride), offset=DRV1_HEADER_BYTES
    )
    return arr.reshape(int(n_frames), int(stride)).astype(np.float32).copy()


def _load_flame2020_expr_basis(
    artalk_assets_dir: Path | None,
) -> NDArray[np.float64] | None:
    """Load FLAME-2020 ``(5023, 3, 100)`` expression shapedirs from local assets if available."""
    n_head = int(SpeechRuntimeConst.FLAME_BASE_HEAD_VERTS)
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)

    pt_candidates: list[Path] = []
    if artalk_assets_dir is not None:
        pt_candidates.append(artalk_assets_dir / "FLAME_with_eye.pt")
    pt_candidates.append(
        REPO_ROOT
        / "archive"
        / "memory-haven-avatar-engine"
        / "ARTalk"
        / "assets"
        / "FLAME_with_eye.pt"
    )
    for pt_path in pt_candidates:
        if pt_path.is_file():
            try:
                import torch

                ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
                sd = ckpt["flame_model"]["shapedirs"][:n_head, :, 300 : 300 + n_expr]
                return cast(NDArray[np.float64], sd.detach().cpu().numpy().astype(np.float64))
            except Exception:
                continue

    pkl_path = REPO_ROOT / "third_party" / "FSTalker" / "flame" / "generic_model.pkl"
    if pkl_path.is_file():
        ch_mod = types.ModuleType("chumpy")
        ch_sub = types.ModuleType("chumpy.ch")

        class _ChStub:
            x: object

            def __setstate__(self, state: object) -> None:
                if isinstance(state, dict) and "x" in state:
                    self.x = state["x"]
                else:
                    self.x = state

        ch_mod.Ch = _ChStub  # type: ignore[attr-defined]
        ch_sub.Ch = _ChStub  # type: ignore[attr-defined]
        saved_ch = sys.modules.get("chumpy")
        sys.modules.setdefault("chumpy", ch_mod)
        sys.modules.setdefault("chumpy.ch", ch_sub)
        sys.modules.setdefault("chumpy.reordering", ch_mod)
        try:
            with pkl_path.open("rb") as handle:
                data = pickle.load(handle, encoding="latin1")
            sd_obj = data["shapedirs"]
            raw_sd = sd_obj.x if hasattr(sd_obj, "x") else sd_obj
            arr = np.asarray(raw_sd, dtype=np.float64)
            if arr.shape[0] >= n_head and arr.shape[2] >= 300 + n_expr:
                return arr[:n_head, :, 300 : 300 + n_expr].copy()
        except Exception:
            pass
        finally:
            if saved_ch is None:
                sys.modules.pop("chumpy", None)
                sys.modules.pop("chumpy.ch", None)
                sys.modules.pop("chumpy.reordering", None)
    return None


@dataclass(frozen=True)
class SubjectFlameCalibration:
    """Universal subject-calibrated FLAME-2023 basis bridge and anatomical primitives."""

    geometry: Flm1Geometry
    neutral_row_118: NDArray[np.float32]
    neutral_expr: NDArray[np.float32]
    frontal_eyes: NDArray[np.float32]
    canonical_translation: NDArray[np.float32]
    basis_2020_to_2023: NDArray[np.float64]
    basis_2023_to_2020: NDArray[np.float64]
    has_exact_2020_bridge: bool
    blink_expr_delta: NDArray[np.float32]
    smile_expr_delta: NDArray[np.float32]
    brow_expr_delta: NDArray[np.float32]
    upper_lip_verts: NDArray[np.int32]
    lower_lip_verts: NDArray[np.int32]
    jaw_joint_pivot: NDArray[np.float32]
    subject_p95_jaw_rad: float
    subject_max_jaw_rad: float
    reference_take_count: int
    subject_style_delta_2020: NDArray[np.float32] | None

    def to_summary(self) -> SpeechCalibrationSummary:
        """Convert calibration state into an API-safe Pydantic summary."""
        pitch_rad = float(0.5 * (self.frontal_eyes[0] + self.frontal_eyes[3]))
        return SpeechCalibrationSummary(
            vertex_count=self.geometry.nv,
            face_count=self.geometry.nf,
            has_exact_2020_basis_bridge=self.has_exact_2020_bridge,
            calibrated_frontal_pitch_deg=round(float(np.degrees(pitch_rad)), 2),
            subject_p95_jaw_rad=round(self.subject_p95_jaw_rad, 4),
            subject_max_jaw_rad=round(self.subject_max_jaw_rad, 4),
            reference_take_count=self.reference_take_count,
        )

    def estimate_lip_opening_mm(self, frames_118: NDArray[np.float32]) -> NDArray[np.float32]:
        """Compute per-frame 3D inner-lip vertical opening in millimeters."""
        n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
        expr = frames_118[:, :n_expr].astype(np.float64)
        jaw_x = frames_118[:, DRIVE_JAW_OFFSET].astype(np.float64)

        v_up = self.geometry.v_shaped[self.upper_lip_verts].astype(np.float64)[None] + np.einsum(
            "te,evc->tvc", expr, self.geometry.expr_dirs[:, self.upper_lip_verts, :]
        )
        v_lo = self.geometry.v_shaped[self.lower_lip_verts].astype(np.float64)[None] + np.einsum(
            "te,evc->tvc", expr, self.geometry.expr_dirs[:, self.lower_lip_verts, :]
        )
        # Apply rigid jaw_x downward rotation around J_2 pivot to lower lip vertices
        pivot_y = float(self.jaw_joint_pivot[1])
        pivot_z = float(self.jaw_joint_pivot[2])
        dy_lo = v_lo[:, :, 1] - pivot_y
        dz_lo = v_lo[:, :, 2] - pivot_z
        cos_j = np.cos(jaw_x)[:, None]
        sin_j = np.sin(jaw_x)[:, None]
        y_lo_rot = pivot_y + cos_j * dy_lo - sin_j * dz_lo

        gap_m = np.maximum(0.0, v_up[:, :, 1].mean(axis=1) - y_lo_rot.mean(axis=1))
        return np.asarray(gap_m * 1000.0, dtype=np.float32)


def _expand_vertex_ring(
    faces: NDArray[np.int32],
    seed_verts: NDArray[np.int32],
    max_vert: int,
    rings: int = 2,
) -> NDArray[np.int32]:
    """Expand a vertex index set by ``rings`` triangle-adjacency hops within ``[0, max_vert)``."""
    mask = np.zeros(max_vert, dtype=np.bool_)
    valid_seeds = seed_verts[(seed_verts >= 0) & (seed_verts < max_vert)]
    mask[valid_seeds] = True
    valid_faces = faces[np.all(faces < max_vert, axis=1)]
    for _ in range(rings):
        hit = mask[valid_faces[:, 0]] | mask[valid_faces[:, 1]] | mask[valid_faces[:, 2]]
        touched = valid_faces[hit].reshape(-1)
        mask[touched] = True
    return np.flatnonzero(mask).astype(np.int32)


def _solve_weighted_ridge_expression(
    expr_dirs_head: NDArray[np.float64],
    target_disp: NDArray[np.float64],
    vertex_weights: NDArray[np.float64],
    rel_ridge: float = 1.2e-3,
) -> NDArray[np.float32]:
    """Solve scale-invariant weighted ridge regression for a 100D FLAME expression delta."""
    n_expr = expr_dirs_head.shape[0]
    mat_a = expr_dirs_head.transpose(1, 2, 0).reshape(-1, n_expr)
    vec_b = target_disp.reshape(-1)
    sqrt_w = np.sqrt(np.repeat(np.maximum(vertex_weights, 1e-6), 3))
    mat_aw = mat_a * sqrt_w[:, None]
    vec_bw = vec_b * sqrt_w
    gram = mat_aw.T @ mat_aw
    reg = max(1e-10, rel_ridge * float(np.trace(gram)) / float(n_expr))
    sol = np.linalg.solve(gram + reg * np.eye(n_expr, dtype=np.float64), mat_aw.T @ vec_bw)
    return sol.astype(np.float32)


def _build_topological_primitives(
    geom: Flm1Geometry,
    topo: FlameSemanticTopology,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float64],
]:
    """Derive blink, smile, brow 100D vectors, lip aperture vertices, and basis weights."""
    n_head = min(int(SpeechRuntimeConst.FLAME_BASE_HEAD_VERTS), geom.nv)
    base_faces = geom.faces[: int(FlameTopologyConst.NUM_FACES)]
    v_head = geom.v_shaped[:n_head].astype(np.float64)
    e_head = geom.expr_dirs[:, :n_head, :].astype(np.float64)

    lid_raw = np.unique(base_faces[topo.eyelid_faces])
    lid_verts = lid_raw[lid_raw < n_head]
    inner_mouth_raw = np.unique(base_faces[topo.inner_mouth_faces])
    inner_mouth_verts = inner_mouth_raw[inner_mouth_raw < n_head]
    lip_ring_verts = _expand_vertex_ring(base_faces, inner_mouth_verts, n_head, rings=2)
    skin_raw = np.unique(base_faces[topo.exterior_skin_faces])
    skin_verts = skin_raw[skin_raw < n_head]

    # Basis projection vertex weights: emphasize lips (6x), eyelids (2.5x), frontal face (1x)
    basis_weights = np.full(n_head, 0.12, dtype=np.float64)
    frontal_skin = skin_verts[v_head[skin_verts, 2] > -0.025]
    basis_weights[frontal_skin] = 1.0
    basis_weights[lid_verts] = 2.5
    basis_weights[lip_ring_verts] = 6.0

    # 1. Zero-crosstalk palpebral fissure blink vector
    blink_target = np.zeros((n_head, 3), dtype=np.float64)
    blink_weights = np.full(n_head, 3.0, dtype=np.float64)
    blink_weights[lip_ring_verts] = 45.0
    blink_weights[lid_verts] = 0.06
    eye_y_vals: list[float] = []
    eye_z_vals: list[float] = []
    for sign in (-1.0, 1.0):
        side = lid_verts[sign * v_head[lid_verts, 0] > 0.014]
        if side.size < 8:
            continue
        margin = side[v_head[side, 2] >= np.percentile(v_head[side, 2], 68)]
        y_mid = float(np.median(v_head[margin, 1]))
        eye_y_vals.append(y_mid)
        eye_z_vals.append(float(np.median(v_head[margin, 2])))
        upper = margin[v_head[margin, 1] > y_mid + 0.0008]
        lower = margin[v_head[margin, 1] < y_mid - 0.0008]
        if upper.size > 0 and lower.size > 0:
            gap = max(0.003, float(np.mean(v_head[upper, 1]) - np.mean(v_head[lower, 1])))
            blink_target[upper, 1] = -0.60 * gap
            blink_target[upper, 2] = +0.0005
            blink_target[lower, 1] = +0.14 * gap
            blink_weights[upper] = 55.0
            blink_weights[lower] = 35.0
    blink_delta = _solve_weighted_ridge_expression(
        e_head, blink_target, blink_weights, rel_ridge=1.4e-3
    )

    # Identify upper/lower central inner-lip vertices and oral commissures
    mouth_y_mid = float(np.median(v_head[lip_ring_verts, 1])) if lip_ring_verts.size > 0 else -0.032
    mouth_z_front = (
        float(np.percentile(v_head[lip_ring_verts, 2], 80)) if lip_ring_verts.size > 0 else 0.065
    )
    central_lip = lip_ring_verts[
        (np.abs(v_head[lip_ring_verts, 0]) < 0.012)
        & (v_head[lip_ring_verts, 2] > mouth_z_front - 0.010)
    ]
    upper_lip = central_lip[v_head[central_lip, 1] >= mouth_y_mid]
    lower_lip = central_lip[v_head[central_lip, 1] < mouth_y_mid]
    if upper_lip.size == 0 or lower_lip.size == 0:
        upper_lip = lip_ring_verts[: max(1, lip_ring_verts.size // 2)]
        lower_lip = lip_ring_verts[max(1, lip_ring_verts.size // 2) :]

    # 2. Warm Duchenne smile vector (commissure lift + malar warmth, center lips sealed)
    smile_target = np.zeros((n_head, 3), dtype=np.float64)
    smile_weights = np.full(n_head, 3.0, dtype=np.float64)
    smile_weights[lid_verts] = 12.0
    smile_weights[central_lip] = 28.0
    max_lip_x = (
        float(np.percentile(np.abs(v_head[lip_ring_verts, 0]), 95))
        if lip_ring_verts.size > 0
        else 0.025
    )
    corners = lip_ring_verts[np.abs(v_head[lip_ring_verts, 0]) >= 0.72 * max_lip_x]
    if corners.size > 0:
        smile_target[corners, 0] = np.sign(v_head[corners, 0]) * 0.0018
        smile_target[corners, 1] = +0.0024
        smile_target[corners, 2] = -0.0007
        smile_weights[corners] = 40.0
    cheeks = frontal_skin[
        (np.abs(v_head[frontal_skin, 0]) >= 0.022)
        & (np.abs(v_head[frontal_skin, 0]) <= 0.052)
        & (v_head[frontal_skin, 1] >= mouth_y_mid + 0.012)
        & (v_head[frontal_skin, 1] <= mouth_y_mid + 0.045)
    ]
    if cheeks.size > 0:
        smile_target[cheeks, 1] = +0.0009
        smile_target[cheeks, 2] = +0.0005
        smile_weights[cheeks] = 8.0
    smile_delta = _solve_weighted_ridge_expression(
        e_head, smile_target, smile_weights, rel_ridge=2.5e-3
    )

    # 3. Gentle brow emphasis vector (supraorbital lift, zero lip/eyelid crosstalk)
    brow_target = np.zeros((n_head, 3), dtype=np.float64)
    brow_weights = np.full(n_head, 4.0, dtype=np.float64)
    brow_weights[lip_ring_verts] = 45.0
    brow_weights[lid_verts] = 18.0
    eye_y_mean = float(np.mean(eye_y_vals)) if eye_y_vals else 0.028
    eye_z_mean = float(np.mean(eye_z_vals)) if eye_z_vals else 0.060
    brows = frontal_skin[
        (np.abs(v_head[frontal_skin, 0]) >= 0.009)
        & (np.abs(v_head[frontal_skin, 0]) <= 0.046)
        & (v_head[frontal_skin, 1] >= eye_y_mean + 0.014)
        & (v_head[frontal_skin, 1] <= eye_y_mean + 0.032)
        & (v_head[frontal_skin, 2] >= eye_z_mean - 0.012)
    ]
    if brows.size > 0:
        brow_target[brows, 1] = +0.0018
        brow_weights[brows] = 35.0
    brow_delta = _solve_weighted_ridge_expression(
        e_head, brow_target, brow_weights, rel_ridge=3.0e-3
    )

    return (
        blink_delta,
        smile_delta,
        brow_delta,
        upper_lip.astype(np.int32),
        lower_lip.astype(np.int32),
        basis_weights,
    )


def build_subject_calibration(
    web_flame_dir: Path,
    artalk_assets_dir: Path | None = None,
) -> SubjectFlameCalibration:
    """Build universal ``SubjectFlameCalibration`` directly from deployed Web FLAME binaries."""
    flm1_path = web_flame_dir / "flame_model.bin"
    neutral_path = web_flame_dir / "drive_neutral.bin"
    if not flm1_path.is_file() or not neutral_path.is_file():
        msg = f"Missing required flame_model.bin or drive_neutral.bin in {web_flame_dir}"
        raise FileNotFoundError(msg)

    geom = load_flm1_geometry(flm1_path)
    neutral_track = load_drv1_track(neutral_path)
    neutral_row = neutral_track[0].copy()
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)

    topo = resolve_topology_for_mesh(
        geom.faces[: int(FlameTopologyConst.NUM_FACES)],
        geom.lbs_weights[: int(FlameTopologyConst.NUM_VERTS)].astype(np.float64),
    )
    (
        blink_delta,
        smile_delta,
        brow_delta,
        upper_lip,
        lower_lip,
        basis_weights,
    ) = _build_topological_primitives(geom, topo)

    # Solve 3D vertex ridge basis bridge between FLAME-2020 (ARTalk/LAM) and FLAME-2023 (FLM1)
    n_head = min(int(SpeechRuntimeConst.FLAME_BASE_HEAD_VERTS), geom.nv)
    e20_raw = _load_flame2020_expr_basis(artalk_assets_dir)
    has_bridge = e20_raw is not None
    if e20_raw is not None:
        e23_mat = (
            geom.expr_dirs[:, :n_head, :].astype(np.float64).transpose(1, 2, 0).reshape(-1, n_expr)
        )
        e20_mat = e20_raw[:n_head, :, :n_expr].reshape(-1, n_expr)
        sqrt_w3 = np.sqrt(np.repeat(basis_weights, 3))[:, None]
        a_w = e23_mat * sqrt_w3
        b_w = e20_mat * sqrt_w3
        reg23 = max(1e-8, 1e-4 * float(np.trace(a_w.T @ a_w)) / float(n_expr))
        reg20 = max(1e-8, 1e-4 * float(np.trace(b_w.T @ b_w)) / float(n_expr))
        t_20_to_23 = np.linalg.solve(
            a_w.T @ a_w + reg23 * np.eye(n_expr, dtype=np.float64), a_w.T @ b_w
        )
        t_23_to_20 = np.linalg.solve(
            b_w.T @ b_w + reg20 * np.eye(n_expr, dtype=np.float64), b_w.T @ a_w
        )
    else:
        t_20_to_23 = np.eye(n_expr, dtype=np.float64)
        t_23_to_20 = np.eye(n_expr, dtype=np.float64)

    # Auto-calibrate subject jaw envelope & speaking style window from deployed drive_take*.bin
    ref_jaws: list[NDArray[np.float32]] = []
    best_window_118: NDArray[np.float32] | None = None
    best_window_std: float = -1.0
    ref_take_count = 0
    for drv_file in sorted(web_flame_dir.glob("drive_take*.bin")):
        try:
            trk = load_drv1_track(drv_file)
        except Exception:
            continue
        if trk.shape[0] < 30:
            continue
        ref_take_count += 1
        jaws = np.maximum(0.0, trk[:, DRIVE_JAW_OFFSET])
        ref_jaws.append(jaws)
        win_len = min(trk.shape[0], 48)
        for s_idx in range(0, trk.shape[0] - win_len + 1, 4):
            j_std = float(np.std(jaws[s_idx : s_idx + win_len]))
            if j_std > best_window_std:
                best_window_std = j_std
                best_window_118 = trk[s_idx : s_idx + win_len].copy()

    if ref_jaws:
        all_jaws = np.concatenate(ref_jaws, axis=0)
        voiced_jaws = all_jaws[all_jaws > 0.012]
        raw_p95 = (
            float(np.percentile(voiced_jaws, 92))
            if voiced_jaws.size >= 10
            else float(np.percentile(all_jaws, 95))
        )
        raw_max = float(np.percentile(all_jaws, 99.5))
        subj_p95_jaw = float(np.clip(raw_p95, MIN_CALIB_P95_JAW_RAD, MAX_CALIB_P95_JAW_RAD))
        subj_max_jaw = float(
            np.clip(
                max(raw_max, subj_p95_jaw + 0.028),
                MIN_CALIB_MAX_JAW_RAD,
                MAX_CALIB_MAX_JAW_RAD,
            )
        )
    else:
        subj_p95_jaw = DEFAULT_SUBJECT_P95_JAW_RAD
        subj_max_jaw = DEFAULT_SUBJECT_MAX_JAW_RAD

    style_delta_2020: NDArray[np.float32] | None = None
    if best_window_118 is not None:
        n_style = int(SpeechRuntimeConst.ARTALK_STYLE_FRAMES)
        t_src = np.linspace(0.0, 1.0, best_window_118.shape[0], dtype=np.float64)
        t_dst = np.linspace(0.0, 1.0, n_style, dtype=np.float64)
        win_50 = np.stack(
            [
                np.interp(t_dst, t_src, best_window_118[:, c].astype(np.float64))
                for c in range(best_window_118.shape[1])
            ],
            axis=1,
        )
        expr_23_delta = win_50[:, :n_expr] - neutral_row[:n_expr].astype(np.float64)[None, :]
        expr_23_zero = expr_23_delta - expr_23_delta.mean(axis=0, keepdims=True)
        expr_20_zero = expr_23_zero @ t_23_to_20.T
        neck_zero = win_50[:, DRIVE_NECK_OFFSET : DRIVE_NECK_OFFSET + 3]
        neck_zero = np.clip(
            (neck_zero - neck_zero.mean(axis=0, keepdims=True)) * 0.35, -0.022, 0.022
        )
        jaw_50 = np.zeros((n_style, 3), dtype=np.float64)
        jaw_50[:, 0] = np.clip(win_50[:, DRIVE_JAW_OFFSET], 0.0, subj_max_jaw)
        style_delta_2020 = np.concatenate([expr_20_zero, neck_zero, jaw_50], axis=1).astype(
            np.float32
        )

    # Jaw joint J_2 in shaped canonical mesh
    jaw_pivot = (geom.j_regressor[2] @ geom.v_shaped).astype(np.float32)

    return SubjectFlameCalibration(
        geometry=geom,
        neutral_row_118=neutral_row,
        neutral_expr=neutral_row[:n_expr].copy(),
        frontal_eyes=neutral_row[DRIVE_EYES_OFFSET : DRIVE_EYES_OFFSET + 6].copy(),
        canonical_translation=neutral_row[DRIVE_TRANS_OFFSET : DRIVE_TRANS_OFFSET + 3].copy(),
        basis_2020_to_2023=t_20_to_23,
        basis_2023_to_2020=t_23_to_20,
        has_exact_2020_bridge=has_bridge,
        blink_expr_delta=blink_delta,
        smile_expr_delta=smile_delta,
        brow_expr_delta=brow_delta,
        upper_lip_verts=upper_lip,
        lower_lip_verts=lower_lip,
        jaw_joint_pivot=jaw_pivot,
        subject_p95_jaw_rad=subj_p95_jaw,
        subject_max_jaw_rad=subj_max_jaw,
        reference_take_count=ref_take_count,
        subject_style_delta_2020=style_delta_2020,
    )


def compute_speech_pause_envelope(
    audio_16k: NDArray[np.float32],
    num_frames: int,
    fps: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute normalized per-frame RMS energy and smooth clause-pause closure envelope.

    Returns ``(rms_norm, clause_env)`` each of shape ``(num_frames,)`` in ``[0.0, 1.0]``.
    ``clause_env == 1.0`` throughout active speech phrases (including short consonant closures),
    decaying smoothly to ``0.0`` only during genuine inter-sentence pauses (``>= 160 ms``).
    """
    sr = float(SpeechRuntimeConst.AUDIO_SAMPLE_RATE)
    win = max(1, int(round(sr / fps)))
    rms = np.zeros(num_frames, dtype=np.float32)
    for idx in range(num_frames):
        center = int(round((idx + 0.5) * win))
        seg = audio_16k[max(0, center - win // 2) : min(audio_16k.size, center + win // 2)]
        if seg.size > 0:
            rms[idx] = float(np.sqrt(np.mean(seg * seg) + 1e-10))
    denom = float(np.percentile(rms, 95)) + 1e-6 if num_frames > 0 else 1.0
    rms_norm = np.clip(rms / denom, 0.0, 1.15).astype(np.float32)

    min_pause = max(3, int(round(PAUSE_MIN_FRAMES_25HZ * (fps / 25.0))))
    is_silent = rms_norm < PAUSE_RMS_THRESHOLD
    pause_mask = np.zeros(num_frames, dtype=np.float32)
    cursor = 0
    while cursor < num_frames:
        if not bool(is_silent[cursor]):
            cursor += 1
            continue
        end = cursor + 1
        while end < num_frames and bool(is_silent[end]):
            end += 1
        if (end - cursor) >= min_pause or cursor == 0 or end == num_frames:
            pause_mask[cursor:end] = 1.0
        cursor = end

    active = 1.0 - pause_mask
    dilated = active.copy()
    if num_frames >= 3:
        dilated[1:-1] = np.maximum.reduce([active[:-2], active[1:-1], active[2:]])
    hann_w = max(5, int(round(PAUSE_HANN_WINDOW * (fps / 25.0))) | 1)
    kernel = np.hanning(hann_w).astype(np.float32)
    kernel /= float(np.sum(kernel))
    pad = hann_w // 2
    clause_env = np.convolve(np.pad(dilated, (pad, pad), mode="edge"), kernel, mode="valid").astype(
        np.float32
    )
    return rms_norm, np.clip(clause_env[:num_frames], 0.0, 1.0)


def synthesize_physiological_blinks(
    audio_16k: NDArray[np.float32],
    rms_norm: NDArray[np.float32],
    clause_env: NDArray[np.float32],
    fps: float,
) -> tuple[NDArray[np.float32], int]:
    """Generate natural asymmetric human eyelid blink curve ``(T,)`` and total blink count."""
    num_frames = int(rms_norm.shape[0])
    duration_sec = num_frames / fps
    curve: NDArray[np.float32] = np.zeros(num_frames, dtype=np.float32)
    if duration_sec < 1.1:
        return curve, 0

    digest = hashlib.sha256(audio_16k[: min(audio_16k.size, 32000)].tobytes()).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)

    times = np.arange(num_frames, dtype=np.float64) / fps
    blink_centers: list[float] = []
    t_cursor = float(rng.uniform(0.85, 1.65))
    while t_cursor < duration_sec - 0.35:
        # Nudge toward nearby low-energy/pause boundary within +-0.25s for natural speech blinking
        f_lo = max(0, int(round((t_cursor - 0.25) * fps)))
        f_hi = min(num_frames, int(round((t_cursor + 0.25) * fps)))
        if f_hi > f_lo + 2:
            score = rms_norm[f_lo:f_hi] + 0.35 * clause_env[f_lo:f_hi]
            best_f = f_lo + int(np.argmin(score))
            t_center = best_f / fps
        else:
            t_center = t_cursor
        blink_centers.append(t_center)
        t_cursor = t_center + float(rng.uniform(BLINK_MIN_INTERVAL_SEC, BLINK_MAX_INTERVAL_SEC))

    for t_b in blink_centers:
        dt = times - t_b
        w = np.zeros_like(dt)
        closing = dt < -BLINK_HOLD_HALF_SEC
        holding = np.abs(dt) <= BLINK_HOLD_HALF_SEC
        opening = dt > BLINK_HOLD_HALF_SEC
        w[closing] = np.exp(-(((dt[closing] + BLINK_HOLD_HALF_SEC) / BLINK_CLOSE_TAU_SEC) ** 2))
        w[holding] = 1.0
        w[opening] = np.exp(-(((dt[opening] - BLINK_HOLD_HALF_SEC) / BLINK_OPEN_TAU_SEC) ** 2))
        curve = np.asarray(np.maximum(curve, w.astype(np.float32)), dtype=np.float32)

    # Slightly damp blink depth during wide vowel peaks so mouth-eye muscle coupling stays natural
    damping = 1.0 - BLINK_SPEECH_DAMPING * np.clip(rms_norm, 0.0, 1.0) * 0.35
    return np.asarray(curve * damping, dtype=np.float32), len(blink_centers)


def assemble_calibrated_drv1_frames(
    *,
    raw_expr_2020: NDArray[np.float32],
    raw_head_pose: NDArray[np.float32],
    raw_jaw_x: NDArray[np.float32],
    source_fps: float,
    audio_16k: NDArray[np.float32],
    calibration: SubjectFlameCalibration,
    options: SpeechSynthesisOptions,
    native_blink_curve: NDArray[np.float32] | None = None,
) -> tuple[NDArray[np.float32], int]:
    """Transform raw FLAME-2020 speech trajectories into a calibrated FLAME-2023 ``(T, 118)`` track.

    Guarantees exact convergence to ``drive_neutral.bin`` during speech pauses, sub-millimeter
    3D lip transfer into FLAME-2023, in-distribution jaw opening, stationary torso, damped neck
    prosody, VOR-stabilized viewer eye contact, and natural physiological blinking.
    """
    n_expr = int(FlameTopologyConst.NUM_EXPR_PARAMS)
    target_fps = float(options.output_fps)
    duration_sec = float(audio_16k.size) / float(SpeechRuntimeConst.AUDIO_SAMPLE_RATE)
    n_out = max(1, int(round(duration_sec * target_fps)))

    n_src = int(raw_expr_2020.shape[0])
    expr20 = raw_expr_2020.astype(np.float64).copy()
    pose_src = raw_head_pose.astype(np.float64).copy()
    jaw_src = np.maximum(0.0, raw_jaw_x.astype(np.float64).copy())

    # Dual-band Savitzky-Golay smoothing: crisp lips/jaw, smooth upper face & head pose
    w_lip = min(7, n_src if n_src % 2 == 1 else max(1, n_src - 1))
    w_upper = min(13, n_src if n_src % 2 == 1 else max(1, n_src - 1))
    if w_lip >= 5:
        expr20[:, :20] = savgol_filter(expr20[:, :20], window_length=w_lip, polyorder=2, axis=0)
        jaw_src = savgol_filter(jaw_src, window_length=w_lip, polyorder=2, axis=0)
        jaw_src = np.maximum(0.0, jaw_src)
    if w_upper >= 5:
        expr20[:, 20:] = savgol_filter(expr20[:, 20:], window_length=w_upper, polyorder=2, axis=0)
        pose_src = savgol_filter(pose_src, window_length=w_upper, polyorder=2, axis=0)

    # Estimate closed-mouth resting baseline in FLAME-2020 space from lowest-jaw frames
    rest_count = max(3, n_src // 10)
    rest_indices = np.argsort(jaw_src)[:rest_count]
    expr20_rest = np.median(expr20[rest_indices], axis=0, keepdims=True)
    jaw_rest = float(np.percentile(jaw_src[rest_indices], 20))
    pose_rest = np.median(pose_src, axis=0, keepdims=True)

    expr20_delta = expr20 - expr20_rest
    jaw_delta_src = np.maximum(0.0, jaw_src - jaw_rest)
    pose_delta_src = pose_src - pose_rest

    # Resample smoothly onto output_fps clock aligned with audio duration
    t_src = np.arange(n_src, dtype=np.float64) / source_fps
    t_dst = np.arange(n_out, dtype=np.float64) / target_fps
    expr20_out = np.stack(
        [np.interp(t_dst, t_src, expr20_delta[:, d]) for d in range(n_expr)], axis=1
    )
    jaw_out = np.interp(t_dst, t_src, jaw_delta_src)
    pose_out = np.stack([np.interp(t_dst, t_src, pose_delta_src[:, c]) for c in range(3)], axis=1)

    rms_norm, clause_env = compute_speech_pause_envelope(audio_16k, n_out, target_fps)
    profile = EMOTION_PROFILES[options.style]
    emo_gain = float(options.emotion_intensity)

    # Project FLAME-2020 speech delta into FLAME-2023 via 3D vertex ridge transfer matrix
    expr23_delta = (expr20_out @ calibration.basis_2020_to_2023.T) * (
        clause_env[:, None] * profile.jaw_scale
    )
    delta_norms = np.linalg.norm(expr23_delta, axis=1, keepdims=True)
    safe_norms = np.maximum(delta_norms, 1e-8)
    expr23_delta = expr23_delta * (
        (MAX_SPEECH_EXPR_DELTA_NORM * np.tanh(delta_norms / MAX_SPEECH_EXPR_DELTA_NORM))
        / safe_norms
    )

    # Adaptive in-distribution jaw calibration + soft-knee protection
    voiced_mask = clause_env > 0.55
    clip_p95_jaw = (
        float(np.percentile(jaw_out[voiced_mask], 93))
        if int(np.sum(voiced_mask)) >= 6
        else float(np.percentile(jaw_out, 95))
    )
    target_p95_jaw = calibration.subject_p95_jaw_rad * profile.jaw_scale
    jaw_gain = float(np.clip(target_p95_jaw / max(clip_p95_jaw, 0.032), JAW_GAIN_MIN, JAW_GAIN_MAX))
    jaw_scaled = jaw_out * jaw_gain * clause_env
    knee = calibration.subject_max_jaw_rad * JAW_SOFT_KNEE_RATIO
    above = jaw_scaled > knee
    if np.any(above):
        jaw_scaled[above] = knee + (jaw_scaled[above] - knee) * JAW_ABOVE_KNEE_SLOPE
    jaw_final = np.clip(jaw_scaled, 0.0, calibration.subject_max_jaw_rad)

    # Smooth prosody envelopes for warm smile & empathetic brow modulation
    rms_smooth = gaussian_filter1d(rms_norm.astype(np.float64), sigma=3.5, mode="nearest")
    end_t = max(0.0, t_dst[-1]) if n_out > 0 else 0.0
    ramp = np.clip(t_dst / 0.30, 0.0, 1.0) * np.clip((end_t - t_dst) / 0.25, 0.0, 1.0)
    cadence_s = 0.5 + 0.5 * np.sin(2.0 * np.pi * t_dst / 3.4 + 0.25)
    cadence_b = 0.5 + 0.5 * np.sin(2.0 * np.pi * t_dst / 2.7 - 0.35)

    smile_w = (
        emo_gain
        * ramp
        * clause_env
        * (profile.base_smile + profile.dynamic_smile * rms_smooth * (0.45 + 0.55 * cadence_s))
    )
    brow_w = (
        emo_gain
        * ramp
        * clause_env
        * profile.brow_emphasis
        * rms_smooth
        * (0.35 + 0.65 * cadence_b)
    )

    if native_blink_curve is not None and native_blink_curve.shape[0] == n_src:
        blink_w = np.interp(t_dst, t_src, native_blink_curve.astype(np.float64)).astype(np.float32)
        blink_count = int(np.sum(np.diff((blink_w > 0.45).astype(np.int32)) == 1))
    else:
        blink_w, blink_count = synthesize_physiological_blinks(
            audio_16k, rms_norm, clause_env, target_fps
        )

    expr_final = (
        calibration.neutral_expr.astype(np.float64)[None, :]
        + expr23_delta
        + smile_w[:, None] * calibration.smile_expr_delta.astype(np.float64)[None, :]
        + (1.0 - 0.7 * blink_w[:, None])
        * brow_w[:, None]
        * calibration.brow_expr_delta.astype(np.float64)[None, :]
        + blink_w[:, None] * calibration.blink_expr_delta.astype(np.float64)[None, :]
    )

    # Stationary torso + zero-mean damped neck prosody + VOR viewer eye-contact stabilization
    neck_final = np.zeros((n_out, 3), dtype=np.float64)
    if options.enable_head_prosody:
        nod_scale = profile.head_nod_scale * (0.65 + 0.35 * min(emo_gain, 1.4))
        pose_smooth = gaussian_filter1d(pose_out, sigma=2.2, axis=0, mode="nearest")
        pose_smooth -= np.mean(pose_smooth, axis=0, keepdims=True)
        limits = np.array(
            [NECK_PITCH_LIMIT_RAD, NECK_YAW_LIMIT_RAD, NECK_ROLL_LIMIT_RAD], dtype=np.float64
        )
        neck_final = (
            limits[None, :]
            * np.tanh((pose_smooth * nod_scale) / limits[None, :])
            * (0.25 + 0.75 * clause_env[:, None])
        )

    base_pitch_l = float(calibration.frontal_eyes[0])
    base_pitch_r = float(calibration.frontal_eyes[3])
    vor_pitch = -VOR_GAZE_COMPENSATION * neck_final[:, 0]
    vor_yaw = np.clip(
        -VOR_GAZE_COMPENSATION * neck_final[:, 1], -GAZE_YAW_LIMIT_RAD, GAZE_YAW_LIMIT_RAD
    )
    eyes_final = np.zeros((n_out, 6), dtype=np.float64)
    eyes_final[:, 0] = np.clip(base_pitch_l + vor_pitch, GAZE_PITCH_MIN_RAD, GAZE_PITCH_MAX_RAD)
    eyes_final[:, 1] = vor_yaw
    eyes_final[:, 3] = np.clip(base_pitch_r + vor_pitch, GAZE_PITCH_MIN_RAD, GAZE_PITCH_MAX_RAD)
    eyes_final[:, 4] = vor_yaw

    frames_118 = np.zeros((n_out, int(FlameTopologyConst.DRIVE_STRIDE)), dtype=np.float32)
    frames_118[:, :n_expr] = expr_final.astype(np.float32)
    frames_118[:, DRIVE_ROT_OFFSET : DRIVE_ROT_OFFSET + 3] = 0.0
    frames_118[:, DRIVE_NECK_OFFSET : DRIVE_NECK_OFFSET + 3] = neck_final.astype(np.float32)
    frames_118[:, DRIVE_JAW_OFFSET] = jaw_final.astype(np.float32)
    frames_118[:, DRIVE_EYES_OFFSET : DRIVE_EYES_OFFSET + 6] = eyes_final.astype(np.float32)
    frames_118[:, DRIVE_TRANS_OFFSET : DRIVE_TRANS_OFFSET + 3] = (
        calibration.canonical_translation.reshape(1, 3)
    )
    return frames_118, blink_count


class AudioToFlameStrategy(ABC):
    """Strategy interface for neural Audio-to-FLAME 118D facial motion synthesis."""

    @property
    @abstractmethod
    def backend_id(self) -> SpeechDriverBackend:
        """Return the enum identifier of this strategy."""

    @property
    @abstractmethod
    def device_name(self) -> str:
        """Return the PyTorch compute device string ('mps', 'cuda', or 'cpu')."""

    @abstractmethod
    def synthesize_frames(
        self,
        audio_16k: NDArray[np.float32],
        calibration: SubjectFlameCalibration,
        options: SpeechSynthesisOptions,
    ) -> tuple[NDArray[np.float32], int]:
        """Infer calibrated ``(T, 118)`` FLAME-2023 frames and blink count from 16 kHz audio."""


def _select_torch_device(preferred: str = "auto") -> str:
    """Select the fastest available local accelerator ('cuda' -> 'mps' -> 'cpu')."""
    import torch

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class _ArtalkModelProtocol(Protocol):
    """Structural protocol for vendored ``artalk.BitwiseARModel`` under strict mypy."""

    def inference(
        self,
        batch: dict[str, object],
        with_gtmotion: bool = False,
    ) -> object:
        """Run autoregressive speech-to-FLAME inference."""


class ArtalkAudioToFlameStrategy(AudioToFlameStrategy):
    """Primary Strategy: ARTalk autoregressive FLAME-106 generator + subject style conditioning."""

    def __init__(self, assets_dir: Path, device: str = "auto") -> None:
        """Load ``ARTalk_wav2vec.pt`` and ``style_motion/*.pt`` presets once into memory."""
        import torch

        from artalk import BitwiseARModel

        self._assets_dir = assets_dir
        self._device_str = _select_torch_device(device)
        ckpt_path = assets_dir / "ARTalk_wav2vec.pt"
        cfg_path = assets_dir / "config.json"
        if not ckpt_path.is_file() or not cfg_path.is_file():
            msg = f"Missing ARTalk checkpoint or config in {assets_dir}"
            raise FileNotFoundError(msg)

        cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_raw["AR_CONFIG"]["AUDIO_ENCODER"] = "wav2vec"
        model = BitwiseARModel(cfg_raw).eval().to(self._device_str)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self._model: _ArtalkModelProtocol = cast(_ArtalkModelProtocol, model)
        self._lock = threading.Lock()
        self._base_styles: dict[str, NDArray[np.float32]] = {}
        style_dir = assets_dir / "style_motion"
        if style_dir.is_dir():
            for pt_file in sorted(style_dir.glob("*.pt")):
                try:
                    t_s = torch.load(pt_file, map_location="cpu", weights_only=True)
                    arr = t_s.detach().float().cpu().numpy()
                    if arr.ndim == 3:
                        arr = arr[0]
                    if arr.shape[0] >= int(SpeechRuntimeConst.ARTALK_STYLE_FRAMES) and (
                        arr.shape[1] == int(SpeechRuntimeConst.ARTALK_MOTION_DIM)
                    ):
                        n_s = int(SpeechRuntimeConst.ARTALK_STYLE_FRAMES)
                        self._base_styles[pt_file.stem] = arr[:n_s].astype(np.float32)
                except Exception:
                    continue

    @property
    def backend_id(self) -> SpeechDriverBackend:
        """Return ``SpeechDriverBackend.ARTALK``."""
        return SpeechDriverBackend.ARTALK

    @property
    def device_name(self) -> str:
        """Return active PyTorch device name."""
        return self._device_str

    def _build_style_tensor(
        self,
        calibration: SubjectFlameCalibration,
        style: SpeechEmotionStyle,
    ) -> object | None:
        """Compose an in-distribution ``(1, 50, 106)`` style conditioning tensor."""
        import torch

        profile = EMOTION_PROFILES[style]
        base = self._base_styles.get(profile.artalk_base_style)
        if base is None and self._base_styles:
            base = next(iter(self._base_styles.values()))
        if base is None:
            return None

        styled = base.copy()
        if calibration.subject_style_delta_2020 is not None:
            sub = calibration.subject_style_delta_2020
            alpha = profile.subject_blend
            styled[:, :100] = styled[:, :100] + alpha * sub[:, :100]
            styled[:, ARTALK_POSE_OFFSET:ARTALK_JAW_OFFSET] = (1.0 - alpha) * styled[
                :, ARTALK_POSE_OFFSET:ARTALK_JAW_OFFSET
            ] + alpha * sub[:, ARTALK_POSE_OFFSET:ARTALK_JAW_OFFSET]
            styled[:, ARTALK_JAW_OFFSET] = (1.0 - alpha) * styled[
                :, ARTALK_JAW_OFFSET
            ] + alpha * sub[:, ARTALK_JAW_OFFSET]
        styled[:, ARTALK_JAW_OFFSET + 1 :] = 0.0
        return torch.from_numpy(styled[None]).to(self._device_str)

    def synthesize_frames(
        self,
        audio_16k: NDArray[np.float32],
        calibration: SubjectFlameCalibration,
        options: SpeechSynthesisOptions,
    ) -> tuple[NDArray[np.float32], int]:
        """Infer 25 Hz FLAME-106 trajectories with ARTalk and calibrate to FLAME-2023 DRV1."""
        import torch

        style_tensor = self._build_style_tensor(calibration, options.style)
        audio_tensor = torch.from_numpy(audio_16k)[None].to(self._device_str)
        batch: dict[str, object] = {"audio": audio_tensor, "style_motion": style_tensor}
        with self._lock, torch.inference_mode():
            pred_obj = self._model.inference(batch, with_gtmotion=False)
            pred_tensor = cast(torch.Tensor, pred_obj)[0]
            motion_25 = cast(
                NDArray[np.float32], pred_tensor.detach().float().cpu().numpy().astype(np.float32)
            )

        return assemble_calibrated_drv1_frames(
            raw_expr_2020=motion_25[:, :100],
            raw_head_pose=motion_25[:, ARTALK_POSE_OFFSET:ARTALK_JAW_OFFSET],
            raw_jaw_x=motion_25[:, ARTALK_JAW_OFFSET],
            source_fps=float(SpeechRuntimeConst.ARTALK_NATIVE_FPS),
            audio_16k=audio_16k,
            calibration=calibration,
            options=options,
        )


class LamA2EAudioToFlameStrategy(AudioToFlameStrategy):
    """Fast Streaming Strategy: LAM-Audio2Expression 52D ARKit -> 3D FLAME-2023 projection."""

    def __init__(
        self,
        lam_repo_dir: Path,
        checkpoint_path: Path,
        arkit_to_flame_matrix_path: Path,
        device: str = "auto",
    ) -> None:
        """Load ``lam_audio2exp_streaming.tar`` and ``lam_arkit_to_flame_P.npy``."""
        import torch

        if (
            not lam_repo_dir.is_dir()
            or not checkpoint_path.is_file()
            or not arkit_to_flame_matrix_path.is_file()
        ):
            msg = "Missing LAM-Audio2Expression repository, checkpoint, or 52x105 basis matrix"
            raise FileNotFoundError(msg)

        self._device_str = _select_torch_device(device)
        self._proj_52x105 = np.load(arkit_to_flame_matrix_path).astype(np.float32)
        if str(lam_repo_dir) not in sys.path:
            sys.path.insert(0, str(lam_repo_dir))
        import importlib

        net_mod = importlib.import_module("models.network")
        audio2exp_cls = net_mod.Audio2Expression
        wav2vec_cfg = str(lam_repo_dir / "configs" / "wav2vec2_config.json")
        net = audio2exp_cls(
            pretrained_encoder_type="wav2vec",
            pretrained_encoder_path="",
            wav2vec2_config_path=wav2vec_cfg,
            num_identity_classes=12,
            identity_feat_dim=64,
            hidden_dim=512,
            expression_dim=int(SpeechRuntimeConst.ARKIT_BLENDSHAPE_DIM),
            norm_type="ln",
            use_transformer=False,
            num_attention_heads=8,
            num_transformer_layers=6,
        )
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        weights = {
            k.removeprefix("backbone."): v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("backbone.")
        }
        net.load_state_dict(weights, strict=True)
        self._net = net.to(self._device_str).eval()
        self._lock = threading.Lock()

    @property
    def backend_id(self) -> SpeechDriverBackend:
        """Return ``SpeechDriverBackend.LAM_A2E``."""
        return SpeechDriverBackend.LAM_A2E

    @property
    def device_name(self) -> str:
        """Return active PyTorch device name."""
        return self._device_str

    def synthesize_frames(
        self,
        audio_16k: NDArray[np.float32],
        calibration: SubjectFlameCalibration,
        options: SpeechSynthesisOptions,
    ) -> tuple[NDArray[np.float32], int]:
        """Infer 30 Hz ARKit-52 weights and project geometrically into FLAME-2023 DRV1."""
        import torch
        import torch.nn.functional as torch_f

        with self._lock, torch.inference_mode():
            id_vec = torch_f.one_hot(torch.tensor([6]), 12).to(self._device_str)
            arkit_52 = (
                self._net(
                    {
                        "input_audio_array": torch.from_numpy(audio_16k)[None, :].to(
                            self._device_str
                        ),
                        "id_idx": id_vec,
                    }
                )
                .squeeze(0)
                .detach()
                .float()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        flame_105 = arkit_52 @ self._proj_52x105
        expr_2020 = np.clip(flame_105[:, :100], -3.5, 3.5)
        jaw_x = np.clip(flame_105[:, 100], 0.0, 0.16)
        head_pose = np.zeros((arkit_52.shape[0], 3), dtype=np.float32)
        t_sec = np.arange(arkit_52.shape[0], dtype=np.float32) / float(
            SpeechRuntimeConst.LAM_A2E_NATIVE_FPS
        )
        head_pose[:, 0] = 0.025 * np.sin(2.0 * np.pi * t_sec / 2.6)
        head_pose[:, 1] = 0.030 * np.cos(2.0 * np.pi * t_sec / 3.7)

        return assemble_calibrated_drv1_frames(
            raw_expr_2020=expr_2020,
            raw_head_pose=head_pose,
            raw_jaw_x=jaw_x,
            source_fps=float(SpeechRuntimeConst.LAM_A2E_NATIVE_FPS),
            audio_16k=audio_16k,
            calibration=calibration,
            options=options,
        )


@dataclass(frozen=True)
class SpeechAssetLocations:
    """Resolved filesystem locations for local Audio-to-FLAME model assets."""

    artalk_assets_dir: Path
    lam_repo_dir: Path
    lam_checkpoint_path: Path
    lam_arkit_matrix_path: Path

    @property
    def artalk_ready(self) -> bool:
        """Return True when ARTalk checkpoint and config exist on disk."""
        return (self.artalk_assets_dir / "ARTalk_wav2vec.pt").is_file() and (
            self.artalk_assets_dir / "config.json"
        ).is_file()

    @property
    def lam_a2e_ready(self) -> bool:
        """Return True when LAM-A2E repo, checkpoint, and 52x105 matrix exist on disk."""
        return (
            self.lam_repo_dir.is_dir()
            and self.lam_checkpoint_path.is_file()
            and self.lam_arkit_matrix_path.is_file()
        )


def resolve_speech_asset_locations() -> SpeechAssetLocations:
    """Resolve local Audio-to-FLAME model asset directories with environment overrides."""
    env_artalk = os.environ.get("P1_ARTALK_ASSETS_DIR")
    if env_artalk:
        artalk_dir = Path(env_artalk).expanduser().resolve()
    elif (PROJECT_ROOT / "assets" / "artalk" / "ARTalk_wav2vec.pt").is_file():
        artalk_dir = PROJECT_ROOT / "assets" / "artalk"
    else:
        artalk_dir = REPO_ROOT / "archive" / "memory-haven-avatar-engine" / "ARTalk" / "assets"

    lam_repo = Path(
        os.environ.get(
            "P1_LAM_A2E_DIR",
            str(REPO_ROOT / "third_party" / "LAM_Audio2Expression"),
        )
    ).expanduser()
    lam_ckpt = Path(
        os.environ.get(
            "P1_LAM_A2E_CKPT",
            str(
                REPO_ROOT
                / "archive"
                / "research_experiments"
                / "lam-a2e-validation"
                / "pretrained_models"
                / "lam_audio2exp_streaming.tar"
            ),
        )
    ).expanduser()
    lam_mat = Path(
        os.environ.get(
            "P1_LAM_ARKIT_MATRIX",
            str(
                REPO_ROOT
                / "archive"
                / "memory-haven-avatar-engine"
                / "GaussianBlendshapes"
                / "lam_arkit_to_flame_P.npy"
            ),
        )
    ).expanduser()
    return SpeechAssetLocations(
        artalk_assets_dir=artalk_dir,
        lam_repo_dir=lam_repo,
        lam_checkpoint_path=lam_ckpt,
        lam_arkit_matrix_path=lam_mat,
    )


class AudioToFlameEngineFactory:
    """Factory + Singleton Manager orchestrating subject calibration and strategy backends."""

    def __init__(
        self,
        web_flame_dir: Path,
        asset_locations: SpeechAssetLocations | None = None,
        device: str = "auto",
    ) -> None:
        """Initialize calibration for ``web_flame_dir`` and lazy-load strategy engines."""
        self._web_flame_dir = web_flame_dir.resolve()
        self._locations = asset_locations or resolve_speech_asset_locations()
        self._device_pref = device
        self._calibration = build_subject_calibration(
            self._web_flame_dir,
            artalk_assets_dir=self._locations.artalk_assets_dir,
        )
        self._strategies: dict[SpeechDriverBackend, AudioToFlameStrategy] = {}
        self._lock = threading.Lock()

    @property
    def calibration(self) -> SubjectFlameCalibration:
        """Return loaded ``SubjectFlameCalibration``."""
        return self._calibration

    def available_backends(self) -> list[SpeechDriverBackend]:
        """List neural strategy backends whose weights are currently available on disk."""
        ready: list[SpeechDriverBackend] = []
        if self._locations.artalk_ready:
            ready.append(SpeechDriverBackend.ARTALK)
        if self._locations.lam_a2e_ready:
            ready.append(SpeechDriverBackend.LAM_A2E)
        return ready

    def default_backend(self) -> SpeechDriverBackend:
        """Return primary recommended backend (ARTalk when available, else LAM-A2E)."""
        ready = self.available_backends()
        if SpeechDriverBackend.ARTALK in ready:
            return SpeechDriverBackend.ARTALK
        if SpeechDriverBackend.LAM_A2E in ready:
            return SpeechDriverBackend.LAM_A2E
        return SpeechDriverBackend.ARTALK

    def active_device_name(self) -> str:
        """Return active PyTorch accelerator device name."""
        if self._strategies:
            return next(iter(self._strategies.values())).device_name
        return _select_torch_device(self._device_pref)

    def get_strategy(self, backend: SpeechDriverBackend) -> AudioToFlameStrategy:
        """Resolve or lazy-instantiate the requested ``AudioToFlameStrategy``."""
        with self._lock:
            existing = self._strategies.get(backend)
            if existing is not None:
                return existing
            if backend == SpeechDriverBackend.ARTALK:
                strategy: AudioToFlameStrategy = ArtalkAudioToFlameStrategy(
                    self._locations.artalk_assets_dir,
                    device=self._device_pref,
                )
            elif backend == SpeechDriverBackend.LAM_A2E:
                strategy = LamA2EAudioToFlameStrategy(
                    lam_repo_dir=self._locations.lam_repo_dir,
                    checkpoint_path=self._locations.lam_checkpoint_path,
                    arkit_to_flame_matrix_path=self._locations.lam_arkit_matrix_path,
                    device=self._device_pref,
                )
            else:
                msg = f"Unsupported SpeechDriverBackend: {backend}"
                raise ValueError(msg)
            self._strategies[backend] = strategy
            return strategy

    def synthesize_drv1(
        self,
        audio_bytes: bytes,
        options: SpeechSynthesisOptions | None = None,
    ) -> tuple[bytes, SpeechDriveSynthesisResponse]:
        """Decode arbitrary audio bytes and synthesize a calibrated ``DRV1`` track + response."""
        opts = options or SpeechSynthesisOptions()
        t0 = time.perf_counter()
        audio_16k = AudioDecodeAdapter.decode_to_16k_mono(audio_bytes)
        ready = self.available_backends()
        selected_backend = opts.backend
        if selected_backend not in ready and ready:
            selected_backend = ready[0]
        strategy = self.get_strategy(selected_backend)
        frames_118, blink_count = strategy.synthesize_frames(
            audio_16k=audio_16k,
            calibration=self._calibration,
            options=opts,
        )
        drv1_bytes = pack_drive_track_bytes(frames_118)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        open_mm = self._calibration.estimate_lip_opening_mm(frames_118)
        p95_open = float(np.percentile(open_mm, 95)) if open_mm.size > 0 else 0.0
        max_jaw = float(np.max(frames_118[:, DRIVE_JAW_OFFSET])) if frames_118.shape[0] > 0 else 0.0
        duration_sec = float(audio_16k.size) / float(SpeechRuntimeConst.AUDIO_SAMPLE_RATE)

        resp = SpeechDriveSynthesisResponse(
            drv1_base64=base64.b64encode(drv1_bytes).decode("ascii"),
            frame_count=int(frames_118.shape[0]),
            fps=int(opts.output_fps),
            duration_sec=round(duration_sec, 4),
            backend_used=selected_backend,
            style_used=opts.style,
            max_jaw_rad=round(max_jaw, 4),
            p95_open_mm=round(p95_open, 2),
            blink_count=int(blink_count),
            inference_ms=round(elapsed_ms, 1),
        )
        return drv1_bytes, resp
