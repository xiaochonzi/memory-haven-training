"""Strongly-typed Pydantic V2 schemas for P1 pipeline configuration and manifests."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from p1_training.enums import (
    FlameTopologyConst,
    SpeechDriverBackend,
    SpeechEmotionStyle,
    SpeechRuntimeConst,
    TrackingConst,
    TrainingConst,
)


class P1PipelinePaths(BaseModel):
    """Resolved input, intermediate, and output directory layout for one P1 training run."""

    project_root: Path = Field(..., description="Absolute path to the p1-training project root.")
    vhap_src_dir: Path = Field(..., description="Vendored VHAP package directory under src/vhap.")
    gaussian_avatars_dir: Path = Field(
        ..., description="Vendored GaussianAvatars directory under src/gaussian_avatars."
    )
    flame_assets_dir: Path = Field(
        ..., description="Shared FLAME-2023 assets directory under assets/flame."
    )
    orbit_dir: Path = Field(
        ..., description="Subject Stage A-F orbit dataset directory (e.g. dataset_207_colmap)."
    )
    face_dynamic_dir: Path = Field(
        ..., description="Subject face_dynamic directory containing takes/take_XXXX/video.mp4."
    )
    work_dir: Path = Field(..., description="Intermediate workspace directory for this run.")
    vhap_data_dir: Path = Field(
        ..., description="Extracted frames + alpha_maps directory for VHAP."
    )
    vhap_out_dir: Path = Field(..., description="VHAP tracker output directory per take.")
    vhap_export_dir: Path = Field(..., description="VHAP NeRF-style export directory per take.")
    merged_dir: Path = Field(
        ..., description="Merged GaussianAvatars DynamicNerf dataset directory."
    )
    gv_out_dir: Path = Field(
        ..., description="GaussianAvatars model & checkpoint output directory."
    )
    web_out_dir: Path = Field(
        ..., description="Target web public/flame directory for binary exports."
    )
    outer_ply_path: Path | None = Field(
        default=None,
        description="Optional Stage-E P0 avatar_360.ply for co-rasterized 360 outer shell.",
    )


class TakeTimestepRange(BaseModel):
    """Inclusive timestep index range assigned to one dynamic take inside the merged dataset."""

    take_name: str = Field(..., description="Take directory identifier (e.g. take_0002).")
    start_timestep: int = Field(..., ge=1, description="First inclusive timestep index in merged.")
    end_timestep: int = Field(..., ge=1, description="Last inclusive timestep index in merged.")
    alignment_scale: float = Field(
        ...,
        gt=0.0,
        description="Umeyama similarity scale factor mapping VHAP world -> orbit world.",
    )
    alignment_translation: list[float] = Field(
        ..., min_length=3, max_length=3, description="Umeyama translation vector (meters)."
    )
    skin_rgb_gain: list[float] = Field(
        default_factory=lambda: [1.0, 1.0, 1.0],
        min_length=3,
        max_length=3,
        description="Per-channel RGB gain harmonizing dynamic take facial skin tone to orbit.",
    )


class MergeManifest(BaseModel):
    """Metadata emitted by ``merge.py`` describing the assembled GaussianAvatars dataset."""

    total_frames: int = Field(..., ge=1, description="Total frames in transforms_train.json.")
    orbit_frames: int = Field(..., ge=1, description="Number of static orbit frames at timestep 0.")
    total_timesteps: int = Field(
        ..., ge=1, description="Total unique timesteps (1 static + dynamic frames)."
    )
    num_verts: int = Field(
        default=int(FlameTopologyConst.NUM_VERTS),
        description="FLAME vertex count including procedural teeth.",
    )
    num_faces: int = Field(
        default=int(FlameTopologyConst.NUM_FACES),
        description="FLAME triangle count including procedural teeth.",
    )
    takes: list[TakeTimestepRange] = Field(
        ..., description="Ordered list of merged dynamic takes with inclusive timestep ranges."
    )
    outer_shell_splats: int = Field(
        default=0,
        ge=0,
        description="Count of P0 outer-shell Gaussians staged for co-rasterization (0 = disabled).",
    )
    active_inner_faces: int = Field(
        default=int(FlameTopologyConst.NUM_FACES),
        ge=1,
        description="Count of trainable inner-face FLAME triangles.",
    )


class TrackingConfig(BaseModel):
    """Hyperparameters governing frame extraction, RVM alpha matting, and VHAP tracking."""

    fps: int = Field(
        default=int(TrackingConst.TRACK_FPS),
        ge=1,
        le=60,
        description="Frame extraction rate in frames per second.",
    )
    landmark_njobs: int = Field(
        default=int(TrackingConst.VHAP_LANDMARK_NJOBS),
        ge=1,
        description="Worker count for VHAP STAR 68-point facial landmark detection.",
    )
    photometric: bool = Field(
        default=True,
        description="Enable two-stage coarse-to-fine landmark + photometric VHAP refinement.",
    )


class SequenceArticulationReport(BaseModel):
    """Automatic kinematic articulation & gaze quality verification metrics for a tracked take."""

    take_name: str = Field(..., description="Dynamic take identifier.")
    num_frames: int = Field(..., ge=1, description="Number of tracked frames in the sequence.")
    lmk2d_open_range_norm: float = Field(
        ...,
        ge=0.0,
        description="95th-5th percentile 2D inner-lip vertical opening normalized by eye span.",
    )
    flame3d_open_max_mm: float = Field(
        ..., ge=0.0, description="Maximum tracked 3D FLAME inner-lip vertical gap in millimeters."
    )
    flame3d_open_range_mm: float = Field(
        ...,
        ge=0.0,
        description="95th-5th percentile tracked 3D FLAME inner-lip vertical gap in millimeters.",
    )
    jaw_pose_max_rad: float = Field(
        ..., ge=0.0, description="Maximum tracked jaw_pose[:, 0] opening angle in radians."
    )
    lip_open_correlation: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Pearson correlation between 2D landmark lip opening and 3D FLAME lip opening.",
    )
    pupil_valid_ratio: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of frames with open-eye subpixel 2D pupil gaze supervision.",
    )


class TrainingConfig(BaseModel):
    """Hyperparameters governing GaussianAvatars training."""

    iterations: int = Field(
        default=int(TrainingConst.ITERATIONS),
        ge=1,
        description="Total GaussianAvatars training iterations.",
    )
    save_interval: int = Field(
        default=int(TrainingConst.SAVE_INTERVAL),
        ge=1,
        description="Checkpoint and point_cloud.ply save interval.",
    )
    resolution_scale: int = Field(
        default=int(TrainingConst.RESOLUTION_SCALE),
        ge=1,
        description="Image downscale factor (-r 1 = native 1080x1920 full-frame).",
    )
    sh_degree: int = Field(
        default=int(TrainingConst.SH_DEGREE),
        ge=0,
        le=3,
        description="Maximum spherical harmonics degree during training.",
    )
    white_background: bool = Field(
        default=True,
        description="Render against white background matching white-composited training images.",
    )


class FlameAssetStatus(BaseModel):
    """Presence check summary for required FLAME-2023 asset files."""

    assets_dir: Path = Field(..., description="Checked FLAME assets directory.")
    present_files: list[str] = Field(..., description="Required asset filenames found on disk.")
    missing_files: list[str] = Field(..., description="Required asset filenames missing on disk.")

    @property
    def is_complete(self) -> bool:
        """Return True when every required FLAME-2023 file is present."""
        return len(self.missing_files) == 0


class WebExportSummary(BaseModel):
    """Summary of binary artifacts exported for ``avatar-360-web`` ``?flame=1`` mode."""

    iteration: int = Field(..., ge=1, description="Checkpoint iteration exported.")
    gaussian_count: int = Field(
        ..., ge=1, description="Number of exported triangle-bound Gaussians."
    )
    face_count: int = Field(..., ge=1, description="FLAME triangle count.")
    gv_avatar_path: Path = Field(..., description="Path to exported gv_avatar.bin (GVA1).")
    flame_model_path: Path = Field(..., description="Path to exported flame_model.bin (FLM1).")
    drive_track_paths: dict[str, Path] = Field(
        ..., description="Mapping from track label (neutral/take_XXXX) to exported DRV1 file."
    )
    outer_shell_splat_count: int = Field(
        default=0,
        ge=0,
        description="Number of P0 outer-shell Gaussians fused into unified gv_avatar.bin.",
    )
    used_finetuned_params: bool = Field(
        ...,
        description="True when drive tracks and shape come from finetuned post-training FLAME.",
    )


class SpeechSynthesisOptions(BaseModel):
    """Runtime control parameters for neural Audio-to-FLAME 118D speech synthesis."""

    backend: SpeechDriverBackend = Field(
        default=SpeechDriverBackend.ARTALK,
        description="Neural Audio-to-FLAME strategy backend used to infer facial motion.",
    )
    style: SpeechEmotionStyle = Field(
        default=SpeechEmotionStyle.SUBJECT_NATURAL,
        description="Speaking style and emotional prosody conditioning preset.",
    )
    emotion_intensity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.8,
        description="Multiplier scaling emotional smile, brow emphasis, and prosody amplitude.",
    )
    enable_head_prosody: bool = Field(
        default=True,
        description="Fold subtle zero-mean conversational head nods into neck_pose.",
    )
    output_fps: int = Field(
        default=int(SpeechRuntimeConst.DEFAULT_OUTPUT_FPS),
        ge=15,
        le=60,
        description="Target output frame rate in Hz for the synthesized DRV1 track.",
    )


class SpeechStyleDescriptor(BaseModel):
    """UI-facing metadata describing one selectable FLAME speaking style."""

    style_id: SpeechEmotionStyle = Field(..., description="Unique emotion/style enum key.")
    label: str = Field(..., description="Human-readable Chinese display label.")
    badge: str = Field(..., description="Short emotion tag shown on the preset pill.")
    description: str = Field(..., description="Concise explanation of lip/brow/smile modulation.")


class SpeechCalibrationSummary(BaseModel):
    """Subject-specific FLAME-2023 calibration summary derived from deployed Web binaries."""

    vertex_count: int = Field(..., ge=1, description="Vertex count in loaded flame_model.bin.")
    face_count: int = Field(..., ge=1, description="Triangle count in loaded flame_model.bin.")
    has_exact_2020_basis_bridge: bool = Field(
        ...,
        description="True when FLAME-2020 -> FLAME-2023 3D vertex ridge transfer matrix is active.",
    )
    calibrated_frontal_pitch_deg: float = Field(
        ..., description="Calibrated straight-ahead conjugate eyeball pitch angle in degrees."
    )
    subject_p95_jaw_rad: float = Field(
        ..., ge=0.0, description="95th-percentile in-distribution jaw opening angle in radians."
    )
    subject_max_jaw_rad: float = Field(
        ..., ge=0.0, description="Maximum safe in-distribution jaw opening angle in radians."
    )
    reference_take_count: int = Field(
        ..., ge=0, description="Number of deployed DRV1 speaking tracks used for style anchoring."
    )


class SpeechHealthStatus(BaseModel):
    """Health and capability report returned by ``GET /api/flame-speech/health``."""

    status: str = Field(..., description="Service readiness label ('ok' or 'degraded').")
    device: str = Field(..., description="Active PyTorch compute device ('mps', 'cuda', or 'cpu').")
    default_backend: SpeechDriverBackend = Field(
        ..., description="Recommended default Audio-to-FLAME strategy backend."
    )
    available_backends: list[SpeechDriverBackend] = Field(
        ..., description="Backends whose model weights are present and ready for inference."
    )
    styles: list[SpeechStyleDescriptor] = Field(
        ..., description="Available speaking emotion/style presets."
    )
    calibration: SpeechCalibrationSummary = Field(
        ..., description="Loaded subject FLAME-2023 calibration metrics."
    )


class SpeechDriveSynthesisResponse(BaseModel):
    """Synthesized FLAME-2023 ``DRV1`` 118D track payload returned to the WebGL2 client."""

    drv1_base64: str = Field(
        ..., description="Base64-encoded binary DRV1 file (12B header + frame_count*118 float32)."
    )
    frame_count: int = Field(..., ge=1, description="Number of synthesized 118D FLAME frames.")
    fps: int = Field(..., ge=15, le=60, description="Synthesized track frame rate in Hz.")
    duration_sec: float = Field(..., gt=0.0, description="Decoded audio duration in seconds.")
    backend_used: SpeechDriverBackend = Field(
        ..., description="Audio-to-FLAME strategy backend that produced this sequence."
    )
    style_used: SpeechEmotionStyle = Field(
        ..., description="Speaking emotion/style applied during synthesis."
    )
    max_jaw_rad: float = Field(
        ..., ge=0.0, description="Peak jaw_pose[0] opening angle in radians across the clip."
    )
    p95_open_mm: float = Field(
        ..., ge=0.0, description="95th-percentile 3D inner-lip vertical opening in millimeters."
    )
    blink_count: int = Field(
        ..., ge=0, description="Number of natural physiological blinks synthesized."
    )
    inference_ms: float = Field(
        ..., ge=0.0, description="End-to-end audio decode + neural inference wall time in ms."
    )


class FlameSpeechPresetItem(BaseModel):
    """One prebaked unseen-audio FLAME 118D speech preset served under ``/flame/``."""

    preset_id: str = Field(..., description="Unique preset identifier (e.g. warm_joy).")
    label: str = Field(..., description="Human-readable Chinese preset title.")
    badge: str = Field(..., description="Short emotion or backend badge.")
    style: SpeechEmotionStyle = Field(..., description="Emotion style used when synthesizing.")
    backend: SpeechDriverBackend = Field(..., description="Neural backend used to synthesize DRV1.")
    description: str = Field(..., description="Preset description shown in the FLAME control card.")
    audio_url: str = Field(..., description="Public URL to the speech audio file.")
    drv_url: str = Field(..., description="Public URL to the prebaked DRV1 binary track.")
    duration_sec: float = Field(..., gt=0.0, description="Clip duration in seconds.")
    frame_count: int = Field(..., ge=1, description="Frame count inside the DRV1 binary.")
    fps: int = Field(..., ge=15, le=60, description="Frame rate of the DRV1 binary in Hz.")


class FlameSpeechPresetManifest(BaseModel):
    """Manifest listing instant-play unseen-audio FLAME 118D speech presets."""

    version: str = Field(default="1.0.0", description="Manifest schema version.")
    presets: list[FlameSpeechPresetItem] = Field(
        ..., description="Ordered list of prebaked unseen-audio FLAME speech presets."
    )
