"""Strongly-typed Pydantic V2 schemas for static 360-degree orbit reconstruction."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from p1_training.orbit.enums import (
    BrushAlphaMode,
    CameraModelType,
    MattingBackendType,
    OrbitRingType,
    PoseValidationStatus,
    SphericalHarmonicsDegree,
    TakeIdentifier,
)


class PinholeIntrinsics(BaseModel):
    """Pinhole camera intrinsic parameters for a specific image resolution."""

    model_config = ConfigDict(extra="forbid")

    width_px: int = Field(..., ge=1, description="Image width in pixels")
    height_px: int = Field(..., ge=1, description="Image height in pixels")
    fx: float = Field(..., gt=0.0, description="Horizontal focal length in pixels")
    fy: float = Field(..., gt=0.0, description="Vertical focal length in pixels")
    cx: float = Field(..., gt=0.0, description="Principal point X coordinate in pixels")
    cy: float = Field(..., gt=0.0, description="Principal point Y coordinate in pixels")


class RawFrameJsonlRecord(BaseModel):
    """Strongly-typed representation of a single row in takes/take_XXXX/frames.jsonl."""

    model_config = ConfigDict(extra="ignore")

    video_frame_index: int = Field(..., ge=0, description="Zero-based video frame index")
    relative_seconds: float = Field(..., ge=0.0, description="Timestamp in seconds from take start")
    camera_to_world: list[float] = Field(
        ..., min_length=16, max_length=16, description="16-float column-major ARKit c2w matrix"
    )
    intrinsics: list[float] = Field(
        ..., min_length=9, max_length=9, description="9-float row-major sensor intrinsics matrix"
    )


class SelectedKeyframe(BaseModel):
    """Metadata and calibrated pose for a single selected training keyframe."""

    model_config = ConfigDict(extra="forbid")

    frame_id: int = Field(..., ge=0, description="Sequential dataset frame ID (0..N-1)")
    image_name: str = Field(..., min_length=1, description="Image filename (e.g. frame_000000.png)")
    take_id: TakeIdentifier = Field(..., description="Source take directory identifier")
    ring_type: OrbitRingType = Field(..., description="Orbit ring type")
    source_frame_index: int = Field(..., ge=0, description="Zero-based frame index in source video")
    sector_index: int = Field(
        ..., ge=0, lt=256, description="Azimuthal sector index within the orbit ring"
    )
    yaw_deg: float = Field(
        ..., ge=0.0, lt=360.0, description="Horizontal orbit yaw angle in degrees"
    )
    pitch_deg: float = Field(..., description="Vertical elevation pitch angle in degrees")
    angular_speed_rad_s: float = Field(
        ..., ge=0.0, description="Instantaneous camera angular speed in rad/s"
    )
    sharpness_score: float = Field(
        ..., ge=0.0, description="Foreground Laplacian/contrast sharpness score"
    )
    eye_aspect_ratio: float = Field(
        ..., ge=0.0, description="Detected Eye Aspect Ratio (EAR) or default 0.30"
    )
    is_blinking: bool = Field(..., description="Whether the frame was flagged as a blink")
    selection_score: float = Field(
        ..., ge=0.0, description="Combined covisible sharpness selection score"
    )
    intrinsics_portrait: PinholeIntrinsics = Field(
        ..., description="Full-frame portrait 1080x1920 intrinsics"
    )
    c2w_arkit_centered: list[float] = Field(
        ...,
        min_length=16,
        max_length=16,
        description="Row-major 4x4 camera-to-world matrix in centered ARKit world coordinates",
    )
    qvec_colmap_w2c: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Unit quaternion (qw, qx, qy, qz) of COLMAP world-to-camera rotation",
    )
    tvec_colmap_w2c: list[float] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Translation vector (tx, ty, tz) of COLMAP world-to-camera transform",
    )


class ReferencePresetView(BaseModel):
    """Preset camera angle and reference ground-truth frame exported for avatar-360-web."""

    model_config = ConfigDict(extra="forbid")

    preset_id: str = Field(..., min_length=1, description="Unique preset view identifier")
    label: str = Field(..., min_length=1, description="Display label in Chinese for the web viewer")
    yaw_deg: float = Field(..., description="Target orbit yaw angle in degrees")
    pitch_deg: float = Field(..., description="Target orbit pitch angle in degrees")
    distance_m: float = Field(
        ..., gt=0.0, description="Recommended camera orbit distance in meters"
    )
    reference_image_url: str = Field(
        ..., min_length=1, description="Relative web path to reference image"
    )
    source_frame_id: int = Field(..., ge=0, description="Matched dataset frame_id")


class StageASelectorSummary(BaseModel):
    """Summary report produced by Stage A (3-ring x 72-sector selection and 58-point face lock)."""

    model_config = ConfigDict(extra="forbid")

    dataset_dir: str = Field(..., min_length=1, description="Output dataset directory path")
    total_selected_frames: int = Field(..., ge=1, description="Total number of selected keyframes")
    per_ring_counts: dict[str, int] = Field(..., description="Selected frame count per orbit ring")
    reference_gaze_center_arkit_m: list[float] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Triangulated gaze intersection center (x, y, z) of EYE_LEVEL_ORBIT in meters",
    )
    ring_center_offsets_m: dict[str, list[float]] = Field(
        ...,
        description="Per-ring gaze center translation offset relative to EYE_LEVEL_ORBIT in meters",
    )
    blink_rejected_count: int = Field(
        ..., ge=0, description="Number of candidate frames rejected due to blinking"
    )
    frontal_58_landmark_frames: int = Field(
        ..., ge=0, description="Number of frontal frames with valid 58-point facial landmarks"
    )
    face_pose_refinement_applied: bool = Field(
        default=False,
        description="Whether experimental facial-landmark PnP camera corrections were applied",
    )
    face_58_reproj_error_before_median_px: float = Field(
        ...,
        ge=0.0,
        description="Diagnostic median landmark reprojection error before candidate PnP (px)",
    )
    face_58_reproj_error_after_median_px: float = Field(
        ...,
        ge=0.0,
        description="Diagnostic median landmark reprojection error after candidate PnP (px)",
    )
    keyframes: list[SelectedKeyframe] = Field(
        ..., description="All selected keyframes ordered monotonically"
    )
    preset_views: list[ReferencePresetView] = Field(
        ..., description="Exported reference preset views for web viewer"
    )


class StageBMattingSummary(BaseModel):
    """Summary report produced by Stage B (Guided-filter portrait matting & dual-format masks)."""

    model_config = ConfigDict(extra="forbid")

    dataset_dir: str = Field(
        ..., min_length=1, description="Dataset directory containing images and masks"
    )
    backend_used: MattingBackendType = Field(
        ..., description="Segmentation and matting backend executed"
    )
    processed_frames: int = Field(
        ..., ge=1, description="Number of frames processed into RGBA + colmap_masks"
    )
    guided_filter_radius: int = Field(
        ..., ge=1, description="Radius of edge-preserving guided filter in pixels"
    )
    mean_foreground_coverage_ratio: float = Field(
        ..., ge=0.0, le=1.0, description="Mean ratio of foreground pixels across all frames"
    )
    within_ring_exposure_diff_before: float = Field(
        ...,
        ge=0.0,
        description="Mean adjacent frame foreground luma difference before harmonic lock",
    )
    within_ring_exposure_diff_after: float = Field(
        ...,
        ge=0.0,
        description="Mean adjacent frame foreground luma difference after harmonic lock",
    )


class StageCColmapBaSummary(BaseModel):
    """Summary report produced by Stage C (OOOSplat COLMAP 4.2.1 Masked SIFT + Ceres BA)."""

    model_config = ConfigDict(extra="forbid")

    dataset_dir: str = Field(
        ..., min_length=1, description="Dataset directory containing calibrated sparse/0"
    )
    camera_model: CameraModelType = Field(..., description="COLMAP camera model used")
    registered_frames: int = Field(..., ge=1, description="Number of registered images in sparse/0")
    total_input_frames: int = Field(..., ge=1, description="Total number of input images")
    loop_detection_enabled: bool = Field(
        ..., description="Whether 256K vocabulary tree loop detection was used"
    )
    triangulated_points_before_ba: int = Field(
        ..., ge=1, description="Number of 3D points triangulated before Ceres Global BA"
    )
    triangulated_points_after_ba: int = Field(
        ..., ge=1, description="Number of 3D points retained after Ceres BA and 2.2px filtering"
    )
    mean_reprojection_error_before_px: float = Field(
        ..., ge=0.0, description="Mean reprojection error before Ceres BA in pixels"
    )
    mean_reprojection_error_after_px: float = Field(
        ..., ge=0.0, description="Mean reprojection error after Ceres BA and filtering in pixels"
    )
    umeyama_scale_factor: float = Field(
        ..., gt=0.0, description="7-DoF Umeyama metric alignment scale factor"
    )
    median_camera_translation_step_mm: float = Field(
        ...,
        ge=0.0,
        description="Median camera position correction relative to prior in millimeters",
    )
    median_camera_rotation_step_deg: float = Field(
        ..., ge=0.0, description="Median camera rotation correction relative to prior in degrees"
    )
    validation_status: PoseValidationStatus = Field(
        ..., description="Photometric and reprojection validation status"
    )


class StageDDensifySummary(BaseModel):
    """Summary report produced by Stage D (Visual Hull carving & hair seed densification)."""

    model_config = ConfigDict(extra="forbid")

    dataset_dir: str = Field(
        ..., min_length=1, description="Dataset directory containing densified points3D.txt"
    )
    colmap_base_points: int = Field(
        ..., ge=1, description="Number of base COLMAP triangulated points"
    )
    supplemental_edge_points: int = Field(
        ..., ge=0, description="Number of high-gradient edge seed points added"
    )
    supplemental_interior_points: int = Field(
        ..., ge=0, description="Number of smooth hair/interior seed points added"
    )
    voxel_size_mm: float = Field(..., gt=0.0, description="Spatial hash voxel size in millimeters")
    visual_hull_min_ratio: float = Field(
        ...,
        gt=0.0,
        le=1.0,
        description="Minimum fraction of views where a seed point falls inside mask",
    )
    final_seed_points: int = Field(
        ..., ge=1, description="Total 3D seed points written to sparse/0/points3D.txt"
    )


class BrushTrainingConfig(BaseModel):
    """Configuration parameters for local OOOBrush static 360-degree 3DGS training."""

    model_config = ConfigDict(extra="forbid")

    total_train_iters: int = Field(
        default=20000, ge=100, description="Total Brush optimization iterations"
    )
    refine_every: int = Field(default=200, ge=50, description="Gaussian densification interval")
    growth_stop_iter: int = Field(
        default=14000, ge=100, description="Iteration at which Gaussian splitting stops"
    )
    growth_grad_threshold: float = Field(
        default=0.002,
        gt=0.0,
        description="Positional gradient threshold for Gaussian densification",
    )
    growth_select_fraction: float = Field(
        default=0.12,
        gt=0.0,
        le=1.0,
        description="Fraction of candidate Gaussians selected for splitting",
    )
    max_splats: int = Field(default=420000, ge=10000, description="Maximum Gaussian budget")
    max_resolution: int = Field(
        default=1920, ge=512, description="Maximum image dimension loaded during training"
    )
    alpha_mode: BrushAlphaMode = Field(
        default=BrushAlphaMode.TRANSPARENT, description="Alpha channel supervision mode"
    )
    match_alpha_weight: float = Field(
        default=0.5, ge=0.0, description="L1 alpha matching loss weight"
    )
    sh_degree: SphericalHarmonicsDegree = Field(
        default=SphericalHarmonicsDegree.DEGREE_1, description="Spherical harmonics degree"
    )


class StageEBrushTrainSummary(BaseModel):
    """Summary report produced by Stage E (local Brush training + Visual Hull PLY pruning)."""

    model_config = ConfigDict(extra="forbid")

    raw_ply_path: str = Field(..., min_length=1, description="Path to raw Brush-exported PLY")
    final_ply_path: str = Field(
        ..., min_length=1, description="Path to pruned, centered static avatar_360.ply"
    )
    raw_splat_count: int = Field(
        ..., ge=1, description="Gaussian count before Visual Hull & bust pruning"
    )
    final_splat_count: int = Field(..., ge=1, description="Gaussian count in final avatar_360.ply")
    floaters_removed_count: int = Field(
        ..., ge=0, description="Number of out-of-hull floaters pruned"
    )
    aabb_min_m: list[float] = Field(
        ..., min_length=3, max_length=3, description="Final AABB minimum (x, y, z) in m"
    )
    aabb_max_m: list[float] = Field(
        ..., min_length=3, max_length=3, description="Final AABB maximum (x, y, z) in m"
    )
    training_config: BrushTrainingConfig = Field(
        ..., description="Brush training configuration used"
    )


class StageFFlameAlignSummary(BaseModel):
    """Summary of static multi-view FLAME canonical alignment & NeRSemble transforms export."""

    model_config = ConfigDict(extra="forbid")

    transforms_json_path: str = Field(
        ..., min_length=1, description="Path to exported NeRSemble transforms_train.json"
    )
    flame_param_npz_path: str = Field(
        ..., min_length=1, description="Path to exported canonical flame_param/00000.npz"
    )
    flame_landmark_fit_rmse_mm: float = Field(
        ...,
        ge=0.0,
        description="3D facial landmark alignment RMSE between FLAME and COLMAP in millimeters",
    )
    flame_scale: float = Field(
        ..., gt=0.0, description="Rigid scale factor aligning FLAME to COLMAP metric frame"
    )
    camera_count: int = Field(
        ..., ge=1, description="Number of multi-view orbit cameras written to transforms_train.json"
    )


class OrbitPipelineSummary(BaseModel):
    """End-to-end summary report across static orbit reconstruction Stages A through F0."""

    model_config = ConfigDict(extra="forbid")

    stage_a: StageASelectorSummary = Field(
        ..., description="Stage A keyframe selection & face lock summary"
    )
    stage_b: StageBMattingSummary = Field(
        ..., description="Stage B matting & mask generation summary"
    )
    stage_c: StageCColmapBaSummary = Field(
        ..., description="Stage C COLMAP 4.2.1 global BA summary"
    )
    stage_d: StageDDensifySummary = Field(..., description="Stage D seed densification summary")
    stage_e: StageEBrushTrainSummary = Field(
        ..., description="Stage E Brush training & PLY export summary"
    )
    stage_f_flame: StageFFlameAlignSummary = Field(
        ..., description="Stage F0 static FLAME canonical alignment & NeRSemble export summary"
    )


class OrbitPathsConfig(BaseModel):
    """File system paths for running static 360-degree orbit reconstruction."""

    model_config = ConfigDict(extra="forbid")

    samples_orbit_dir: Path = Field(..., description="Path to subject appearance_orbit directory")
    orbit_workspace_dir: Path = Field(
        ..., description="Output directory for dataset_207_colmap and brush_export artifacts"
    )
    static_ply_output_path: Path = Field(
        ..., description="Destination path for pruned static avatar_360.ply outer-shell base"
    )
    web_public_dir: Path = Field(
        ..., description="Path to avatar-360-web/public directory for ref-views and metadata"
    )
    colmap_bin: Path = Field(..., description="Path to native COLMAP 4.2.1 binary")
    vocab_tree_path: Path = Field(..., description="Path to 256K FAISS vocabulary tree binary")
    brush_bin: Path = Field(..., description="Path to native OOOBrush binary")


class ViewerModelMetadata(BaseModel):
    """Metadata JSON exported for avatar-360-web preset camera views and COLMAP telemetry."""

    model_config = ConfigDict(extra="forbid")

    model_url: str = Field(..., min_length=1, description="Web path to static PLY")
    splat_count: int = Field(..., ge=1, description="Final pruned Gaussian splat count")
    floaters_removed: int = Field(..., ge=0, description="Number of floating splats removed")
    colmap_registered_frames: int = Field(
        ..., ge=1, description="Number of COLMAP registered views"
    )
    colmap_reproj_error_px: float = Field(
        ..., ge=0.0, description="Mean COLMAP reprojection error in pixels"
    )
    seed_point_count: int = Field(..., ge=1, description="Total Stage D 3D seed points")
    aabb_min: list[float] = Field(
        ..., min_length=3, max_length=3, description="AABB minimum corner (x, y, z) in meters"
    )
    aabb_max: list[float] = Field(
        ..., min_length=3, max_length=3, description="AABB maximum corner (x, y, z) in meters"
    )
    preset_views: list[ReferencePresetView] = Field(
        ..., description="Preset camera angles and reference images"
    )
    hybrid_manifest_url: str | None = Field(
        default=None, description="Deprecated legacy field kept null for viewer compatibility"
    )
