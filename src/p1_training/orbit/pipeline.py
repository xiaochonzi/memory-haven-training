"""Orchestrator for static 360-degree 3-ring orbit reconstruction (Stages A through F0)."""

from __future__ import annotations

from pathlib import Path

from p1_training.orbit.enums import OrbitRingType
from p1_training.orbit.schemas import (
    BrushTrainingConfig,
    OrbitPathsConfig,
    OrbitPipelineSummary,
    ViewerModelMetadata,
)
from p1_training.orbit.stage_a_selector import run_stage_a_selector
from p1_training.orbit.stage_b_matting import run_stage_b_matting
from p1_training.orbit.stage_c_colmap_ba import run_stage_c_colmap_ba
from p1_training.orbit.stage_d_densify import run_stage_d_densify
from p1_training.orbit.stage_e_brush_train import run_stage_e_brush_train
from p1_training.orbit.stage_f_flame_align import run_stage_f_static_flame_align
from p1_training.paths import REPO_ROOT


def default_orbit_paths(
    *,
    samples_orbit_dir: Path | None = None,
    orbit_workspace_dir: Path | None = None,
    static_ply_output_path: Path | None = None,
    web_public_dir: Path | None = None,
) -> OrbitPathsConfig:
    """Construct default repository paths for static 360-degree orbit reconstruction."""
    resolved_web_public = web_public_dir or (REPO_ROOT / "avatar-360-web" / "public")
    return OrbitPathsConfig(
        samples_orbit_dir=samples_orbit_dir
        or (REPO_ROOT / "samples" / "current_subject" / "appearance_orbit"),
        orbit_workspace_dir=orbit_workspace_dir
        or (REPO_ROOT / "samples" / "current_subject" / "orbit_360"),
        static_ply_output_path=static_ply_output_path
        or (resolved_web_public / "models" / "avatar_360.ply"),
        web_public_dir=resolved_web_public,
        colmap_bin=REPO_ROOT / "third_party/ooosplat/engines/macos/arm64/colmap/bin/colmap",
        vocab_tree_path=(
            REPO_ROOT
            / "third_party/ooosplat/engines/macos/arm64/colmap/lib/colmap"
            / "vocab_tree_faiss_flickr100K_words256K.bin"
        ),
        brush_bin=REPO_ROOT / "third_party/ooosplat/engines/macos/arm64/bin/brush_app",
    )


def run_orbit_reconstruction_pipeline(
    paths: OrbitPathsConfig | None = None,
    brush_config: BrushTrainingConfig | None = None,
) -> OrbitPipelineSummary:
    """Execute Stages A -> E + static FLAME canonical alignment (zero remote T4 / legacy rig)."""
    resolved_paths = paths or default_orbit_paths()
    resolved_brush = brush_config or BrushTrainingConfig(
        total_train_iters=20000,
        growth_stop_iter=14000,
        max_splats=420000,
    )

    dataset_dir = resolved_paths.orbit_workspace_dir / "dataset_207_colmap"
    brush_out_dir = resolved_paths.orbit_workspace_dir / "brush_export"
    final_ply_path = resolved_paths.static_ply_output_path

    stage_a = run_stage_a_selector(
        samples_orbit_dir=resolved_paths.samples_orbit_dir,
        dataset_dir=dataset_dir,
        web_public_dir=resolved_paths.web_public_dir,
    )
    stage_b = run_stage_b_matting(
        dataset_dir=dataset_dir,
        stage_a_summary=stage_a,
    )
    eye_cnt = stage_a.per_ring_counts.get(OrbitRingType.EYE_LEVEL.value, 72)
    stage_c = run_stage_c_colmap_ba(
        dataset_dir=dataset_dir,
        colmap_bin=resolved_paths.colmap_bin,
        vocab_tree_path=resolved_paths.vocab_tree_path,
        eye_level_frame_count=eye_cnt,
    )
    stage_d = run_stage_d_densify(dataset_dir=dataset_dir)
    stage_e = run_stage_e_brush_train(
        dataset_dir=dataset_dir,
        output_dir=brush_out_dir,
        final_web_ply_path=final_ply_path,
        brush_bin=resolved_paths.brush_bin,
        config=resolved_brush,
    )
    stage_f_flame = run_stage_f_static_flame_align(
        dataset_dir=dataset_dir,
        final_ply_path=final_ply_path,
        web_public_dir=resolved_paths.web_public_dir,
    )

    summary = OrbitPipelineSummary(
        stage_a=stage_a,
        stage_b=stage_b,
        stage_c=stage_c,
        stage_d=stage_d,
        stage_e=stage_e,
        stage_f_flame=stage_f_flame,
    )

    viewer_meta = ViewerModelMetadata(
        model_url="/models/avatar_360.ply",
        splat_count=stage_e.final_splat_count,
        floaters_removed=stage_e.floaters_removed_count,
        colmap_registered_frames=stage_c.registered_frames,
        colmap_reproj_error_px=round(stage_c.mean_reprojection_error_after_px, 4),
        seed_point_count=stage_d.final_seed_points,
        aabb_min=stage_e.aabb_min_m,
        aabb_max=stage_e.aabb_max_m,
        preset_views=stage_a.preset_views,
        hybrid_manifest_url=None,
    )
    meta_path = resolved_paths.web_public_dir / "models" / "avatar_360_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(viewer_meta.model_dump_json(indent=2) + "\n", encoding="utf-8")

    summary_path = resolved_paths.orbit_workspace_dir / "orbit_pipeline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary
