"""Unified CLI entry point (``uv run p1-train``) for the self-contained P1 training pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from p1_training.assets import fetch_flame_assets
from p1_training.bundle import build_training_bundle, is_stage_done, mark_stage_done
from p1_training.enums import (
    FlameAssetSource,
    PipelineStage,
    TrackingConst,
    TrainingConst,
    WebAssetFormat,
)
from p1_training.export_web import export_web_bundle
from p1_training.merge import merge_orbit_and_dynamic_takes
from p1_training.paths import (
    DEFAULT_APPEARANCE_ORBIT_DIR,
    DEFAULT_FACE_DYNAMIC_DIR,
    DEFAULT_ORBIT_DIR,
    DEFAULT_ORBIT_WORKSPACE_DIR,
    DEFAULT_OUTER_PLY_PATH,
    DEFAULT_WEB_FLAME_DIR,
    DEFAULT_WORK_DIR,
    build_pipeline_paths,
    discover_takes,
)
from p1_training.qa import run_avatar_qa
from p1_training.schemas import TrackingConfig, TrainingConfig
from p1_training.train_gv import run_gaussian_avatars_training
from p1_training.vhap_track import export_vhap_as_nerf, run_vhap_tracking
from p1_training.web_codec import compress_gv_avatar_file


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``p1-train``."""
    parser = argparse.ArgumentParser(
        prog="p1-train",
        description="Self-contained P1 FLAME-bound 3D Gaussian Avatar training pipeline.",
    )
    parser.add_argument(
        "--stage",
        choices=[stage.value for stage in PipelineStage],
        default=PipelineStage.ALL.value,
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--appearance-orbit-dir",
        type=Path,
        default=DEFAULT_APPEARANCE_ORBIT_DIR,
        help="Raw iPhone 3-ring orbit capture directory (samples/<subject>/appearance_orbit).",
    )
    parser.add_argument(
        "--orbit-workspace-dir",
        type=Path,
        default=DEFAULT_ORBIT_WORKSPACE_DIR,
        help="Output workspace for --stage orbit-build (dataset_207_colmap + brush_export).",
    )
    parser.add_argument(
        "--orbit-dir",
        type=Path,
        default=DEFAULT_ORBIT_DIR,
        help="Reconstructed orbit dataset directory (dataset_207_colmap).",
    )
    parser.add_argument(
        "--face-dynamic-dir",
        type=Path,
        default=DEFAULT_FACE_DYNAMIC_DIR,
        help="Subject dynamic capture directory containing takes/take_XXXX/video.mp4.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Intermediate workspace directory.",
    )
    parser.add_argument(
        "--web-dir",
        type=Path,
        default=DEFAULT_WEB_FLAME_DIR,
        help="Destination directory for avatar-360-web FLAME binary exports.",
    )
    parser.add_argument(
        "--outer-ply",
        type=Path,
        default=None,
        help=f"Optional Stage-E P0 avatar_360.ply path (auto-uses {DEFAULT_OUTER_PLY_PATH.name}).",
    )
    parser.add_argument(
        "--no-outer-ply",
        action="store_true",
        help="Disable P0 360 outer-shell co-rasterization and export standalone FLAME Gaussians.",
    )
    parser.add_argument(
        "--takes",
        nargs="*",
        default=None,
        help="Optional explicit take names; omitted = auto-discover takes/take_* with video.mp4.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=int(TrackingConst.TRACK_FPS),
        help="Frame extraction rate for VHAP tracking (default: 15).",
    )
    parser.add_argument(
        "--landmark-njobs",
        type=int,
        default=int(TrackingConst.VHAP_LANDMARK_NJOBS),
        help="Parallel worker count for STAR landmark detection (default: 4).",
    )
    parser.add_argument(
        "--photometric",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable two-stage coarse-to-fine landmark + photometric tracking (default: True).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=int(TrainingConst.ITERATIONS),
        help="Total GaussianAvatars training iterations (default: 50000).",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=int(TrainingConst.SAVE_INTERVAL),
        help="Checkpoint save interval (default: 10000).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=int(TrainingConst.RESOLUTION_SCALE),
        help="Image downscale factor (-r 1 = native 1080x1920 full-frame).",
    )
    parser.add_argument(
        "--orbit-batch-size",
        type=int,
        default=int(TrainingConst.ORBIT_BATCH_SIZE),
        help="Static orbit cameras rasterized per batch step via gsplat (default: 4).",
    )
    parser.add_argument(
        "--reduced-blendshapes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable local micro-region reduced Gaussian blendshapes (default: True).",
    )
    parser.add_argument(
        "--num-blendshape-bases",
        type=int,
        default=int(TrainingConst.NUM_BLENDSHAPE_BASES),
        help="Number of reduced Gaussian blendshape bases K (default: 6).",
    )
    parser.add_argument(
        "--asset-source",
        choices=[src.value for src in FlameAssetSource],
        default=FlameAssetSource.HUGGINGFACE.value,
        help="Remote hub for --stage fetch-assets.",
    )
    parser.add_argument(
        "--export-all-takes",
        action="store_true",
        help="Export DRV1 drive tracks for every merged take instead of legacy take2/take5 subset.",
    )
    parser.add_argument(
        "--web-format",
        choices=[fmt.value for fmt in WebAssetFormat],
        default=WebAssetFormat.GVA3.value,
        help="gv_avatar.bin encoding for export-web (gva3 = compact quantized, default).",
    )
    parser.add_argument(
        "--qa-dir",
        type=Path,
        default=None,
        help="Output directory for --stage qa diagnostics (default: <work-dir>/qa).",
    )
    parser.add_argument(
        "--qa-strict",
        action="store_true",
        help="Exit non-zero when the QA gate fails (use before deploying).",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Output directory for --stage bundle (default: <work-dir>/bundle).",
    )
    parser.add_argument(
        "--bundle-keep-png",
        action="store_true",
        help="Keep original orbit PNGs in the bundle instead of JPEG (larger upload).",
    )
    parser.add_argument(
        "--bundle-copy-video",
        action="store_true",
        help="Copy original take videos instead of re-encoding to H.264 at --fps.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run stages even if a completion marker exists in <work-dir>/.stage_done.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the selected P1 training pipeline stage(s)."""
    args = _parse_args(argv)
    outer_ply: Path | None = args.outer_ply
    if not args.no_outer_ply and outer_ply is None and DEFAULT_OUTER_PLY_PATH.is_file():
        outer_ply = DEFAULT_OUTER_PLY_PATH
    paths = build_pipeline_paths(
        orbit_dir=args.orbit_dir,
        face_dynamic_dir=args.face_dynamic_dir,
        work_dir=args.work_dir,
        web_out_dir=args.web_dir,
        outer_ply_path=None if args.no_outer_ply else outer_ply,
    )
    if args.no_outer_ply:
        paths = paths.model_copy(update={"outer_ply_path": None})
    selected_stage = PipelineStage(args.stage)

    if selected_stage == PipelineStage.FETCH_ASSETS:
        status = fetch_flame_assets(
            source=FlameAssetSource(args.asset_source),
            assets_dir=paths.flame_assets_dir,
        )
        print(status.model_dump_json(indent=2))
        return

    if selected_stage == PipelineStage.BUNDLE:
        bundle_takes = discover_takes(paths.face_dynamic_dir, explicit_takes=args.takes)
        bundle = build_training_bundle(
            orbit_dir=paths.orbit_dir,
            face_dynamic_dir=paths.face_dynamic_dir,
            outer_ply=outer_ply or DEFAULT_OUTER_PLY_PATH,
            takes=bundle_takes,
            output_dir=args.bundle_dir or (paths.work_dir / "bundle"),
            orbit_jpeg=not args.bundle_keep_png,
            reencode_video=not args.bundle_copy_video,
            fps=int(args.fps),
        )
        size_mb = bundle.archive_path.stat().st_size / 1e6
        print(
            f"[bundle] {bundle.archive_path} ({size_mb:.1f} MB, {len(bundle.files)} files, "
            f"sha256={bundle.archive_sha256})"
        )
        return

    if selected_stage == PipelineStage.COMPRESS_WEB:
        gv_path = paths.web_out_dir / "gv_avatar.bin"
        report = compress_gv_avatar_file(
            gv_path,
            gv_path,
            backup_path=paths.work_dir / "gva_backup" / "gv_avatar.bin",
        )
        print(
            f"[compress-web] {report.source_bytes:,} -> {report.compact_bytes:,} bytes "
            f"({report.ratio:.1%}); splats={report.splat_count:,}"
        )
        return

    if selected_stage == PipelineStage.QA:
        qa_dir: Path = args.qa_dir or (paths.work_dir / "qa")
        qa_report = run_avatar_qa(
            paths.web_out_dir,
            qa_dir,
            reference_ply=outer_ply or DEFAULT_OUTER_PLY_PATH,
        )
        print(qa_report.model_dump_json(indent=2))
        if args.qa_strict and not qa_report.passed:
            raise SystemExit("[qa] FAILED seam gate; do not deploy this avatar")
        return

    if selected_stage == PipelineStage.ORBIT_BUILD:
        from p1_training.orbit.pipeline import (
            default_orbit_paths,
            run_orbit_reconstruction_pipeline,
        )

        orbit_paths = default_orbit_paths(
            samples_orbit_dir=args.appearance_orbit_dir,
            orbit_workspace_dir=args.orbit_workspace_dir,
            static_ply_output_path=outer_ply or DEFAULT_OUTER_PLY_PATH,
        )
        orbit_summary = run_orbit_reconstruction_pipeline(paths=orbit_paths)
        print(orbit_summary.model_dump_json(indent=2))
        return

    stages: list[PipelineStage] = (
        [
            PipelineStage.TRACK,
            PipelineStage.EXPORT,
            PipelineStage.MERGE,
            PipelineStage.TRAIN,
            PipelineStage.EXPORT_WEB,
        ]
        if selected_stage == PipelineStage.ALL
        else [selected_stage]
    )

    takes: list[str] | None = None
    needs_takes = any(
        s in (PipelineStage.TRACK, PipelineStage.EXPORT, PipelineStage.MERGE) for s in stages
    )
    if needs_takes:
        takes = discover_takes(paths.face_dynamic_dir, explicit_takes=args.takes)

    tracking_cfg = TrackingConfig(
        fps=int(args.fps),
        landmark_njobs=int(args.landmark_njobs),
        photometric=bool(args.photometric),
    )
    training_cfg = TrainingConfig(
        iterations=int(args.iterations),
        save_interval=int(args.save_interval),
        resolution_scale=int(args.resolution),
        orbit_batch_size=int(args.orbit_batch_size),
        enable_reduced_blendshapes=bool(args.reduced_blendshapes),
        num_blendshape_bases=int(args.num_blendshape_bases),
    )

    work_dir = paths.work_dir
    upstream_ran = False
    for stage in stages:
        # Markers are honored only until some stage actually re-runs (downstream is then stale).
        resumable = selected_stage == PipelineStage.ALL and not args.force and not upstream_ran
        if stage == PipelineStage.TRACK:
            assert takes is not None
            for take in takes:
                if resumable and is_stage_done(work_dir, stage.value, take):
                    print(f"[track] {take} already done (marker) -> skip")
                    continue
                out_dir = run_vhap_tracking(take, paths, config=tracking_cfg)
                upstream_ran = True
                mark_stage_done(work_dir, stage.value, take, output=str(out_dir))
                print(f"[track] {take} -> {out_dir}")
        elif stage == PipelineStage.EXPORT:
            assert takes is not None
            for take in takes:
                if resumable and is_stage_done(work_dir, stage.value, take):
                    print(f"[export] {take} already done (marker) -> skip")
                    continue
                export_dir = export_vhap_as_nerf(take, paths)
                upstream_ran = True
                mark_stage_done(work_dir, stage.value, take, output=str(export_dir))
                print(f"[export] {take} -> {export_dir}")
        elif resumable and is_stage_done(work_dir, stage.value):
            print(f"[{stage.value}] already done (marker) -> skip")
        elif stage == PipelineStage.MERGE:
            assert takes is not None
            manifest = merge_orbit_and_dynamic_takes(paths, takes)
            upstream_ran = True
            mark_stage_done(work_dir, stage.value)
            print(manifest.model_dump_json(indent=2))
        elif stage == PipelineStage.TRAIN:
            ckpt_dir = run_gaussian_avatars_training(paths, config=training_cfg)
            upstream_ran = True
            mark_stage_done(work_dir, stage.value, output=str(ckpt_dir))
            print(f"[train] finished -> {ckpt_dir}")
        elif stage == PipelineStage.EXPORT_WEB:
            summary = export_web_bundle(
                paths,
                iteration=training_cfg.iterations,
                export_all_takes=bool(args.export_all_takes),
                web_format=WebAssetFormat(args.web_format),
            )
            mark_stage_done(work_dir, stage.value)
            print(summary.model_dump_json(indent=2))
            qa_after = run_avatar_qa(
                paths.web_out_dir,
                args.qa_dir or (work_dir / "qa"),
                reference_ply=outer_ply or DEFAULT_OUTER_PLY_PATH,
            )
            print(qa_after.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
