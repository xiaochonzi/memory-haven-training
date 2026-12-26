"""Project-internal path resolution and dynamic take discovery (zero third_party refs)."""

from __future__ import annotations

from pathlib import Path

from p1_training.enums import MIN_TAKE_PREFIX
from p1_training.schemas import P1PipelinePaths

# p1-training/src/p1_training/paths.py -> parents[2] is p1-training/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = PROJECT_ROOT.parent

VHAP_SRC_DIR: Path = PROJECT_ROOT / "src" / "vhap"
GAUSSIAN_AVATARS_DIR: Path = PROJECT_ROOT / "src" / "gaussian_avatars"
FLAME_ASSETS_DIR: Path = PROJECT_ROOT / "assets" / "flame"

DEFAULT_WORK_DIR: Path = PROJECT_ROOT / "workspace"
DEFAULT_APPEARANCE_ORBIT_DIR: Path = REPO_ROOT / "samples" / "current_subject" / "appearance_orbit"
DEFAULT_ORBIT_WORKSPACE_DIR: Path = REPO_ROOT / "samples" / "current_subject" / "orbit_360"
DEFAULT_ORBIT_DIR: Path = DEFAULT_ORBIT_WORKSPACE_DIR / "dataset_207_colmap"
DEFAULT_FACE_DYNAMIC_DIR: Path = REPO_ROOT / "samples" / "current_subject" / "face_dynamic"
DEFAULT_WEB_FLAME_DIR: Path = REPO_ROOT / "avatar-360-web" / "public" / "flame"
DEFAULT_OUTER_PLY_PATH: Path = REPO_ROOT / "avatar-360-web" / "public" / "models" / "avatar_360.ply"


def build_pipeline_paths(
    *,
    orbit_dir: Path = DEFAULT_ORBIT_DIR,
    face_dynamic_dir: Path = DEFAULT_FACE_DYNAMIC_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    web_out_dir: Path = DEFAULT_WEB_FLAME_DIR,
    outer_ply_path: Path | None = None,
) -> P1PipelinePaths:
    """Build a complete, self-contained ``P1PipelinePaths`` bundle.

    All engine code and shared FLAME assets resolve strictly inside ``p1-training/``.

    Args:
        orbit_dir: Subject orbit dataset directory from Stage A-F.
        face_dynamic_dir: Subject dynamic video capture directory containing ``takes/``.
        work_dir: Intermediate artifacts directory for this run.
        web_out_dir: Target directory for WebGL2 FLAME binary exports.
        outer_ply_path: Optional P0 ``avatar_360.ply`` path for 360 outer-shell co-rasterization;
            auto-detected from ``DEFAULT_OUTER_PLY_PATH`` when omitted and present on disk.

    Returns:
        Validated ``P1PipelinePaths`` instance.
    """
    resolved_work = work_dir.resolve()
    resolved_outer: Path | None = None
    if outer_ply_path is not None:
        resolved_outer = outer_ply_path.resolve()
    elif DEFAULT_OUTER_PLY_PATH.is_file():
        resolved_outer = DEFAULT_OUTER_PLY_PATH.resolve()
    return P1PipelinePaths(
        project_root=PROJECT_ROOT,
        vhap_src_dir=VHAP_SRC_DIR,
        gaussian_avatars_dir=GAUSSIAN_AVATARS_DIR,
        flame_assets_dir=FLAME_ASSETS_DIR,
        orbit_dir=orbit_dir.resolve(),
        face_dynamic_dir=face_dynamic_dir.resolve(),
        work_dir=resolved_work,
        vhap_data_dir=resolved_work / "vhap_data" / "mono",
        vhap_out_dir=resolved_work / "vhap_out",
        vhap_export_dir=resolved_work / "vhap_export",
        merged_dir=resolved_work / "merged",
        gv_out_dir=resolved_work / "ga_out",
        web_out_dir=web_out_dir.resolve(),
        outer_ply_path=resolved_outer,
    )


def discover_takes(face_dynamic_dir: Path, explicit_takes: list[str] | None = None) -> list[str]:
    """Discover sorted take directories with ``video.mp4`` under ``face_dynamic_dir/takes``.

    Args:
        face_dynamic_dir: Subject face_dynamic directory.
        explicit_takes: Optional user-provided subset of take names; validated against disk.

    Returns:
        Sorted list of valid take names (e.g. ``["take_0001", "take_0002", ...]``).

    Raises:
        FileNotFoundError: If ``takes/`` or any requested take's ``video.mp4`` does not exist.
        ValueError: If no valid takes with ``video.mp4`` are found.
    """
    takes_root = face_dynamic_dir / "takes"
    if not takes_root.is_dir():
        msg = f"Dynamic takes directory not found: {takes_root}"
        raise FileNotFoundError(msg)

    if explicit_takes:
        validated: list[str] = []
        for name in explicit_takes:
            video = takes_root / name / "video.mp4"
            if not video.is_file():
                msg = f"Requested take video not found: {video}"
                raise FileNotFoundError(msg)
            validated.append(name)
        return validated

    discovered = sorted(
        entry.name
        for entry in takes_root.iterdir()
        if entry.is_dir()
        and entry.name.startswith(MIN_TAKE_PREFIX)
        and (entry / "video.mp4").is_file()
    )
    if not discovered:
        msg = f"No take directories with video.mp4 found under {takes_root}"
        raise ValueError(msg)
    return discovered
