"""Strongly-typed enums and named constants for the P1 training pipeline."""

from __future__ import annotations

import sys
from enum import Enum, IntEnum

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        """Backport of Python 3.11 StrEnum for Python 3.10 CUDA environments."""

        def __str__(self) -> str:
            """Return the underlying string value."""
            return str(self.value)


class PipelineStage(StrEnum):
    """Supported execution stages for ``p1-train`` CLI."""

    FETCH_ASSETS = "fetch-assets"
    TRACK = "track"
    EXPORT = "export"
    MERGE = "merge"
    TRAIN = "train"
    EXPORT_WEB = "export-web"
    ALL = "all"


class FlameAssetSource(StrEnum):
    """Remote hubs providing ``LAM_human_model.tar`` containing FLAME-2023 assets."""

    HUGGINGFACE = "huggingface"
    MODELSCOPE = "modelscope"


class WebBinaryMagic(StrEnum):
    """4-byte little-endian magic headers matching ``avatar-360-web/src/utils/flameAvatar.ts``."""

    FLAME_MODEL = "FLM1"
    GV_AVATAR = "GVA1"
    GV_AVATAR_SH3 = "GVA2"
    DRIVE_TRACK = "DRV1"


class FlameTopologyConst(IntEnum):
    """FLAME-2023 + teeth topology dimensions used by VHAP and GaussianAvatars."""

    NUM_VERTS = 5143
    NUM_FACES = 10144
    NUM_JOINTS = 5
    NUM_SHAPE_PARAMS = 300
    NUM_EXPR_PARAMS = 100
    NUM_POSE_BASIS = 36
    DRIVE_STRIDE = 118
    SH1_COEFF_COUNT = 9
    SH_REST_COEFF_COUNT = 45


class OuterShellConst(IntEnum):
    """Topology extensions for rigid P0 360-degree outer-shell LBS anchor triangles."""

    NUM_RIGID_ANCHOR_FACES = 5
    NUM_RIGID_ANCHOR_VERTS = 15
    EXTENDED_NUM_VERTS = 5158
    EXTENDED_NUM_FACES = 10149


class TrackingConst(IntEnum):
    """Default VHAP monocular tracking & RVM alpha parameters (matching Colab L4 run)."""

    TRACK_FPS = 24
    VHAP_LANDMARK_NJOBS = 4
    RVM_WARMUP_FRAMES = 10
    PHOTOMETRIC_TEX_RES = 512
    PHOTOMETRIC_INIT_STEPS = 250
    PHOTOMETRIC_GLOBAL_EPOCHS = 15


class TrainingConst(IntEnum):
    """Default GaussianAvatars training parameters (matching Colab L4 full-frame 50k)."""

    ITERATIONS = 50_000
    SAVE_INTERVAL = 10_000
    RESOLUTION_SCALE = 1
    SH_DEGREE = 3


RVM_DOWNSAMPLE_RATIO: float = 0.5
PHOTOMETRIC_SCALE_FACTOR: float = 0.5
WHITE_BG_VALUE: float = 255.0
JPEG_SAVE_QUALITY: int = 98
OUTER_SHELL_ARCHIVE_NAME: str = "outer_shell.npz"
MIN_TAKE_PREFIX: str = "take_"
PYTORCH_CUDA_ALLOC_CONF_VALUE: str = "expandable_segments:True"

REQUIRED_FLAME_STATIC_FILES: tuple[str, ...] = (
    "head_template_mesh.obj",
    "landmark_embedding_with_eyes.npy",
    "tex_mean_painted.png",
    "uv_masks.npz",
)
REQUIRED_FLAME_DOWNLOAD_FILES: tuple[str, ...] = (
    "flame2023.pkl",
    "FLAME_masks.pkl",
)
ALL_REQUIRED_FLAME_FILES: tuple[str, ...] = (
    *REQUIRED_FLAME_STATIC_FILES,
    *REQUIRED_FLAME_DOWNLOAD_FILES,
)
