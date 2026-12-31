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
    ORBIT_BUILD = "orbit-build"
    TRACK = "track"
    EXPORT = "export"
    MERGE = "merge"
    TRAIN = "train"
    EXPORT_WEB = "export-web"
    COMPRESS_WEB = "compress-web"
    QA = "qa"
    BUNDLE = "bundle"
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
    GV_AVATAR_COMPACT = "GVA3"
    GV_BLENDSHAPES = "GVB1"
    DRIVE_TRACK = "DRV1"


class WebAssetFormat(StrEnum):
    """Selectable on-disk ``gv_avatar.bin`` encodings emitted by ``export-web``."""

    GVA2 = "gva2"
    GVA3 = "gva3"


class Gva3Const(IntEnum):
    """Byte layout constants of the compact ``GVA3`` quantized Gaussian avatar format."""

    HEADER_BYTES = 80
    SH_COEFFS_PER_CHANNEL = 15
    SH_INT8_MAX = 127
    OPACITY_U8_MAX = 255
    MAX_U16_FACE_INDEX = 65535
    FLAG_LOG_SCALE = 1


class Gvb1Const(IntEnum):
    """Byte layout constants of the compact ``GVB1`` reduced Gaussian blendshapes format."""

    HEADER_BYTES = 32
    COND_DIM = 103
    HIDDEN_DIM = 32
    DEFAULT_NUM_BASES = 6
    INT8_MAX = 127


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


class FlameSemanticRegion(StrEnum):
    """Universal FLAME-2023 + teeth topological semantic regions."""

    EYEBALL = "eyeball"
    IRIS = "iris"
    SCLERA = "sclera"
    EYELID = "eyelid"
    UPPER_OUTER_LIP = "upper_outer_lip"
    LOWER_OUTER_LIP = "lower_outer_lip"
    INNER_MOUTH = "inner_mouth"
    UPPER_TEETH = "upper_teeth"
    LOWER_TEETH = "lower_teeth"
    EXTERIOR_SKIN = "exterior_skin"


class TrackingConst(IntEnum):
    """Default VHAP coarse-to-fine monocular tracking & RVM alpha parameters."""

    TRACK_FPS = 24
    VHAP_LANDMARK_NJOBS = 4
    RVM_WARMUP_FRAMES = 10
    LMK_SEQUENTIAL_STEPS = 60
    PHOTOMETRIC_TEX_RES = 512
    PHOTOMETRIC_INIT_STEPS = 250
    PHOTOMETRIC_SEQ_STEPS = 15
    PHOTOMETRIC_GLOBAL_EPOCHS = 20


class TrainingConst(IntEnum):
    """Default end-to-end GaussianAvatars training parameters (32k full-frame SH3)."""

    ITERATIONS = 32_000
    SAVE_INTERVAL = 8_000
    RESOLUTION_SCALE = 1
    SH_DEGREE = 3
    ORBIT_BATCH_SIZE = 4
    NUM_BLENDSHAPE_BASES = 6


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
