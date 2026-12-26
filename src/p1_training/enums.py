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
    SERVE_SPEECH = "serve-speech"
    ALL = "all"


class SpeechDriverBackend(StrEnum):
    """Supported neural Audio-to-FLAME 118D speech driving strategy backends."""

    ARTALK = "artalk"
    LAM_A2E = "lam_a2e"


class SpeechEmotionStyle(StrEnum):
    """Supported speaking emotion and style conditioning presets for FLAME speech synthesis."""

    SUBJECT_NATURAL = "subject_natural"
    SUBJECT_WARM = "subject_warm"
    GENTLE_CARE = "gentle_care"
    LIVELY_JOY = "lively_joy"


class SpeechRuntimeConst(IntEnum):
    """Audio-to-FLAME inference, resampling, and HTTP upload guard constants."""

    AUDIO_SAMPLE_RATE = 16_000
    ARTALK_NATIVE_FPS = 25
    LAM_A2E_NATIVE_FPS = 30
    DEFAULT_OUTPUT_FPS = 30
    ARTALK_MOTION_DIM = 106
    ARTALK_STYLE_FRAMES = 50
    ARKIT_BLENDSHAPE_DIM = 52
    FLAME_BASE_HEAD_VERTS = 5023
    MAX_UPLOAD_BYTES = 26_214_400
    MIN_AUDIO_SAMPLES = 4_000
    MAX_AUDIO_SAMPLES = 960_000
    DEFAULT_SERVER_PORT = 8788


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
    """Default end-to-end GaussianAvatars training parameters (24k full-frame SH3)."""

    ITERATIONS = 24_000
    SAVE_INTERVAL = 8_000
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
