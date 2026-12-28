"""
Global configuration.

No dataset-specific assumptions are made here.
"""

from pathlib import Path


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# IMAGE SETTINGS
# ============================================================

IMAGE_SIZE = 224

IMAGE_CHANNELS = 3


# ============================================================
# TRAINING SETTINGS
# ============================================================

DEFAULT_EPOCHS = 20

DEFAULT_BATCH_SIZE = 32

DEFAULT_LEARNING_RATE = 1e-4

DEFAULT_WEIGHT_DECAY = 1e-4


# ============================================================
# DATASET SETTINGS
# ============================================================

SUPPORTED_IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
]


# ============================================================
# DETECTOR SETTINGS
# ============================================================

BEATRIX_ENABLED = True

NEURAL_CLEANSE_ENABLED = True

FLARE_ENABLED = True

IBD_PSC_ENABLED = True


# ============================================================
# ENSEMBLE SETTINGS
# ============================================================

ENSEMBLE_THRESHOLD = 0.5


# ============================================================
# RANDOM SEED
# ============================================================

RANDOM_SEED = 42
# ============================================================
# LEGACY BACKDOOR TRAINING CONFIGURATION
# Used by train.py
# ============================================================

import argparse


def get_arguments():
    parser = argparse.ArgumentParser(
        description="Backdoor attack model training"
    )

    # --------------------------------------------------------
    # DIRECTORIES
    # --------------------------------------------------------

    parser.add_argument(
        "--checkpoints",
        type=str,
        default="./checkpoints/"
    )
    
    parser.add_argument(
    "--data_root",
    type=str,
    default="./data/"
    )
    parser.add_argument(
        "--temps",
        type=str,
        default="./temps"
    )

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    parser.add_argument(
        "--device",
        type=str,
        default="cpu"
    )

    parser.add_argument(
        "--gpu",
        type=str,
        default="0"
    )

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["mnist", "cifar10", "gtsrb", "vggface"]
    )

    parser.add_argument(
        "--input_height",
        type=int,
        default=None
    )

    parser.add_argument(
        "--input_width",
        type=int,
        default=None
    )

    parser.add_argument(
        "--input_channel",
        type=int,
        default=None
    )

    parser.add_argument(
        "--num_classes",
        type=int,
        default=None
    )

    parser.add_argument(
        "--random_crop",
        type=int,
        default=4
    )

    parser.add_argument(
        "--random_rotation",
        type=int,
        default=0
    )

    # --------------------------------------------------------
    # ATTACK
    # --------------------------------------------------------

    parser.add_argument(
        "--attack_mode",
        type=str,
        default="all2one",
        choices=["all2one", "all2all"]
    )

    parser.add_argument(
        "--target_label",
        type=int,
        default=0
    )

    parser.add_argument(
        "--p_attack",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--p_cross",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--mask_density",
        type=float,
        default=0.032
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------
    parser.add_argument(
    "--batchsize",
    type=int,
    default=128
    )
    parser.add_argument(
        "--n_iters",
        type=int,
        default=2
    )

    parser.add_argument(
        "--lr_G",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--lr_C",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--lr_M",
        type=float,
        default=0.01
    )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    parser.add_argument(
        "--lambda_div",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--lambda_norm",
        type=float,
        default=100.0
    )

    # --------------------------------------------------------
    # SCHEDULERS
    # --------------------------------------------------------

    parser.add_argument(
        "--schedulerG_milestones",
        type=int,
        nargs="+",
        default=[200, 300, 400, 500]
    )

    parser.add_argument(
        "--schedulerC_milestones",
        type=int,
        nargs="+",
        default=[100, 200, 300, 400]
    )

    parser.add_argument(
        "--schedulerM_milestones",
        type=int,
        nargs="+",
        default=[10, 20]
    )

    parser.add_argument(
        "--schedulerG_lambda",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--schedulerC_lambda",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--schedulerM_lambda",
        type=float,
        default=0.1
    )

    # --------------------------------------------------------
    # OTHER
    # --------------------------------------------------------

    parser.add_argument(
        "--EPSILON",
        type=float,
        default=1e-7
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4
    )

    return parser
import argparse


