"""
config.py — Central configuration for Medical Image Classification Project
PneumoniaMNIST Binary Classification (Normal vs Pneumonia)
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data set", "raw_data")
NPZ_PATH    = os.path.join(DATA_DIR, "pneumoniamnist_224.npz")
PROC_DIR    = os.path.join(BASE_DIR, "data set", "processed_data")
MODEL_DIR   = os.path.join(BASE_DIR, "saved_models")
LOG_DIR     = os.path.join(BASE_DIR, "logs")
GRADCAM_DIR = os.path.join(BASE_DIR, "gradcam_outputs")

# ─── Image Settings ───────────────────────────────────────────────────────────
IMG_HEIGHT   = 224
IMG_WIDTH    = 224
IMG_CHANNELS = 3          # grayscale -> RGB for transfer learning
IMG_SIZE     = (IMG_HEIGHT, IMG_WIDTH)

# ─── Classes ──────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Normal", "Pneumonia"]
NUM_CLASSES = 2           # binary; model uses sigmoid output

# ─── Training Hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE      = 32
EPOCHS_FROZEN   = 20      # Phase-1: train head only (backbone frozen)
EPOCHS_FINETUNE = 30      # Phase-2: fine-tune last N layers
LEARNING_RATE   = 1e-3    # Phase-1 LR
FINETUNE_LR     = 2e-5    # Phase-2 LR — slightly higher for better convergence
DROPOUT_RATE    = 0.4     # reduced dropout for higher accuracy
L2_REG          = 5e-5    # lighter regularization
UNFREEZE_LAYERS = 50      # unfreeze more layers for better fine-tuning

# ─── Early Stopping ───────────────────────────────────────────────────────────
PATIENCE  = 10     # more patience to reach peak accuracy
MIN_DELTA = 5e-5   # smaller delta to detect tiny improvements

# ─── Model Selection ──────────────────────────────────────────────────────────
# Options: "custom_cnn" | "efficientnetb3" | "resnet50" | "densenet121"
MODEL_NAME = "efficientnetb3"

# ─── Augmentation ─────────────────────────────────────────────────────────────
AUGMENT_TRAIN    = True
ROTATION_RANGE   = 10     # reduced rotation for medical images
ZOOM_RANGE       = 0.05   # minimal zoom to preserve image integrity
HORIZONTAL_FLIP  = True
WIDTH_SHIFT      = 0.05   # minimal shift
HEIGHT_SHIFT     = 0.05   # minimal shift

# ─── Misc ─────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
VERBOSE     = 1
