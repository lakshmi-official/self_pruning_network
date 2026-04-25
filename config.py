# config.py

import torch


SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR        = "./data"           # CIFAR-10 will be downloaded here
NUM_WORKERS     = 2                  # DataLoader workers
PIN_MEMORY      = True               # Faster GPU transfer (no effect on CPU)

INPUT_SIZE      = 32 * 32 * 3        # CIFAR-10: 32x32 RGB images = 3072
HIDDEN_SIZES    = [1024, 512, 256]   # Three hidden layers
NUM_CLASSES     = 10                 # CIFAR-10 has 10 classes

BATCH_SIZE      = 128
EPOCHS          = 30
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-4               # L2 regularization on weights

# Three lambda values to compare: low, medium, high
LAMBDA_VALUES   = [1e-3, 1e-2, 1e-1]

GATE_THRESHOLD  = 1e-2               # Gates below this are considered "pruned"

CHECKPOINT_DIR  = "./outputs/checkpoints"
PLOTS_DIR       = "./outputs/plots"
RESULTS_FILE    = "./outputs/results.json"