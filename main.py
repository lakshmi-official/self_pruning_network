# main.py

import os
import sys
import torch
import json

import config
from experiments.run_experiments import run_all_experiments
from tests.test_prunable_linear  import run_all_tests




def set_seed(seed: int):
    """
    Sets seed for full reproducibility across torch and python.

    Args:
        seed : Integer seed value
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False




def create_output_dirs():
    """
    Creates all output directories if they don't exist.
    """
    dirs = [
        config.CHECKPOINT_DIR,
        config.PLOTS_DIR,
        os.path.dirname(config.RESULTS_FILE)
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    print("  Output directories ready")




def print_system_info():
    """
    Prints system and environment information.
    """
    print("\n" + "="*60)
    print("  SYSTEM INFO")
    print("="*60)
    print(f"  Python  version : {sys.version.split()[0]}")
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  Device          : {config.DEVICE}")

    if torch.cuda.is_available():
        print(f"  GPU             : {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version    : {torch.version.cuda}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU Memory      : {mem:.1f} GB")
    else:
        print("  GPU             : Not available — running on CPU")

    print("="*60)




def print_config():
    """
    Prints all hyperparameters from config.
    """
    print("\n" + "="*60)
    print("  CONFIGURATION")
    print("="*60)
    print(f"  Seed            : {config.SEED}")
    print(f"  Input size      : {config.INPUT_SIZE}")
    print(f"  Hidden sizes    : {config.HIDDEN_SIZES}")
    print(f"  Num classes     : {config.NUM_CLASSES}")
    print(f"  Batch size      : {config.BATCH_SIZE}")
    print(f"  Epochs          : {config.EPOCHS}")
    print(f"  Learning rate   : {config.LEARNING_RATE}")
    print(f"  Weight decay    : {config.WEIGHT_DECAY}")
    print(f"  Lambda values   : {config.LAMBDA_VALUES}")
    print(f"  Gate threshold  : {config.GATE_THRESHOLD}")
    print("="*60)




def print_final_summary(results: list):
    """
    Prints a clean final summary table of all experiment results.

    Args:
        results : List of result dicts from run_all_experiments()
    """
    print("\n" + "="*60)
    print("  FINAL SUMMARY")
    print("="*60)
    print(f"  {'Lambda':<12} {'Test Accuracy':<18} {'Sparsity Level':<18} {'Best Epoch'}")
    print(f"  {'-'*55}")

    for r in results:
        print(
            f"  {r['lambda']:<12} "
            f"{str(r['test_accuracy']) + '%':<18} "
            f"{str(r['sparsity_level']) + '%':<18} "
            f"{r['best_epoch']}"
        )

    print("="*60)

    # ── Best accuracy 
    best_acc = max(results, key=lambda x: x['test_accuracy'])
    print(f"\n  Best Accuracy  : {best_acc['test_accuracy']}% at λ = {best_acc['lambda']}")

    # ── Best sparsity 
    best_sparse = max(results, key=lambda x: x['sparsity_level'])
    print(f"  Best Sparsity  : {best_sparse['sparsity_level']}% at λ = {best_sparse['lambda']}")

    print(f"\n  All plots saved to   : {config.PLOTS_DIR}")
    print(f"  All checkpoints saved: {config.CHECKPOINT_DIR}")
    print(f"  Results JSON saved   : {config.RESULTS_FILE}")
    print("="*60 + "\n")




def main():
    """
    Main entry point.

    Execution order:
      1. Print system info and config
      2. Create output directories
      3. Set seed for reproducibility
      4. Run all tests to verify implementation
      5. Run all experiments (3 lambda values)
      6. Print final summary
    """

    print_system_info()
    print_config()


    create_output_dirs()

    set_seed(config.SEED)
    print(f"\n  Seed set to {config.SEED} for reproducibility")

    print("\n  Running sanity tests before training...")
    all_passed = run_all_tests()

    if not all_passed:
        print("\n   Some tests failed. Please fix before training.")
        sys.exit(1)

    print("\n  All tests passed. Starting experiments...\n")

    results = run_all_experiments()

    print_final_summary(results)




if __name__ == "__main__":
    main()