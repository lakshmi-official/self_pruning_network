# experiments/run_experiments.py

import torch
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import config
from src.model      import SelfPruningNet
from src.train      import train
from src.evaluate   import (
    evaluate,
    plot_gate_distribution,
    plot_training_curves,
    print_layer_wise_sparsity
)

import torchvision
import torchvision.transforms as transforms





def get_dataloaders():
    """
    Downloads CIFAR-10 and returns train, val and test dataloaders.

    CIFAR-10:
      - 50,000 training images
      - 10,000 test images
      - 10 classes: airplane, automobile, bird, cat, deer,
                    dog, frog, horse, ship, truck
      - Image size: 32x32 RGB

    Splits:
      - Train : 45,000 images
      - Val   : 5,000  images  (split from training set)
      - Test  : 10,000 images

    Returns:
        train_loader : DataLoader for training
        val_loader   : DataLoader for validation
        test_loader  : DataLoader for testing
    """

    # Training: augmentation + normalization
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),          # Random horizontal flip
        transforms.RandomCrop(32, padding=4),       # Random crop with padding
        transforms.ToTensor(),                      # Convert to tensor [0, 1]
        transforms.Normalize(                       # Normalize with CIFAR-10 stats
            mean = (0.4914, 0.4822, 0.4465),
            std  = (0.2023, 0.1994, 0.2010)
        )
    ])

    # Validation/Test: only normalization (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean = (0.4914, 0.4822, 0.4465),
            std  = (0.2023, 0.1994, 0.2010)
        )
    ])

    # Download datasets 
    full_train_dataset = torchvision.datasets.CIFAR10(
        root      = config.DATA_DIR,
        train     = True,
        download  = True,
        transform = train_transform
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root      = config.DATA_DIR,
        train     = False,
        download  = True,
        transform = test_transform
    )

    # Split training into train + val 
    val_size   = 5000
    train_size = len(full_train_dataset) - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train_dataset,
        [train_size, val_size],
        generator = torch.Generator().manual_seed(config.SEED)
    )

    # DataLoaders 
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size  = config.BATCH_SIZE,
        shuffle     = True,
        num_workers = config.NUM_WORKERS,
        pin_memory  = config.PIN_MEMORY
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size  = config.BATCH_SIZE,
        shuffle     = False,
        num_workers = config.NUM_WORKERS,
        pin_memory  = config.PIN_MEMORY
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size  = config.BATCH_SIZE,
        shuffle     = False,
        num_workers = config.NUM_WORKERS,
        pin_memory  = config.PIN_MEMORY
    )

    print(f"\n  CIFAR-10 loaded successfully")
    print(f"  Train   : {len(train_dataset):,} images")
    print(f"  Val     : {len(val_dataset):,} images")
    print(f"  Test    : {len(test_dataset):,} images")

    return train_loader, val_loader, test_loader





def run_single_experiment(
    lambda_sparse : float,
    train_loader  : torch.utils.data.DataLoader,
    val_loader    : torch.utils.data.DataLoader,
    test_loader   : torch.utils.data.DataLoader
) -> dict:
    """
    Runs a single experiment for a given λ value.

    Steps:
      1. Initialize a fresh SelfPruningNet model
      2. Train with the given λ
      3. Evaluate on test set
      4. Save plots and checkpoint
      5. Return results

    Args:
        lambda_sparse : λ value for sparsity regularization
        train_loader  : Training DataLoader
        val_loader    : Validation DataLoader
        test_loader   : Test DataLoader

    Returns:
        result : dict with lambda, test_accuracy, sparsity_level
    """

    print(f"\n{'#'*60}")
    print(f"  Experiment: λ = {lambda_sparse}")
    print(f"{'#'*60}")

 
    torch.manual_seed(config.SEED)


    model = SelfPruningNet(
        input_size   = config.INPUT_SIZE,
        hidden_sizes = config.HIDDEN_SIZES,
        num_classes  = config.NUM_CLASSES
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model Parameters : {total_params:,}")
    print(f"  Architecture     : {config.INPUT_SIZE} → "
          f"{' → '.join(map(str, config.HIDDEN_SIZES))} → {config.NUM_CLASSES}")


    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(
        config.CHECKPOINT_DIR,
        f"model_lambda_{str(lambda_sparse).replace('.', '_')}.pt"
    )

    history = train(
        model         = model,
        train_loader  = train_loader,
        val_loader    = val_loader,
        lambda_sparse = lambda_sparse,
        config        = config,
        save_path     = checkpoint_path
    )

  
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    print(f"\n  Loaded best checkpoint from epoch {checkpoint['epoch']}")


    test_metrics = evaluate(
        model      = model,
        dataloader = test_loader,
        device     = config.DEVICE,
        threshold  = config.GATE_THRESHOLD
    )

    print(f"\n  Test Accuracy  : {test_metrics['accuracy']:.2f}%")
    print(f"  Sparsity Level : {test_metrics['sparsity']:.2f}%")

  
    print_layer_wise_sparsity(model, config.GATE_THRESHOLD)


    plot_gate_distribution(
        model      = model,
        lambda_val = lambda_sparse,
        save_dir   = config.PLOTS_DIR,
        sparsity   = test_metrics['sparsity'],
        accuracy   = test_metrics['accuracy']
    )

    plot_training_curves(
        history    = history,
        lambda_val = lambda_sparse,
        save_dir   = config.PLOTS_DIR
    )


    return {
        "lambda"          : lambda_sparse,
        "test_accuracy"   : round(test_metrics['accuracy'], 2),
        "sparsity_level"  : round(test_metrics['sparsity'], 2),
        "best_val_acc"    : round(checkpoint['val_accuracy'], 2),
        "best_epoch"      : checkpoint['epoch']
    }



def run_all_experiments():
    """
    Runs experiments for all λ values defined in config.LAMBDA_VALUES.
    Saves all results to outputs/results.json.

    Returns:
        all_results : list of result dicts for each λ
    """

    print("\n" + "="*60)
    print("  SELF-PRUNING NEURAL NETWORK — EXPERIMENT SUITE")
    print("="*60)
    print(f"  Lambda values : {config.LAMBDA_VALUES}")
    print(f"  Epochs        : {config.EPOCHS}")
    print(f"  Batch size    : {config.BATCH_SIZE}")
    print(f"  Device        : {config.DEVICE}")


    train_loader, val_loader, test_loader = get_dataloaders()

    all_results = []


    for lambda_val in config.LAMBDA_VALUES:
        result = run_single_experiment(
            lambda_sparse = lambda_val,
            train_loader  = train_loader,
            val_loader    = val_loader,
            test_loader   = test_loader
        )
        all_results.append(result)


    print("\n" + "="*60)
    print("  RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Lambda':<12} {'Test Accuracy':<18} {'Sparsity Level':<18} {'Best Epoch'}")
    print(f"  {'-'*55}")
    for r in all_results:
        print(
            f"  {r['lambda']:<12} "
            f"{r['test_accuracy']:<18} "
            f"{r['sparsity_level']:<18} "
            f"{r['best_epoch']}"
        )
    print("="*60)


    os.makedirs(os.path.dirname(config.RESULTS_FILE), exist_ok=True)
    with open(config.RESULTS_FILE, 'w') as f:
        json.dump(all_results, f, indent=4)

    print(f"\n  Results saved → {config.RESULTS_FILE}")

    return all_results