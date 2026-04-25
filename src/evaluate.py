# src/evaluate.py

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from src.model import PrunableLinear


def evaluate(
    model       : nn.Module,
    dataloader  : torch.utils.data.DataLoader,
    device      : str,
    threshold   : float = 1e-2
) -> dict:
    """
    Evaluates model on given dataloader.

    Args:
        model      : SelfPruningNet model
        dataloader : Validation or Test DataLoader
        device     : 'cuda' or 'cpu'
        threshold  : Gates below this are counted as pruned

    Returns:
        metrics : dict with keys:
                  - accuracy  : accuracy % on given dataloader
                  - sparsity  : % of gates below threshold
    """

    model.eval()

    correct       = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            logits      = model(images)
            predictions = logits.argmax(dim=1)

            correct       += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    accuracy = 100.0 * correct / total_samples
    sparsity = model.get_overall_sparsity(threshold) * 100.0

    return {
        "accuracy" : accuracy,
        "sparsity" : sparsity
    }




def get_all_gate_values(model: nn.Module) -> np.ndarray:
    """
    Collects all gate values from every PrunableLinear layer
    and returns them as a flat numpy array.

    Args:
        model : SelfPruningNet model

    Returns:
        all_gates : 1D numpy array of all gate values across network
    """

    all_gates = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates().cpu().numpy().flatten()
            all_gates.append(gates)

    return np.concatenate(all_gates)





def plot_gate_distribution(
    model       : nn.Module,
    lambda_val  : float,
    save_dir    : str,
    sparsity    : float,
    accuracy    : float
) -> None:
    """
    Plots the distribution of final gate values for a trained model.

    A successful result shows:
      - A large spike near 0   → many weights pruned
      - A cluster away from 0  → important weights kept

    Args:
        model      : Trained SelfPruningNet model
        lambda_val : λ value used during training (for plot title)
        save_dir   : Directory to save the plot
        sparsity   : Sparsity level % (for annotation)
        accuracy   : Test accuracy % (for annotation)
    """

    all_gates = get_all_gate_values(model)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Gate Value Distribution  |  λ = {lambda_val}  |  "
        f"Sparsity = {sparsity:.1f}%  |  Accuracy = {accuracy:.2f}%",
        fontsize=13,
        fontweight='bold'
    )

    # ── Plot 1: Full distribution histogram 
    axes[0].hist(
        all_gates,
        bins      = 100,
        color     = 'steelblue',
        edgecolor = 'white',
        linewidth = 0.3
    )
    axes[0].set_title("Full Gate Distribution", fontsize=11)
    axes[0].set_xlabel("Gate Value", fontsize=10)
    axes[0].set_ylabel("Count", fontsize=10)
    axes[0].axvline(
        x=0.01, color='red', linestyle='--',
        linewidth=1.5, label='Prune threshold (0.01)'
    )
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Annotate pruned vs active
    pruned_count = (all_gates < 0.01).sum()
    active_count = (all_gates >= 0.01).sum()
    axes[0].text(
        0.98, 0.95,
        f"Pruned : {pruned_count:,} ({100*pruned_count/len(all_gates):.1f}%)\n"
        f"Active : {active_count:,} ({100*active_count/len(all_gates):.1f}%)",
        transform            = axes[0].transAxes,
        fontsize             = 9,
        verticalalignment    = 'top',
        horizontalalignment  = 'right',
        bbox                 = dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    )

    # ── Plot 2: Zoomed in near 0 to show spike clearly
    near_zero = all_gates[all_gates < 0.1]
    axes[1].hist(
        near_zero,
        bins      = 100,
        color     = 'tomato',
        edgecolor = 'white',
        linewidth = 0.3
    )
    axes[1].set_title("Zoomed: Gates < 0.1", fontsize=11)
    axes[1].set_xlabel("Gate Value", fontsize=10)
    axes[1].set_ylabel("Count", fontsize=10)
    axes[1].axvline(
        x=0.01, color='black', linestyle='--',
        linewidth=1.5, label='Prune threshold (0.01)'
    )
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    filename = f"gate_distribution_lambda_{str(lambda_val).replace('.', '_')}.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Plot saved → {save_path}")




def plot_training_curves(
    history     : dict,
    lambda_val  : float,
    save_dir    : str
) -> None:
    """
    Plots training curves — loss and accuracy over epochs.

    Args:
        history    : dict returned by train()
        lambda_val : λ value used during training
        save_dir   : Directory to save the plot
    """

    epochs = range(1, len(history["train_accuracy"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"Training Curves  |  λ = {lambda_val}",
        fontsize=13,
        fontweight='bold'
    )

    # ── Plot 1: Total loss
    axes[0].plot(epochs, history["train_total_loss"], color='steelblue', label='Total Loss')
    axes[0].plot(epochs, history["train_c_loss"],     color='green',     label='Classification Loss')
    axes[0].plot(epochs, history["train_s_loss"],     color='orange',    label='Sparsity Loss')
    axes[0].set_title("Training Loss", fontsize=11)
    axes[0].set_xlabel("Epoch", fontsize=10)
    axes[0].set_ylabel("Loss", fontsize=10)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # ── Plot 2: Accuracy
    axes[1].plot(epochs, history["train_accuracy"], color='steelblue', label='Train Accuracy')
    axes[1].plot(epochs, history["val_accuracy"],   color='tomato',    label='Val Accuracy')
    axes[1].set_title("Accuracy", fontsize=11)
    axes[1].set_xlabel("Epoch", fontsize=10)
    axes[1].set_ylabel("Accuracy (%)", fontsize=10)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # ── Plot 3: Sparsity over training
    axes[2].plot(epochs, history["sparsity_level"], color='purple', label='Sparsity Level')
    axes[2].set_title("Sparsity Level Over Training", fontsize=11)
    axes[2].set_xlabel("Epoch", fontsize=10)
    axes[2].set_ylabel("Sparsity (%)", fontsize=10)
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()


    os.makedirs(save_dir, exist_ok=True)
    filename  = f"training_curves_lambda_{str(lambda_val).replace('.', '_')}.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Plot saved → {save_path}")




def print_layer_wise_sparsity(model: nn.Module, threshold: float = 1e-2) -> None:
    """
    Prints sparsity level for each PrunableLinear layer individually.
    Useful for understanding which layers prune more aggressively.

    Args:
        model     : Trained SelfPruningNet model
        threshold : Gates below this are counted as pruned
    """

    print("\n  Layer-wise Sparsity:")
    print(f"  {'Layer':<10} {'Shape':<20} {'Total Gates':<15} {'Pruned':<10} {'Sparsity':>10}")
    print(f"  {'-'*65}")

    total_pruned = 0
    total_gates  = 0

    for i, module in enumerate(m for m in model.modules() if isinstance(m, PrunableLinear)):
        gates         = module.get_gates()
        pruned        = (gates < threshold).sum().item()
        total         = gates.numel()
        sparsity      = 100.0 * pruned / total
        shape         = f"({module.out_features}, {module.in_features})"

        total_pruned += pruned
        total_gates  += total

        print(f"  Layer {i+1:<4} {shape:<20} {total:<15} {pruned:<10} {sparsity:>9.2f}%")

    overall = 100.0 * total_pruned / total_gates
    print(f"  {'-'*65}")
    print(f"  {'Overall':<10} {'':<20} {total_gates:<15} {total_pruned:<10} {overall:>9.2f}%\n")