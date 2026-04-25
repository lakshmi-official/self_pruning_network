# src/train.py

import torch
import torch.nn as nn
from tqdm import tqdm
from src.loss import total_loss


def train_one_epoch(
    model           : nn.Module,
    dataloader      : torch.utils.data.DataLoader,
    optimizer       : torch.optim.Optimizer,
    criterion       : nn.Module,
    lambda_sparse   : float,
    device          : str
) -> dict:
    """
    Trains the model for one epoch.

    Args:
        model         : SelfPruningNet model
        dataloader    : Training DataLoader
        optimizer     : Adam optimizer
        criterion     : CrossEntropyLoss
        lambda_sparse : λ value for sparsity regularization
        device        : 'cuda' or 'cpu'

    Returns:
        metrics : dict with keys:
                  - avg_total_loss          : average total loss over epoch
                  - avg_classification_loss : average classification loss
                  - avg_sparsity_loss       : average sparsity loss
                  - train_accuracy          : training accuracy %
    """

    model.train()

    total_loss_sum          = 0.0
    classification_loss_sum = 0.0
    sparsity_loss_sum       = 0.0
    correct                 = 0
    total_samples           = 0


    progress_bar = tqdm(dataloader, desc="  Training", leave=False)

    for images, labels in progress_bar:

        # Move data to device
        images = images.to(device)
        labels = labels.to(device)


        logits = model(images)                          # (batch, 10)

        # Classification loss — CrossEntropy
        c_loss = criterion(logits, labels)

        # Total loss = classification loss + λ * sparsity loss
        t_loss, s_loss_val = total_loss(c_loss, model, lambda_sparse)


        optimizer.zero_grad()   # Clear gradients from previous step
        t_loss.backward()       # Compute gradients for all parameters
        optimizer.step()        # Update weights AND gate_scores

        total_loss_sum          += t_loss.item()
        classification_loss_sum += c_loss.item()
        sparsity_loss_sum       += s_loss_val

        # Accuracy
        predictions  = logits.argmax(dim=1)
        correct      += (predictions == labels).sum().item()
        total_samples += labels.size(0)

        # Update progress bar
        progress_bar.set_postfix({
            "loss"     : f"{t_loss.item():.4f}",
            "c_loss"   : f"{c_loss.item():.4f}",
            "s_loss"   : f"{s_loss_val:.4f}"
        })

    num_batches = len(dataloader)

    return {
        "avg_total_loss"          : total_loss_sum          / num_batches,
        "avg_classification_loss" : classification_loss_sum / num_batches,
        "avg_sparsity_loss"       : sparsity_loss_sum       / num_batches,
        "train_accuracy"          : 100.0 * correct / total_samples
    }




def train(
    model           : nn.Module,
    train_loader    : torch.utils.data.DataLoader,
    val_loader      : torch.utils.data.DataLoader,
    lambda_sparse   : float,
    config          : object,
    save_path       : str = None
) -> dict:
    """
    Full training loop over all epochs.

    Args:
        model         : SelfPruningNet model
        train_loader  : Training DataLoader
        val_loader    : Validation DataLoader
        lambda_sparse : λ value for sparsity regularization
        config        : config module with all hyperparameters
        save_path     : Path to save best model checkpoint

    Returns:
        history : dict with per-epoch metrics for plotting/analysis
    """

    # ── Setup ─────────────────────────────────────────────────────────────────
    device    = config.DEVICE
    model     = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = config.LEARNING_RATE,
        weight_decay = config.WEIGHT_DECAY
    )

    # Learning rate scheduler — reduces LR when validation loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode     = 'min',
        factor   = 0.5,
        patience = 5,
    )

    criterion = nn.CrossEntropyLoss()

    # ── History tracking ──────────────────────────────────────────────────────
    history = {
        "train_total_loss"    : [],
        "train_c_loss"        : [],
        "train_s_loss"        : [],
        "train_accuracy"      : [],
        "val_accuracy"        : [],
        "sparsity_level"      : [],
        "learning_rate"       : []
    }

    best_val_accuracy = 0.0

    print(f"\n{'='*60}")
    print(f"  Training with λ = {lambda_sparse}")
    print(f"  Device  : {device}")
    print(f"  Epochs  : {config.EPOCHS}")
    print(f"{'='*60}")

    for epoch in range(1, config.EPOCHS + 1):

        # ── Train one epoch ───────────────────────────────────────────────────
        train_metrics = train_one_epoch(
            model         = model,
            dataloader    = train_loader,
            optimizer     = optimizer,
            criterion     = criterion,
            lambda_sparse = lambda_sparse,
            device        = device
        )

        # ── Validate ──────────────────────────────────────────────────────────
        from src.evaluate import evaluate
        val_metrics = evaluate(model, val_loader, device, config.GATE_THRESHOLD)

        # ── Scheduler step ────────────────────────────────────────────────────
        scheduler.step(train_metrics["avg_total_loss"])

        # ── Save best model ───────────────────────────────────────────────────
        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            if save_path:
                torch.save({
                    "epoch"         : epoch,
                    "model_state"   : model.state_dict(),
                    "optimizer"     : optimizer.state_dict(),
                    "val_accuracy"  : best_val_accuracy,
                    "lambda"        : lambda_sparse
                }, save_path)

        # ── Log history ───────────────────────────────────────────────────────
        history["train_total_loss"].append(train_metrics["avg_total_loss"])
        history["train_c_loss"].append(train_metrics["avg_classification_loss"])
        history["train_s_loss"].append(train_metrics["avg_sparsity_loss"])
        history["train_accuracy"].append(train_metrics["train_accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["sparsity_level"].append(val_metrics["sparsity"])
        history["learning_rate"].append(optimizer.param_groups[0]["lr"])

        # ── Print epoch summary ───────────────────────────────────────────────
        print(
            f"  Epoch [{epoch:02d}/{config.EPOCHS}] "
            f"| Total Loss: {train_metrics['avg_total_loss']:.4f} "
            f"| C Loss: {train_metrics['avg_classification_loss']:.4f} "
            f"| S Loss: {train_metrics['avg_sparsity_loss']:.4f} "
            f"| Train Acc: {train_metrics['train_accuracy']:.2f}% "
            f"| Val Acc: {val_metrics['accuracy']:.2f}% "
            f"| Sparsity: {val_metrics['sparsity']:.2f}% "
            f"| LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

    print(f"\n  Best Validation Accuracy : {best_val_accuracy:.2f}%")
    print(f"{'='*60}\n")

    return history