# src/loss.py

import torch
import torch.nn as nn
from src.model import PrunableLinear


def sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Computes the L1 sparsity penalty across all PrunableLinear layers.

    Why L1 on sigmoid gates encourages sparsity:
      - Sigmoid gates are always in (0, 1)
      - L1 norm = sum of absolute values = sum of gate values (since all positive)
      - Minimizing L1 norm pushes gate values toward exactly 0
      - Unlike L2 (which pushes toward small but nonzero values),
        L1 creates a constant gradient (-λ or +λ) that keeps pushing
        gates to zero even when they are already very small
      - This is the same principle behind Lasso regression in ML

    Args:
        model : The SelfPruningNet model containing PrunableLinear layers

    Returns:
        s_loss : Scalar tensor — sum of all gate values across all
                 PrunableLinear layers. Differentiable w.r.t gate_scores.
    """

    s_loss = torch.tensor(0.0, device=next(model.parameters()).device)

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            # Compute gates from gate_scores (must stay in computation graph)
            # Do NOT use .detach() here — gradients must flow back to gate_scores
            gates   = torch.sigmoid(module.gate_scores)  # (out_features, in_features)

            # L1 norm of gates = sum of all gate values
            # Since sigmoid output is always positive, abs() is redundant
            # but included for clarity and correctness
            s_loss  = s_loss + torch.sum(torch.abs(gates))

    return s_loss


def total_loss(
    classification_loss : torch.Tensor,
    model               : nn.Module,
    lambda_sparse       : float
) -> torch.Tensor:
    """
    Combines classification loss with sparsity regularization.

    Formula:
        Total Loss = ClassificationLoss + λ * SparsityLoss

    Where:
        ClassificationLoss = CrossEntropyLoss (computed outside, passed in)
        SparsityLoss       = L1 norm of all gate values across all layers
        λ (lambda_sparse)  = trade-off hyperparameter
            - Low  λ → network prioritizes accuracy, less pruning
            - High λ → network prioritizes sparsity, more pruning
                       but may sacrifice accuracy

    Args:
        classification_loss : CrossEntropy loss tensor from the forward pass
        model               : The SelfPruningNet model
        lambda_sparse       : λ hyperparameter controlling sparsity strength

    Returns:
        t_loss      : Scalar tensor — total loss (differentiable)
        s_loss_val  : Float — sparsity loss value for logging purposes
    """

    # Compute sparsity penalty
    s_loss = sparsity_loss(model)

    # Combine losses
    t_loss = classification_loss + lambda_sparse * s_loss

    return t_loss, s_loss.item()