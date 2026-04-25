# src/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gate parameters.

    Each weight has a corresponding gate_score. During forward pass:
      - gate_scores are passed through Sigmoid → gates (values between 0 and 1)
      - weights are element-wise multiplied by gates → pruned_weights
      - if a gate → 0, that weight is effectively pruned/removed
      - if a gate → 1, that weight is fully active

    Both `weight` and `gate_scores` are nn.Parameter tensors, so gradients
    flow through both and the optimizer updates both.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(PrunableLinear, self).__init__()

        self.in_features  = in_features
        self.out_features = out_features


        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )


        # Exact same shape as weight tensor.
        # Raw unconstrained scalars — Sigmoid squashes them to (0, 1)
        # Initialized to zero → sigmoid(0) = 0.5 (neutral start)
        self.gate_scores = nn.Parameter(
            torch.empty(out_features, in_features)
        )


        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        # Initialize all parameters
        self._initialize_parameters()


    def _initialize_parameters(self):
        """
        Weight : Kaiming Uniform (same as PyTorch nn.Linear default)
        Gates  : Zeros → sigmoid(0) = 0.5, neutral start
        Bias   : Uniform in [-1/√fan_in, +1/√fan_in]
        """

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))


        nn.init.zeros_(self.gate_scores)

        # Standard bias initialization
        if self.bias is not None:
            fan_in = self.in_features
            bound  = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated weights.

        Steps:
          1. sigmoid(gate_scores)        → gates         ∈ (0, 1)
          2. weight * gates              → pruned_weights
          3. F.linear(x, pruned_weights) → output

        Gradient flow:
          - d(Loss)/d(weight)      flows via pruned_weights = weight * gates
          - d(Loss)/d(gate_scores) flows via gates = sigmoid(gate_scores)
            then through pruned_weights = weight * gates
          PyTorch autograd handles both automatically.

        Args:
            x : Input tensor of shape (batch_size, in_features)

        Returns:
            Output tensor of shape (batch_size, out_features)
        """


        gates = torch.sigmoid(self.gate_scores)       # (out_features, in_features)


        pruned_weights = self.weight * gates           # (out_features, in_features)

        output = F.linear(x, pruned_weights, self.bias)  # (batch_size, out_features)

        return output


    def get_gates(self) -> torch.Tensor:
        """
        Returns current gate values after sigmoid.
        Useful for monitoring sparsity during and after training.
        """
        return torch.sigmoid(self.gate_scores).detach()


    def get_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Returns fraction of gates below threshold (considered pruned).

        Args:
            threshold : Default 1e-2 as specified in the case study.

        Returns:
            sparsity : Float in [0, 1]. 1.0 = fully pruned, 0.0 = nothing pruned.
        """
        gates   = self.get_gates()
        pruned  = (gates < threshold).sum().item()
        total   = gates.numel()
        return pruned / total


    def extra_repr(self) -> str:
        """Makes print(model) show useful info for this layer."""
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")





class SelfPruningNet(nn.Module):
    """
    A feed-forward neural network for CIFAR-10 image classification
    built entirely with PrunableLinear layers.

    Architecture:
        Input (3072) → Linear(1024) → BN → ReLU → Dropout
                     → Linear(512)  → BN → ReLU → Dropout
                     → Linear(256)  → BN → ReLU → Dropout
                     → Linear(10)   → output logits

    All Linear layers are PrunableLinear so the entire network
    can learn to prune itself during training.
    """

    def __init__(
        self,
        input_size:   int       = 32 * 32 * 3,
        hidden_sizes: list      = [1024, 512, 256],
        num_classes:  int       = 10,
        dropout_rate: float     = 0.3
    ):
        super(SelfPruningNet, self).__init__()

        self.input_size   = input_size
        self.hidden_sizes = hidden_sizes
        self.num_classes  = num_classes

        # ── Build layers dynamically from hidden_sizes 
        layers     = []
        in_size    = input_size

        for hidden_size in hidden_sizes:
            layers.append(PrunableLinear(in_size, hidden_size))  # Prunable layer
            layers.append(nn.BatchNorm1d(hidden_size))           # Batch normalization
            layers.append(nn.ReLU())                             # Activation
            layers.append(nn.Dropout(dropout_rate))              # Regularization
            in_size = hidden_size

        # ── Output layer (also prunable) 
        layers.append(PrunableLinear(in_size, num_classes))


        self.network = nn.Sequential(*layers)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : Input tensor of shape (batch_size, 3, 32, 32) — CIFAR-10 images

        Returns:
            logits : Shape (batch_size, 10) — raw class scores
        """
        # Flatten image: (batch, 3, 32, 32) → (batch, 3072)
        x = x.view(x.size(0), -1)

        # Forward through all layers
        return self.network(x)


    def get_all_gates(self) -> list:
        """
        Returns a list of gate tensors from every PrunableLinear layer.
        Used by the sparsity loss and evaluation functions.
        """
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates())
        return gates


    def get_overall_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Returns the overall sparsity across all PrunableLinear layers.
        = total pruned gates / total gates across entire network.

        Args:
            threshold : Gates below this are counted as pruned.

        Returns:
            overall_sparsity : Float in [0, 1]
        """
        total_pruned = 0
        total_gates  = 0

        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates         = module.get_gates()
                total_pruned += (gates < threshold).sum().item()
                total_gates  += gates.numel()

        return total_pruned / total_gates if total_gates > 0 else 0.0


    def get_prunable_layers(self) -> list:
        """
        Returns list of all PrunableLinear layers in the network.
        Useful for layer-wise analysis.
        """
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]