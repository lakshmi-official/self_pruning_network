# tests/test_prunable_linear.py

import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.model import PrunableLinear, SelfPruningNet
from src.loss  import sparsity_loss, total_loss
import config




def test_prunable_linear_output_shape():
    """
    Test 1: Output shape must be (batch_size, out_features)
    """
    layer  = PrunableLinear(in_features=4, out_features=3)
    x      = torch.randn(2, 4)
    output = layer(x)

    assert output.shape == (2, 3), \
        f"Expected (2, 3) but got {output.shape}"

    print("  Test 1 Passed: Output shape is correct")




def test_gradient_flow_weight():
    """
    Test 2: Gradients must flow to weight parameter
    """
    layer  = PrunableLinear(in_features=4, out_features=3)
    x      = torch.randn(2, 4)
    output = layer(x)
    loss   = output.sum()
    loss.backward()

    assert layer.weight.grad is not None, \
        "weight.grad is None — gradients not flowing to weight!"

    assert layer.weight.grad.shape == layer.weight.shape, \
        f"weight.grad shape mismatch: {layer.weight.grad.shape}"

    print("  Test 2 Passed: Gradients flow correctly to weight")




def test_gradient_flow_gate_scores():
    """
    Test 3: Gradients must flow to gate_scores parameter
    This is the most critical test — ensures pruning is learnable
    """
    layer  = PrunableLinear(in_features=4, out_features=3)
    x      = torch.randn(2, 4)
    output = layer(x)
    loss   = output.sum()
    loss.backward()

    assert layer.gate_scores.grad is not None, \
        "gate_scores.grad is None — gradients not flowing to gate_scores!"

    assert layer.gate_scores.grad.shape == layer.gate_scores.shape, \
        f"gate_scores.grad shape mismatch: {layer.gate_scores.grad.shape}"

    print("  Test 3 Passed: Gradients flow correctly to gate_scores")




def test_gates_between_zero_and_one():
    """
    Test 4: All gate values must be strictly between 0 and 1
    (sigmoid output property)
    """
    layer = PrunableLinear(in_features=8, out_features=4)
    gates = layer.get_gates()

    assert (gates >= 0).all() and (gates <= 1).all(), \
        "Gate values are not in [0, 1]!"

    print("   Test 4 Passed: All gate values are in [0, 1]")




def test_initial_gates_near_half():
    """
    Test 5: At initialization (gate_scores=0), all gates should be ~0.5
    sigmoid(0) = 0.5
    """
    layer = PrunableLinear(in_features=8, out_features=4)
    gates = layer.get_gates()

    assert torch.allclose(gates, torch.ones_like(gates) * 0.5, atol=1e-5), \
        f"Initial gates not near 0.5! Mean: {gates.mean().item()}"

    print("   Test 5 Passed: Initial gates are all ~0.5 (sigmoid(0))")




def test_gate_zero_prunes_weight():
    """
    Test 6: When gate_scores → -inf, gate → 0, weight contribution → 0
    Verifies the pruning mechanism works correctly
    """
    layer = PrunableLinear(in_features=4, out_features=3)

    # Force all gate_scores to very negative → gates ≈ 0
    with torch.no_grad():
        layer.gate_scores.fill_(-100.0)

    gates = layer.get_gates()

    assert (gates < 1e-10).all(), \
        f"Gates should be ~0 when scores=-100, got max={gates.max().item()}"

    print("   Test 6 Passed: Gate=0 correctly prunes weight contributions")




def test_gate_one_keeps_weight():
    """
    Test 7: When gate_scores → +inf, gate → 1, layer behaves like standard linear
    """
    layer = PrunableLinear(in_features=4, out_features=3)

    # Force all gate_scores to very large → gates ≈ 1
    with torch.no_grad():
        layer.gate_scores.fill_(100.0)

    gates = layer.get_gates()

    assert (gates > 1 - 1e-5).all(), \
        f"Gates should be ~1 when scores=100, got min={gates.min().item()}"

    print("  Test 7 Passed: Gate=1 keeps weight fully active")




def test_sparsity_loss_positive():
    """
    Test 8: Sparsity loss must always be positive
    (sum of sigmoid values which are always > 0)
    """
    model  = SelfPruningNet(
        input_size   = config.INPUT_SIZE,
        hidden_sizes = config.HIDDEN_SIZES,
        num_classes  = config.NUM_CLASSES
    )
    s_loss = sparsity_loss(model)

    assert s_loss.item() > 0, \
        f"Sparsity loss should be positive, got {s_loss.item()}"

    print("  Test 8 Passed: Sparsity loss is positive")




def test_total_loss_greater_than_classification_loss():
    """
    Test 9: Total loss must be greater than classification loss alone
    (since we add a positive sparsity term)
    """
    model     = SelfPruningNet(
        input_size   = config.INPUT_SIZE,
        hidden_sizes = config.HIDDEN_SIZES,
        num_classes  = config.NUM_CLASSES
    )
    criterion = nn.CrossEntropyLoss()
    x         = torch.randn(4, 3, 32, 32)
    labels    = torch.randint(0, 10, (4,))
    logits    = model(x)
    c_loss    = criterion(logits, labels)

    t_loss, s_loss_val = total_loss(c_loss, model, lambda_sparse=1e-3)

    assert t_loss.item() > c_loss.item(), \
        "Total loss should be greater than classification loss!"

    print("  Test 9 Passed: Total loss > Classification loss")




def test_higher_lambda_gives_higher_sparsity_loss():
    """
    Test 10: Higher lambda must produce higher total loss contribution
    from the sparsity term
    """
    model     = SelfPruningNet(
        input_size   = config.INPUT_SIZE,
        hidden_sizes = config.HIDDEN_SIZES,
        num_classes  = config.NUM_CLASSES
    )
    criterion = nn.CrossEntropyLoss()
    x         = torch.randn(4, 3, 32, 32)
    labels    = torch.randint(0, 10, (4,))
    logits    = model(x)
    c_loss    = criterion(logits, labels)

    t_loss_low,  _ = total_loss(c_loss, model, lambda_sparse=1e-4)
    t_loss_high, _ = total_loss(c_loss, model, lambda_sparse=1e-2)

    assert t_loss_high.item() > t_loss_low.item(), \
        "Higher lambda should produce higher total loss!"

    print("  Test 10 Passed: Higher λ produces higher total loss")




def test_no_bias_option():
    """
    Test 11: PrunableLinear with bias=False should work correctly
    """
    layer  = PrunableLinear(in_features=4, out_features=3, bias=False)

    assert layer.bias is None, \
        "bias should be None when bias=False"

    x      = torch.randn(2, 4)
    output = layer(x)

    assert output.shape == (2, 3), \
        f"Expected (2, 3) but got {output.shape}"

    print("  Test 11 Passed: bias=False works correctly")




def test_get_sparsity_returns_zero_at_init():
    """
    Test 12: At initialization gates are ~0.5, so sparsity
    (gates < 0.01) should be 0%
    """
    layer    = PrunableLinear(in_features=8, out_features=4)
    sparsity = layer.get_sparsity(threshold=0.01)

    assert sparsity == 0.0, \
        f"Initial sparsity should be 0.0, got {sparsity}"

    print("  Test 12 Passed: Initial sparsity is 0% (gates all ~0.5)")




def run_all_tests():
    """
    Runs all tests and prints a summary.
    """
    print("\n" + "="*60)
    print("  RUNNING ALL TESTS")
    print("="*60)

    tests = [
        test_prunable_linear_output_shape,
        test_gradient_flow_weight,
        test_gradient_flow_gate_scores,
        test_gates_between_zero_and_one,
        test_initial_gates_near_half,
        test_gate_zero_prunes_weight,
        test_gate_one_keeps_weight,
        test_sparsity_loss_positive,
        test_total_loss_greater_than_classification_loss,
        test_higher_lambda_gives_higher_sparsity_loss,
        test_no_bias_option,
        test_get_sparsity_returns_zero_at_init,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"   FAILED: {test.__name__}")
            print(f"     {e}")
            failed += 1
        except Exception as e:
            print(f"   ERROR in {test.__name__}: {e}")
            failed += 1

    print("\n" + "="*60)
    print(f"  Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("="*60 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)