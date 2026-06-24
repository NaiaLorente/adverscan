"""Unit tests for adversarial attacks — runs on CPU with a toy model."""

import torch
import torch.nn as nn
import pytest
from adverscan.attacks import fgsm, pgd, deepfool


class ToyLinear(nn.Module):
    """Tiny 2-class linear classifier for fast testing."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
        # Bias the weights so class 0 is predicted for zero input
        with torch.no_grad():
            self.fc.weight.fill_(0.1)
            self.fc.bias.data = torch.tensor([1.0, -1.0])

    def forward(self, x):
        return self.fc(x.flatten(1))


@pytest.fixture
def toy():
    model = ToyLinear().eval()
    x = torch.zeros(4, 1, 2, 2)   # (N, C, H, W)
    y = torch.zeros(4, dtype=torch.long)
    return model, x, y


def test_fgsm_shape(toy):
    model, x, y = toy
    result = fgsm(model, x, y, epsilon=0.1)
    assert result.x_adv.shape == x.shape


def test_fgsm_linf_bound(toy):
    model, x, y = toy
    eps = 0.1
    result = fgsm(model, x, y, epsilon=eps)
    assert result.l_inf_norm <= eps + 1e-5


def test_fgsm_pixel_range(toy):
    model, x, y = toy
    result = fgsm(model, x, y, epsilon=0.2)
    assert result.x_adv.min() >= -1e-5
    assert result.x_adv.max() <= 1.0 + 1e-5


def test_pgd_shape(toy):
    model, x, y = toy
    result = pgd(model, x, y, epsilon=0.1, n_steps=5)
    assert result.x_adv.shape == x.shape


def test_pgd_linf_bound(toy):
    model, x, y = toy
    eps = 0.15
    result = pgd(model, x, y, epsilon=eps, n_steps=10)
    assert result.l_inf_norm <= eps + 1e-4


def test_pgd_stronger_than_fgsm(toy):
    """PGD with many steps should cause >= accuracy drop as FGSM."""
    model, x, y = toy
    eps = 0.2
    fgsm_r = fgsm(model, x, y, epsilon=eps)
    pgd_r  = pgd(model, x, y, epsilon=eps, n_steps=20)
    # PGD perturbation should be at least as large as FGSM
    assert pgd_r.l_inf_norm >= fgsm_r.l_inf_norm - 1e-4


def test_deepfool_shape(toy):
    model, x, y = toy
    result = deepfool(model, x, n_classes=2, max_iter=10)
    assert result.x_adv.shape == x.shape


def test_deepfool_pixel_range(toy):
    model, x, y = toy
    result = deepfool(model, x, n_classes=2, max_iter=10)
    assert result.x_adv.min() >= -1e-5
    assert result.x_adv.max() <= 1.0 + 1e-5


def test_attack_result_fields(toy):
    model, x, y = toy
    r = fgsm(model, x, y, epsilon=0.1)
    assert hasattr(r, "name")
    assert hasattr(r, "l_inf_norm")
    assert hasattr(r, "l2_norm")
    assert r.l2_norm >= 0
