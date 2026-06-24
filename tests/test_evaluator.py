"""Integration tests for RobustnessEvaluator."""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from adverscan import RobustnessEvaluator


class ConstantModel(nn.Module):
    """Always predicts class 0 regardless of input (uses x so grad graph exists)."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 3)

    def forward(self, x):
        flat = x.view(x.shape[0], -1)        # (N, 64)
        out = self.proj(flat) * 0            # zero contribution keeps prediction constant
        bias = torch.zeros(x.shape[0], 3, device=x.device)
        bias[:, 0] = 10.0
        return out + bias


class RandomModel(nn.Module):
    """Random logits via a linear layer so gradients flow."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 3)

    def forward(self, x):
        return self.proj(x.view(x.shape[0], -1))


def _make_loader(n=100, n_classes=3):
    x = torch.rand(n, 1, 8, 8)
    y = torch.randint(0, n_classes, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=32)


def test_report_structure():
    loader = _make_loader()
    ev = RobustnessEvaluator(
        ConstantModel(), loader,
        epsilons=[0.0, 0.1], run_deepfool=False, n_classes=3,
    )
    report = ev.evaluate()
    d = report.to_dict()
    assert "robustness_score" in d
    assert "clean_accuracy" in d
    assert "results" in d
    assert isinstance(d["results"], list)


def test_robustness_score_range():
    loader = _make_loader()
    ev = RobustnessEvaluator(
        ConstantModel(), loader,
        epsilons=[0.0, 0.1, 0.2], run_deepfool=False, n_classes=3,
    )
    report = ev.evaluate()
    assert 0 <= report.robustness_score <= 100


def test_verdict_values():
    loader = _make_loader()
    ev = RobustnessEvaluator(
        ConstantModel(), loader,
        epsilons=[0.0, 0.1], run_deepfool=False, n_classes=3,
    )
    report = ev.evaluate()
    assert report.overall_verdict in ("ROBUST", "MODERATE", "FRAGILE")


def test_constant_model_is_robust():
    """A model that always predicts class 0 is robust — gradients don't help."""
    loader = _make_loader()
    ev = RobustnessEvaluator(
        ConstantModel(), loader,
        epsilons=[0.0, 0.1, 0.2, 0.3], run_deepfool=False, n_classes=3,
    )
    report = ev.evaluate()
    # Clean accuracy should be ~1/3 and stay constant under attack
    for r in report.results:
        assert abs(r.accuracy_drop) < 0.05


def test_html_report_renders(tmp_path):
    loader = _make_loader(n=50)
    ev = RobustnessEvaluator(
        ConstantModel(), loader,
        epsilons=[0.0, 0.1], run_deepfool=False, n_classes=3,
    )
    report = ev.evaluate()
    path = str(tmp_path / "report.html")
    report.save_html(path)
    html = open(path).read()
    assert "AdverScan" in html
    assert "FGSM" in html


def test_summary_contains_attacks():
    loader = _make_loader(n=50)
    ev = RobustnessEvaluator(
        ConstantModel(), loader,
        epsilons=[0.0, 0.1], run_deepfool=False, n_classes=3,
    )
    report = ev.evaluate()
    summary = report.summary()
    assert "FGSM" in summary
    assert "PGD" in summary
