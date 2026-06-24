"""
Adversarial attack implementations.

All attacks are white-box (require model gradients) and untargeted
(maximise loss on the true label).

References
----------
FGSM : Goodfellow et al. (2015) — "Explaining and Harnessing Adversarial Examples"
PGD  : Madry et al. (2018)      — "Towards Deep Learning Models Resistant to Adversarial Attacks"
DeepFool : Moosavi-Dezfooli et al. (2016) — "DeepFool: a simple and accurate method"
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class AttackResult:
    name: str
    epsilon: float
    x_adv: torch.Tensor          # adversarial examples  (N, C, H, W)
    perturbation: torch.Tensor   # x_adv − x_clean       (N, C, H, W)
    l_inf_norm: float            # max pixel perturbation
    l2_norm: float               # mean L2 per example


# ── FGSM ──────────────────────────────────────────────────────────────────────

def fgsm(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    loss_fn: nn.Module | None = None,
) -> AttackResult:
    """
    Fast Gradient Sign Method.
    x_adv = x + ε · sign(∇_x L(θ, x, y))
    Single step — fast but weaker than iterative attacks.
    """
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()

    x_in = x.clone().detach().requires_grad_(True)
    loss = loss_fn(model(x_in), y)
    loss.backward()

    grad_sign = x_in.grad.sign()
    x_adv = (x_in + epsilon * grad_sign).detach()
    x_adv = torch.clamp(x_adv, 0.0, 1.0)

    delta = x_adv - x
    return AttackResult(
        name="FGSM",
        epsilon=epsilon,
        x_adv=x_adv,
        perturbation=delta,
        l_inf_norm=float(delta.abs().max()),
        l2_norm=float(delta.norm(p=2, dim=(1, 2, 3)).mean()),
    )


# ── PGD ───────────────────────────────────────────────────────────────────────

def pgd(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    step_size: float | None = None,
    n_steps: int = 40,
    n_restarts: int = 1,
    loss_fn: nn.Module | None = None,
) -> AttackResult:
    """
    Projected Gradient Descent (Madry et al.).
    Iterative FGSM with L∞ projection back onto the ε-ball around x.
    Stronger than FGSM; standard benchmark for robustness evaluation.
    """
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    if step_size is None:
        step_size = epsilon / (n_steps ** 0.5)

    best_x_adv = x.clone()
    best_loss = torch.full((x.shape[0],), -1e9, device=x.device)

    for _ in range(n_restarts):
        # Random start within ε-ball
        x_adv = x + torch.empty_like(x).uniform_(-epsilon, epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0).detach()

        for _ in range(n_steps):
            x_adv.requires_grad_(True)
            loss = loss_fn(model(x_adv), y)
            loss.backward()

            with torch.no_grad():
                x_adv = x_adv + step_size * x_adv.grad.sign()
                # Project back into ε-ball and [0, 1]
                x_adv = torch.clamp(x_adv, x - epsilon, x + epsilon)
                x_adv = torch.clamp(x_adv, 0.0, 1.0)

        # Keep best (highest loss) across restarts
        with torch.no_grad():
            per_sample_loss = nn.CrossEntropyLoss(reduction="none")(model(x_adv), y)
            improved = per_sample_loss > best_loss
            best_x_adv[improved] = x_adv[improved]
            best_loss[improved] = per_sample_loss[improved]

    delta = best_x_adv - x
    return AttackResult(
        name="PGD",
        epsilon=epsilon,
        x_adv=best_x_adv.detach(),
        perturbation=delta,
        l_inf_norm=float(delta.abs().max()),
        l2_norm=float(delta.norm(p=2, dim=(1, 2, 3)).mean()),
    )


# ── DeepFool ──────────────────────────────────────────────────────────────────

def deepfool(
    model: nn.Module,
    x: torch.Tensor,
    n_classes: int,
    max_iter: int = 50,
    overshoot: float = 0.02,
) -> AttackResult:
    """
    DeepFool: finds the minimal L2 perturbation to cross the decision boundary.
    Operates sample-by-sample (slower but exact).
    Returns perturbations clipped to [0, 1].
    """
    device = x.device
    x_adv_all = []

    for i in range(x.shape[0]):
        xi = x[i: i + 1].clone().detach()
        xi_adv = xi.clone()

        for _ in range(max_iter):
            xi_adv.requires_grad_(True)
            logits = model(xi_adv)
            pred = logits.argmax(dim=1).item()

            if pred != logits.topk(1)[1][0].item():
                break

            # Compute gradients for all classes
            grads = []
            for c in range(n_classes):
                if xi_adv.grad is not None:
                    xi_adv.grad.zero_()
                logits[0, c].backward(retain_graph=(c < n_classes - 1))
                grads.append(xi_adv.grad.clone().detach())

            # Find class with smallest |f_k - f_pred| / |w_k|
            logits_det = logits.detach()
            best_c, best_ratio = None, float("inf")
            g_pred = grads[pred]

            for c in range(n_classes):
                if c == pred:
                    continue
                w = grads[c] - g_pred
                f = float(logits_det[0, c] - logits_det[0, pred])
                ratio = abs(f) / (w.norm().item() + 1e-8)
                if ratio < best_ratio:
                    best_ratio, best_c = ratio, c

            if best_c is None:
                break

            w = (grads[best_c] - g_pred)
            f = float(logits_det[0, best_c] - logits_det[0, pred])
            r = (abs(f) / (w.norm() ** 2 + 1e-8)) * w
            with torch.no_grad():
                xi_adv = torch.clamp(xi_adv + (1 + overshoot) * r, 0.0, 1.0).detach()

        x_adv_all.append(xi_adv)

    x_adv = torch.cat(x_adv_all, dim=0)
    delta = x_adv - x
    return AttackResult(
        name="DeepFool",
        epsilon=float(delta.abs().max()),
        x_adv=x_adv,
        perturbation=delta,
        l_inf_norm=float(delta.abs().max()),
        l2_norm=float(delta.norm(p=2, dim=(1, 2, 3)).mean()),
    )
