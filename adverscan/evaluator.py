"""
RobustnessEvaluator — main entry point.

Sweeps epsilon values, runs all attacks, computes accuracy at each point,
and returns a RobustnessReport with a 0–100 score.
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from datetime import datetime

from adverscan.attacks import fgsm, pgd, deepfool, AttackResult
from adverscan.report import render_html

DEFAULT_EPSILONS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


@dataclass
class EpsilonResult:
    attack: str
    epsilon: float
    accuracy: float          # model accuracy under this attack at this epsilon
    accuracy_drop: float     # clean_acc − adv_acc
    l2_norm: float


@dataclass
class RobustnessReport:
    model_name: str
    dataset_name: str
    n_samples: int
    n_classes: int
    clean_accuracy: float
    timestamp: str
    results: list[EpsilonResult]
    robustness_score: float    # 0–100; area under robustness curve (normalised)
    attack_summary: dict       # attack → worst-case accuracy
    example_images: list[dict] = field(default_factory=list)
    # [{clean, adv, label, pred_clean, pred_adv, attack, epsilon}]

    @property
    def overall_verdict(self) -> str:
        if self.robustness_score >= 75:
            return "ROBUST"
        if self.robustness_score >= 45:
            return "MODERATE"
        return "FRAGILE"

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "clean_accuracy": round(self.clean_accuracy, 4),
            "robustness_score": round(self.robustness_score, 1),
            "overall_verdict": self.overall_verdict,
            "timestamp": self.timestamp,
            "attack_summary": {k: round(v, 4) for k, v in self.attack_summary.items()},
            "results": [
                {
                    "attack": r.attack,
                    "epsilon": r.epsilon,
                    "accuracy": round(r.accuracy, 4),
                    "accuracy_drop": round(r.accuracy_drop, 4),
                    "l2_norm": round(r.l2_norm, 4),
                }
                for r in self.results
            ],
        }

    def save_html(self, path: str) -> None:
        html = render_html(self)
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Report saved → {path}")

    def summary(self) -> str:
        lines = [
            f"╔══ AdverScan Robustness Report ════════════════════════╗",
            f"  Model    : {self.model_name}",
            f"  Dataset  : {self.dataset_name}  ({self.n_samples} samples)",
            f"  Clean acc: {self.clean_accuracy:.2%}",
            f"  Score    : {self.robustness_score}/100  [{self.overall_verdict}]",
            f"╚═══════════════════════════════════════════════════════╝",
        ]
        for attack, worst_acc in self.attack_summary.items():
            drop = self.clean_accuracy - worst_acc
            lines.append(f"  {attack:<10} worst-case acc={worst_acc:.2%}  drop={drop:.2%}")
        return "\n".join(lines)


class RobustnessEvaluator:
    """
    Evaluate a PyTorch model's robustness to adversarial attacks.

    Parameters
    ----------
    model        : trained nn.Module in eval mode
    dataloader   : DataLoader yielding (x, y) batches, pixel values in [0, 1]
    model_name   : display name for reports
    dataset_name : display name for reports
    device       : 'cpu' | 'cuda' | 'mps' — auto-detected if None
    epsilons     : L∞ perturbation budgets to sweep
    run_deepfool : DeepFool is slow; disable for large datasets
    n_classes    : number of output classes (required for DeepFool)
    n_examples   : how many adversarial image pairs to store for visualisation
    """

    def __init__(
        self,
        model: nn.Module,
        dataloader,
        model_name: str = "Model",
        dataset_name: str = "Dataset",
        device: str | None = None,
        epsilons: list[float] = DEFAULT_EPSILONS,
        run_deepfool: bool = True,
        n_classes: int = 10,
        n_examples: int = 8,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.dataloader = dataloader
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.epsilons = epsilons
        self.run_deepfool = run_deepfool
        self.n_classes = n_classes
        self.n_examples = n_examples

    # ── Public ────────────────────────────────────────────────────────────────

    def evaluate(self, progress_cb=None) -> RobustnessReport:
        """
        Run full evaluation. progress_cb(msg: str) is called with status updates.
        """
        def log(msg):
            print(msg)
            if progress_cb:
                progress_cb(msg)

        # Collect all test data (cap at 1000 samples for speed)
        log("Loading test data…")
        x_all, y_all = self._collect_data(max_samples=1000)
        n = len(y_all)

        # Clean accuracy
        clean_acc = self._accuracy(x_all, y_all)
        log(f"Clean accuracy: {clean_acc:.2%}  ({n} samples)")

        results: list[EpsilonResult] = []
        attack_worst: dict[str, float] = {}
        example_images: list[dict] = []

        # ── FGSM sweep ────────────────────────────────────────────────────────
        log("Running FGSM…")
        for eps in self.epsilons:
            if eps == 0.0:
                results.append(EpsilonResult("FGSM", 0.0, clean_acc, 0.0, 0.0))
                continue
            ar = self._run_batched_attack("fgsm", x_all, y_all, eps)
            acc = self._accuracy(ar.x_adv, y_all)
            results.append(EpsilonResult("FGSM", eps, acc, clean_acc - acc, ar.l2_norm))
            if len(example_images) < self.n_examples:
                example_images += self._collect_examples(ar, x_all, y_all, "FGSM", eps)

        fgsm_results = [r for r in results if r.attack == "FGSM"]
        attack_worst["FGSM"] = min(r.accuracy for r in fgsm_results)

        # ── PGD sweep ─────────────────────────────────────────────────────────
        log("Running PGD (this may take a moment)…")
        for eps in self.epsilons:
            if eps == 0.0:
                results.append(EpsilonResult("PGD", 0.0, clean_acc, 0.0, 0.0))
                continue
            ar = self._run_batched_attack("pgd", x_all, y_all, eps)
            acc = self._accuracy(ar.x_adv, y_all)
            results.append(EpsilonResult("PGD", eps, acc, clean_acc - acc, ar.l2_norm))
            if len(example_images) < self.n_examples * 2:
                example_images += self._collect_examples(ar, x_all, y_all, "PGD", eps)

        pgd_results = [r for r in results if r.attack == "PGD"]
        attack_worst["PGD"] = min(r.accuracy for r in pgd_results)

        # ── DeepFool (single ε, applied on small batch) ───────────────────────
        if self.run_deepfool:
            log("Running DeepFool…")
            n_df = min(200, n)
            ar_df = deepfool(self.model, x_all[:n_df].to(self.device),
                             n_classes=self.n_classes)
            acc_df = self._accuracy(ar_df.x_adv, y_all[:n_df])
            results.append(EpsilonResult(
                "DeepFool", ar_df.epsilon, acc_df, clean_acc - acc_df, ar_df.l2_norm
            ))
            attack_worst["DeepFool"] = acc_df
            example_images += self._collect_examples(ar_df, x_all[:n_df],
                                                     y_all[:n_df], "DeepFool",
                                                     ar_df.epsilon)

        score = self._robustness_score(results, clean_acc)

        return RobustnessReport(
            model_name=self.model_name,
            dataset_name=self.dataset_name,
            n_samples=n,
            n_classes=self.n_classes,
            clean_accuracy=clean_acc,
            timestamp=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            results=results,
            robustness_score=score,
            attack_summary=attack_worst,
            example_images=example_images[: self.n_examples],
        )

    # ── Internals ─────────────────────────────────────────────────────────────

    def _collect_data(self, max_samples: int):
        xs, ys = [], []
        for xb, yb in self.dataloader:
            xs.append(xb)
            ys.append(yb)
            if sum(len(y) for y in ys) >= max_samples:
                break
        x = torch.cat(xs)[:max_samples]
        y = torch.cat(ys)[:max_samples]
        return x, y

    @torch.no_grad()
    def _accuracy(self, x: torch.Tensor, y: torch.Tensor, batch_size: int = 256) -> float:
        correct = 0
        for i in range(0, len(x), batch_size):
            xb = x[i: i + batch_size].to(self.device)
            yb = y[i: i + batch_size].to(self.device)
            preds = self.model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
        return correct / len(y)

    def _run_batched_attack(self, attack: str, x: torch.Tensor, y: torch.Tensor,
                            eps: float, batch_size: int = 128) -> AttackResult:
        adv_parts = []
        for i in range(0, len(x), batch_size):
            xb = x[i: i + batch_size].to(self.device)
            yb = y[i: i + batch_size].to(self.device)
            if attack == "fgsm":
                ar = fgsm(self.model, xb, yb, eps)
            else:
                ar = pgd(self.model, xb, yb, eps, n_steps=20)
            adv_parts.append(ar.x_adv.cpu())

        x_adv = torch.cat(adv_parts)
        delta = x_adv - x
        return AttackResult(
            name=attack.upper(), epsilon=eps, x_adv=x_adv, perturbation=delta,
            l_inf_norm=float(delta.abs().max()),
            l2_norm=float(delta.norm(p=2, dim=(1, 2, 3)).mean()),
        )

    def _collect_examples(self, ar: AttackResult, x: torch.Tensor, y: torch.Tensor,
                          attack: str, eps: float) -> list[dict]:
        examples = []
        with torch.no_grad():
            preds_clean = self.model(x[:8].to(self.device)).argmax(1).cpu()
            preds_adv   = self.model(ar.x_adv[:8].to(self.device)).argmax(1).cpu()
        for i in range(min(4, len(y))):
            if preds_clean[i] != preds_adv[i]:   # only fooled examples
                examples.append({
                    "clean": x[i].numpy(),
                    "adv":   ar.x_adv[i].numpy(),
                    "label":      int(y[i]),
                    "pred_clean": int(preds_clean[i]),
                    "pred_adv":   int(preds_adv[i]),
                    "attack": attack,
                    "epsilon": eps,
                })
        return examples

    @staticmethod
    def _robustness_score(results: list[EpsilonResult], clean_acc: float) -> float:
        """
        Robustness score = normalised area under the robustness curve.
        100 = model is unaffected at all epsilons tested.
        0   = model collapses to 0% accuracy immediately.
        """
        if clean_acc == 0:
            return 0.0

        scores = []
        for attack in ("FGSM", "PGD"):
            eps_results = sorted(
                [r for r in results if r.attack == attack],
                key=lambda r: r.epsilon,
            )
            if not eps_results:
                continue
            accs = np.array([r.accuracy for r in eps_results])
            # Normalise by clean accuracy so a model that starts at 95% isn't
            # penalised vs one starting at 99%
            normalised = accs / max(clean_acc, 1e-9)
            area = float(np.trapezoid(normalised, dx=1 / max(len(normalised) - 1, 1)))
            scores.append(area)

        if not scores:
            return 50.0
        return round(min(100.0, np.mean(scores) * 100), 1)
