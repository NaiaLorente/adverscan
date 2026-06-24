# 🛡️ AdverScan — Neural Network Robustness Evaluation Suite

> How fragile is your model? Find out in minutes.

AdverScan attacks any PyTorch image classifier with **FGSM**, **PGD**, and **DeepFool**, sweeps perturbation budgets from imperceptible to visible, plots the robustness curve, and generates a report — all without touching your training pipeline.

```python
from adverscan import RobustnessEvaluator

evaluator = RobustnessEvaluator(model=my_model, dataloader=test_loader,
                                model_name="ResNet-18", dataset_name="CIFAR-10")
report = evaluator.evaluate()
print(report.summary())         # score, verdict, worst-case accuracy per attack
report.save_html("report.html") # full visual report with robustness curve
```

---

## Why this matters

A model with 98% clean accuracy can drop to **< 5% under a PGD attack with ε = 0.1** — a perturbation invisible to the human eye. This is not a hypothetical: every production vision model is exposed to this risk.

Most teams discover this the hard way. AdverScan makes robustness evaluation as routine as accuracy evaluation.

---

## Attacks

| Attack | Type | Strength | Reference |
|---|---|---|---|
| **FGSM** | Single-step gradient sign | Fast upper bound | Goodfellow et al. (2015) |
| **PGD** | Iterative, 20 steps + random restart | Strong, standard benchmark | Madry et al. (2018) |
| **DeepFool** | Minimal L2 boundary crossing | Exact perturbation geometry | Moosavi-Dezfooli et al. (2016) |

All attacks are **white-box** (require model gradients) and **untargeted** (maximise loss on the true label). All implementations are from scratch in PyTorch — no external attack libraries.

---

## Robustness score

A single **0–100 score** summarising model robustness:

- **≥ 75 → ROBUST** — suitable for adversarial environments
- **45–74 → MODERATE** — consider adversarial training before production
- **< 45 → FRAGILE** — not safe; will fail against basic attacks

Score = normalised area under the robustness curve (accuracy vs ε) for FGSM and PGD, averaged.

---

## Quick start

```bash
git clone https://github.com/NaiaLorente/adverscan.git
cd adverscan
pip install -e .
pip install streamlit plotly

# Demo: train a CNN on MNIST and evaluate it (~2 min)
python demo/run_demo.py

# Interactive dashboard
streamlit run dashboard/app.py
```

---

## Usage

### Any PyTorch model

```python
from torch.utils.data import DataLoader
from adverscan import RobustnessEvaluator

# dataloader must yield (x, y) with pixel values in [0, 1]
evaluator = RobustnessEvaluator(
    model=model,
    dataloader=test_loader,
    model_name="My CNN",
    dataset_name="CIFAR-10",
    epsilons=[0.0, 0.05, 0.1, 0.2, 0.3],
    run_deepfool=True,
    n_classes=10,
)
report = evaluator.evaluate()
report.save_html("robustness_report.html")
```

### Individual attacks

```python
from adverscan.attacks import fgsm, pgd, deepfool

# FGSM
result = fgsm(model, x_batch, y_batch, epsilon=0.1)
print(result.x_adv.shape)      # adversarial examples
print(result.l_inf_norm)       # max pixel perturbation

# PGD (stronger)
result = pgd(model, x_batch, y_batch, epsilon=0.1, n_steps=40)

# DeepFool (minimal perturbation)
result = deepfool(model, x_batch, n_classes=10)
```

---

## Running tests

```bash
pip install pytest ruff
pytest tests/ -v
ruff check .
```

Tests run on CPU with toy models — no GPU or dataset download needed.

---

## Project structure

```
adverscan/
├── adverscan/
│   ├── attacks.py      # FGSM, PGD, DeepFool — implemented from scratch
│   ├── evaluator.py    # RobustnessEvaluator — sweeps ε, scores, reports
│   └── report.py       # Self-contained HTML report renderer
├── dashboard/
│   └── app.py          # Streamlit interactive evaluator
├── demo/
│   └── run_demo.py     # End-to-end demo: train CNN on MNIST, evaluate, report
├── tests/
│   ├── test_attacks.py    # Unit tests for each attack
│   └── test_evaluator.py  # Integration tests for the evaluator
└── requirements.txt
```

---

## Tech stack

| | |
|---|---|
| Deep learning | PyTorch |
| Attacks | Implemented from scratch (FGSM, PGD, DeepFool) |
| Visualisation | Plotly, Streamlit |
| Image processing | Pillow |
| CI | GitHub Actions |

---

## Roadmap

- [ ] C&W (Carlini & Wagner) L2 attack
- [ ] AutoAttack (the current state-of-the-art ensemble)
- [ ] Certified robustness bounds via randomised smoothing
- [ ] Adversarial training mode (harden the model, not just evaluate it)
- [ ] CIFAR-10 / ImageNet pretrained demo models

---

## Author

**Naia Lorente** · [github.com/NaiaLorente](https://github.com/NaiaLorente)  
*Data Science & AI · Deep Learning · Adversarial ML*
