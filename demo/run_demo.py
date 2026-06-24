"""
AdverScan demo — trains a CNN on MNIST, then evaluates its adversarial robustness.
No dataset download required beyond what torchvision auto-fetches (~11 MB).

Run from project root:
    python demo/run_demo.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from adverscan import RobustnessEvaluator


# ── Simple CNN ────────────────────────────────────────────────────────────────

class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── Data ───────────────────────────────────────────────────────────────────────

tf = transforms.ToTensor()   # pixels already in [0, 1] — required for attacks
train_ds = datasets.MNIST("data", train=True,  download=True, transform=tf)
test_ds  = datasets.MNIST("data", train=False, download=True, transform=tf)
train_dl = DataLoader(train_ds, batch_size=128, shuffle=True,  num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=0)

# ── Train ──────────────────────────────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MnistCNN().to(device)
opt   = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

print("Training CNN on MNIST (3 epochs)…")
for epoch in range(3):
    model.train()
    total, correct = 0, 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        correct += (model(xb).argmax(1) == yb).sum().item()
        total += len(yb)
    print(f"  Epoch {epoch+1}/3  train acc={correct/total:.2%}")

# ── Evaluate robustness ────────────────────────────────────────────────────────

print("\nEvaluating adversarial robustness…")
model.eval()
evaluator = RobustnessEvaluator(
    model=model,
    dataloader=test_dl,
    model_name="MNIST CNN (3-epoch)",
    dataset_name="MNIST",
    epsilons=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    run_deepfool=True,
    n_classes=10,
    n_examples=8,
)

report = evaluator.evaluate()
print("\n" + report.summary())
report.save_html("adverscan_mnist_report.html")
print("\nOpen adverscan_mnist_report.html in your browser to see the full report.")
