"""AdverScan Streamlit dashboard — evaluate robustness of a PyTorch model."""

import io
import json
import tempfile
import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from adverscan import RobustnessEvaluator

st.set_page_config(page_title="AdverScan", page_icon="🛡️", layout="wide")

# ── Helper ─────────────────────────────────────────────────────────────────────
_VERDICT_COLOR = {"ROBUST": "#2ecc71", "MODERATE": "#f39c12", "FRAGILE": "#e74c3c"}


class _SimpleCNN(nn.Module):
    """Built-in demo CNN (MNIST)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🛡️ AdverScan")
    st.caption("Adversarial Robustness Evaluator · Built by Naia Lorente")
    st.divider()
    st.markdown("""
**Attacks implemented**
- **FGSM** — Fast Gradient Sign Method
- **PGD** — Projected Gradient Descent (20 steps)
- **DeepFool** — Minimal L2 perturbation

**Robustness score**
- 75–100 → ROBUST ✅
- 45–74  → MODERATE ⚠️
- 0–44   → FRAGILE ❌
""")
    st.divider()
    epsilons = st.multiselect(
        "Epsilon values to sweep",
        [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        default=[0.0, 0.1, 0.2, 0.3],
    )
    run_deepfool = st.toggle("Run DeepFool", value=True,
                             help="Slower but finds minimal perturbation.")
    n_samples = st.slider("Max test samples", 100, 1000, 500, step=100)

st.title("🛡️ AdverScan — Neural Network Robustness Evaluator")
st.caption("How much does your model resist adversarial attacks?")

# ── Model selection ────────────────────────────────────────────────────────────
st.subheader("1. Load a model")
mode = st.radio("", ["Use built-in demo (MNIST CNN)", "Upload .pt file"],
                horizontal=True)

model = None
dataset_name = "MNIST"

if mode == "Use built-in demo (MNIST CNN)":
    st.info("Will train a small CNN on MNIST for 2 epochs, then evaluate it. Takes ~1–2 min.")
    if st.button("Train demo model", type="primary"):
        with st.spinner("Training CNN on MNIST…"):
            tf = transforms.ToTensor()
            train_ds = datasets.MNIST("data", train=True,  download=True, transform=tf)
            test_ds  = datasets.MNIST("data", train=False, download=True, transform=tf)
            train_dl = DataLoader(train_ds, batch_size=256, shuffle=True,  num_workers=0)

            m = _SimpleCNN()
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            loss_fn = nn.CrossEntropyLoss()
            m.train()
            for _ in range(2):
                for xb, yb in train_dl:
                    opt.zero_grad()
                    loss_fn(m(xb), yb).backward()
                    opt.step()
            m.eval()

            # Store model + dataloader in session
            test_sub = Subset(test_ds, list(range(n_samples)))
            st.session_state["model"] = m
            st.session_state["loader"] = DataLoader(test_sub, batch_size=256)
            st.session_state["dataset_name"] = "MNIST"
            st.session_state["n_classes"] = 10
        st.success("Model trained.")

else:
    uploaded = st.file_uploader("Upload a PyTorch state dict (.pt)", type=["pt", "pth"])
    arch = st.selectbox("Architecture", ["SimpleCNN (MNIST)"])
    if uploaded:
        m = _SimpleCNN()
        m.load_state_dict(torch.load(io.BytesIO(uploaded.read()), map_location="cpu"))
        m.eval()
        tf = transforms.ToTensor()
        test_ds  = datasets.MNIST("data", train=False, download=True, transform=tf)
        test_sub = Subset(test_ds, list(range(n_samples)))
        st.session_state["model"] = m
        st.session_state["loader"] = DataLoader(test_sub, batch_size=256)
        st.session_state["dataset_name"] = "MNIST"
        st.session_state["n_classes"] = 10
        st.success("Model loaded.")

# ── Run evaluation ─────────────────────────────────────────────────────────────
if "model" not in st.session_state:
    st.stop()

st.divider()
st.subheader("2. Run evaluation")

if st.button("🔍 Evaluate robustness", type="primary"):
    progress = st.empty()

    def _log(msg):
        progress.info(msg)

    evaluator = RobustnessEvaluator(
        model=st.session_state["model"],
        dataloader=st.session_state["loader"],
        model_name="Demo CNN",
        dataset_name=st.session_state.get("dataset_name", "MNIST"),
        epsilons=sorted(set(epsilons + [0.0])),
        run_deepfool=run_deepfool,
        n_classes=st.session_state.get("n_classes", 10),
        n_examples=8,
        progress_cb=_log,
    )
    with st.spinner("Running attacks…"):
        report = evaluator.evaluate()

    st.session_state["report"] = report
    progress.empty()

if "report" not in st.session_state:
    st.stop()

report = st.session_state["report"]
st.divider()

# ── KPIs ───────────────────────────────────────────────────────────────────────
vc = _VERDICT_COLOR.get(report.overall_verdict, "#555")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Robustness Score", f"{report.robustness_score} / 100")
k2.metric("Verdict", report.overall_verdict)
k3.metric("Clean Accuracy", f"{report.clean_accuracy:.2%}")
k4.metric("Samples evaluated", f"{report.n_samples:,}")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_curve, tab_table, tab_examples, tab_report = st.tabs(
    ["📈 Robustness Curve", "📊 Results Table", "🖼️ Adversarial Examples", "📄 HTML Report"]
)

with tab_curve:
    attacks = list(dict.fromkeys(r.attack for r in report.results))
    attack_colors = {"FGSM": "#4f8ef7", "PGD": "#e74c3c", "DeepFool": "#f39c12"}
    fig = go.Figure()
    for attack in attacks:
        pts = sorted([(r.epsilon, r.accuracy) for r in report.results if r.attack == attack])
        if not pts:
            continue
        eps_vals, acc_vals = zip(*pts)
        fig.add_trace(go.Scatter(
            x=eps_vals, y=acc_vals, name=attack, mode="lines+markers",
            line=dict(color=attack_colors.get(attack, "#555"), width=2.5),
            marker=dict(size=7),
        ))
    fig.update_layout(
        title="Accuracy under adversarial attack vs perturbation budget ε",
        xaxis_title="L∞ perturbation budget (ε)",
        yaxis_title="Accuracy",
        yaxis=dict(tickformat=".0%", range=[0, 1.05]),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_table:
    import pandas as pd
    rows = [r.__dict__ for r in report.results]
    df = pd.DataFrame(rows)[["attack", "epsilon", "accuracy", "accuracy_drop", "l2_norm"]]
    df["accuracy"]      = df["accuracy"].map("{:.2%}".format)
    df["accuracy_drop"] = df["accuracy_drop"].map("{:+.2%}".format)
    df["l2_norm"]       = df["l2_norm"].round(4)
    st.dataframe(df, width="stretch", hide_index=True)

    st.subheader("Worst-case accuracy by attack")
    for attack, worst in report.attack_summary.items():
        drop = report.clean_accuracy - worst
        color = "red" if drop > 0.3 else "orange" if drop > 0.1 else "green"
        st.metric(attack, f"{worst:.2%}", delta=f"{-drop:.2%}", delta_color="inverse")

with tab_examples:
    if not report.example_images:
        st.info("No fooled examples found — model may be very robust, or DeepFool was disabled.")
    else:
        st.caption("Clean → Adversarial pairs where the model was fooled. Perturbation is imperceptible to humans.")
        cols = st.columns(min(4, len(report.example_images)))
        for i, ex in enumerate(report.example_images[:4]):
            with cols[i % 4]:
                clean = np.clip(ex["clean"], 0, 1)
                adv   = np.clip(ex["adv"],   0, 1)
                if clean.shape[0] == 1:
                    clean = clean[0]; adv = adv[0]
                else:
                    clean = np.transpose(clean, (1, 2, 0))
                    adv   = np.transpose(adv,   (1, 2, 0))
                st.image(clean, caption=f"Clean → {ex['pred_clean']}", clamp=True)
                st.image(adv,   caption=f"Adv → {ex['pred_adv']} ❌ ({ex['attack']} ε={ex['epsilon']:.2f})", clamp=True)

with tab_report:
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
        report.save_html(tmp.name)
        html_bytes = open(tmp.name, "rb").read()

    st.download_button("⬇️ Download HTML Report", data=html_bytes,
                       file_name="adverscan_report.html", mime="text/html")
    st.download_button("⬇️ Download JSON", mime="application/json",
                       data=json.dumps(report.to_dict(), indent=2),
                       file_name="adverscan_report.json")
