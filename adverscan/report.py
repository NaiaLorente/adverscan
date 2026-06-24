"""Self-contained HTML report renderer for AdverScan."""

from __future__ import annotations
import base64, io, numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from adverscan.evaluator import RobustnessReport

_VERDICT_COLOR = {"ROBUST": "#2ecc71", "MODERATE": "#f39c12", "FRAGILE": "#e74c3c"}
_VERDICT_BG    = {"ROBUST": "#eafaf1", "MODERATE": "#fef9e7", "FRAGILE": "#fdedec"}


def _score_ring(score: float, verdict: str) -> str:
    color = _VERDICT_COLOR.get(verdict, "#95a5a6")
    r, cx, cy = 54, 70, 70
    circ = 2 * 3.14159 * r
    dash = (score / 100) * circ
    return f"""
    <svg width="140" height="140" viewBox="0 0 140 140">
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#ecf0f1" stroke-width="12"/>
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{color}" stroke-width="12"
              stroke-dasharray="{dash:.1f} {circ:.1f}" stroke-linecap="round"
              transform="rotate(-90 {cx} {cy})"/>
      <text x="{cx}" y="{cy+6}" text-anchor="middle" font-size="22" font-weight="700"
            fill="{color}" font-family="system-ui">{score}</text>
      <text x="{cx}" y="{cy+22}" text-anchor="middle" font-size="10" fill="#888"
            font-family="system-ui">/ 100</text>
    </svg>"""


def _array_to_b64_png(arr: np.ndarray) -> str:
    """Convert a CHW float numpy array to a base64 PNG string."""
    try:
        from PIL import Image
        img = np.clip(arr, 0, 1)
        if img.shape[0] in (1, 3):
            img = np.transpose(img, (1, 2, 0))
        if img.shape[-1] == 1:
            img = img[:, :, 0]
        pil = Image.fromarray((img * 255).astype(np.uint8))
        pil = pil.resize((96, 96), Image.NEAREST)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _example_cards(examples: list[dict]) -> str:
    if not examples:
        return "<p style='color:#888'>No fooled examples captured.</p>"
    cards = ""
    for ex in examples[:6]:
        b64_clean = _array_to_b64_png(ex["clean"])
        b64_adv   = _array_to_b64_png(ex["adv"])
        img_clean = f'<img src="data:image/png;base64,{b64_clean}" width="96">' if b64_clean else ""
        img_adv   = f'<img src="data:image/png;base64,{b64_adv}" width="96">' if b64_adv else ""
        cards += f"""
        <div style="border:1px solid #ecf0f1;border-radius:8px;padding:12px;
                    text-align:center;font-size:0.8em">
          <div style="display:flex;gap:8px;justify-content:center;margin-bottom:8px">
            <div>{img_clean}<br><span style="color:#2ecc71">Clean ✓ {ex['pred_clean']}</span></div>
            <div style="align-self:center;font-size:1.5em;color:#bbb">→</div>
            <div>{img_adv}<br><span style="color:#e74c3c">Adv ✗ {ex['pred_adv']}</span></div>
          </div>
          <div style="color:#888">{ex['attack']} ε={ex['epsilon']:.2f}  |  true label: {ex['label']}</div>
        </div>"""
    return f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px">{cards}</div>'


def _robustness_chart_js(results) -> str:
    """Inline JS canvas chart — no CDN."""
    attacks = list(dict.fromkeys(r.attack for r in results))
    colors  = {"FGSM": "#4f8ef7", "PGD": "#e74c3c", "DeepFool": "#f39c12"}
    series  = {}
    for a in attacks:
        pts = sorted([(r.epsilon, r.accuracy) for r in results if r.attack == a])
        series[a] = pts

    import json
    js_series = json.dumps({a: [[ep, acc] for ep, acc in pts] for a, pts in series.items()})

    return f"""
<canvas id="robChart" style="max-height:300px"></canvas>
<script>
(function(){{
  var series = {js_series};
  var canvas = document.getElementById('robChart');
  var ctx = canvas.getContext('2d');
  var W = canvas.width = canvas.parentElement.clientWidth || 700;
  var H = canvas.height = 300;
  var pad = {{l:50,r:20,t:30,b:50}};
  var colors = {{"FGSM":"#4f8ef7","PGD":"#e74c3c","DeepFool":"#f39c12"}};
  var allEps = [], allAcc = [];
  Object.values(series).forEach(function(pts){{pts.forEach(function(p){{allEps.push(p[0]);allAcc.push(p[1]);}});}});
  var maxEps = Math.max.apply(null,allEps)||0.3, minAcc=0, maxAcc=1;
  function toX(e){{ return pad.l + (e/maxEps)*(W-pad.l-pad.r); }}
  function toY(a){{ return H-pad.b - (a-minAcc)/(maxAcc-minAcc)*(H-pad.t-pad.b); }}
  // grid
  ctx.strokeStyle='#ecf0f1'; ctx.lineWidth=1;
  [0,0.25,0.5,0.75,1.0].forEach(function(a){{
    ctx.beginPath(); ctx.moveTo(pad.l,toY(a)); ctx.lineTo(W-pad.r,toY(a)); ctx.stroke();
    ctx.fillStyle='#aaa'; ctx.font='11px system-ui'; ctx.textAlign='right';
    ctx.fillText((a*100).toFixed(0)+'%', pad.l-4, toY(a)+4);
  }});
  [0,0.1,0.2,0.3].forEach(function(e){{
    ctx.beginPath(); ctx.moveTo(toX(e),pad.t); ctx.lineTo(toX(e),H-pad.b); ctx.stroke();
    ctx.fillStyle='#aaa'; ctx.textAlign='center';
    ctx.fillText('ε='+e.toFixed(2), toX(e), H-pad.b+16);
  }});
  // axes labels
  ctx.fillStyle='#555'; ctx.font='12px system-ui';
  ctx.textAlign='center'; ctx.fillText('L∞ perturbation budget (ε)',W/2,H-2);
  ctx.save(); ctx.translate(14,H/2); ctx.rotate(-Math.PI/2);
  ctx.textAlign='center'; ctx.fillText('Accuracy',0,0); ctx.restore();
  ctx.font='13px system-ui'; ctx.textAlign='center'; ctx.fillText('Robustness Curve',W/2,16);
  // series
  Object.entries(series).forEach(function([name,pts]){{
    if(!pts.length) return;
    ctx.strokeStyle = colors[name]||'#555'; ctx.lineWidth=2.5;
    ctx.beginPath();
    pts.forEach(function(p,i){{ i===0?ctx.moveTo(toX(p[0]),toY(p[1])):ctx.lineTo(toX(p[0]),toY(p[1])); }});
    ctx.stroke();
    pts.forEach(function(p){{
      ctx.beginPath(); ctx.arc(toX(p[0]),toY(p[1]),4,0,2*Math.PI);
      ctx.fillStyle=colors[name]||'#555'; ctx.fill();
    }});
    // legend
    var li = Object.keys(series).indexOf(name);
    ctx.fillStyle=colors[name]; ctx.fillRect(W-100,pad.t+li*22,14,14);
    ctx.fillStyle='#333'; ctx.font='12px system-ui'; ctx.textAlign='left';
    ctx.fillText(name, W-82, pad.t+li*22+11);
  }});
}})();
</script>"""


def render_html(report: "RobustnessReport") -> str:
    verdict = report.overall_verdict
    vc = _VERDICT_COLOR.get(verdict, "#95a5a6")
    vbg = _VERDICT_BG.get(verdict, "#fff")
    ring = _score_ring(report.robustness_score, verdict)
    examples_html = _example_cards(report.example_images)
    chart = _robustness_chart_js(report.results)

    summary_rows = ""
    for attack, worst in report.attack_summary.items():
        drop = report.clean_accuracy - worst
        color = "#e74c3c" if drop > 0.3 else "#f39c12" if drop > 0.1 else "#2ecc71"
        summary_rows += f"""
        <tr>
          <td style="padding:10px 14px;font-weight:700">{attack}</td>
          <td style="padding:10px 14px;text-align:center">{worst:.2%}</td>
          <td style="padding:10px 14px;text-align:center;color:{color};font-weight:700">−{drop:.2%}</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>AdverScan — {report.model_name}</title>
<style>
* {{ box-sizing:border-box;margin:0;padding:0; }}
body {{ font-family:system-ui,-apple-system,sans-serif;background:#f5f7fa;color:#2c3e50;padding:32px; }}
.card {{ background:#fff;border-radius:12px;padding:28px;box-shadow:0 2px 12px rgba(0,0,0,.07);margin-bottom:24px; }}
h1 {{ font-size:1.8em;font-weight:800; }}
h2 {{ font-size:1.1em;font-weight:700;margin-bottom:16px;color:#34495e;
      border-bottom:2px solid #ecf0f1;padding-bottom:8px; }}
.header {{ display:flex;align-items:center;gap:24px; }}
.meta {{ color:#888;font-size:.9em;margin-top:6px; }}
.banner {{ padding:12px 20px;border-radius:8px;background:{vbg};border-left:5px solid {vc};
           font-weight:700;font-size:1.1em;margin-top:12px; }}
table {{ width:100%;border-collapse:collapse;font-size:.9em; }}
th {{ background:#f8f9fa;padding:10px 14px;text-align:left;font-weight:700;
      color:#555;border-bottom:2px solid #ecf0f1; }}
tr:hover {{ background:#fafbfc; }}
footer {{ text-align:center;color:#bbb;font-size:.8em;margin-top:24px; }}
</style></head><body>

<div class="card">
  <div class="header">
    {ring}
    <div style="flex:1">
      <h1>🛡️ AdverScan — Robustness Report</h1>
      <div class="meta">
        Model: <strong>{report.model_name}</strong> &nbsp;|&nbsp;
        Dataset: <strong>{report.dataset_name}</strong> &nbsp;|&nbsp;
        {report.n_samples:,} samples · {report.n_classes} classes<br>
        {report.timestamp}
      </div>
      <div class="banner">
        Robustness verdict: <strong>{verdict}</strong>
        &nbsp;·&nbsp; Score: {report.robustness_score}/100
        &nbsp;·&nbsp; Clean accuracy: {report.clean_accuracy:.2%}
      </div>
    </div>
  </div>
</div>

<div class="card">
  <h2>Robustness Curve</h2>
  <p style="color:#666;font-size:.88em;margin-bottom:16px">
    Accuracy vs perturbation budget ε. A robust model stays high across all ε values.
    PGD is the stronger (lower) bound; FGSM is the fast upper estimate.
  </p>
  {chart}
</div>

<div class="card">
  <h2>Worst-case accuracy by attack</h2>
  <table>
    <thead><tr><th>Attack</th><th>Worst-case Accuracy</th><th>Max Accuracy Drop</th></tr></thead>
    <tbody>{summary_rows}</tbody>
  </table>
</div>

<div class="card">
  <h2>Adversarial examples (fooled predictions)</h2>
  <p style="color:#666;font-size:.88em;margin-bottom:12px">
    Pairs where the model was correct on the clean image but wrong on the adversarial version.
    The perturbation is imperceptible to humans.
  </p>
  {examples_html}
</div>

<div class="card" style="background:#fef9e7;border-left:5px solid #f39c12">
  <h2>📋 What this means</h2>
  <ul style="padding-left:20px;line-height:1.9;color:#555;font-size:.92em">
    <li><strong>FGSM</strong> — single-step attack; fast but weak. If a model fails here, it is highly vulnerable.</li>
    <li><strong>PGD</strong> — 20-step iterative attack with random restart; the standard robustness benchmark (Madry et al., 2018).</li>
    <li><strong>DeepFool</strong> — finds the <em>minimal</em> perturbation to flip a prediction; measures the true decision-boundary distance.</li>
    <li><strong>Score ≥ 75</strong> → ROBUST: suitable for safety-critical deployment.</li>
    <li><strong>Score 45–74</strong> → MODERATE: consider adversarial training before production.</li>
    <li><strong>Score &lt; 45</strong> → FRAGILE: not safe for adversarial environments.</li>
  </ul>
</div>

<footer>Generated by <strong>AdverScan</strong> · github.com/NaiaLorente/adverscan</footer>
</body></html>"""
