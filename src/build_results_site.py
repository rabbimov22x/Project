"""Build a self-contained static results page from the experiment outputs."""
from html import escape
from pathlib import Path

import pandas as pd

from preprocessing import DATASETS

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
SITE_DIR = RESULTS_DIR / "site"
MODEL_LABELS = {
    "ols": "Ordinary least squares",
    "ridge": "Ridge",
    "linear_krr": "Linear kernel KRR",
    "rbf_krr": "RBF kernel KRR",
}


def format_num(value):
    return f"{value:,.0f}"


def dataset_description(name):
    split = DATASETS[name]["split"]
    if split == "california_region":
        return "A random 5,000-row experiment sample; all sampled homes south of latitude 35.5 are held out as one test region. Five-fold tuning groups northern training homes into spatial cells."
    if split == "home_group":
        return "A random 5,000-row experiment sample; the fixed test split and five tuning folds keep source street/city/state/ZIP home keys together."
    return "All 545 usable homes; a seeded 80/20 split and nested training samples share the same fixed test homes."


def render_dataset(name, frame):
    config = DATASETS[name]
    group = frame[frame.dataset == name].copy()
    max_n = int(group.training_rows.max())
    test_n = int(group.test_rows.iloc[0])
    sample_n = int(group.sampled_rows.iloc[0])
    usable_n = int(group.usable_rows.iloc[0])
    metrics = group[group.training_rows == max_n].set_index("model")

    rows = []
    for model in ("ols", "ridge", "linear_krr", "rbf_krr"):
        metric = metrics.loc[model]
        pair = ("—" if pd.isna(metric["lambda"]) else
                f"lambda {metric['lambda']:g}" +
                ("" if pd.isna(metric["gamma"]) else f", gamma {metric['gamma']:g}"))
        rows.append(
            f"<tr><th scope=\"row\">{MODEL_LABELS[model]}</th>"
            f"<td>{format_num(metric.rmse)}</td><td>{format_num(metric.mae)}</td>"
            f"<td>{pair}</td></tr>"
        )

    tuning_rows = []
    for n in sorted(group.training_rows.unique()):
        metric = group[(group.training_rows == n) & (group.model == "rbf_krr")].iloc[0]
        tuning_rows.append(
            f"<tr><td>{int(n)}</td><td>{metric['lambda']:g}</td>"
            f"<td>{metric['gamma']:g}</td><td>{metric.tuning_seconds:.3f}</td></tr>"
        )

    plots = [
        ("metrics.png", "RMSE and MAE by nested training size"),
        ("runtime.png", "Kernel, fitting, and tuning time"),
        ("predictions.png", f"Actual vs predicted at {max_n} training rows"),
        ("residuals.png", f"Residuals at {max_n} training rows"),
    ]
    plot_html = "\n".join(
        f"<figure><a href=\"../{name}/{filename}\"><img loading=\"lazy\" "
        f"src=\"../{name}/{filename}\" alt=\"{escape(title)}\"></a>"
        f"<figcaption>{escape(title)}</figcaption></figure>"
        for filename, title in plots
    )
    return f"""
    <section id="{name}" class="dataset">
      <div class="dataset-head">
        <div><p class="eyebrow">Dataset</p><h2>{escape(name.replace('_', ' ').title())}</h2></div>
        <a href="{escape(config['source'])}">Data source</a>
      </div>
      <p class="description">{dataset_description(name)}</p>
      <div class="facts">
        <div><span>Usable source rows</span><strong>{usable_n:,}</strong></div>
        <div><span>Experiment sample</span><strong>{sample_n:,}</strong></div>
        <div><span>Fixed test rows</span><strong>{test_n:,}</strong></div>
        <div><span>Largest training fit</span><strong>{max_n:,}</strong></div>
      </div>
      <p class="units"><strong>Target:</strong> {escape(config['price_units'])}</p>
      <div class="tables">
        <div class="table-wrap"><h3>Held-out errors at largest fit</h3>
          <table><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>Selected setting</th></tr></thead>
          <tbody>{''.join(rows)}</tbody></table>
        </div>
        <div class="table-wrap"><h3>RBF settings selected by five-fold RMSE</h3>
          <table><thead><tr><th>Train rows</th><th>lambda</th><th>gamma</th><th>Tuning (s)</th></tr></thead>
          <tbody>{''.join(tuning_rows)}</tbody></table>
        </div>
      </div>
      <div class="gallery">{plot_html}</div>
    </section>
    """


def main():
    metrics_path = RESULTS_DIR / "model_results.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Run src/experiments.py --all first: {metrics_path}")
    frame = pd.read_csv(metrics_path)
    sections = "\n".join(
        render_dataset(name, frame) for name in DATASETS if name in set(frame.dataset)
    )
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Held-out kernel ridge regression results for three housing datasets.">
<title>Housing Models — Results</title>
<style>
:root{{--ink:#17302a;--muted:#5d7169;--paper:#f3f6f2;--panel:#fff;--line:#d9e2db;--green:#176b55;--orange:#d97943}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,ui-sans-serif,system-ui,sans-serif}}
a{{color:var(--green);text-underline-offset:3px}}.shell{{width:min(1180px,calc(100% - 40px));margin:auto}}
header{{padding:24px 0;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;gap:16px}}
.brand,.eyebrow{{font-size:13px;font-weight:750;letter-spacing:.1em;text-transform:uppercase;color:var(--green)}}
.hero{{padding:54px 0 34px}}h1{{font-size:clamp(38px,6vw,62px);line-height:1.02;letter-spacing:-.05em;margin:10px 0 14px}}
.hero p{{max-width:800px;color:var(--muted);font-size:18px}}h2{{font-size:32px;letter-spacing:-.04em;margin:0}}h3{{font-size:17px;margin:0 0 12px}}
.dataset{{padding:28px;background:var(--panel);border:1px solid var(--line);border-radius:16px;margin:0 0 24px}}
.dataset-head{{display:flex;justify-content:space-between;align-items:end;gap:16px}}.dataset-head .eyebrow{{margin:0 0 5px}}
.description,.units{{color:var(--muted)}}.facts{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:20px 0}}
.facts div{{background:#f4f7f4;border-radius:10px;padding:14px}}.facts span{{display:block;color:var(--muted);font-size:13px}}.facts strong{{font-size:22px}}
.tables{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:20px 0}}.table-wrap{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border-bottom:1px solid var(--line);padding:9px;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}thead th{{color:var(--muted);font-weight:650;font-size:12px}}
.gallery{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:22px}}figure{{margin:0;background:#fff;border:1px solid var(--line);border-radius:12px;padding:10px}}
figure img{{display:block;width:100%;height:auto}}figcaption{{font-size:13px;color:var(--muted);padding:8px 4px 2px}}
.method{{padding:20px 0 40px;color:var(--muted);font-size:14px}}footer{{padding:24px 0 36px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}}
@media(max-width:760px){{.shell{{width:calc(100% - 24px)}}.tables,.gallery{{grid-template-columns:1fr}}.facts{{grid-template-columns:1fr 1fr}}.dataset{{padding:18px}}}}
</style></head><body>
<header class="shell"><div class="brand">MTH 4330 · Housing price prediction</div><a href="../analysis.md">Full analysis notes</a></header>
<main class="shell"><div class="hero"><div class="eyebrow">Kernel ridge regression · Results</div><h1>Three datasets, one evaluation protocol</h1>
<p>Each dataset has its own fixed test rows and nested training samples. Preprocessing is fitted inside each training fold. Compare models within each dataset: the targets represent different markets and observations.</p></div>
{sections}
<div class="method"><strong>Protocol:</strong> seeded experiment samples capped at 5,000 source rows; nested training sizes up to 1,000 (all 436 Housing training rows at the largest fit); five-fold CV; joint RBF grid of lambda {escape(str([1e-4, 1e-3, 1e-2, 1e-1, 1.0]))} and gamma {escape(str([1e-3, 1e-2, 1e-1, 1.0]) )}. Ridge uses the same folds and applies alpha = n_fit × lambda within each fit. Timing charts separate kernel construction, solver fitting, and grid search.</div>
</main><footer class="shell"><a href="https://github.com/smaharjan-dev/HousingPricePrediction">Public project repository</a> · Static figures are generated from the CSV outputs; no external JavaScript is required.</footer>
</body></html>"""
    html = "\n".join(line.rstrip() for line in html.splitlines()).strip() + "\n"
    (SITE_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"Built {SITE_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
