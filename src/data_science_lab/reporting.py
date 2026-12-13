"""Self-contained HTML and Markdown reports; no web server or CDN needed."""

import base64
from html import escape

import matplotlib.pyplot as plt


def write_report(output, ranking, folds, selected_oof, holdout, metrics, source, horizon_days):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    fig.suptitle(
        "Retail forecasting | "
        + ("SYNTHETIC DEMO" if "SYNTHETIC" in source else "External dataset"),
        fontsize=17,
    )
    axes[0, 0].barh(ranking.model[::-1], ranking.rmspe[::-1], color="#247d89")
    axes[0, 0].set(title="Development model comparison", xlabel="Pooled RMSPE (lower is better)")
    for name, rows in folds.groupby("model"):
        axes[0, 1].plot(rows.fold, rows.rmspe, marker="o", label=name)
    axes[0, 1].set(title="Stability across origins", xlabel="Development fold", ylabel="RMSPE")
    axes[0, 1].legend(fontsize=8)
    dates = holdout.groupby("Date")[["Sales", "prediction"]].sum()
    axes[1, 0].plot(dates.index, dates.Sales, label="Actual", color="#253653")
    axes[1, 0].plot(
        dates.index, dates.prediction, label="Forecast", color="#da8041", linestyle="--"
    )
    axes[1, 0].set(title="Untouched holdout: aggregate daily sales", ylabel="Sales")
    axes[1, 0].tick_params(axis="x", rotation=30)
    axes[1, 0].legend()
    positive = holdout.Sales > 0
    residual = (holdout.loc[positive, "prediction"] - holdout.loc[positive, "Sales"]) / holdout.loc[
        positive, "Sales"
    ]
    axes[1, 1].hist(residual, bins=32, color="#247d89", edgecolor="white")
    axes[1, 1].axvline(0, color="#da8041")
    axes[1, 1].set(
        title="Holdout relative errors",
        xlabel="(Prediction − actual) / actual",
        ylabel="Store-days",
    )
    fig.savefig(output / "overview.png", dpi=145)
    plt.close(fig)
    winner = metrics["selected_model"]
    scored = ranking.set_index("model")
    improvement = None
    if "store_mean" in scored.index and scored.loc["store_mean", "rmspe"] > 0:
        improvement = 1 - scored.loc[winner, "rmspe"] / scored.loc["store_mean", "rmspe"]
    improvement_text = (
        f"Development RMSPE improvement over store_mean: {improvement:.1%}."
        if improvement is not None
        else "A store_mean comparison was not available."
    )
    coverage = metrics["empirical_band_positive_sales_coverage"]
    coverage_text = (
        f"{coverage:.1%}" if coverage is not None else "undefined (no positive-sales rows)"
    )
    findings = f"""# Retail forecasting findings for a {horizon_days}-day horizon

**Data provenance: {source}**

- Selected recipe: **{winner}**, using pooled development RMSPE only.
- {improvement_text}
- Final holdout RMSPE: **{metrics["rmspe"]:.4f}**; MAE: **{metrics["mae"]:.2f}**; bias (prediction − actual): **{metrics["bias"]:.2f}**.
- Nominal {metrics["band_nominal_level"]:.0%} exploratory residual bands covered **{coverage_text}** of positive-sales holdout rows.
- The deployment model is subsequently refit on all labeled history; its forecast has no observed test labels here.

## Interpretation and limits

The development score compares complete future blocks from fixed forecast origins. The final holdout was reserved before model comparison and evaluated after selecting the recipe. Repeatedly changing the recipe after reading that score would turn it into development data.

Use development_error_slices.csv to inspect store, promotion and horizon patterns. The holdout slices describe final generalization; they are not additional selection criteria in this run. Low-volume days carry greater relative-error weight in RMSPE, while MAE reflects absolute sales error. Undefined slice RMSPE is left blank if every actual is zero.

These are {"software demonstration results on generated data, not evidence of real Rossmann accuracy" if "SYNTHETIC" in source else "results on user-provided external CSVs, not a verified Kaggle leaderboard result"}. Promotion coefficients and feature importance are predictive associations. Estimating causal promotional lift requires an identification strategy and additional assumptions. These sales forecasts alone cannot determine optimal inventory quantities without product-level units, margins, stockouts and decision costs.

Residual bands pool the selected model's out-of-fold relative errors. Model selection, serial dependence, changing models and distribution shift invalidate a simple IID coverage claim. Check observed coverage and width before using them operationally. Closed stores have exactly zero bounds under the known-closure assumption.

## Next investigation

Inspect the weakest development slices, propose one feature or model change, and evaluate it on the same development protocol. Once the final holdout has informed that change, reserve a later untouched period for a new final claim. Record dataset hashes and dependencies with each run.
"""
    (output / "findings.md").write_text(findings)
    encoded = base64.b64encode((output / "overview.png").read_bytes()).decode()
    table = ranking[["model", "rmspe", "mae", "fold_rmspe_std"]].to_html(
        index=False, float_format=lambda v: f"{v:.4f}", border=0
    )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Data Science Lab — Retail forecasting</title><style>
body{{font:16px/1.6 system-ui,sans-serif;color:#203149;background:#f3f6f8;margin:0}}main{{max-width:1100px;margin:auto;padding:36px 22px}}
h1{{font-size:34px;line-height:1.2}}.tag{{display:inline-block;background:#fff1d9;color:#774916;padding:7px 13px;border-radius:8px}}
.cards{{display:flex;gap:16px;flex-wrap:wrap}}.card,section{{background:white;border:1px solid #dde5eb;border-radius:12px;padding:22px;margin:18px 0}}
.card{{flex:1;min-width:180px}}strong.value{{font-size:29px;display:block;color:#176a77}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #e3e8ec}}
.scroll{{overflow:auto}}small{{color:#566776}}a{{color:#176a77}}pre{{white-space:pre-wrap;font:14px/1.6 system-ui}}
</style><main><small>DATA SCIENCE LAB / CASE STUDY 01</small><h1>Retail sales forecasting</h1><span class="tag">{escape(source)}</span>
<p>A {horizon_days}-day decision window. Development-only model selection. A final chronological holdout.</p>
<div class="cards"><div class="card">Selected model<strong class="value">{escape(winner)}</strong></div>
<div class="card">Holdout RMSPE<strong class="value">{metrics["rmspe"]:.4f}</strong></div>
<div class="card">Holdout MAE<strong class="value">{metrics["mae"]:.1f}</strong></div></div>
<section><h2>Model comparison</h2><p>These scores use development folds, not the final holdout.</p><div class="scroll">{table}</div></section>
<section><h2>Forecast diagnostics</h2><img alt="Development scores, fold stability, holdout sales and relative errors" src="data:image/png;base64,{encoded}"></section>
<section><h2>Interpretation</h2><pre>{escape(findings)}</pre></section>
<small>Local report; all assets embedded. Dataset hashes and dependency versions are in run_manifest.json.</small></main></html>"""
    (output / "report.html").write_text(html)
