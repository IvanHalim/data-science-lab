"""Self-contained HTML, built only from the audited study and its issued forecasts."""

from html import escape

import pandas as pd

from .study_report import STYLE, table

EXTRA = """
header{background:#102f38;padding:32px}header h1{margin-top:10px}
header small{letter-spacing:.15em}section{padding:26px}p{max-width:86ch}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr));gap:32px}
.bar{grid-template-columns:142px auto 72px;font-variant-numeric:tabular-nums}
.bar b{background:#397478}.bar .naive{background:#bb652d}
small,a{color:#146856}h3{font-size:1.03rem;color:#3a535a;margin-top:20px}
.charts span:last-child{text-align:right}.muted{color:#516b72;font-size:.92rem}
summary{color:#146856;font-weight:600;cursor:pointer;padding:10px 0}
@media(max-width:480px){section,header{padding:16px}.bar{grid-template-columns:118px auto 56px;font-size:12px}}
@media print{header,section{background:white;color:#11343a}header small,header p{color:#11343a}
main{max-width:none;padding:0}td,th{font-size:9px;padding:3px}.bar b{print-color-adjust:exact}}
"""


def _mae_chart(title, frame, scale):
    bars = []
    for row in frame.itertuples():
        color = "naive" if row.recipe == "seasonal_naive" else ""
        label = escape(row.recipe.replace("_", " "))
        bars.append(
            f'<div class="bar"><span>{label}</span><b class="{color}" '
            f'style="width:{100 * row.mae / scale:.2f}%"></b><span>£{row.mae:,.0f}</span></div>'
        )
    return f"<div><h3>{title}</h3>{''.join(bars)}</div>"


def write_retail_report(output, study, audit, tables):
    cfg = study.cfg
    dev, final = [tables["pooled"].query("phase == @phase") for phase in ("development", "final")]
    by_name = final.set_index("recipe")
    scale = max(1, tables["pooled"].mae.max())
    example = final.iloc[0]
    corrections = tables["corrections"]
    intervals = tables["interval_metrics"]
    primary = intervals[intervals.dimension == "population"]
    selection = pd.DataFrame(study.selections)
    winner = selection.query("search == 'selection' and selected_overall").recipe.item()
    target = f"{cfg.horizon_days} days of invoiced value"
    html = [
        f'<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{target} · Online Retail II</title><style>{STYLE}{EXTRA}</style>"
        "<main><header><small>DATA SCIENCE LAB &nbsp; / &nbsp; UCI ONLINE RETAIL II</small>"
        f"<h1>{target}</h1><p>Daily gross positive invoice lines in GBP by customer country, "
        f"issued together at a single cutoff.</p>{len(audit['cohort'])} countries · "
        f"{cfg.outer_folds} development origins · {example.n_rows} final country-days · "
        f"{example.n_zero} with no included transactions</header>"
    ]

    def section(title, detail, content=""):
        html.append(f"<section><h2>{escape(title)}</h2><p>{escape(detail)}</p>{content}</section>")

    def more(title, data):
        return f"<details><summary>{title}</summary>{table(data)}</details>"

    points = ["recipe", "n_rows", "mae", "delta_mae", "rmse", "bias", "wape"]
    section(
        "How far off were the daily forecasts?",
        "Mean absolute error gives each country-day one vote. Shorter bars indicate smaller errors. "
        "Orange marks the seasonal reference. Both panels use the same scale.",
        '<div class="charts">'
        + _mae_chart("Development · pooled", dev, scale)
        + _mae_chart("Final · one block", final, scale)
        + "</div>"
        + f"<p>Inner validation selected {winner.replace('_', ' ')} among the tuned candidates "
        f"before calibration. Its final MAE was £{by_name.loc[winner, 'mae']:,.2f}. "
        "All seven recipes were fixed in advance. Deltas subtract seasonal naive.</p>"
        + more("Development errors", dev[points])
        + more("Final errors", final[points])
        + '<p class="muted">Positive bias means overprediction. WAPE divides total absolute '
        "error by total observed value. A blank ratio has a zero denominator.</p>",
    )
    delta = by_name.loc["ridge_nonnegative", "mae"] - by_name.loc["ridge_positive", "mae"]
    history = by_name.loc["ridge_nonnegative", "mae"] - by_name.loc["ridge_calendar", "mae"]
    section(
        "What changed when zeros entered training?",
        f"At fixed Ridge penalty 20, adding zeros changed final MAE by £{delta:+,.2f}. "
        f"Among the nonnegative fits, adding history to calendar and country changed it by £{history:+,.2f}. "
        "Negative differences favor the addition. Compare this with the variation across origins.",
        table(
            tables["scores"]
            .query("phase == 'development'")
            .pivot(index="forecast_origin", columns="recipe", values="mae")
            .reset_index()
        )
        + more("Paired development MAE differences · moving calendar blocks", tables["paired"])
        + '<p class="muted">The 5th and 95th percentiles describe variation under 500 date-block draws. '
        "Countries stay together. Few origins and common shocks limit inference.</p>",
    )
    slices = tables["slices"].query("phase == 'final' and recipe == @winner")
    section(
        "How much does one country matter?",
        "The panel gives each series the same number of days. Errors in pounds can still concentrate "
        "in the largest market. The last column removes the largest series by observed value from every method.",
        table(
            final.reindex(
                columns=[
                    "recipe",
                    "largest_value_country",
                    "largest_value_share",
                    "mae",
                    "mae_without_largest_value",
                ]
            )
        )
        + more(
            "Selected candidate · country, lead week and outcome",
            slices[["dimension", "group", "n_rows", "status", "mae", "bias", "error_share"]],
        ),
    )
    cols = ["population", "method", "n_rows", "coverage", "width", "interval_score", "crossings"]
    section(
        f"Did the {1 - cfg.alpha:.0%} bands cover the outcomes?",
        "Each row names the fitting population. Both arms use every calibration and evaluation day. "
        "Crossings count unordered triples before sorting. Lower interval scores reward narrow bands "
        "while penalizing misses. The additive correction can only widen an interval.",
        table(primary[cols])
        + "<h3>Coverage on quiet and positive days</h3>"
        + table(intervals.query("dimension == 'outcome'")[["group", "status", *cols[:-1]]])
        + more("Calibration rank and adjustment in GBP", corrections.drop(columns="model_id"))
        + more("All interval diagnostics, including pinball loss", intervals)
        + f'<p class="muted">Subgroups below {cfg.min_group_size} keys have counts only. Serial dependence '
        "and changing activity can invalidate exchangeability. One block cannot establish reliable future coverage.</p>",
    )
    section(
        "What was available at issue?",
        f"Select by activity through {audit['cohort_cutoff']}. Use only country, dates, lead and observed "
        "history through each origin. The workbook has no opening plans or verified ingestion times. "
        "An empty day is assumed to have zero observed value. Sales cannot identify stockouts, "
        "unconstrained demand or business impact.",
        table(study.splits)
        + more("Country eligibility", pd.DataFrame(audit["countries"]))
        + more("Candidate choices on earlier windows", selection)
        + '<p>See <a href="run_manifest.json">run manifest</a>, '
        '<a href="data_audit.json">source audit</a>, <a href="trials.csv">trial log</a> and '
        '<a href="fits.csv">fitting populations and times</a>.</p>'
        '<p class="muted">Adapted from Chen, D. (2012). '
        '<a href="https://doi.org/10.24432/C5CG6D">Online Retail II</a>. UCI Machine Learning Repository. '
        '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. '
        "Filtered and aggregated to country-days. Forecasts and evaluations added.</p>",
    )
    (output / "report.html").write_text("".join(html) + "</main></html>\n", encoding="utf-8")
