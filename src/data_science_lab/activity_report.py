"""Self-contained activity and uncertainty report from the saved scoring tables."""

from html import escape

import pandas as pd

from .retail_report import EXTRA
from .study_report import STYLE, table

FOCUS = ["seasonal_naive", "median_pooled", "median_series", "mixture_median"]
LABELS = {
    "seasonal_naive": "Seasonal naive",
    "historical_mean": "Historical mean",
    "median_pooled": "Pooled median",
    "median_series": "Per-series median",
    "median_onehot": "One-hot median",
    "median_reweighted": "Reweighted median",
    "boost_fixed": "Log booster",
    "boost_tuned": "Tuned log booster",
    "ridge_positive": "Ridge · positive",
    "ridge_nonnegative": "Ridge · all days",
    "ridge_calendar": "Ridge · no history",
    "ridge_tuned": "Tuned Ridge",
    "mixture_median": "Mixture median",
    "mixture_mean": "Mixture mean · diagnostic",
}


def _table(frame, fields, series):
    data = frame[fields.split()].copy()
    for col in data:
        if col in ("recipe", "reference"):
            data[col] = data[col].replace(LABELS)
        elif col == "method":
            data[col] = data[col].replace({"country": series})
        elif col == "reason":
            data[col] = data[col].replace({"missing_country": "missing_" + series})
        elif col in ("wape", "coverage", "error_share", "observed_rate", "mean_p_active"):
            data[col] = data[col].map(lambda x: f"{x:.1%}", na_action="ignore")
        elif pd.api.types.is_float_dtype(data[col]):
            digits = 4 if col == "brier" else 2
            data[col] = data[col].map(lambda x: f"{x:,.{digits}f}", na_action="ignore")
    return table(data.rename(columns={"Country": series.title(), "n_rows": "rows"}))


def _bars(title, scores, scale):
    bars = []
    for recipe in FOCUS:
        mae = scores.at[recipe, "mae"]
        color = "naive" if recipe == "seasonal_naive" else ""
        bars.append(
            f'<div class="bar"><span>{LABELS[recipe]}</span>'
            f'<b class="{color}" style="width:{100 * mae / scale:.3f}%"></b>'
            f"<span>{mae:,.2f}</span></div>"
        )
    return f"<div><h3>{title}</h3>{''.join(bars)}</div>"


def _tradeoff(rows, nominal, series):
    mix = rows[rows.distribution == "mixture"].set_index("method")
    pooled, local = mix.loc["pooled"], mix.loc["country"]
    if local.status != "ok":
        return "This group is too small to assess the calibration change."
    closer = abs(local.coverage - nominal) + 1e-12 < abs(pooled.coverage - nominal)
    better = local.interval_score < pooled.interval_score
    verdict = (
        "both criteria met"
        if closer and better
        else "mixed"
        if closer or better
        else "neither criterion met"
    )
    return (
        f"Mixture, pooled to {series} correction · {verdict}. "
        f"Coverage went from {pooled.coverage:.1%} to {local.coverage:.1%}, "
        f"mean width from {pooled.width:,.2f} to {local.width:,.2f} "
        f"and interval score from {pooled.interval_score:,.2f} to {local.interval_score:,.2f}."
    )


def _credit(audit, external):
    # Keep outbound links confined to the two reviewed public sources.
    if external:
        from .external_data import IDENTITY
    else:
        from .retail_data import IDENTITY
    if audit.get("retrieval", {}).get("doi") != IDENTITY["doi"]:
        return "<p>Fixture run. No public source attribution verified.</p>"
    return (
        f'<p class="muted">Adapted from <a href="{IDENTITY["doi"]}">'
        f"{escape(IDENTITY['attribution'])}</a> "
        f'<a href="{IDENTITY["license_url"]}">{IDENTITY["license"]}</a>. '
        "Filtered and aggregated to daily series. Forecasts and diagnostics added.</p>"
    )


def write_activity_report(output, study, audit, tables):
    cfg = study.cfg
    external = study.phase == "external"
    series = "product" if external else "country"
    unit = "reported PC-scale units" if external else "GBP"
    title = "Reported product quantities" if external else "Gross positive invoiced value"
    label = "External assessment" if external else "Exposed assessment"
    boundary = (
        "This separate retail panel tests transfer to anonymized products. Dates were shifted and "
        "quantities may have been transformed. Future UK invoice accuracy remains unconfirmed."
        if external
        else "This retrospective comparison reuses the UCI Online Retail II period that motivated the "
        "redesign. These outcomes cannot independently confirm improvement."
    )
    if audit.get("retrieval", {}).get("fixture"):
        label = "Synthetic fixture · " + label
        boundary = "These artificial rows test the workflow. They provide no empirical evidence."
    pooled, slices = tables["pooled"], tables["slices"]
    dev, test = [
        pooled[pooled.phase == phase].set_index("recipe") for phase in ("development", study.phase)
    ]
    ref, mix = test.loc["seasonal_naive"], test.loc["mixture_median"]
    final = study.splits.iloc[-1]
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title} · {label}</title><style>{STYLE}{EXTRA}"
        ".bar{grid-template-columns:minmax(115px,32%) 1fr 90px;font-size:14px}"
        "a{overflow-wrap:anywhere}summary:focus{outline:2px solid #397478}"
        "</style><main><header>"
        f"<small>DATA SCIENCE LAB &nbsp; / &nbsp; {label.upper()}</small>"
        f"<h1>{title} over {cfg.horizon_days} days</h1>"
        f"<p>{boundary}</p>{final.start:%d %b %Y} – {final.end:%d %b %Y} · "
        f"{ref.n_rows:,} {series}-days · {ref.n_zero:,} zeros · {unit}</header>"
    ]

    def show(rows, fields):
        return _table(rows, fields, series)

    def more(heading, rows, fields):
        return f"<details><summary>{heading}</summary>{show(rows, fields)}</details>"

    def section(heading, text, body):
        html.append(f"<section><h2>{heading}</h2><p>{escape(text)}</p>{body}</section>")

    scale = max(1.0, dev.loc[FOCUS, "mae"].max(), test.loc[FOCUS, "mae"].max())
    assessed = slices[slices.phase == study.phase]
    positive = assessed[
        (assessed.dimension == "outcome") & (assessed.group == "positive")
    ].set_index("recipe")
    test = test.assign(positive_mae=positive.mae, positive_bias=positive.bias)
    positive_delta = positive.at["mixture_median", "mae"] - positive.at["seasonal_naive", "mae"]
    comparison = (
        f"On positive days the corresponding difference was {positive_delta:+,.2f}. "
        if pd.notna(positive_delta)
        else ""
    )
    section(
        "Did the mixture beat seasonal naive?",
        f"The mixture median had all-day MAE of {mix.mae:,.2f} versus {ref.mae:,.2f} for "
        f"seasonal naive, a difference of {mix.mae - ref.mae:+,.2f} {unit} per {series}-day. "
        f"{comparison}Lower mean absolute error wins the prespecified comparison. Every day has equal weight.",
        '<div class="charts">'
        + _bars("Rolling development · MAE", dev, scale)
        + _bars(label + " · MAE", test, scale)
        + "</div>"
        + f"<h3>{label} · all days and {ref.n_positive:,} positive days</h3>"
        + show(test.reset_index(), "recipe mae bias positive_mae positive_bias rmse wape")
        + "<p class='muted'>Bias is forecast minus observation. WAPE divides absolute error by "
        "observed total and is undefined at zero. The mixture mean is a volume diagnostic. "
        "The median is the declared point forecast.</p>",
    )
    diagnosis = pd.DataFrame(study.diagnosis)
    latest = diagnosis[diagnosis.forecast_origin.eq(final.forecast_origin)]
    baseline = latest[latest.recipe == "median_pooled"].iloc[0]
    section(
        "Where did the zeros come from?",
        f"The pooled original-scale median was already zero on {baseline.raw_zero_count:,} "
        f"of {baseline.n_rows:,} keys before clipping. A further {baseline.negative_before_clip:,} "
        "negative outputs were clipped to zero. The median uses no log transformation. "
        "Separate controls change the series encoding, fit one model per series or give each "
        "repeated label the same total influence.",
        more(
            "Median controls · training support and clipping",
            latest,
            "recipe series train_rows train_zeros distinct_labels unique_codes n_rows raw_zero_count negative_before_clip",
        ),
    )
    per_series = assessed[assessed.dimension == "Country"]
    concentration = (
        f"{ref.largest_value_country} accounted for {ref.largest_value_share:.1%} of the observed total. "
        f"Excluding just this series changes seasonal MAE to {ref.mae_without_largest_value:,.2f} "
        f"and mixture MAE to {mix.mae_without_largest_value:,.2f}. All series remain in the primary score."
        if pd.notna(ref.mae_without_largest_value)
        else "A largest-series exclusion is undefined for this panel."
    )
    section(
        "Where did the errors concentrate?",
        concentration,
        "<h3>Mixture median · assessment by "
        + series
        + "</h3>"
        + show(
            per_series[per_series.recipe == "mixture_median"],
            "group n_rows n_zero mae bias delta_mae error_share",
        )
        + "<p>Delta MAE subtracts seasonal naive on the same keys. Error share is the fraction of "
        "total absolute error attributable to each series.</p>"
        + more(
            "Both zero and positive outcomes",
            assessed[assessed.dimension == "outcome"],
            "recipe group n_rows status mae bias delta_mae",
        ),
    )
    components = tables["components"]
    reliability = tables["reliability"]
    section(
        "Which component missed?",
        "The classifier estimates the probability of a positive observation. Brier loss averages "
        "squared probability error, including exact zero and one. The positive lognormal median is "
        "scored only on observed positives. The combined median is zero whenever inactivity has "
        "at least half the probability.",
        show(
            components[components.dimension != "horizon_week"],
            "group n_rows n_positive observed_rate mean_p_active brier positive_status positive_mae positive_bias",
        )
        + more(
            "Activity reliability · five bins, including 1 in the last bin",
            reliability[reliability.dimension == "population"],
            "bin_lower bin_upper n_rows n_positive observed_rate mean_p_active brier status",
        )
        + f"<p class='muted'>Below {cfg.min_group_size} keys, estimates are suppressed. "
        "The positive component uses its own denominator. A dash also marks unavailable values.</p>",
    )
    nominal = 1 - cfg.alpha
    intervals = tables["interval_metrics"]
    overall = intervals[intervals.dimension == "population"]
    cols = "distribution method n_rows coverage width interval_score lower_misses upper_misses fallback_rows"
    body = show(overall, cols)
    by_series = intervals[intervals.dimension == "Country"]
    uk = by_series[by_series.group == "United Kingdom"]
    if not external and not uk.empty:
        body += (
            "<h3>United Kingdom</h3><p>" + _tradeoff(uk, nominal, series) + "</p>" + show(uk, cols)
        )
    body += (
        "<p>Improvement requires coverage closer to nominal and a lower interval score. The score "
        "penalizes width and the size of misses. Crossed triples are sorted first. Corrections "
        "only widen the band, with the lower bound floored at zero.</p>"
        + more(
            "Mixture by " + series, by_series[by_series.distribution == "mixture"], "group " + cols
        )
        + more(
            "Pinball losses and repaired crossings",
            overall,
            "distribution method pinball_low pinball_median pinball_high repairs",
        )
        + more(
            "Calibration support and fallback",
            tables["corrections"],
            "distribution method Country group_dates calibration_dates calibration_rows rank adjustment reason",
        )
        + f"<p>Each {series} needs {cfg.min_calibration_dates} distinct calibration dates and a "
        "feasible finite rank. Otherwise it uses the pooled correction. Routing uses known series "
        "identity. Serial dependence, common shocks and drift limit future coverage claims.</p>"
    )
    section(
        f"How useful were the {nominal:.0%} intervals?", _tradeoff(overall, nominal, series), body
    )
    paired = tables["paired"]
    rolling = tables["rolling_interval_metrics"]
    section(
        "How stable were the differences?",
        f"Across {cfg.outer_folds} earlier origins, paired MAE differences subtract seasonal naive. "
        "Each resample draws contiguous calendar blocks with every series and recipe together. "
        "The 5th and 95th percentiles describe sensitivity to the sampled dates. Few origins limit inference.",
        show(
            paired[(paired.reference == "seasonal_naive") & paired.recipe.isin(FOCUS)],
            "recipe block_days dates replicates delta_mae p05 p95",
        )
        + more(
            "Earlier mixture intervals · frozen one horizon before each assessment",
            rolling[(rolling.distribution == "mixture") & (rolling.dimension == "population")],
            "assessment_origin method coverage width interval_score",
        )
        + more(
            "All development point recipes", dev.reset_index(), "recipe n_rows mae bias rmse wape"
        ),
    )
    files = (
        "run_manifest.json data_audit.json trials.csv fits.csv diagnosis.csv predictions.csv distributions.csv "
        "pooled.csv slices.csv paired.csv components.csv reliability.csv corrections.csv interval_metrics.csv"
    )
    links = " · ".join(f'<a href="{name}">{name}</a>' for name in files.split())
    section(
        "What was available at issue?",
        f"The cohort was fixed using observations through {audit['cohort_cutoff']}. Use series identity, calendar, lead and "
        "history available through one issue date. Assume end-of-day availability and count no included "
        "lines as zero recorded activity. Missing feeds or constrained supply can look quiet. "
        "Recorded activity cannot establish latent demand, stockouts, profit or savings.",
        table(study.splits)
        + "<p>Parameters stay fixed across calibration and the next issue. History refreshes only "
        "at issuance. Repeating this assessment cannot supply a fresh independent test.</p>"
        + f"<h3>Evidence files</h3><p>{links}</p>"
        + _credit(audit, external),
    )
    with (output / "report.html").open("x", encoding="utf-8") as report:
        report.write("".join(html) + "</main></html>\n")
