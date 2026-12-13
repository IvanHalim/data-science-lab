"""Self-contained, offline reader for a study run (including individual tasks)."""

from html import escape

import pandas as pd

STYLE = """
*{box-sizing:border-box}body{margin:0;color:#173343;background:#f2f5f4;font:16px/1.55 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:32px 16px}header,section{border-radius:12px;margin-bottom:20px;
padding:24px;background:white;border:1px solid #dce4e7}header{background:#103242;color:white}
h1,h2,h3{margin:0 0 8px;line-height:1.2}h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.03em}
header small{color:#8fe1cf;font-weight:700;letter-spacing:.12em}header p{color:#fdd18e}
p{max-width:90ch;margin:12px 0}.scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;
white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}td,th{text-align:right!important;
border-bottom:1px solid #e6ecec;padding:8px}th{color:#21625e}td:first-child,th:first-child{text-align:left!important}
tr:hover{background:#f8f6f1}.bars{margin:22px 0}.bar{display:grid;grid-template-columns:minmax(110px,26%) 1fr 75px;
align-items:center;gap:10px;margin:6px 0;font-size:14px;overflow-wrap:anywhere}.bar b{background:#25817a;height:14px;
border-radius:2px}.bar span:last-child{font-variant-numeric:tabular-nums;text-align:right}
"""


def table(frame):
    data = frame.rename(columns=lambda x: x.replace("_", " "))
    return (
        '<div class="scroll">'
        + data.to_html(index=False, border=0, na_rep="—", float_format=lambda x: f"{x:.4f}")
        + "</div>"
    )


def bars(frame):
    peak = max(1e-12, frame.rmspe.max())
    rows = []
    for row in frame.itertuples():
        if pd.isna(row.rmspe):
            continue
        rows.append(
            f'<div class="bar"><span>{escape(row.recipe)}</span>'
            f'<b style="width:{100 * row.rmspe / peak:.3f}%"></b><span>{row.rmspe:.4f}</span></div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def write_study_report(output, source, cfg, result):
    blocks = result["splits"]
    title = f"Retail forecasting over {cfg.horizon_days} days"
    body = [
        f'<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{STYLE}</style><main><header>"
        f"<small>DATA SCIENCE LAB / TEMPORAL STUDY</small><h1>{title}</h1>"
        f"<p>{escape(source)}</p>{result['effective_rows']:,} labeled rows · "
        f"{len(result['stores'])} stores · up to {cfg.max_training_rows:,} keys per fit · "
        f"seed {cfg.seed}</header>"
    ]
    notes = [f"# {title}", source]

    def section(heading, detail, content):
        notes.extend(["## " + heading, detail])
        body.append(
            f"<section><h2>{escape(heading)}</h2><p>{escape(detail)}</p>{content}</section>"
        )

    section(
        "Forecast calendar",
        "Each row covers one issuance. Later searches can use past assessment blocks. "
        "Calibration and final labels stay outside search. Reserved blocks are shown even when unused.",
        table(blocks),
    )
    sample = result["training"][0]
    section(
        "How much history entered the fit?",
        f"At the first fit on {sample['fit_cutoff']}, {len(sample['origins'])} origins "
        f"spaced {cfg.stride} days apart produced {sample['generated_examples']:,} eligible "
        f"forecast keys for {sample['eligible_labels']:,} distinct store-day labels. "
        f"The fit used {sample['fitted_examples']:,} keys for {sample['fitted_labels']:,} labels. "
        "We sample keys uniformly without replacement when the cap binds.",
        "<p>See the training records in run_manifest.json for each cutoff and horizon distribution.</p>",
    )
    captions = {
        "strategy": (
            "History endpoint",
            "Direct uses history through issue day. Fixed aligns the endpoint with the target weekday.",
        ),
        "ablation": (
            "Feature groups",
            "Known closures always predict zero. Removing a parent also removes its interactions. Differences measure predictive usefulness under this recipe.",
        ),
        "objective": (
            "Training loss",
            "Each fit uses identical positive examples. Relative weights are proportional to inverse squared sales with mean one.",
        ),
        "tuning": (
            "Nested assessment",
            "Each later block assesses the preceding search procedure. Redesign based on these scores makes them development feedback.",
        ),
        "robustness": (
            "Information and demand shocks",
            "Frozen Ridge. Only level_shift changes outcomes. The other perturbations change forecast inputs. Promo sensitivity has no causal interpretation.",
        ),
        "cold_start": (
            "Unseen stores",
            "The same stores are scored twice. The cold fit excludes all their history, including supervised labels. The reference knows their earlier sales.",
        ),
    }
    if "pooled" in result:
        for name, group in result["pooled"].groupby("experiment", sort=False):
            heading, description = captions[name]
            valid = group.dropna(subset=["rmspe"])
            by_name = group.set_index("recipe")
            if name == "robustness":
                delta = by_name.loc["unknown_open", "mae"] - by_name.loc["observed", "mae"]
                description += (
                    f" Hiding opening status changed all-row MAE by {delta:+,.1f}. "
                    "RMSPE omits the zero-sales days most exposed to that failure."
                )
            elif name == "cold_start":
                description += (
                    f" Cold-start MAE was {by_name.loc['cold', 'mae']:,.1f} compared with "
                    f"{by_name.loc['with_history', 'mae']:,.1f} with history."
                )
            elif name == "tuning":
                row = group.iloc[0]
                description += (
                    f" Pooled outer RMSPE was {row.rmspe:.4f} "
                    f"over {row.n_positive:,} positive targets."
                )
            elif not valid.empty:
                best = valid.loc[valid.rmspe.idxmin()]
                description += (
                    f" Lowest pooled development RMSPE was {best.rmspe:.4f} "
                    f"for {best.recipe} across {best.n_positive:,} positive targets. "
                    f"Deltas subtract {best.reference}."
                )
            cols = [
                "recipe",
                "rmspe",
                "delta_rmspe",
                "origin_std",
                "mae",
                "rmse",
                "bias",
                "wape",
                "n_rows",
                "n_positive",
                "fit_seconds",
                "predict_seconds",
            ]
            section(heading, description, bars(group) + table(group[cols]))
    if "selections" in result:
        trials = result["trials"]
        selected = result["selections"].iloc[-1]
        section(
            "Selection on earlier blocks",
            f"{cfg.trial_budget} candidates per search. {sum(trials.status != 'ok')} of "
            f"{len(trials)} trial folds failed. Only complete candidates are eligible. "
            "Scores here pool inner predictions. The last search fixes the direct, full, log-scale "
            f"point model at {selected.family} with parameters {selected.params}.",
            table(result["selections"]),
        )
    if "bounds" in result:
        info = result["interval_info"]
        final = result["final_metrics"]
        rows = result["interval_metrics"]
        summary = rows[(rows.dimension == "population") & (rows.group == "possibly_open")]
        observed = summary[
            (summary.method == "calibrated") & (summary.scenario == "observed")
        ].iloc[0]
        shifted = summary[(summary.method == "calibrated") & (summary.scenario != "observed")].iloc[
            0
        ]
        coverage = (
            f"Calibrated bounds covered {observed.coverage:.1%} of {observed.n_rows} "
            f"possibly-open rows at a mean width of {observed.width:,.1f}. "
            f"Multiplying sales by 1.5 after issuance gave {shifted.coverage:.1%} coverage."
            if observed.n_rows
            else "No possibly-open targets were available to assess coverage."
        )
        point = (
            f"Point RMSPE {final['rmspe']:.4f} over {final['n_positive']} positive rows."
            if final["n_positive"]
            else "Point RMSPE undefined because all outcomes are zero."
        )
        section(
            "Final evaluation",
            f"Parameters frozen on {blocks.forecast_origin.iloc[-2].date()}. History refreshed on "
            f"{blocks.forecast_origin.iloc[-1].date()}. {point} "
            f"Nominal coverage was {1 - cfg.alpha:.1%}. "
            f"We repaired {info['evaluation_crossings']} of {final['n_rows']} quantile triples by sorting. "
            f"Calibration used {info['calibration_rows']} possibly-open rows and rank {info['rank']}. {coverage}",
            table(
                summary[
                    [
                        "scenario",
                        "method",
                        "n_rows",
                        "coverage",
                        "width",
                        "interval_score",
                        "pinball_low",
                        "pinball_median",
                        "pinball_high",
                    ]
                ]
            ),
        )
    section(
        "Reading the evidence",
        "RMSPE excludes zeros. MAE, RMSE and bias include them. The spread across origins describes variation. "
        "Different forecasts of one target share information. Temporal dependence and drift rule out a blanket "
        "coverage guarantee. Synthetic experiments cannot establish real Rossmann accuracy or business impact.",
        "<p>See run_manifest.json for configurations, hashes, cutoffs and costs. CSV files retain denominators and issued forecast keys.</p>",
    )
    (output / "findings.md").write_text("\n\n".join(notes) + "\n")
    (output / "report.html").write_text("".join(body) + "</main></html>\n")
