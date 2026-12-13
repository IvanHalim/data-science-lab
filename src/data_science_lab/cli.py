"""Command-line entry point for repeatable local runs."""

import argparse
import json
from pathlib import Path

import joblib

from .config import ExperimentConfig
from .data import load_dataset
from .demo import generate_demo
from .experiments import make_submission, run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Data Science Lab: Rossmann-style fixed-origin forecasting"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate synthetic data and run the complete experiment")
    demo.add_argument("--output", type=Path, default=Path("reports/my-demo"))
    demo.add_argument("--config", type=Path)
    generate = sub.add_parser(
        "generate-demo", help="Write seeded Rossmann-compatible synthetic CSVs"
    )
    generate.add_argument("--output", type=Path, default=Path("data/demo"))
    generate.add_argument("--seed", type=int, default=42)
    run = sub.add_parser("run", help="Compare, evaluate, refit, report, and write a submission")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--config", type=Path)
    audit = sub.add_parser("audit", help="Validate the CSV contract and print a quality report")
    audit.add_argument("--data", type=Path, required=True)
    predict = sub.add_parser("predict", help="Predict from a trusted local saved artifact")
    predict.add_argument("--artifact", type=Path, required=True)
    predict.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory with train/test/store.csv; test contains future rows",
    )
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate-demo":
            print(generate_demo(args.output, seed=args.seed))
        elif args.command == "audit":
            print(json.dumps(load_dataset(args.data).audit, indent=2))
        elif args.command == "predict":
            # joblib uses pickle: load only artifacts you created or trust.
            bundle = joblib.load(args.artifact)
            dataset = load_dataset(args.data)
            prediction = bundle["model"].predict(dataset.test)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            make_submission(dataset.test, prediction).to_csv(args.output, index=False)
            print(f"Wrote {len(prediction)} predictions to {args.output}")
        else:
            config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
            data = (
                generate_demo(
                    args.output / "demo-data", horizon_days=config.horizon_days, seed=config.seed
                )
                if args.command == "demo"
                else args.data
            )
            result = run_experiment(
                data, args.output, config, progress=lambda message: print(message, flush=True)
            )
            print(f"Source: {result['source']}")
            print(
                f"Selected: {result['selected_model']}; holdout RMSPE: {result['holdout_metrics']['rmspe']:.4f}"
            )
            print(f"Report: {args.output / 'report.html'}")
    except (ValueError, FileNotFoundError, TypeError) as error:
        parser.exit(2, f"Error: {error}\n")
