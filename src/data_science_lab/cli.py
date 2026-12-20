"""Command-line entry point for repeatable local runs."""

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig
from .data import load_dataset
from .demo import generate_demo
from .experiments import load_bundle, make_submission, run_experiment
from .protocol import TASKS, StudyConfig
from .study import run_study


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Data Science Lab: fixed-origin retail forecasting"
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
    generate.add_argument("--scenario", choices=["legacy", "stress"], default="legacy")
    study = sub.add_parser("study", help="Run the temporal study or selected investigations")
    study.add_argument(
        "--source", choices=("stores", "retail", "activity", "external"), default="stores"
    )
    study.add_argument("--data", type=Path)
    study.add_argument("--config", type=Path)
    study.add_argument("--output", type=Path, required=True, help="New or empty directory")
    study.add_argument("--tasks", choices=TASKS, nargs="+", help="Store studies only")
    acquire = sub.add_parser(
        "acquire-retail", help="Download the pinned UCI Online Retail II archive"
    )
    acquire.add_argument("--output", type=Path, required=True)
    external = sub.add_parser("acquire-external", help="Download the pinned Zenodo product archive")
    external.add_argument("--output", type=Path, required=True)
    for command, help_text in (
        ("prepare-external", "Aggregate the Zenodo product panel"),
        ("prepare-retail", "Audit and aggregate the complete UCI workbook"),
        ("rescore", "Verify and rescore saved forecasts offline"),
    ):
        action = sub.add_parser(command, help=help_text)
        action.add_argument("--data", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run", help="Compare, evaluate, refit, report, and write a submission")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--config", type=Path)
    audit = sub.add_parser("audit", help="Validate the CSV contract and print a quality report")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("--source", choices=("stores", "retail", "external"), default="stores")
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
            print(generate_demo(args.output, seed=args.seed, scenario=args.scenario))
        elif args.command in ("acquire-retail", "prepare-retail"):
            from .retail_data import acquire, prepare

            record = (
                acquire(args.output)
                if args.command == "acquire-retail"
                else prepare(args.data, args.output)
            )
            print(json.dumps(record, indent=2))
        elif args.command in ("acquire-external", "prepare-external"):
            from .external_data import acquire_external, prepare_external

            record = (
                acquire_external(args.output)
                if args.command == "acquire-external"
                else prepare_external(args.data, args.output)
            )
            print(json.dumps(record, indent=2))
        elif args.command == "rescore":
            from .retail_run import rescore

            replay = rescore(args.data, args.output)
            changed = [k for k, v in replay["identical"].items() if not v]
            if changed:
                raise ValueError(
                    f"Replay written to {args.output}. Output hashes differ for {changed}"
                )
            print(f"All {len(replay['identical'])} tables matched in {args.output}")
        elif args.command == "study":
            if args.source in ("activity", "external"):
                from .activity_run import run_activity
                from .activity_study import ActivityConfig

                if args.data is None or args.tasks or not args.config:
                    raise ValueError(
                        "Specify --data, --config and omit --tasks for activity studies"
                    )
                manifest = run_activity(
                    args.data,
                    args.output,
                    ActivityConfig.from_json(args.config),
                    external=args.source == "external",
                )
            elif args.source == "retail":
                from .retail_run import run_retail

                if args.data is None or args.tasks or not args.config:
                    raise ValueError(
                        "Specify --data, --config and omit --tasks for the retail study"
                    )
                manifest = run_retail(args.data, args.output, StudyConfig.from_json(args.config))
            else:
                cfg = StudyConfig.from_json(args.config) if args.config else StudyConfig()
                manifest = run_study(
                    args.data or Path("data/demo"), args.output, cfg, tasks=args.tasks or TASKS
                )
            print(f"{manifest['source']} | {manifest['elapsed_seconds']:.1f}s")
            print(f"Report: {args.output / 'report.html'}")
        elif args.command == "audit":
            if args.source == "external":
                from .external_data import load_external

                print(json.dumps(load_external(args.data)[1], indent=2))
            elif args.source == "retail":
                from .retail_data import load_retail

                print(json.dumps(load_retail(args.data)[1], indent=2))
            else:
                print(json.dumps(load_dataset(args.data).audit, indent=2))
        elif args.command == "predict":
            # joblib uses pickle: load only artifacts you created or trust.
            if (
                args.output.resolve()
                in {
                    (args.data / name).resolve()
                    for name in (
                        "train.csv",
                        "test.csv",
                        "store.csv",
                        "dataset_info.json",
                        "sample_submission.csv",
                    )
                }
                or args.output.resolve() == args.artifact.resolve()
            ):
                raise ValueError(
                    "Choose a prediction output separate from source data and artifact"
                )
            bundle = load_bundle(args.artifact)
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
    except (ValueError, OSError, TypeError) as error:
        parser.exit(2, f"Error: {error}\n")
