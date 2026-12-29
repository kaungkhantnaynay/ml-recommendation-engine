import argparse
from pathlib import Path

from recommender.config import load_config


def check_config(config_path: Path) -> None:
    config = load_config(config_path)

    directories = [
        config.data_dir,
        config.artifact_dir,
        config.report_dir,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    print(f"Project: {config.project_id}")
    print(f"Dataset: {config.dataset_source}")
    print(f"Random seed: {config.random_seed}")
    print("Configuration check passed!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Product Recommendation Engine"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    for name, help_text in (
        ("check", "Validate project configuration"),
        ("prepare", "Validate and publish a canonical dataset"),
        ("split", "Publish chronological purchase splits and validation examples"),
    ):
        subparsers.add_parser(name, help=help_text).add_argument(
            "--config", type=Path, required=True
        )

    for name in ("train", "evaluate"):
        command = subparsers.add_parser(name, help=f"{name.capitalize()} a recommendation model")
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--model", choices=["popularity"], required=True)
        if name == "evaluate":
            command.add_argument("--split", choices=["validation"], required=True)

    args = parser.parse_args()
    try:
        if args.command == "check":
            check_config(args.config)
        elif args.command in {"train", "evaluate"}:
            from recommender.evaluation.runner import evaluate, train

            run = train if args.command == "train" else evaluate
            print(run(load_config(args.config)))
        else:
            from recommender.data.pipeline import prepare, split

            run = prepare if args.command == "prepare" else split
            print(run(load_config(args.config)))
    except (ValueError, OSError) as error:
        parser.error(str(error))
